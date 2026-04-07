"""
TabPFN Forward Price Predictor
==============================
Shadow-mode agent that predicts the underlying stock's directional movement
and return magnitude over 1-day and 5-day horizons using TabPFN.

Runs as a non-blocking shadow task after the conviction gate passes.
Output is logged and attached to trade records but has ZERO influence on
trade decisions, scoring, SL/TP, or position sizing.

Output schema (attached to every trade record):
  tabpfn_1d_dir_prob    — probability of ≥+0.5% move over next 1 trading day
  tabpfn_1d_return_est  — estimated return % over 1 day (regression)
  tabpfn_5d_dir_prob    — probability of ≥+0.5% move over next 5 trading days
  tabpfn_5d_return_est  — estimated return % over 5 days (regression)
  tabpfn_n_train        — number of training rows used
  tabpfn_skipped        — True if prediction was skipped
  tabpfn_skip_reason    — reason for skip (or null)
"""

import asyncio
from typing import Optional

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Import guard — TabPFN is optional ────────────────────────────────────────
_TABPFN_AVAILABLE = False
_TABPFN_WARNED = False

try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    _TABPFN_AVAILABLE = True
except ImportError:
    pass

# Minimum number of training rows required to fit
_MIN_TRAIN_ROWS = 20
# Direction threshold: forward return >= this → label 1 (up)
_DIR_THRESHOLD = 0.005  # +0.5%
# Timeout applied externally (orchestrator wraps with asyncio.wait_for)
TABPFN_TIMEOUT = 10  # seconds


def _skipped(reason: str) -> dict:
    return {
        "tabpfn_1d_dir_prob":   None,
        "tabpfn_1d_return_est": None,
        "tabpfn_5d_dir_prob":   None,
        "tabpfn_5d_return_est": None,
        "tabpfn_n_train":       0,
        "tabpfn_skipped":       True,
        "tabpfn_skip_reason":   reason,
    }


def _compute_feature_matrix(df: pd.DataFrame, scan_hour: int = 10) -> pd.DataFrame:
    """
    Compute the 14-feature matrix for each row of OHLCV data.
    Returns a DataFrame with the same index as df.
    NaN rows appear during indicator warm-up periods.
    """
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]

    # 1. RSI(14)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = (100 - 100 / (1 + rs)).fillna(50.0)

    # 2-4. MACD(12,26,9)
    ema12       = close.ewm(span=12, adjust=False).mean()
    ema26       = close.ewm(span=26, adjust=False).mean()
    macd        = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist   = macd - macd_signal

    # 5-7. EMA distance (%)
    ema20      = close.ewm(span=20, adjust=False).mean()
    ema50      = close.ewm(span=50, adjust=False).mean()
    ema200     = close.ewm(span=200, adjust=False).mean()
    ema20_dist  = (close - ema20)  / ema20  * 100
    ema50_dist  = (close - ema50)  / ema50  * 100
    ema200_dist = (close - ema200) / ema200 * 100

    # 8. Above VWAP (rolling 20d)
    typical    = (high + low + close) / 3
    vwap_num   = (typical * volume).rolling(20).sum()
    vwap_den   = volume.rolling(20).sum()
    vwap       = vwap_num / vwap_den.replace(0, np.nan)
    above_vwap = (close > vwap).astype(float)

    # 9. ATR(14) as % of price
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high   - prev_close).abs(),
        (low    - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr     = tr.rolling(14).mean()
    atr_pct = atr / close * 100

    # 10. Volume ratio (today vs 20d avg, excluding today to avoid look-ahead)
    vol_avg      = volume.rolling(20).mean().shift(1)
    volume_ratio = volume / vol_avg.replace(0, np.nan)

    # 11. Bollinger Band position (0 = lower, 1 = upper)
    bb_mid  = close.rolling(20).mean()
    bb_std  = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_range = (bb_upper - bb_lower).replace(0, np.nan)
    bb_position = (close - bb_lower) / bb_range

    # 12. 20-day realized volatility (annualized)
    log_ret = np.log(close / close.shift(1))
    rv_20   = log_ret.rolling(20).std() * np.sqrt(252)

    # 13. Day of week (0=Mon … 4=Fri)
    day_of_week = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # 14. Hour of day — 10.0 for historical rows; caller sets last row to actual scan hour
    hour_of_day = pd.Series(float(scan_hour), index=df.index)

    feat_df = pd.DataFrame({
        "rsi":         rsi,
        "macd":        macd,
        "macd_signal": macd_signal,
        "macd_hist":   macd_hist,
        "ema20_dist":  ema20_dist,
        "ema50_dist":  ema50_dist,
        "ema200_dist": ema200_dist,
        "above_vwap":  above_vwap,
        "atr_pct":     atr_pct,
        "volume_ratio":volume_ratio,
        "bb_position": bb_position,
        "rv_20":       rv_20,
        "day_of_week": day_of_week,
        "hour_of_day": hour_of_day,
    }, index=df.index)

    return feat_df


def predict_ticker(
    ticker: str,
    ohlcv: pd.DataFrame,
    scan_hour: int = 10,
) -> dict:
    """
    Fit TabPFN models and return a prediction dict for the current bar.

    Args:
        ticker:    Ticker symbol (for logging only)
        ohlcv:     DataFrame with columns [open, high, low, close, volume],
                   at least 120+ trading days of history (400 calendar days recommended)
        scan_hour: Hour of day (ET) when the scan is running (feature 14)

    Returns:
        Prediction dict (see module docstring for schema)
    """
    global _TABPFN_WARNED

    if not _TABPFN_AVAILABLE:
        if not _TABPFN_WARNED:
            logger.warning("[TabPFN] tabpfn not installed — predictor disabled. "
                           "Run: pip install tabpfn")
            _TABPFN_WARNED = True
        return _skipped("tabpfn not installed")

    if ohlcv is None or len(ohlcv) < _MIN_TRAIN_ROWS + 5:
        return _skipped(f"insufficient history ({len(ohlcv) if ohlcv is not None else 0} bars)")

    try:
        # Compute features for all rows
        feat_df = _compute_feature_matrix(ohlcv, scan_hour=scan_hour)

        # Take last 125 rows (120 training + 5 label buffer) for efficiency
        window_size = 125
        feat_window = feat_df.tail(window_size).copy()
        close_window = ohlcv["close"].reindex(feat_window.index)

        # Fill NaN with column median (TabPFN handles NaN but median is cleaner)
        col_medians = feat_window.median()
        feat_window = feat_window.fillna(col_medians)

        n_rows = len(feat_window)
        if n_rows < _MIN_TRAIN_ROWS + 1:
            return _skipped(f"too few clean rows after NaN fill ({n_rows})")

        close_vals = close_window.values  # shape: (n_rows,)
        X_all = feat_window.values        # shape: (n_rows, 14)

        # ── 1-day horizon ──────────────────────────────────────────────────────
        # Training: rows 0..n-2, label based on close[i+1]/close[i]
        X_1d = X_all[:-1]
        fwd_ret_1d = (close_vals[1:] / close_vals[:-1]) - 1
        y_1d_dir = (fwd_ret_1d >= _DIR_THRESHOLD).astype(int)
        y_1d_ret = fwd_ret_1d * 100  # % return

        # Prediction input: last row
        X_pred = X_all[[-1]]

        n_train_1d = len(X_1d)
        if n_train_1d < _MIN_TRAIN_ROWS:
            return _skipped(f"insufficient 1d training rows ({n_train_1d})")

        # Fit 1d classifier
        clf_1d = TabPFNClassifier()
        clf_1d.fit(X_1d, y_1d_dir)
        prob_1d = float(clf_1d.predict_proba(X_pred)[0, 1])

        # Fit 1d regressor
        reg_1d = TabPFNRegressor()
        reg_1d.fit(X_1d, y_1d_ret)
        ret_est_1d = float(reg_1d.predict(X_pred)[0])

        # ── 5-day horizon ──────────────────────────────────────────────────────
        # Training: rows 0..n-6, label based on close[i+5]/close[i]
        if n_rows >= 6 + _MIN_TRAIN_ROWS:
            X_5d = X_all[:-5]
            fwd_ret_5d = (close_vals[5:] / close_vals[:-5]) - 1
            # trim to same length as X_5d
            fwd_ret_5d = fwd_ret_5d[:len(X_5d)]
            y_5d_dir = (fwd_ret_5d >= _DIR_THRESHOLD).astype(int)
            y_5d_ret = fwd_ret_5d * 100

            clf_5d = TabPFNClassifier()
            clf_5d.fit(X_5d, y_5d_dir)
            prob_5d = float(clf_5d.predict_proba(X_pred)[0, 1])

            reg_5d = TabPFNRegressor()
            reg_5d.fit(X_5d, y_5d_ret)
            ret_est_5d = float(reg_5d.predict(X_pred)[0])
        else:
            prob_5d = None
            ret_est_5d = None

        result = {
            "tabpfn_1d_dir_prob":   round(prob_1d, 4),
            "tabpfn_1d_return_est": round(ret_est_1d, 4),
            "tabpfn_5d_dir_prob":   round(prob_5d, 4) if prob_5d is not None else None,
            "tabpfn_5d_return_est": round(ret_est_5d, 4) if ret_est_5d is not None else None,
            "tabpfn_n_train":       n_train_1d,
            "tabpfn_skipped":       False,
            "tabpfn_skip_reason":   None,
        }
        five_d_str = f"{prob_5d:.3f}" if prob_5d is not None else "n/a"
        logger.debug(
            f"[TabPFN] {ticker}: 1d_prob={prob_1d:.3f} 1d_ret={ret_est_1d:.2f}% "
            f"5d_prob={five_d_str} n_train={n_train_1d}"
        )
        return result

    except Exception as e:
        logger.warning(f"[TabPFN] {ticker}: prediction failed — {e}")
        return _skipped(f"exception: {e}")


class TabPFNPredictorAgent:
    """
    Async wrapper for the TabPFN predictor.
    Called from orchestrator.py as a non-blocking shadow task.
    """

    async def predict(
        self,
        ticker: str,
        ohlcv: Optional[pd.DataFrame],
        scan_hour: int = 10,
    ) -> dict:
        """
        Run TabPFN prediction in a thread pool (CPU-bound).
        Returns a prediction dict — never raises.
        """
        try:
            result = await asyncio.to_thread(
                predict_ticker, ticker, ohlcv, scan_hour
            )
            return result
        except Exception as e:
            logger.warning(f"[TabPFN] {ticker}: async predict error — {e}")
            return _skipped(f"async error: {e}")
