"""
TabPFN Nightly Walk-Forward Backtest
=====================================
Runs after EOD learning to validate TabPFN's predictive accuracy against
actual outcomes for tickers in the closed trade history.

Method: expanding window over last 60 trading days per ticker.
  For each day t:
    - Train on rows 0..t-1
    - Predict on row t
    - Record predicted vs actual direction and return

Metrics saved to performance/tabpfn_stats.json:
  dir_accuracy_1d  — rolling 20-evaluation directional hit rate (1-day)
  dir_accuracy_5d  — rolling 20-evaluation directional hit rate (5-day)
  mae_1d           — mean absolute error of return estimate (1-day)
  mae_5d           — mean absolute error of return estimate (5-day)
  n_evaluated      — total walk-forward evaluations completed
  last_run         — ISO timestamp

Minimum data guard: skipped entirely if < 20 closed trades exist.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

_BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE = os.path.join(_BASE_DIR, "trades.json")
STATS_FILE  = os.path.join(_BASE_DIR, "tabpfn_stats.json")

_ET = ZoneInfo("America/New_York")
_MIN_CLOSED_TRADES = 20
_MIN_TRAIN_ROWS    = 20
_DIR_THRESHOLD     = 0.005   # +0.5% = "up"
_LOOKBACK_DAYS     = 60      # trading days of bars per ticker for backtest


def run_backtest() -> dict:
    """
    Entry point. Called from EOD hook in main.py.
    Returns the stats dict written to tabpfn_stats.json.
    """
    # ── Import guard ──────────────────────────────────────────────────────────
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
    except ImportError:
        logger.warning("[TabPFN Backtest] tabpfn not installed — skipping nightly backtest")
        return {}

    # ── Load closed trades ────────────────────────────────────────────────────
    try:
        with open(TRADES_FILE) as f:
            all_trades = json.load(f)
    except Exception as e:
        logger.warning(f"[TabPFN Backtest] Cannot read trades.json: {e}")
        return {}

    closed = [t for t in all_trades if t.get("closed")]
    if len(closed) < _MIN_CLOSED_TRADES:
        logger.info(
            f"[TabPFN Backtest] Only {len(closed)} closed trades — need "
            f"{_MIN_CLOSED_TRADES} to run backtest. Skipping."
        )
        return {}

    # Unique tickers in closed trades
    tickers = list({t["ticker"] for t in closed})
    logger.info(f"[TabPFN Backtest] Starting walk-forward backtest | {len(tickers)} tickers")

    from agents.tabpfn_predictor import _compute_feature_matrix, _MIN_TRAIN_ROWS as _pred_min

    # ── Fetch OHLCV for each ticker ───────────────────────────────────────────
    try:
        from data.market_data import MarketDataClient
        mdc = MarketDataClient()
    except Exception as e:
        logger.warning(f"[TabPFN Backtest] Cannot init MarketDataClient: {e}")
        return {}

    all_results_1d: list[dict] = []  # {predicted_dir, actual_dir, pred_ret, actual_ret}
    all_results_5d: list[dict] = []

    for ticker in tickers:
        try:
            # Fetch enough bars for feature warm-up (400 calendar days → ~280 trading)
            ohlcv = mdc.get_ohlcv(ticker, days=400)
        except Exception as e:
            logger.debug(f"[TabPFN Backtest] {ticker}: OHLCV fetch failed — {e}")
            continue

        # Use the last _LOOKBACK_DAYS + buffer trading bars
        backtest_window = 60 + 200  # 200 extra for feature warm-up
        ohlcv = ohlcv.tail(backtest_window).copy()

        if len(ohlcv) < _MIN_TRAIN_ROWS + 5:
            continue

        try:
            feat_df = _compute_feature_matrix(ohlcv, scan_hour=10)
        except Exception as e:
            logger.debug(f"[TabPFN Backtest] {ticker}: feature computation failed — {e}")
            continue

        # Fill NaN with column median
        col_medians = feat_df.median()
        feat_df = feat_df.fillna(col_medians)
        close_vals = ohlcv["close"].reindex(feat_df.index).values
        X_all = feat_df.values

        n = len(X_all)

        # Expanding window: start from _MIN_TRAIN_ROWS, walk forward
        # Use only the last _LOOKBACK_DAYS evaluations to keep compute bounded
        eval_start = max(_MIN_TRAIN_ROWS, n - _LOOKBACK_DAYS - 5)

        for t in range(eval_start, n - 1):
            # ── 1-day evaluation ─────────────────────────────────────────────
            X_train = X_all[:t]
            fwd_ret_1d = (close_vals[1:t+1] / close_vals[:t]) - 1
            y_train_dir = (fwd_ret_1d >= _DIR_THRESHOLD).astype(int)
            y_train_ret = fwd_ret_1d * 100

            if len(np.unique(y_train_dir)) < 2:
                continue  # TabPFN needs both classes

            X_pred = X_all[[t]]
            actual_ret_1d = (close_vals[t+1] / close_vals[t] - 1) * 100

            try:
                clf = TabPFNClassifier()
                clf.fit(X_train, y_train_dir)
                pred_prob_1d = float(clf.predict_proba(X_pred)[0, 1])
                pred_dir_1d  = int(pred_prob_1d >= 0.5)

                reg = TabPFNRegressor()
                reg.fit(X_train, y_train_ret)
                pred_ret_1d = float(reg.predict(X_pred)[0])

                actual_dir_1d = int(actual_ret_1d >= _DIR_THRESHOLD * 100)
                all_results_1d.append({
                    "ticker":       ticker,
                    "predicted_dir": pred_dir_1d,
                    "actual_dir":    actual_dir_1d,
                    "pred_ret":      pred_ret_1d,
                    "actual_ret":    actual_ret_1d,
                })
            except Exception:
                pass

            # ── 5-day evaluation ─────────────────────────────────────────────
            if t + 5 < n:
                try:
                    if t < _MIN_TRAIN_ROWS + 4:
                        pass
                    else:
                        X_train5 = X_all[:t-4]
                        fwd_ret_5d = (close_vals[5:t-3] / close_vals[:t-4]) - 1
                        fwd_ret_5d = fwd_ret_5d[:len(X_train5)]
                        y_train_dir5 = (fwd_ret_5d >= _DIR_THRESHOLD).astype(int)
                        y_train_ret5 = fwd_ret_5d * 100

                        if len(X_train5) >= _MIN_TRAIN_ROWS and len(np.unique(y_train_dir5)) >= 2:
                            actual_ret_5d = (close_vals[t+5] / close_vals[t] - 1) * 100

                            clf5 = TabPFNClassifier()
                            clf5.fit(X_train5, y_train_dir5)
                            pred_prob_5d = float(clf5.predict_proba(X_pred)[0, 1])
                            pred_dir_5d  = int(pred_prob_5d >= 0.5)

                            reg5 = TabPFNRegressor()
                            reg5.fit(X_train5, y_train_ret5)
                            pred_ret_5d = float(reg5.predict(X_pred)[0])

                            actual_dir_5d = int(actual_ret_5d >= _DIR_THRESHOLD * 100)
                            all_results_5d.append({
                                "ticker":        ticker,
                                "predicted_dir": pred_dir_5d,
                                "actual_dir":    actual_dir_5d,
                                "pred_ret":      pred_ret_5d,
                                "actual_ret":    actual_ret_5d,
                            })
                except Exception:
                    pass

    # ── Compute metrics ───────────────────────────────────────────────────────
    stats: dict = {
        "dir_accuracy_1d": None,
        "dir_accuracy_5d": None,
        "mae_1d":          None,
        "mae_5d":          None,
        "n_evaluated":     len(all_results_1d),
        "last_run":        datetime.now(_ET).isoformat(),
    }

    if all_results_1d:
        # Rolling 20-evaluation accuracy (last 20)
        last20_1d = all_results_1d[-20:]
        hits = sum(1 for r in last20_1d if r["predicted_dir"] == r["actual_dir"])
        stats["dir_accuracy_1d"] = round(hits / len(last20_1d), 4)
        mae = float(np.mean([abs(r["pred_ret"] - r["actual_ret"]) for r in all_results_1d]))
        stats["mae_1d"] = round(mae, 4)

    if all_results_5d:
        last20_5d = all_results_5d[-20:]
        hits5 = sum(1 for r in last20_5d if r["predicted_dir"] == r["actual_dir"])
        stats["dir_accuracy_5d"] = round(hits5 / len(last20_5d), 4)
        mae5 = float(np.mean([abs(r["pred_ret"] - r["actual_ret"]) for r in all_results_5d]))
        stats["mae_5d"] = round(mae5, 4)

    # ── Persist ───────────────────────────────────────────────────────────────
    tmp = STATS_FILE + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(stats, f, indent=2)
        os.replace(tmp, STATS_FILE)
    except Exception as e:
        logger.warning(f"[TabPFN Backtest] Failed to write tabpfn_stats.json: {e}")

    logger.info(
        f"[TabPFN Backtest] Complete | "
        f"n_eval={stats['n_evaluated']} "
        f"acc_1d={stats['dir_accuracy_1d']} "
        f"acc_5d={stats['dir_accuracy_5d']} "
        f"mae_1d={stats['mae_1d']} "
        f"mae_5d={stats['mae_5d']}"
    )
    return stats
