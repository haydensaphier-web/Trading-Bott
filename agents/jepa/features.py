"""
JEPA Feature Extraction
=======================
Converts OHLCV + options metadata into a normalized (CONTEXT_BARS, FEATURE_DIM)
float32 array suitable for the JEPAWorldModel encoder.

Feature layout (32 columns per bar):
  [0-11]  Price/momentum block
  [12-21] Vol/options block
  [22-27] Trend/structure block
  [28-31] Temporal encoding block
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

CONTEXT_BARS = 64    # encoder input length (bars)
FEATURE_DIM = 32     # features per bar
_WARMUP = 26         # bars consumed by slowest indicator (EMA-26 for MACD)
_MIN_BARS = CONTEXT_BARS + _WARMUP


@dataclass
class MarketFeatureVector:
    features: np.ndarray   # shape: (CONTEXT_BARS, FEATURE_DIM), float32
    valid: bool
    skip_reason: str = ""


def _zscore_clip(arr: np.ndarray, clip: float = 4.0) -> np.ndarray:
    """Z-score over the array's own values, then clip to ±clip."""
    mu = np.nanmean(arr, axis=0)
    sigma = np.nanstd(arr, axis=0) + 1e-8
    return np.clip((arr - mu) / sigma, -clip, clip)


def extract_features(
    ohlcv: pd.DataFrame,
    iv_rank: Optional[float],
    iv_rv_ratio: Optional[float],
    atm_iv: Optional[float],
    pc_oi_ratio: Optional[float],
    adx: Optional[float],
    di_plus: Optional[float],
    di_minus: Optional[float],
) -> MarketFeatureVector:
    """
    Build the (CONTEXT_BARS, FEATURE_DIM) feature matrix from daily OHLCV data
    and scalar options metadata snapshotted at decision time.

    Options scalars (iv_rank, iv_rv_ratio, etc.) are broadcast across all rows
    because they are only observable at decision time — not historically per bar.
    """
    if len(ohlcv) < _MIN_BARS:
        return MarketFeatureVector(
            features=np.zeros((CONTEXT_BARS, FEATURE_DIM), dtype=np.float32),
            valid=False,
            skip_reason=f"Insufficient bars: {len(ohlcv)} < {_MIN_BARS}",
        )

    df = ohlcv.copy().reset_index(drop=True)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # ── Block 0: Price / momentum (12 cols) ──────────────────────────────────
    log_ret = np.log(close / close.shift(1)).fillna(0.0)
    log_ret_2 = log_ret.rolling(2).sum().fillna(0.0)
    log_ret_5 = log_ret.rolling(5).sum().fillna(0.0)
    log_ret_10 = log_ret.rolling(10).sum().fillna(0.0)
    log_ret_21 = log_ret.rolling(21).sum().fillna(0.0)

    pk_hv = (np.log(high / low) ** 2 / (4 * np.log(2))).rolling(20).mean().fillna(0.0)
    pk_hv_5 = (np.log(high / low) ** 2 / (4 * np.log(2))).rolling(5).mean().fillna(0.0)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rolling_std = close.rolling(20).std(ddof=0).replace(0, np.nan)
    vwap_dev = ((close - close.rolling(20).mean()) / rolling_std).fillna(0.0)
    vol_ratio = (volume / volume.rolling(20).mean().replace(0, np.nan)).fillna(1.0)
    price_vs_ema20 = ((close - ema20) / ema20).fillna(0.0)

    block0 = np.stack([
        log_ret.values,
        log_ret_2.values,
        log_ret_5.values,
        log_ret_10.values,
        log_ret_21.values,
        pk_hv.values,
        pk_hv_5.values,
        vwap_dev.values,
        vol_ratio.values,
        price_vs_ema20.values,
        ((close - ema50) / ema50).fillna(0.0).values,
        log_ret.rolling(5).std().fillna(0.0).values,
    ], axis=1)  # (N, 12)

    # ── Block 1: Vol / options (10 cols) ─────────────────────────────────────
    _iv_rank = float(iv_rank or 50.0) / 100.0
    _iv_rv   = float(iv_rv_ratio or 1.0)
    _atm_iv  = float(atm_iv or 0.25)
    _pc_oi   = float(pc_oi_ratio or 1.0)

    rv5  = log_ret.rolling(5).std().fillna(0.0) * np.sqrt(252)
    rv10 = log_ret.rolling(10).std().fillna(0.0) * np.sqrt(252)
    rv20 = log_ret.rolling(20).std().fillna(0.0) * np.sqrt(252)
    vov = rv5.rolling(10).std().fillna(0.0)

    rv20_last = float(rv20.iloc[-1]) if len(rv20) > 0 else 0.25
    rv20_rank_last = float(rv20.rank(pct=True).fillna(0.5).iloc[-1]) if len(rv20) > 0 else 0.5

    block1 = np.stack([
        rv5.values,
        rv10.values,
        rv20.values,
        vov.values,
        np.full(len(df), _iv_rank),
        np.full(len(df), _iv_rv),
        np.full(len(df), _atm_iv),
        np.full(len(df), _pc_oi),
        np.full(len(df), _atm_iv - rv20_last),
        np.full(len(df), _iv_rank - rv20_rank_last),
    ], axis=1)  # (N, 10)

    # ── Block 2: Trend / structure (6 cols) ──────────────────────────────────
    _adx = float(adx or 25.0)
    _dip = float(di_plus or 25.0)
    _dim = float(di_minus or 25.0)
    ema200 = close.ewm(span=200, adjust=False).mean()
    price_vs_ema200 = ((close - ema200) / ema200).fillna(0.0)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal_line = macd.ewm(span=9, adjust=False).mean()
    macd_hist = (macd - signal_line).fillna(0.0)
    macd_hist_norm = (macd_hist / close).fillna(0.0)

    block2 = np.stack([
        price_vs_ema200.values,
        macd_hist_norm.values,
        np.full(len(df), _adx / 100.0),
        np.full(len(df), _dip / 100.0),
        np.full(len(df), _dim / 100.0),
        np.full(len(df), (_dip - _dim) / 100.0),
    ], axis=1)  # (N, 6)

    # ── Block 3: Temporal encoding (4 cols) ──────────────────────────────────
    n = len(df)
    pos = np.arange(n) / max(n - 1, 1)
    block3 = np.stack([
        np.sin(2 * np.pi * pos),
        np.cos(2 * np.pi * pos),
        np.sin(4 * np.pi * pos),
        np.cos(4 * np.pi * pos),
    ], axis=1)  # (N, 4)

    # ── Assemble and slice last CONTEXT_BARS rows ─────────────────────────────
    raw = np.concatenate([block0, block1, block2, block3], axis=1).astype(np.float32)
    raw = np.nan_to_num(raw, nan=0.0, posinf=4.0, neginf=-4.0)
    raw = _zscore_clip(raw)
    features = raw[-CONTEXT_BARS:]

    return MarketFeatureVector(features=features, valid=True)
