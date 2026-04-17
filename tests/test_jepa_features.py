import numpy as np
import pandas as pd
import pytest
from agents.jepa.features import (
    extract_features,
    CONTEXT_BARS,
    FEATURE_DIM,
    MarketFeatureVector,
)


def _make_ohlcv(n: int = 300) -> pd.DataFrame:
    np.random.seed(42)
    close = 100 * np.cumprod(1 + np.random.randn(n) * 0.01)
    high = close * (1 + np.abs(np.random.randn(n) * 0.005))
    low = close * (1 - np.abs(np.random.randn(n) * 0.005))
    open_ = close * (1 + np.random.randn(n) * 0.003)
    volume = np.random.randint(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def test_output_shape():
    ohlcv = _make_ohlcv(300)
    result = extract_features(
        ohlcv=ohlcv,
        iv_rank=45.0,
        iv_rv_ratio=0.95,
        atm_iv=0.28,
        pc_oi_ratio=0.85,
        adx=32.0,
        di_plus=28.0,
        di_minus=18.0,
    )
    assert result.valid
    assert result.features.shape == (CONTEXT_BARS, FEATURE_DIM)


def test_no_nan_in_output():
    ohlcv = _make_ohlcv(300)
    result = extract_features(
        ohlcv=ohlcv,
        iv_rank=60.0,
        iv_rv_ratio=1.1,
        atm_iv=0.35,
        pc_oi_ratio=1.2,
        adx=20.0,
        di_plus=22.0,
        di_minus=25.0,
    )
    assert result.valid
    assert not np.isnan(result.features).any()


def test_insufficient_data_returns_invalid():
    ohlcv = _make_ohlcv(30)  # fewer than CONTEXT_BARS + warmup
    result = extract_features(
        ohlcv=ohlcv,
        iv_rank=50.0,
        iv_rv_ratio=1.0,
        atm_iv=0.25,
        pc_oi_ratio=1.0,
        adx=25.0,
        di_plus=25.0,
        di_minus=25.0,
    )
    assert not result.valid
    assert result.skip_reason != ""


def test_values_clipped_to_four_sigma():
    ohlcv = _make_ohlcv(300)
    result = extract_features(
        ohlcv=ohlcv,
        iv_rank=50.0,
        iv_rv_ratio=1.0,
        atm_iv=0.25,
        pc_oi_ratio=1.0,
        adx=25.0,
        di_plus=25.0,
        di_minus=25.0,
    )
    assert result.valid
    assert result.features.max() <= 4.01
    assert result.features.min() >= -4.01
