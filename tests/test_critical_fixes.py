"""Tests for the three critical profitability fixes."""
import sys
import os
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.quant_signal import QuantSignalAgent, QuantSignal


def _make_ohlcv(n=260, trend="up"):
    """Minimal OHLCV DataFrame that passes Gates A-C."""
    dates = pd.date_range("2025-01-01", periods=n)
    if trend == "up":
        close = pd.Series(np.linspace(100, 130, n))  # steady uptrend
    else:
        close = pd.Series(np.linspace(130, 100, n))  # steady downtrend
    df = pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.01,
        "low":    close * 0.98,
        "close":  close,
        "volume": pd.Series([1_000_000] * n),
    }, index=dates)
    return df


def _make_options_chain(ticker, price, direction="call"):
    """Minimal options chain with one valid contract."""
    expiry = (pd.Timestamp.today() + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    strike = round(price * (1.05 if direction == "call" else 0.95))
    return pd.DataFrame([{
        "symbol":        f"{ticker}{expiry.replace('-', '')}C{strike:08d}",
        "expiration":    expiry,
        "strike":        float(strike),
        "type":          "call" if direction == "call" else "put",
        "delta":         0.35,
        "bid":           1.00,
        "ask":           1.10,
        "iv":            0.25,
        "open_interest": 500,
        "volume":        100,
    }])


class TestGateDEnforcement:
    """P1: Gate D score must block trades below min_signal_score."""

    def test_gate_d_blocks_low_score(self):
        """A signal that passes A-B-C but scores 0 should be skipped."""
        agent = QuantSignalAgent()
        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        # risk_params with min_signal_score=99 forces Gate D to fail
        rp = {"min_signal_score": 99, "IV_RV_THRESHOLD": 1.20, "ADX_THRESHOLD": 0.0, "ROC_THRESHOLD": 0.0}
        signal = agent.run(
            ticker="TEST",
            ohlcv=ohlcv,
            options_chain=chain,
            risk_params=rp,
        )
        # With min_signal_score=99, Gate D must fail → direction must be "skip"
        assert signal.direction == "skip", (
            f"Expected 'skip' when signal_score < min_signal_score, got '{signal.direction}' "
            f"(score={signal.signal_score}, gate={signal.signal_score_gate})"
        )

    def test_gate_d_passes_sufficient_score(self):
        """A signal scoring >= min_signal_score must not be blocked by Gate D."""
        agent = QuantSignalAgent()
        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        # min_signal_score=0 means any score passes Gate D
        rp = {"min_signal_score": 0, "IV_RV_THRESHOLD": 1.20, "ADX_THRESHOLD": 0.0, "ROC_THRESHOLD": 0.0}
        signal = agent.run(
            ticker="TEST",
            ohlcv=ohlcv,
            options_chain=chain,
            risk_params=rp,
        )
        # May still be skip due to Gates A/B/C, but if those pass, Gate D must not be the blocker
        if signal.direction != "skip":
            assert signal.signal_score_gate is True, (
                f"signal_score_gate should be True when score={signal.signal_score} >= min=0"
            )

    def test_gate_d_score_gate_flag_is_accurate(self):
        """signal_score_gate must equal (signal_score >= min_signal_score) when scoring ran.

        When Gates A-C fail, score_gate stays False (no scoring occurred) regardless
        of min_signal_score — this is correct behaviour and is NOT tested here.
        Use lowercase threshold keys so gates A-C pass and Gate D scoring actually runs.
        """
        agent = QuantSignalAgent()
        ohlcv = _make_ohlcv()
        chain = _make_options_chain("TEST", 130.0)

        for min_score in [0, 2, 4, 10, 99]:
            rp = {"min_signal_score": min_score, "iv_rv_threshold": 2.0,
                  "adx_threshold": 0.0, "roc_threshold": 0.0}
            signal = agent.run("TEST", ohlcv, chain, risk_params=rp)
            # Only assert the invariant when scoring actually ran (Gates A-C passed).
            if signal.momentum_gate:
                expected_gate = signal.signal_score >= min_score
                assert signal.signal_score_gate == expected_gate, (
                    f"min_score={min_score}, signal_score={signal.signal_score}: "
                    f"expected signal_score_gate={expected_gate}, got {signal.signal_score_gate}"
                )
            else:
                # Gates A-C failed: score_gate must stay False (no scoring occurred).
                assert signal.signal_score_gate is False, (
                    f"min_score={min_score}: signal_score_gate should be False when "
                    f"momentum_gate=False, got {signal.signal_score_gate}"
                )
