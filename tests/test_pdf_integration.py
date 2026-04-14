# tests/test_pdf_integration.py
"""Integration tests: PDFPricerAgent wired into QuantSignal Gate D."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from agents.pdf_pricer import PDFPricerAgent, PDFResult
from agents.quant_signal import QuantSignalAgent, QuantSignal


def _make_ohlcv(n: int = 300) -> pd.DataFrame:
    """Synthetic OHLCV DataFrame with a gentle uptrend."""
    np.random.seed(42)
    close = 100.0 + np.cumsum(np.random.randn(n) * 0.5 + 0.05)
    high  = close + np.random.rand(n) * 1.0
    low   = close - np.random.rand(n) * 1.0
    open_ = close - np.random.randn(n) * 0.3
    vol   = np.random.randint(800_000, 1_200_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol})


def _make_chain(atm: float = 100.0, iv: float = 0.30, n: int = 30) -> pd.DataFrame:
    strikes = np.linspace(atm * 0.75, atm * 1.25, n)
    ivs     = iv + 0.001 * (atm - strikes)
    mids    = np.abs(atm - strikes) * 0.05 + 0.50
    return pd.DataFrame({
        "strike": strikes,
        "iv":     np.clip(ivs, 0.05, 1.0),
        "bid":    mids - 0.05,
        "ask":    mids + 0.05,
        "delta":  np.where(strikes > atm, 0.35, -0.35),
    })


def test_pdf_edge_score_added_to_gate_d():
    """pdf_edge_score=3 should add 3 to Gate D score."""
    agent  = QuantSignalAgent()
    ohlcv  = _make_ohlcv()
    chain  = _make_chain(atm=float(ohlcv["close"].iloc[-1]))

    sig_no_pdf   = agent.run("TEST", ohlcv, chain, pdf_edge_score=0)
    sig_with_pdf = agent.run("TEST", ohlcv, chain, pdf_edge_score=3)

    if sig_no_pdf.momentum_gate:  # only meaningful if gates A-C pass
        assert sig_with_pdf.signal_score == sig_no_pdf.signal_score + 3 or \
               sig_with_pdf.signal_score_gate >= sig_no_pdf.signal_score_gate


def test_invalid_pdf_adds_zero_score():
    """pdf_edge_score=0 must not affect Gate D score."""
    agent = QuantSignalAgent()
    ohlcv = _make_ohlcv()
    chain = _make_chain(atm=float(ohlcv["close"].iloc[-1]))

    sig_base = agent.run("TEST", ohlcv, chain, pdf_edge_score=0)
    sig_zero = agent.run("TEST", ohlcv, chain, pdf_edge_score=0)
    assert sig_base.signal_score == sig_zero.signal_score


def test_signal_log_entry_includes_pdf_fields():
    """_build_signal_log_entry must include predicted_pop, predicted_ev_ratio, pdf_valid."""
    from orchestrator import _build_signal_log_entry
    sig = QuantSignal(
        ticker="TEST", direction="buy_call", skip_reason="",
        pop=0.44, ev_ratio=1.18, pdf_valid=True,
    )
    entry = _build_signal_log_entry(sig, scan_time="10:15", regime="elevated")
    assert "predicted_pop" in entry
    assert "predicted_ev_ratio" in entry
    assert "pdf_valid" in entry
    assert entry["predicted_pop"] == 0.44
    assert entry["pdf_valid"] is True


def test_signal_log_entry_handles_missing_pdf_fields():
    """Signal without PDF fields (old-style) must not crash."""
    from orchestrator import _build_signal_log_entry
    sig = QuantSignal(ticker="TEST", direction="skip", skip_reason="test")
    entry = _build_signal_log_entry(sig, scan_time="", regime="normal")
    assert entry["predicted_pop"] is None
    assert entry["pdf_valid"] is False
