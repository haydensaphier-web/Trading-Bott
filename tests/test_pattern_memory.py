"""Unit tests for PatternMemory."""
import pytest
import os

from agents.pattern_memory import PatternMemory


@pytest.fixture
def pm(tmp_path):
    pm = PatternMemory(db_path=str(tmp_path / "pattern_store.db"))
    yield pm
    pm.close()


def test_build_fingerprint_deterministic(pm):
    fp1 = pm.build_fingerprint("Technology", 32.0, 0.9, "normal", "bull", "buy_call")
    fp2 = pm.build_fingerprint("Technology", 32.0, 0.9, "normal", "bull", "buy_call")
    assert fp1 == fp2
    assert "|" in fp1


def test_build_fingerprint_adx_buckets(pm):
    strong = pm.build_fingerprint("Tech", 30.0, 1.0, "normal", "bull", "buy_call")
    weak   = pm.build_fingerprint("Tech", 29.9, 1.0, "normal", "bull", "buy_call")
    assert "strong" in strong
    assert "weak" in weak
    assert strong != weak


def test_build_fingerprint_iv_rv_buckets(pm):
    low  = pm.build_fingerprint("Tech", 30.0, 0.79, "normal", "bull", "buy_call")
    mid  = pm.build_fingerprint("Tech", 30.0, 0.80, "normal", "bull", "buy_call")
    high = pm.build_fingerprint("Tech", 30.0, 1.21, "normal", "bull", "buy_call")
    assert "low"  in low
    assert "mid"  in mid
    assert "high" in high


def test_query_edge_none_when_empty(pm):
    fp = pm.build_fingerprint("Energy", 28.0, 1.1, "elevated", "bear", "buy_put")
    assert pm.query_edge(fp) is None


def test_query_edge_none_below_min_samples(pm):
    fp = pm.build_fingerprint("Energy", 28.0, 1.1, "elevated", "bear", "buy_put")
    for _ in range(4):
        pm.record_outcome(fp, 0.10)  # 4 wins
    assert pm.query_edge(fp) is None  # need >= 5


def test_query_edge_returns_dict_at_min_samples(pm):
    fp = pm.build_fingerprint("Energy", 28.0, 1.1, "elevated", "bear", "buy_put")
    for _ in range(5):
        pm.record_outcome(fp, 0.10)
    edge = pm.query_edge(fp)
    assert edge is not None
    assert "win_rate" in edge
    assert "avg_pnl" in edge
    assert "sample_count" in edge
    assert edge["sample_count"] == 5


def test_win_rate_all_wins(pm):
    fp = pm.build_fingerprint("Tech", 35.0, 0.85, "normal", "bull", "buy_call")
    for _ in range(10):
        pm.record_outcome(fp, 0.20)
    edge = pm.query_edge(fp)
    # decay-weighted win rate should be close to 1.0 with all wins
    assert edge["win_rate"] > 0.90


def test_win_rate_all_losses(pm):
    fp = pm.build_fingerprint("Tech", 35.0, 0.85, "normal", "bull", "buy_call")
    for _ in range(10):
        pm.record_outcome(fp, -0.15)
    edge = pm.query_edge(fp)
    assert edge["win_rate"] < 0.10


def test_decay_floor_applied_at_15_wins(pm):
    fp = pm.build_fingerprint("Tech", 35.0, 0.85, "normal", "bull", "buy_call")
    # Record 15 wins then many losses — floor should prevent win_rate dropping below 0.40
    for _ in range(15):
        pm.record_outcome(fp, 0.20)
    for _ in range(50):
        pm.record_outcome(fp, -0.20)
    edge = pm.query_edge(fp)
    assert edge["win_rate"] >= 0.40


def test_record_outcome_handles_db_error_gracefully(tmp_path):
    """record_outcome must not raise even when DB is closed."""
    pm = PatternMemory(db_path=str(tmp_path / "pattern_store.db"))
    pm.close()  # close DB then try to record — should not raise
    fp = pm.build_fingerprint("Tech", 30.0, 1.0, "normal", "bull", "buy_call")
    pm.record_outcome(fp, 0.10)  # no exception


def test_corrupt_db_recreated(tmp_path):
    """PatternMemory should recreate schema if DB file is corrupt."""
    db_path = tmp_path / "pattern_store.db"
    db_path.write_bytes(b"not a valid sqlite db")
    pm = PatternMemory(db_path=str(db_path))  # should not raise
    fp = pm.build_fingerprint("Tech", 30.0, 1.0, "normal", "bull", "buy_call")
    pm.record_outcome(fp, 0.10)
    pm.close()


def test_none_values_in_fingerprint(pm):
    """build_fingerprint must handle None adx and iv_rv_ratio gracefully."""
    fp = pm.build_fingerprint(None, None, None, "normal", "unknown", "buy_call")
    assert isinstance(fp, str)
    assert len(fp) > 0


def test_query_edge_returns_none_when_conn_closed(tmp_path):
    """query_edge must return None when DB connection is closed."""
    pm = PatternMemory(db_path=str(tmp_path / "pattern_store.db"))
    pm.close()
    fp = pm.build_fingerprint("Tech", 30.0, 1.0, "normal", "bull", "buy_call")
    assert pm.query_edge(fp) is None


def test_tracker_record_close_calls_pattern_memory(tmp_path):
    """record_close must call pattern_memory.record_outcome with correct fingerprint."""
    from unittest.mock import MagicMock
    from performance.tracker import PerformanceTracker
    import performance.tracker as t_mod
    from agents.quant_signal import QuantSignal

    orig_trades  = t_mod.TRADES_FILE
    orig_weights = t_mod.WEIGHTS_FILE
    orig_risk    = t_mod.RISK_PARAMS_FILE
    t_mod.TRADES_FILE    = str(tmp_path / "trades.json")
    t_mod.WEIGHTS_FILE   = str(tmp_path / "weights.json")
    t_mod.RISK_PARAMS_FILE = str(tmp_path / "risk_params.json")

    tracker = PerformanceTracker()
    qs = QuantSignal(
        ticker="AAPL", direction="buy_call", skip_reason="",
        adx=32.0, iv_rv_ratio=0.95, sector="Technology",
        regime="normal", spy_trend="bull",
        volatility_gate=True, trend_gate=True, momentum_gate=True,
    )
    tracker.record_open(
        ticker="AAPL",
        action="buy_call",
        option_symbol="AAPL260101C00200000",
        expiry="2026-01-01",
        strike=200.0,
        delta=0.35,
        premium=150.0,
        contracts=1,
        entry_stock_price=198.0,
        signals={},
        bull_bear_score=0.70,
        quant_signal=qs,
    )

    mock_pm = MagicMock()
    tracker.set_pattern_memory(mock_pm)
    tracker.record_close("AAPL260101C00200000", 0.25, "take_profit")

    mock_pm.record_outcome.assert_called_once()
    call_args = mock_pm.record_outcome.call_args
    fingerprint, pnl_pct = call_args[0]
    assert "technology" in fingerprint
    assert "buy_call" in fingerprint
    assert pnl_pct == pytest.approx(0.25)

    t_mod.TRADES_FILE    = orig_trades
    t_mod.WEIGHTS_FILE   = orig_weights
    t_mod.RISK_PARAMS_FILE = orig_risk
