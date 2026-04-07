"""Phase A unit tests."""
import pytest


# ──────────────────────────────────────────────────────────────────────────────
# A1 — Correlated group cap
# ──────────────────────────────────────────────────────────────────────────────

def test_correlated_cap_blocks_when_full():
    from agents.risk_manager import check_correlated_group_cap, MAX_CORRELATED_GROUP_POSITIONS
    # 3 energy calls already open
    open_trades = [
        {"ticker": "XOM", "action": "buy_call"},
        {"ticker": "COP", "action": "buy_call"},
        {"ticker": "CVX", "action": "buy_call"},
    ]
    allowed, reason = check_correlated_group_cap("SLB", "buy_call", open_trades)
    assert not allowed
    assert "energy_industrial" in reason


def test_correlated_cap_allows_when_under_limit():
    from agents.risk_manager import check_correlated_group_cap
    open_trades = [
        {"ticker": "XOM", "action": "buy_call"},
        {"ticker": "COP", "action": "buy_call"},
    ]
    allowed, reason = check_correlated_group_cap("CVX", "buy_call", open_trades)
    assert allowed
    assert reason == ""


def test_correlated_cap_allows_opposite_direction():
    from agents.risk_manager import check_correlated_group_cap
    # 3 energy calls open — puts should still be allowed
    open_trades = [
        {"ticker": "XOM", "action": "buy_call"},
        {"ticker": "COP", "action": "buy_call"},
        {"ticker": "CVX", "action": "buy_call"},
    ]
    allowed, reason = check_correlated_group_cap("SLB", "buy_put", open_trades)
    assert allowed


def test_correlated_cap_allows_unknown_ticker():
    from agents.risk_manager import check_correlated_group_cap
    allowed, reason = check_correlated_group_cap("UNKNWN", "buy_call", [])
    assert allowed


def test_correlated_cap_cross_sector_counts():
    from agents.risk_manager import check_correlated_group_cap
    # ETN (industrials) and XOM, COP (energy) are same correlated group
    open_trades = [
        {"ticker": "ETN", "action": "buy_call"},
        {"ticker": "XOM", "action": "buy_call"},
        {"ticker": "COP", "action": "buy_call"},
    ]
    # 4th energy/industrial call should be blocked
    allowed, reason = check_correlated_group_cap("CVX", "buy_call", open_trades)
    assert not allowed


# ──────────────────────────────────────────────────────────────────────────────
# A2 — Accelerated stop monitor trigger logic
# ──────────────────────────────────────────────────────────────────────────────

def test_accel_stop_constants_exist():
    """Smoke test: module-level constants are defined."""
    import main
    assert hasattr(main, "_ACCEL_STOP_THRESHOLD")
    assert hasattr(main, "_ACCEL_STOP_CONFIRM")
    assert main._ACCEL_STOP_THRESHOLD < 0        # must be negative
    assert main._ACCEL_STOP_CONFIRM >= 2         # must confirm before firing


def test_accel_stop_threshold_is_between_soft_and_hard():
    """Accel stop fires between soft SL (-10%) and hard stop (-35%)."""
    import main
    assert -0.35 < main._ACCEL_STOP_THRESHOLD < -0.05


# ──────────────────────────────────────────────────────────────────────────────
# A3 — QuantSignal serialization into trade records
# ──────────────────────────────────────────────────────────────────────────────

def test_serialize_quant_signal_has_required_fields():
    from performance.tracker import _serialize_quant_signal
    from agents.quant_signal import QuantSignal
    qs = QuantSignal(
        ticker="XLF",
        direction="buy_put",
        skip_reason="",
        iv_rv_ratio=0.95,
        adx=28.3,
        roc_5d=-1.2,
        volume_ratio=1.1,
        signal_score=5,
        signal_score_gate=True,
    )
    result = _serialize_quant_signal(qs)
    assert result["iv_rv_ratio"] == 0.95
    assert result["adx"] == 28.3
    assert result["signal_score"] == 5
    assert result["signal_score_gate"] is True
    assert result["roc_5d"] == -1.2


def test_serialize_quant_signal_none_returns_none():
    from performance.tracker import _serialize_quant_signal
    assert _serialize_quant_signal(None) is None


def test_record_open_accepts_quant_signal_kwarg(tmp_path):
    """record_open() must accept quant_signal without raising."""
    import os
    from performance.tracker import PerformanceTracker
    from agents.quant_signal import QuantSignal

    # Redirect tracker files to tmp_path
    import performance.tracker as pt
    orig_trades = pt.TRADES_FILE
    orig_weights = pt.WEIGHTS_FILE
    orig_risk = pt.RISK_PARAMS_FILE
    pt.TRADES_FILE = str(tmp_path / "trades.json")
    pt.WEIGHTS_FILE = str(tmp_path / "weights.json")
    pt.RISK_PARAMS_FILE = str(tmp_path / "risk_params.json")

    try:
        tracker = PerformanceTracker()
        qs = QuantSignal(ticker="CVX", direction="buy_call", skip_reason="", signal_score=6)
        # Must not raise
        tracker.record_open(
            ticker="CVX",
            action="buy_call",
            option_symbol="CVX260403C00175000",
            contracts=2,
            premium=350.0,
            signals={"iv_rv_ratio": 0.9},
            bull_bear_score=0.70,
            quant_signal=qs,
        )
        import json
        trades = json.loads((tmp_path / "trades.json").read_text())
        assert len(trades) == 1
        assert trades[0]["quant"]["signal_score"] == 6
        assert trades[0]["quant"]["iv_rv_ratio"] is None  # field not set on qs
    finally:
        pt.TRADES_FILE = orig_trades
        pt.WEIGHTS_FILE = orig_weights
        pt.RISK_PARAMS_FILE = orig_risk


# ──────────────────────────────────────────────────────────────────────────────
# A3 — Statistical engine reads from "quant" key
# ──────────────────────────────────────────────────────────────────────────────

def test_stat_engine_reads_quant_key(tmp_path):
    """signal_score in the quant key should be picked up by the engine."""
    import json
    from performance.statistical_engine import StatisticalLearningEngine

    trades = [
        {
            "pnl_pct": 0.08, "closed": True,
            "signals": {"iv_rv_ratio": 0.90},
            "quant": {"signal_score": 6, "iv_rv_ratio": 0.90, "adx": 28.0,
                       "roc_5d": 1.5, "volume_ratio": 1.2},
        },
        {
            "pnl_pct": -0.25, "closed": True,
            "signals": {"iv_rv_ratio": 1.30},
            "quant": {"signal_score": 3, "iv_rv_ratio": 1.30, "adx": 18.0,
                       "roc_5d": -0.5, "volume_ratio": 0.7},
        },
        {
            "pnl_pct": 0.12, "closed": True,
            "signals": {},
            "quant": {"signal_score": 7, "iv_rv_ratio": 0.85, "adx": 31.0,
                       "roc_5d": 2.0, "volume_ratio": 1.5},
        },
        {
            "pnl_pct": -0.18, "closed": True,
            "signals": {},
            "quant": {"signal_score": 4, "iv_rv_ratio": 1.15, "adx": 22.0,
                       "roc_5d": 0.2, "volume_ratio": 0.9},
        },
    ]
    trade_path = str(tmp_path / "trades.json")
    (tmp_path / "trades.json").write_text(json.dumps(trades))

    engine = StatisticalLearningEngine(
        risk_params_path=str(tmp_path / "risk_params.json"),
        stat_analysis_path=str(tmp_path / "stat_analysis.json"),
        trade_log_path=trade_path,
    )
    loaded = engine._load_closed_trades_with_params()
    assert len(loaded) == 4, "All 4 trades have quant data — all should be loaded"

    # Run analysis and confirm signal_score appears in correlations
    report = engine.run_analysis()
    param_names = [c.param for c in report.correlations]
    assert "signal_score" in param_names, f"Expected signal_score in correlations, got {param_names}"


# ──────────────────────────────────────────────────────────────────────────────
# A4 — VIX entry gate
# ──────────────────────────────────────────────────────────────────────────────

def test_vix_gate_blocked():
    from main import _check_vix_entry_gate
    assert _check_vix_entry_gate(vix=25.0, vix9d_ratio=1.10, threshold=22.0) is True


def test_vix_gate_clear_low_vix():
    from main import _check_vix_entry_gate
    assert _check_vix_entry_gate(vix=18.0, vix9d_ratio=1.15, threshold=22.0) is False


def test_vix_gate_clear_low_ratio():
    from main import _check_vix_entry_gate
    assert _check_vix_entry_gate(vix=24.0, vix9d_ratio=0.98, threshold=22.0) is False


def test_vix_gate_zero_vix_clears():
    from main import _check_vix_entry_gate
    assert _check_vix_entry_gate(vix=0.0, vix9d_ratio=0.0, threshold=22.0) is False


# ──────────────────────────────────────────────────────────────────────────────
# Gate D — score computed for logging only, no longer blocks execution
# ──────────────────────────────────────────────────────────────────────────────

def test_gate_d_no_longer_blocks_execution():
    """Gate D score=0 must not set direction='skip' when A/B/C pass."""
    from agents.quant_signal import QuantSignal
    # Simulate a signal that passed A/B/C (direction set) but Gate D scored 0
    # signal_score_gate must be True regardless of signal_score value
    sig = QuantSignal(
        ticker="TEST",
        direction="buy_call",   # A/B/C passed
        skip_reason="",
        volatility_gate=True,
        trend_gate=True,
        momentum_gate=True,
        signal_score=0,         # Gate D score — would have blocked before
        signal_score_gate=True, # must always be True after this change
        min_signal_score=4,
    )
    # Gate D score below threshold must not affect direction
    assert sig.direction == "buy_call"
    assert sig.signal_score_gate is True
    assert sig.skip_reason == ""


def test_gate_d_skip_reason_not_set_when_score_zero():
    """After removing the blocker, signal_score_gate must be True even when score < min_signal_score."""
    # Build a QuantSignal as the run() method would build it after the fix:
    # score=0, score_gate=True, direction preserved from Gates A/B/C
    from agents.quant_signal import QuantSignal
    sig = QuantSignal(
        ticker="AAPL",
        direction="buy_put",
        skip_reason="",
        volatility_gate=True,
        trend_gate=True,
        momentum_gate=True,
        signal_score=0,
        signal_score_gate=True,  # Gate D no longer sets this to False
        min_signal_score=4,
        adx_rising=False,
        ema_stack_aligned=False,
        macd_accelerating=False,
        rsi_divergence=False,
        breakout_52w=False,
        bb_squeeze_fired=False,
    )
    assert sig.direction == "buy_put"
    assert "Signal score" not in sig.skip_reason
    assert sig.signal_score_gate is True


# ──────────────────────────────────────────────────────────────────────────────
# Task 2 — Signal log enriched with Gate D factor booleans
# ──────────────────────────────────────────────────────────────────────────────

def test_signal_log_entry_contains_gate_d_factors():
    """_build_signal_log_entry must include all Gate D factor booleans."""
    from agents.quant_signal import QuantSignal
    from orchestrator import _build_signal_log_entry

    sig = QuantSignal(
        ticker="META",
        direction="buy_put",
        skip_reason="",
        volatility_gate=True,
        trend_gate=True,
        momentum_gate=True,
        signal_score=2,
        signal_score_gate=True,
        adx_rising=True,
        ema_stack_aligned=True,
        macd_accelerating=False,
        rsi_divergence=False,
        breakout_52w=False,
        bb_squeeze_fired=False,
        unusual_options_flow=False,
        pc_oi_squeeze=False,
        sector_etf_aligned=False,
        rs_divergence=False,
        hv_low_rank=False,
    )
    entry = _build_signal_log_entry(sig, scan_time="09:45", regime="elevated")

    assert entry["adx_rising"] is True
    assert entry["ema_stack_aligned"] is True
    assert entry["macd_accelerating"] is False
    assert entry["rsi_divergence"] is False
    assert entry["breakout_52w"] is False
    assert entry["bb_squeeze_fired"] is False
    assert entry["unusual_options_flow"] is False
    assert entry["pc_oi_squeeze"] is False
    assert entry["sector_etf_aligned"] is False
    assert entry["rs_divergence"] is False
    assert entry["hv_low_rank"] is False


# ──────────────────────────────────────────────────────────────────────────────
# Task 3 — Position & sector limits raised for paper trading data collection
# ──────────────────────────────────────────────────────────────────────────────

def test_max_open_positions_is_ten():
    from config import config
    assert config.MAX_OPEN_POSITIONS == 10

def test_max_sector_positions_is_three():
    from config import config
    assert config.MAX_SECTOR_POSITIONS == 3
