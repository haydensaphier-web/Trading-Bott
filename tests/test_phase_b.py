"""Phase B unit tests."""
import json
import pytest
from pathlib import Path


def test_runner_module_importable():
    """runner.py must import without errors."""
    from backtester import runner  # noqa


def test_runner_produces_report_keys():
    """WalkForwardResult serialization must contain required keys."""
    from backtester.results import WalkForwardResult, WindowResult, TradeResult

    # Build a minimal WalkForwardResult using the actual dataclass interface.
    # WalkForwardResult has: ticker (str), windows (list), thresholds_tested (dict)
    trade_won = TradeResult(
        ticker="XLF",
        date="2025-01-10",
        direction="buy_call",
        entry_price=40.0,
        exit_price=42.0,
        underlying_move_pct=0.05,
        delta_at_entry=0.35,
        option_pnl_pct=0.10,
        won=True,
    )
    trade_lost = TradeResult(
        ticker="XLF",
        date="2025-01-17",
        direction="buy_put",
        entry_price=40.0,
        exit_price=39.0,
        underlying_move_pct=-0.025,
        delta_at_entry=-0.35,
        option_pnl_pct=-0.03,
        won=False,
    )
    oos_window = WindowResult(
        window_type="out_of_sample",
        start_date="2025-01-10",
        end_date="2025-01-31",
        trades=[trade_won, trade_lost],
    )
    result = WalkForwardResult(ticker="XLF", windows=[oos_window])

    from backtester.runner import _result_to_report
    report = _result_to_report([result], tickers=["XLF"])
    assert "generated_at" in report
    assert "tickers" in report
    assert "oos_win_rate" in report
    assert "oos_expectancy" in report
    assert "gate_pass_rate" in report


def test_optimizer_proposal_format():
    """Each proposal must have required keys and valid types."""
    from backtester.optimizer import _make_proposal
    proposal = _make_proposal(
        param="adx_threshold",
        current_value=25.0,
        proposed_value=28.0,
        current_win_rate=0.27,
        proposed_win_rate=0.35,
        n_oos_trades=45,
    )
    assert proposal["param"] == "adx_threshold"
    assert proposal["current_value"] == 25.0
    assert proposal["proposed_value"] == 28.0
    assert proposal["oos_win_rate_delta"] == pytest.approx(0.08, abs=0.001)
    assert proposal["n_oos_trades"] == 45
    assert isinstance(proposal["significance"], bool)


def test_optimizer_respects_bounds():
    """Optimizer must not propose values outside THRESHOLD_BOUNDS."""
    from backtester.optimizer import OPTIMIZER_BOUNDS
    from performance.statistical_engine import THRESHOLD_BOUNDS
    for param in OPTIMIZER_BOUNDS:
        lo, hi, _ = OPTIMIZER_BOUNDS[param]
        stat_lo, stat_hi = THRESHOLD_BOUNDS.get(param, (lo, hi))
        assert lo >= stat_lo, f"{param} optimizer lower bound below stat engine floor"
        assert hi <= stat_hi, f"{param} optimizer upper bound above stat engine ceiling"


def test_optimizer_requires_min_trades(tmp_path):
    """No proposals when OOS trade count is below minimum."""
    from backtester.optimizer import BacktestOptimizer
    report = {"total_oos_trades": 5, "oos_win_rate": 0.3, "tickers": []}
    opt = BacktestOptimizer(backtest_report=report)
    proposals = opt.run()
    assert proposals == [], "Should return empty list when fewer than MIN_OOS_TRADES"


def test_governance_safety_rails():
    """GovernanceAgent must not write params outside HARD_LIMITS."""
    from agents.governance import HARD_LIMITS
    # Hard limits must be defined and non-empty
    assert "max_position_pct" in HARD_LIMITS
    assert "max_open_positions" in HARD_LIMITS
    assert "earnings_block_days" in HARD_LIMITS
    assert "hard_stop_pct" in HARD_LIMITS


def test_governance_apply_validates_bounds():
    """_apply_accepted_change must clamp values to PARAM_BOUNDS."""
    from agents.governance import _apply_accepted_change, PARAM_BOUNDS
    params = {"adx_threshold": 25.0}
    # Try to set adx_threshold to an out-of-bounds value (too high)
    _apply_accepted_change(params, "adx_threshold", 999.0)
    lo, hi = PARAM_BOUNDS["adx_threshold"]
    assert params["adx_threshold"] <= hi

    # Try too low
    _apply_accepted_change(params, "adx_threshold", -5.0)
    assert params["adx_threshold"] >= lo


def test_governance_defer_format():
    """A defer decision must include days_needed."""
    from agents.governance import GovernanceDecision
    d = GovernanceDecision(action="defer", param="adx_threshold",
                           reason="insufficient data", days_needed=7)
    assert d.days_needed == 7
    assert d.action == "defer"


def test_signal_log_entry_format():
    """Signal log entries must have required fields."""
    from orchestrator import _build_signal_log_entry
    from agents.quant_signal import QuantSignal
    qs = QuantSignal(ticker="XLF", direction="buy_put", skip_reason="",
                     adx=29.0, iv_rv_ratio=0.88, roc_5d=-1.3, signal_score=5)
    entry = _build_signal_log_entry(qs, scan_time="09:45", regime="normal")
    assert entry["ticker"] == "XLF"
    assert entry["direction"] == "buy_put"
    assert entry["signal_score"] == 5
    assert "logged_at" in entry
    assert entry["regime"] == "normal"
