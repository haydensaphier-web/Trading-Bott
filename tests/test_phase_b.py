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
