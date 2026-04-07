"""Tests for pending order cancellation — Tasks 1–4."""
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone


# ── Task 1: AlpacaClient ──────────────────────────────────────────────────────

def _make_alpaca_client():
    """Return AlpacaClient with mocked internal TradingClient."""
    with patch("broker.alpaca_client.TradingClient"):
        from broker.alpaca_client import AlpacaClient
        client = AlpacaClient()
    return client


def test_cancel_order_returns_true_on_success():
    client = _make_alpaca_client()
    client._client.cancel_order_by_id = MagicMock(return_value=None)
    assert client.cancel_order("abc-123") is True


def test_cancel_order_returns_false_on_exception():
    client = _make_alpaca_client()
    client._client.cancel_order_by_id = MagicMock(side_effect=Exception("not found"))
    assert client.cancel_order("abc-123") is False


def test_get_pending_orders_returns_list():
    client = _make_alpaca_client()
    fake_order = MagicMock()
    fake_order.id = "ord-1"
    fake_order.symbol = "XOMB260418C00115000"
    fake_order.submitted_at = datetime(2026, 3, 31, 13, 0, 0, tzinfo=timezone.utc)
    client._client.get_orders = MagicMock(return_value=[fake_order])
    result = client.get_pending_orders()
    assert len(result) == 1
    assert result[0]["order_id"] == "ord-1"
    assert result[0]["symbol"] == "XOMB260418C00115000"
    assert isinstance(result[0]["submitted_at"], datetime)


def test_get_pending_orders_returns_empty_on_error():
    client = _make_alpaca_client()
    client._client.get_orders = MagicMock(side_effect=Exception("api error"))
    assert client.get_pending_orders() == []


# ── Task 2: ExecutionResult + _place_order ────────────────────────────────────

def test_execution_result_has_order_id_field():
    from agents.execution import ExecutionResult
    r = ExecutionResult(ticker="XOM", action="skip", success=False)
    assert hasattr(r, "order_id")
    assert r.order_id is None


def test_place_order_returns_order_id_on_success():
    import uuid
    with patch("broker.alpaca_client.TradingClient"):
        from agents.execution import ExecutionAgent
        agent = ExecutionAgent()
    fake_order = MagicMock()
    fake_order.id = uuid.UUID("12345678-1234-5678-1234-567812345678")
    agent._alpaca.place_option_order = MagicMock(return_value=fake_order)
    order_id = agent._place_order("XOMB260418C00115000", 2, limit_price=1.50)
    assert order_id == "12345678-1234-5678-1234-567812345678"
    assert isinstance(order_id, str)


def test_place_order_returns_none_on_failure():
    with patch("broker.alpaca_client.TradingClient"):
        from agents.execution import ExecutionAgent
        agent = ExecutionAgent()
    agent._alpaca.place_option_order = MagicMock(side_effect=Exception("rejected"))
    order_id = agent._place_order("XOMB260418C00115000", 2, limit_price=1.50)
    assert order_id is None


# ── Task 3: Tracker ───────────────────────────────────────────────────────────

import tempfile, os, json

def _make_tracker(tmp_path):
    """Return a PerformanceTracker pointed at a temp directory.

    Uses a fixture-like approach where patches persist for the lifetime of the
    tracker instance used in the test.
    """
    import performance.tracker as tracker_mod

    trades_file = os.path.join(tmp_path, "trades.json")
    weights_file = os.path.join(tmp_path, "weights.json")
    risk_file = os.path.join(tmp_path, "risk_params.json")

    # Create empty initial files
    with open(trades_file, "w") as f:
        json.dump([], f)
    with open(weights_file, "w") as f:
        json.dump({"weights": {}, "history": []}, f)
    with open(risk_file, "w") as f:
        json.dump({}, f)

    # Save originals and patch module-level constants
    original_trades = tracker_mod.TRADES_FILE
    original_weights = tracker_mod.WEIGHTS_FILE
    original_risk = tracker_mod.RISK_PARAMS_FILE

    tracker_mod.TRADES_FILE = trades_file
    tracker_mod.WEIGHTS_FILE = weights_file
    tracker_mod.RISK_PARAMS_FILE = risk_file

    # Now instantiate tracker with patched paths
    from performance.tracker import PerformanceTracker
    t = PerformanceTracker()

    # Store restoration function on the tracker instance so tests can clean up
    def restore_paths():
        tracker_mod.TRADES_FILE = original_trades
        tracker_mod.WEIGHTS_FILE = original_weights
        tracker_mod.RISK_PARAMS_FILE = original_risk

    t._restore_paths = restore_paths

    return t, trades_file


def test_record_open_stores_order_id_and_submitted_at():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, trades_file = _make_tracker(tmp)
        try:
            tracker.record_open(
                ticker="XOM",
                action="buy_call",
                option_symbol="XOMB260418C00115000",
                contracts=2,
                premium=150.0,
                signals={},
                bull_bear_score=0.65,
                order_id="ord-abc",
                submitted_at="2026-03-31T13:00:00",
            )
            trades = json.loads(open(trades_file).read())
            assert trades[0]["order_id"] == "ord-abc"
            assert trades[0]["submitted_at"] == "2026-03-31T13:00:00"
        finally:
            tracker._restore_paths()


def test_record_open_without_order_id_still_works():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, trades_file = _make_tracker(tmp)
        try:
            tracker.record_open(
                ticker="XOM",
                action="buy_call",
                option_symbol="XOMB260418C00115000",
                contracts=2,
                premium=150.0,
                signals={},
                bull_bear_score=0.65,
            )
            trades = json.loads(open(trades_file).read())
            assert trades[0].get("order_id") is None
            assert trades[0].get("submitted_at") is None
        finally:
            tracker._restore_paths()


def test_get_pending_trades_returns_trades_with_order_id():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, _ = _make_tracker(tmp)
        try:
            tracker.record_open(
                ticker="XOM", action="buy_call",
                option_symbol="XOMB260418C00115000",
                contracts=2, premium=150.0, signals={}, bull_bear_score=0.65,
                order_id="ord-abc", submitted_at="2026-03-31T13:00:00",
            )
            tracker.record_open(
                ticker="SLB", action="buy_call",
                option_symbol="SLBB260418C00040000",
                contracts=1, premium=80.0, signals={}, bull_bear_score=0.60,
                # No order_id — old-style entry
            )
            pending = tracker.get_pending_trades()
            assert len(pending) == 1
            assert pending[0]["order_id"] == "ord-abc"
        finally:
            tracker._restore_paths()


def test_get_pending_trades_excludes_closed():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, _ = _make_tracker(tmp)
        try:
            tracker.record_open(
                ticker="XOM", action="buy_call",
                option_symbol="XOMB260418C00115000",
                contracts=2, premium=150.0, signals={}, bull_bear_score=0.65,
                order_id="ord-abc", submitted_at="2026-03-31T13:00:00",
            )
            tracker.cancel_ghost_trade("XOMB260418C00115000")
            pending = tracker.get_pending_trades()
            assert len(pending) == 0
        finally:
            tracker._restore_paths()


# ── Task 4: pending_order_monitor ────────────────────────────────────────────

import asyncio

def test_monitor_cancels_stale_order():
    """Monitor should cancel orders older than timeout and clean up tracker."""
    from unittest.mock import AsyncMock, patch as upatch
    import main as main_mod

    mock_tracker = MagicMock()
    stale_trade = {
        "option_symbol": "XOMB260418C00115000",
        "order_id": "ord-stale",
        "submitted_at": "2026-03-31T09:00:00-04:00",  # well over 5 min ago
    }
    mock_tracker.get_pending_trades.return_value = [stale_trade]

    mock_alpaca = MagicMock()
    mock_alpaca.cancel_order.return_value = True

    # Patch the module-level singletons in main
    with upatch.object(main_mod, "_tracker", mock_tracker), \
         upatch.object(main_mod, "_alpaca_client", mock_alpaca, create=True):
        asyncio.run(main_mod.pending_order_monitor(dry_run=False))

    mock_alpaca.cancel_order.assert_called_once_with("ord-stale")
    mock_tracker.cancel_ghost_trade.assert_called_once_with("XOMB260418C00115000")


def test_monitor_skips_fresh_order():
    """Monitor should NOT cancel orders younger than timeout."""
    from unittest.mock import patch as upatch
    from datetime import datetime, timezone, timedelta
    import main as main_mod

    now_et = datetime.now(timezone.utc)
    fresh_time = (now_et - timedelta(minutes=1)).isoformat()

    mock_tracker = MagicMock()
    mock_tracker.get_pending_trades.return_value = [{
        "option_symbol": "XOMB260418C00115000",
        "order_id": "ord-fresh",
        "submitted_at": fresh_time,
    }]

    mock_alpaca = MagicMock()

    with upatch.object(main_mod, "_tracker", mock_tracker), \
         upatch.object(main_mod, "_alpaca_client", mock_alpaca, create=True):
        asyncio.run(main_mod.pending_order_monitor(dry_run=False))

    mock_alpaca.cancel_order.assert_not_called()
    mock_tracker.cancel_ghost_trade.assert_not_called()


def test_monitor_dry_run_skips_cancel():
    """In dry_run mode, cancel_order must NOT be called."""
    from unittest.mock import patch as upatch
    import main as main_mod

    mock_tracker = MagicMock()
    mock_tracker.get_pending_trades.return_value = [{
        "option_symbol": "XOMB260418C00115000",
        "order_id": "ord-stale",
        "submitted_at": "2026-03-31T09:00:00-04:00",
    }]

    mock_alpaca = MagicMock()

    with upatch.object(main_mod, "_tracker", mock_tracker), \
         upatch.object(main_mod, "_alpaca_client", mock_alpaca, create=True):
        asyncio.run(main_mod.pending_order_monitor(dry_run=True))

    mock_alpaca.cancel_order.assert_not_called()
    # ghost trade still cleaned up in dry run
    mock_tracker.cancel_ghost_trade.assert_called_once_with("XOMB260418C00115000")
