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
