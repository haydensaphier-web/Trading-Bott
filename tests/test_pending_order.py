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
