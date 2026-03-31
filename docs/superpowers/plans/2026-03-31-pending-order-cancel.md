# Pending Order Cancellation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatically cancel unfilled Alpaca limit orders after a configurable timeout and clean up the corresponding tracker ghost entry so the dedup check stays accurate.

**Architecture:** Five coordinated changes — AlpacaClient gains cancel/list methods, ExecutionResult gets an `order_id` field, tracker stores `order_id`/`submitted_at` on record_open and exposes `get_pending_trades()`, and a new `pending_order_monitor` APScheduler job polls every 60 s during market hours to cancel stale orders.

**Tech Stack:** Python 3.11, alpaca-py (`TradingClient.cancel_order_by_id`, `get_orders`), APScheduler (already used), pydantic `ExecutionResult`, `performance/tracker.py`, `performance/risk_params.json`.

---

### Task 1: AlpacaClient — add `cancel_order` and `get_pending_orders`

**Files:**
- Modify: `broker/alpaca_client.py`
- Test: `tests/test_pending_order.py` (create)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_pending_order.py`:

```python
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
```

- [ ] **Step 2: Run tests — verify they fail**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py -v
```

Expected: 4 failures — `cancel_order` and `get_pending_orders` not yet defined.

- [ ] **Step 3: Implement in `broker/alpaca_client.py`**

Add after the `close_position` method (line 72):

```python
    def cancel_order(self, order_id: str) -> bool:
        try:
            self._client.cancel_order_by_id(order_id)
            return True
        except Exception as e:
            logger.warning(f"[AlpacaClient] cancel_order failed for {order_id}: {e}")
            return False

    def get_pending_orders(self) -> list[dict]:
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            orders = self._client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)
            )
            return [
                {
                    "order_id": str(o.id),
                    "symbol": str(o.symbol),
                    "submitted_at": o.submitted_at,
                }
                for o in orders
            ]
        except Exception as e:
            logger.warning(f"[AlpacaClient] get_pending_orders failed: {e}")
            return []
```

- [ ] **Step 4: Run tests — verify they pass**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py::test_cancel_order_returns_true_on_success tests/test_pending_order.py::test_cancel_order_returns_false_on_exception tests/test_pending_order.py::test_get_pending_orders_returns_list tests/test_pending_order.py::test_get_pending_orders_returns_empty_on_error -v
```

Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
cd /root/trading_bot
git add broker/alpaca_client.py tests/test_pending_order.py
git commit -m "feat(alpaca-client): add cancel_order and get_pending_orders methods"
```

---

### Task 2: ExecutionResult gets `order_id`; `_place_order` returns `str | None`

**Files:**
- Modify: `agents/execution.py` (lines 68–88 for `ExecutionResult`, lines 299–314 for `execute`, lines 534–541 for `_place_order`)
- Test: `tests/test_pending_order.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pending_order.py`:

```python
# ── Task 2: ExecutionResult + _place_order ────────────────────────────────────

def test_execution_result_has_order_id_field():
    from agents.execution import ExecutionResult
    r = ExecutionResult(ticker="XOM", action="skip", success=False)
    assert hasattr(r, "order_id")
    assert r.order_id is None


def test_place_order_returns_order_id_on_success():
    with patch("broker.alpaca_client.TradingClient"):
        from agents.execution import ExecutionAgent
        agent = ExecutionAgent()
    fake_order = MagicMock()
    fake_order.id = "order-xyz"
    agent._alpaca.place_option_order = MagicMock(return_value=fake_order)
    order_id = agent._place_order("XOMB260418C00115000", 2, limit_price=1.50)
    assert order_id == "order-xyz"


def test_place_order_returns_none_on_failure():
    with patch("broker.alpaca_client.TradingClient"):
        from agents.execution import ExecutionAgent
        agent = ExecutionAgent()
    agent._alpaca.place_option_order = MagicMock(side_effect=Exception("rejected"))
    order_id = agent._place_order("XOMB260418C00115000", 2, limit_price=1.50)
    assert order_id is None
```

- [ ] **Step 2: Run tests — verify they fail**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py::test_execution_result_has_order_id_field tests/test_pending_order.py::test_place_order_returns_order_id_on_success tests/test_pending_order.py::test_place_order_returns_none_on_failure -v
```

Expected: 3 failures.

- [ ] **Step 3: Add `order_id` to `ExecutionResult`**

In `agents/execution.py`, after `limit_price: Optional[float] = None` (line 85):

```python
    order_id: Optional[str] = None
```

- [ ] **Step 4: Change `_place_order` return type to `str | None`**

Replace the existing `_place_order` method (lines 534–541):

```python
    def _place_order(self, symbol: str, contracts: int, limit_price: float | None = None) -> str | None:
        try:
            order = self._alpaca.place_option_order(symbol=symbol, qty=contracts, side="buy",
                                                    limit_price=limit_price)
            return str(order.id)
        except Exception as e:
            logger.error(f"[ExecutionAgent] Order failed for {symbol}: {e}")
            return None
```

- [ ] **Step 5: Capture `order_id` in `execute`**

In `agents/execution.py`, replace lines 306–313:

```python
        # 4. Place order — use limit at midpoint
        order_id = self._place_order(contract["symbol"], contracts, limit_price=result.limit_price)
        result.success = order_id is not None
        result.order_id = order_id
        if order_id is None:
            result.action = "rejected"
            result.rejection_reason = "Order submission failed — see logs"
        else:
            self._write_entry_context(result)
        return result
```

- [ ] **Step 6: Run tests — verify they pass**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py::test_execution_result_has_order_id_field tests/test_pending_order.py::test_place_order_returns_order_id_on_success tests/test_pending_order.py::test_place_order_returns_none_on_failure -v
```

Expected: 3 PASSED.

- [ ] **Step 7: Commit**

```bash
cd /root/trading_bot
git add agents/execution.py
git commit -m "feat(execution): _place_order returns order_id str|None; ExecutionResult.order_id field"
```

---

### Task 3: Tracker — `record_open` stores `order_id`/`submitted_at`; add `get_pending_trades`

**Files:**
- Modify: `performance/tracker.py` (lines 228–269 for `record_open`; after `cancel_ghost_trade` for new method)
- Test: `tests/test_pending_order.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pending_order.py`:

```python
# ── Task 3: Tracker ───────────────────────────────────────────────────────────

import tempfile, os, json

def _make_tracker(tmp_path):
    """Return a TradeTracker pointed at a temp directory."""
    import importlib
    import performance.tracker as tracker_mod
    # Patch file paths to temp dir
    trades_file = os.path.join(tmp_path, "trades.json")
    weights_file = os.path.join(tmp_path, "weights.json")
    risk_file = os.path.join(tmp_path, "risk_params.json")
    with open(risk_file, "w") as f:
        json.dump({}, f)
    with patch.object(tracker_mod, "TRADES_FILE", trades_file), \
         patch.object(tracker_mod, "WEIGHTS_FILE", weights_file), \
         patch.object(tracker_mod, "RISK_PARAMS_FILE", risk_file):
        from performance.tracker import TradeTracker
        t = TradeTracker()
    return t, trades_file


def test_record_open_stores_order_id_and_submitted_at():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, trades_file = _make_tracker(tmp)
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


def test_record_open_without_order_id_still_works():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, trades_file = _make_tracker(tmp)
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


def test_get_pending_trades_returns_trades_with_order_id():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, _ = _make_tracker(tmp)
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


def test_get_pending_trades_excludes_closed():
    with tempfile.TemporaryDirectory() as tmp:
        tracker, _ = _make_tracker(tmp)
        tracker.record_open(
            ticker="XOM", action="buy_call",
            option_symbol="XOMB260418C00115000",
            contracts=2, premium=150.0, signals={}, bull_bear_score=0.65,
            order_id="ord-abc", submitted_at="2026-03-31T13:00:00",
        )
        tracker.cancel_ghost_trade("XOMB260418C00115000")
        pending = tracker.get_pending_trades()
        assert len(pending) == 0
```

- [ ] **Step 2: Run tests — verify they fail**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py -k "record_open or get_pending" -v
```

Expected: 4 failures.

- [ ] **Step 3: Add `order_id` and `submitted_at` params to `record_open`**

In `performance/tracker.py`, change the `record_open` signature (line 228) to:

```python
    def record_open(
        self,
        ticker: str,
        action: str,
        option_symbol: str,
        contracts: int,
        premium: float,
        signals: dict,
        bull_bear_score: float,
        quant_signal=None,
        order_id: str | None = None,
        submitted_at: str | None = None,
    ):
```

Inside the `trade` dict (after `"closed": False,` around line 258), add:

```python
            "order_id":      order_id,
            "submitted_at":  submitted_at if submitted_at else datetime.now(ET).isoformat(),
```

- [ ] **Step 4: Add `get_pending_trades` method**

After the `cancel_ghost_trade` method (after line 398 in tracker.py), add:

```python
    def get_pending_trades(self) -> list[dict]:
        """Return open trades that have an order_id — submitted but not yet confirmed filled."""
        return [
            t for t in self._trades
            if not t.get("closed") and t.get("order_id")
        ]
```

- [ ] **Step 5: Run tests — verify they pass**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py -k "record_open or get_pending" -v
```

Expected: 4 PASSED.

- [ ] **Step 6: Commit**

```bash
cd /root/trading_bot
git add performance/tracker.py
git commit -m "feat(tracker): record_open accepts order_id/submitted_at; add get_pending_trades()"
```

---

### Task 4: `main.py` — pass `order_id` to `record_open`; add `pending_order_monitor` + scheduler job

**Files:**
- Modify: `main.py` (record_open call site ~line 828; new monitor function; `run_scheduler`)
- Test: `tests/test_pending_order.py` (append)

- [ ] **Step 1: Write the failing test for the monitor logic**

Append to `tests/test_pending_order.py`:

```python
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
```

- [ ] **Step 2: Run tests — verify they fail**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py -k "monitor" -v
```

Expected: 3 failures — `pending_order_monitor` not yet defined in main.

- [ ] **Step 3: Update `record_open` call site in `main.py`**

Find the `_tracker.record_open(` block around line 828. Replace it:

```python
                _tracker.record_open(
                    ticker=result.ticker,
                    action=result.action,
                    option_symbol=result.option_symbol,
                    contracts=result.contracts,
                    premium=result.premium_per_contract or 0.0,
                    signals=trade_signals,
                    bull_bear_score=decision.bull_bear_score,
                    quant_signal=scan_result.quant_signals.get(result.ticker),
                    order_id=result.order_id,
                    submitted_at=_dt.now(ET).isoformat(),
                )
```

- [ ] **Step 4: Add `_alpaca_client` module-level singleton and `pending_order_monitor` coroutine**

Find where `_tracker` is initialised at module level (near the top of main.py). Add alongside it:

```python
_alpaca_client = AlpacaClient()
```

(Import `AlpacaClient` if not already imported — check existing imports; `broker.alpaca_client` is already used via `order_manager` but `AlpacaClient` may not be directly imported. Add `from broker.alpaca_client import AlpacaClient` if missing.)

Add the new coroutine near the other monitor functions (e.g. after `hard_stop_monitor`):

```python
async def pending_order_monitor(dry_run: bool = False):
    """
    Cancel unfilled limit orders older than order_cancel_timeout_minutes.
    Runs every 60 s during market hours via the scheduler.
    """
    from datetime import timezone
    rp = _tracker._risk_params
    timeout_min = float(rp.get("order_cancel_timeout_minutes", 5))

    pending = _tracker.get_pending_trades()
    if not pending:
        return

    now = _dt.now(timezone.utc)
    for trade in pending:
        raw_ts = trade.get("submitted_at")
        if not raw_ts:
            continue  # no timestamp — skip, backward compatible
        try:
            submitted = _dt.fromisoformat(raw_ts)
            if submitted.tzinfo is None:
                submitted = submitted.replace(tzinfo=ET)
        except (ValueError, TypeError):
            continue

        age_min = (now - submitted.astimezone(timezone.utc)).total_seconds() / 60.0
        if age_min <= timeout_min:
            continue

        symbol = trade["option_symbol"]
        order_id = trade["order_id"]

        if dry_run:
            logger.info(
                f"[PendingMonitor] DRY RUN — would cancel stale order: {symbol} "
                f"order_id={order_id} age={age_min:.1f}min"
            )
            _tracker.cancel_ghost_trade(symbol)
            continue

        cancelled = _alpaca_client.cancel_order(order_id)
        if cancelled:
            logger.info(
                f"[PendingMonitor] Cancelled stale order: {symbol} "
                f"order_id={order_id} age={age_min:.1f}min"
            )
            _tracker.cancel_ghost_trade(symbol)
        else:
            # cancel_order returned False — order may have just filled
            # SL/TP monitor will take over; do not clean up ghost
            logger.warning(
                f"[PendingMonitor] cancel_order failed for {symbol} ({order_id}) — "
                f"may have filled; leaving for SL/TP monitor"
            )
```

- [ ] **Step 5: Register `pending_order_monitor` in `run_scheduler`**

In `run_scheduler`, after the `hard_stop_monitor` job block (after line 1236), add:

```python
    # Pending order cleanup every 60 seconds — cancel stale unfilled limit orders
    scheduler.add_job(
        pending_order_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*",
        second="30",
        kwargs={"dry_run": dry_run},
        id="pending_order_monitor",
        name="Pending Order Monitor (every 60s)",
    )
```

(Using `second="30"` to offset from the hard stop monitor which fires at `second="0"`.)

- [ ] **Step 6: Run tests — verify they pass**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/test_pending_order.py -k "monitor" -v
```

Expected: 3 PASSED.

- [ ] **Step 7: Commit**

```bash
cd /root/trading_bot
git add main.py
git commit -m "feat(main): pending_order_monitor coroutine + scheduler job; pass order_id to record_open"
```

---

### Task 5: `risk_params.json` — add `order_cancel_timeout_minutes`

**Files:**
- Modify: `performance/risk_params.json`

> **Note:** Check current content first — this key may already have been added during the design session.

- [ ] **Step 1: Verify current state**

```bash
python3 -c "import json; rp=json.load(open('performance/risk_params.json')); print(rp.get('order_cancel_timeout_minutes', 'MISSING'))"
```

If output is `5` (or any number), skip to Step 3.

- [ ] **Step 2: Add the key (only if missing)**

Open `performance/risk_params.json` and add to the top-level object:

```json
"order_cancel_timeout_minutes": 5
```

- [ ] **Step 3: Commit (only if file changed)**

```bash
cd /root/trading_bot
git add performance/risk_params.json
git commit -m "config: add order_cancel_timeout_minutes=5 to risk_params"
```

---

### Task 6: Full test run and smoke check

- [ ] **Step 1: Run full test suite**

```
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```

Expected: all existing tests still pass; all new tests in `test_pending_order.py` pass.

- [ ] **Step 2: Smoke-test dry-run once**

```
cd /root/trading_bot && venv/bin/python main.py --once --dry-run 2>&1 | tail -30
```

Expected: starts, runs scan, logs `[PendingMonitor] DRY RUN` if any pending trades exist, exits cleanly.

- [ ] **Step 3: Verify `trades.json` schema**

```bash
python3 -c "
import json
trades = json.load(open('performance/trades.json'))
open_with_oid = [t for t in trades if not t.get('closed') and t.get('order_id')]
print(f'Pending trades with order_id: {len(open_with_oid)}')
for t in open_with_oid:
    print(f'  {t[\"option_symbol\"]} order_id={t[\"order_id\"]} submitted={t[\"submitted_at\"]}')
"
```

- [ ] **Step 4: Commit final state if any loose files**

```bash
cd /root/trading_bot
git status
# commit anything not yet committed
```

---

## Spec Coverage Check

| Spec requirement | Implemented in |
|---|---|
| `cancel_order(order_id)` on AlpacaClient | Task 1 |
| `get_pending_orders()` on AlpacaClient | Task 1 |
| `_place_order` returns `str \| None` | Task 2 |
| `ExecutionResult.order_id` field | Task 2 |
| `execute()` captures `order_id` | Task 2 |
| `record_open` accepts `order_id`/`submitted_at` | Task 3 |
| `get_pending_trades()` on tracker | Task 3 |
| `pending_order_monitor` coroutine | Task 4 |
| Scheduler registration (every 60 s) | Task 4 |
| `record_open` call site passes `order_id` | Task 4 |
| `order_cancel_timeout_minutes` in risk_params | Task 5 |
| dry_run skips `cancel_order`, still logs | Task 4 (monitor) |
| `cancel_order` failure: do NOT clean ghost | Task 4 (monitor) |
| Missing `submitted_at`: skip (no-op) | Task 4 (monitor) |
