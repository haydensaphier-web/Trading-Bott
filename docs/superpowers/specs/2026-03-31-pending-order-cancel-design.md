# Pending Order Cancellation — Design Spec
**Date:** 2026-03-31  
**Status:** Approved

## Problem

Limit orders submitted to Alpaca are not always filled immediately. When a fill doesn't happen (e.g., midpoint price moves away), the order sits open indefinitely. The tracker's `record_open` is called on submission (not fill), creating a ghost open-trade entry. The dedup check only queries Alpaca filled positions, so the same ticker can be re-entered on the next scan. This caused a duplicate HAL order today and left stale ghost entries in trades.json.

## Goal

Automatically cancel unfilled limit orders after a configurable timeout (default 5 minutes) and clean up the corresponding tracker entry.

---

## Components

### 1. `broker/alpaca_client.py`

Add two methods:

**`cancel_order(order_id: str) -> bool`**  
Calls `self._client.cancel_order_by_id(order_id)`. Returns `True` on success, `False` on error (logs warning). Non-fatal — caller continues regardless.

**`get_pending_orders() -> list[dict]`**  
Calls `self._client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))`.  
Returns list of `{"order_id": str, "symbol": str, "submitted_at": datetime}` for open (unfilled) orders only.

---

### 2. `agents/execution.py`

**`_place_order`** currently returns `bool`. Change return type to `str | None` — returns `order.id` on success, `None` on failure.

**`execute`** currently ignores the return value of `_place_order`. Change to capture it:
```python
order_id = self._place_order(...)
result.order_id = order_id  # stored on ExecutionResult
```

Add `order_id: str | None = None` field to `ExecutionResult`.

---

### 3. `performance/tracker.py`

**`record_open`** — add two new optional parameters: `order_id: str | None = None` and `submitted_at: str | None = None` (ISO 8601). Store both in the trade dict. If `submitted_at` is not provided, default to `datetime.now(ET).isoformat()`.

**`get_pending_trades() -> list[dict]`** — new helper. Returns all open trades that have an `order_id` field set and `closed=False`. These are submitted-but-not-yet-confirmed-filled orders.

No schema migration needed — existing trades without `order_id` simply won't appear in `get_pending_trades()`.

---

### 4. `main.py`

**`run_pending_order_monitor(dry_run: bool)`** — new async coroutine, mirrors the structure of `run_sl_tp_monitor`:

```
Loop every 60 seconds while market hours (9:00–16:00 ET):
  1. Load order_cancel_timeout_minutes from risk_params.json (default 5)
  2. Get pending trades from tracker (have order_id, not closed)
  3. For each pending trade:
     a. Compute age = now - submitted_at
     b. If age > timeout:
        - Call alpaca.cancel_order(order_id)  [no-op if dry_run]
        - Call tracker.cancel_ghost_trade(option_symbol)
        - Log: "[PendingMonitor] Cancelled stale order: {symbol} age={age:.1f}min"
  4. Sleep 60s
```

**Scheduler** — register `run_pending_order_monitor` in the asyncio task list alongside `run_hard_stop_monitor` and `run_sl_tp_monitor` (inside `run_scheduler`).

**`record_open` call site** (main.py ~line 783) — pass `order_id` and `submitted_at`:
```python
_tracker.record_open(
    ...
    order_id=result.order_id,
    submitted_at=datetime.now(ET).isoformat(),
)
```

---

### 5. `performance/risk_params.json`

Add:
```json
"order_cancel_timeout_minutes": 5
```

---

## Data Flow

```
execute() → _place_order() → alpaca.place_option_order()
                ↓ returns order_id
           result.order_id = order_id
                ↓
main.py → tracker.record_open(order_id=..., submitted_at=...)
                ↓ stored in trades.json

[60s loop]
run_pending_order_monitor():
  tracker.get_pending_trades()
    → for each: if age > 5min:
        alpaca.cancel_order(order_id)
        tracker.cancel_ghost_trade(option_symbol)
```

---

## Error Handling

- `cancel_order` failure (order already filled, network error): log warning, do NOT call `cancel_ghost_trade` — the fill may have just arrived. The SL/TP monitor will handle it from here.
- `cancel_order` returns 404 (order not found): treat as already cancelled/filled — check `alpaca.get_open_positions()` for the symbol; if not present, call `cancel_ghost_trade`; if present, leave it (filled race, SL/TP monitor takes over).
- If `submitted_at` is missing from a pending trade: skip it (no-op, backward compatible).

---

## Out of Scope

- Retry logic for partially-filled orders (Alpaca paper trading doesn't do partial fills for options)
- Price adjustment / re-submission after cancellation
- Dashboard UI changes for pending order state

---

## Testing

- Dry-run mode: `cancel_order` is skipped, log message says `[DRY RUN] would cancel ...`
- Verify: after 5+ minutes with an unfilled order, monitor cancels it and trades.json shows `outcome=cancelled, close_reason=unfilled`
- Verify: a filled order (Alpaca position exists) is NOT cancelled by the monitor
