# Noise Stop Filter — Multi-Confirmation Stop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single-threshold P&L stop with a 3-gate confirmation system that distinguishes IV/spread/theta noise from genuine directional reversals.

**Architecture:** `SmartPositionMonitor.evaluate_position` tracks a per-symbol consecutive-below-floor counter. The stop only fires when: (1) option P&L ≤ -20% floor, (2) underlying direction score broken (≤10/40), AND (3) counter ≥ 2 consecutive checks with non-positive acceleration. The hard stop (60s) and accel stop (2-min) are unchanged.

**Tech Stack:** Python, Pydantic, Alpaca positions API, `performance/risk_params.json` for tunable thresholds.

---

## File Map

| File | Change |
|---|---|
| `agents/position_monitor.py` | Add `_below_floor_count` class dict, two new module constants, counter update block, replace stop_loss decision branch with 3-gate logic, add cleanup in `evaluate_all` |
| `performance/risk_params.json` | Widen `stop_loss_pct` -0.10 → -0.20, add `noise_stop_confirm_checks: 2` |
| `tests/test_noise_stop.py` | New file — 5 unit tests covering the gate logic |

---

## Task 1: Widen stop floor and add confirm threshold in risk_params.json

**Files:**
- Modify: `performance/risk_params.json`

- [ ] **Step 1: Edit risk_params.json**

Open `performance/risk_params.json`. Make two changes:
1. Change `"stop_loss_pct"` from `-0.1` to `-0.2`
2. Add `"noise_stop_confirm_checks": 2` as a new top-level key (add it after `"hard_stop_pct"`)

The relevant section should look like this after the edit:
```json
{
  "stop_loss_pct": -0.2,
  ...
  "hard_stop_pct": -0.35,
  "noise_stop_confirm_checks": 2,
  ...
}
```

- [ ] **Step 2: Verify JSON is valid**

```bash
cd /root/trading_bot && python -c "import json; json.load(open('performance/risk_params.json')); print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
cd /root/trading_bot
git add performance/risk_params.json
git commit -m "config: widen stop_loss_pct to -20% and add noise_stop_confirm_checks"
```

---

## Task 2: Add module-level constants to position_monitor.py

**Files:**
- Modify: `agents/position_monitor.py` (lines 66–79 — the constants block)

- [ ] **Step 1: Write failing test**

Create `tests/test_noise_stop.py`:

```python
"""Tests for multi-confirmation noise stop filter."""
from agents.position_monitor import NOISE_STOP_UNDERLYING_THRESHOLD, NOISE_STOP_CONFIRM_CHECKS


def test_constants_exist_and_are_sensible():
    """Module-level gate constants must exist with expected defaults."""
    assert NOISE_STOP_UNDERLYING_THRESHOLD == 10
    assert NOISE_STOP_CONFIRM_CHECKS == 2
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_constants_exist_and_are_sensible -v
```
Expected: `FAILED` with `ImportError: cannot import name 'NOISE_STOP_UNDERLYING_THRESHOLD'`

- [ ] **Step 3: Add constants to position_monitor.py**

In `agents/position_monitor.py`, after the existing constants block (after line `TRAIL_TRIGGER_RATIO = ...`), add:

```python
NOISE_STOP_UNDERLYING_THRESHOLD = 10   # Gate 2: underlying direction score (out of 40) ≤ this = broken
NOISE_STOP_CONFIRM_CHECKS = int(_adaptive.get("noise_stop_confirm_checks", 2))  # Gate 3: consecutive checks required
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_constants_exist_and_are_sensible -v
```
Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
cd /root/trading_bot
git add agents/position_monitor.py tests/test_noise_stop.py
git commit -m "feat: add NOISE_STOP_UNDERLYING_THRESHOLD and NOISE_STOP_CONFIRM_CHECKS constants"
```

---

## Task 3: Add _below_floor_count class dict to SmartPositionMonitor

**Files:**
- Modify: `agents/position_monitor.py` (`SmartPositionMonitor` class body, lines 127–131)

- [ ] **Step 1: Write failing test**

Add to `tests/test_noise_stop.py`:

```python
def test_below_floor_count_attr_exists():
    """SmartPositionMonitor must have _below_floor_count class-level dict."""
    from agents.position_monitor import SmartPositionMonitor
    from collections import defaultdict
    assert hasattr(SmartPositionMonitor, "_below_floor_count")
    # Should be a defaultdict(int) or equivalent dict
    assert isinstance(SmartPositionMonitor._below_floor_count, dict)
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_below_floor_count_attr_exists -v
```
Expected: `FAILED` with `AssertionError`

- [ ] **Step 3: Add _below_floor_count to the class**

In `agents/position_monitor.py`, inside `class SmartPositionMonitor:`, add `_below_floor_count` alongside the existing class-level dicts. The class body currently starts with:

```python
class SmartPositionMonitor:
    # Per-position state — persists across 15-min checks
    _price_history: dict[str, list[dict]] = defaultdict(list)
    _underlying_history: dict[str, list[dict]] = defaultdict(list)
    _peak_pnl: dict[str, float] = {}
    _peak_underlying: dict[str, float] = {}
```

Change it to:

```python
class SmartPositionMonitor:
    # Per-position state — persists across 15-min checks
    _price_history: dict[str, list[dict]] = defaultdict(list)
    _underlying_history: dict[str, list[dict]] = defaultdict(list)
    _peak_pnl: dict[str, float] = {}
    _peak_underlying: dict[str, float] = {}
    _below_floor_count: dict[str, int] = defaultdict(int)  # Gate 3: consecutive checks below floor
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_below_floor_count_attr_exists -v
```
Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
cd /root/trading_bot
git add agents/position_monitor.py tests/test_noise_stop.py
git commit -m "feat: add _below_floor_count class-level state to SmartPositionMonitor"
```

---

## Task 4: Add counter update block and cleanup in evaluate_position / evaluate_all

**Files:**
- Modify: `agents/position_monitor.py`
  - `evaluate_position` — insert counter update after `_momentum_thresholds` call (after line ~278)
  - `evaluate_all` — add cleanup (lines ~477–483)

- [ ] **Step 1: Write failing tests**

Add to `tests/test_noise_stop.py`:

```python
from unittest.mock import patch, MagicMock


def _fresh_monitor():
    """Return a SmartPositionMonitor with all class-level state cleared."""
    from agents.position_monitor import SmartPositionMonitor
    mon = SmartPositionMonitor()
    mon._price_history.clear()
    mon._underlying_history.clear()
    mon._peak_pnl.clear()
    mon._peak_underlying.clear()
    mon._below_floor_count.clear()
    return mon


def _make_pos(symbol="AAPL260417C00200000", pnl_pct=-0.22, current_price=0.78, entry_price=1.00):
    pos = MagicMock()
    pos.symbol = symbol
    pos.unrealized_plpc = pnl_pct
    pos.current_price = current_price
    pos.avg_entry_price = entry_price
    return pos


def _make_ctx(direction="call", underlying_now=95.0, underlying_entry=100.0):
    return {
        "direction": direction,
        "underlying_entry_price": underlying_entry,
        "entry_delta": 0.35,
        "entry_theta": -0.01,
        "entry_option_price": 1.00,
        "entry_time": None,
    }


def test_counter_increments_when_below_floor():
    """_below_floor_count must be 1 after one check below the stop floor."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        mon.evaluate_position(pos, ctx)

    assert mon._below_floor_count[sym] == 1


def test_counter_resets_on_recovery():
    """When position recovers above the floor, _below_floor_count must reset to 0."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    pos_down = _make_pos(symbol=sym, pnl_pct=-0.22)
    pos_up   = _make_pos(symbol=sym, pnl_pct=-0.05)  # above floor

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        mon.evaluate_position(pos_down, ctx)
        assert mon._below_floor_count[sym] == 1
        mon.evaluate_position(pos_up, ctx)
        assert mon._below_floor_count[sym] == 0


def test_counter_cleaned_up_in_evaluate_all():
    """evaluate_all must remove _below_floor_count entry for closed positions."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    mon._below_floor_count[sym] = 1  # simulate an in-progress count

    # evaluate_all with empty positions list triggers cleanup
    from unittest.mock import MagicMock as MM
    entry_store = MM()
    entry_store.read.return_value = None
    mon.evaluate_all([], entry_store)

    assert sym not in mon._below_floor_count
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_counter_increments_when_below_floor tests/test_noise_stop.py::test_counter_resets_on_recovery tests/test_noise_stop.py::test_counter_cleaned_up_in_evaluate_all -v
```
Expected: all `FAILED`

- [ ] **Step 3: Add counter update block in evaluate_position**

In `agents/position_monitor.py`, inside `evaluate_position`, find the block after the `_momentum_thresholds` call:

```python
        # ── Decision logic (priority order) ───────────────────────────────
```

Insert the counter update immediately before that comment:

```python
        # ── Gate 1 counter: track consecutive checks below stop floor ─────
        if pnl_pct <= stop_threshold:
            self._below_floor_count[symbol] = self._below_floor_count.get(symbol, 0) + 1
        else:
            self._below_floor_count[symbol] = 0
        floor_count = self._below_floor_count[symbol]

        # ── Decision logic (priority order) ───────────────────────────────
```

- [ ] **Step 4: Add cleanup in evaluate_all**

In `agents/position_monitor.py`, inside `evaluate_all`, find the cleanup block:

```python
        # Clean up tracking state for positions that are no longer open
        open_symbols = {p.symbol for p in positions}
        for sym in list(self._price_history.keys()):
            if sym not in open_symbols:
                self._price_history.pop(sym, None)
                self._underlying_history.pop(sym, None)
                self._peak_pnl.pop(sym, None)
                self._peak_underlying.pop(sym, None)
```

Change it to:

```python
        # Clean up tracking state for positions that are no longer open
        open_symbols = {p.symbol for p in positions}
        for sym in list(self._price_history.keys()):
            if sym not in open_symbols:
                self._price_history.pop(sym, None)
                self._underlying_history.pop(sym, None)
                self._peak_pnl.pop(sym, None)
                self._peak_underlying.pop(sym, None)
                self._below_floor_count.pop(sym, None)
```

- [ ] **Step 5: Run tests to confirm they pass**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_counter_increments_when_below_floor tests/test_noise_stop.py::test_counter_resets_on_recovery tests/test_noise_stop.py::test_counter_cleaned_up_in_evaluate_all -v
```
Expected: all `PASSED`

- [ ] **Step 6: Commit**

```bash
cd /root/trading_bot
git add agents/position_monitor.py tests/test_noise_stop.py
git commit -m "feat: track consecutive below-floor checks in SmartPositionMonitor"
```

---

## Task 5: Replace stop_loss decision branch with 3-gate logic

**Files:**
- Modify: `agents/position_monitor.py` — decision block inside `evaluate_position` (check 4, around line 319)

- [ ] **Step 1: Write failing tests**

Add to `tests/test_noise_stop.py`:

```python
def test_single_check_below_floor_holds():
    """First check below stop floor must NOT stop — Gate 3 needs 2 consecutive."""
    mon = _fresh_monitor()
    pos = _make_pos(pnl_pct=-0.22)
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)  # underlying down 5% vs call

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        sig = mon.evaluate_position(pos, ctx)

    assert sig.action == "hold", f"Expected hold on first check, got {sig.action}: {sig.reasoning}"


def test_two_consecutive_checks_with_broken_underlying_stops():
    """Two consecutive checks below floor with underlying broken must fire stop."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        sig1 = mon.evaluate_position(pos, ctx)
        sig2 = mon.evaluate_position(pos, ctx)

    assert sig1.action == "hold", f"First check should hold: {sig1.reasoning}"
    assert sig2.action == "stop",  f"Second check should stop: {sig2.reasoning}"
    assert sig2.exit_reason == "stop_loss"


def test_gate2_suppresses_stop_when_underlying_strong():
    """Gate 2: stop must not fire when underlying is still moving in thesis direction."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)
    # underlying UP 3% — call thesis intact; option drop is IV/spread noise
    ctx = _make_ctx(underlying_now=103.0, underlying_entry=100.0)

    with patch.object(mon, "_get_underlying_price", return_value=103.0):
        sig1 = mon.evaluate_position(pos, ctx)
        sig2 = mon.evaluate_position(pos, ctx)

    assert sig1.action == "hold", f"First check should hold: {sig1.reasoning}"
    assert sig2.action == "hold", f"Gate 2 should suppress stop (underlying strong): {sig2.reasoning}"


def test_legacy_position_gate2_does_not_fire():
    """Legacy position (no entry_context) — underlying defaults to 15/40, Gate 2 not met (≤10)."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)

    sig1 = mon.evaluate_position(pos, None)  # no entry context
    sig2 = mon.evaluate_position(pos, None)

    # With no context, underlying component defaults to 15/40 > threshold of 10 → Gate 2 not met
    assert sig1.action == "hold"
    assert sig2.action == "hold", f"Legacy position Gate 2 should not fire at 15/40: {sig2.reasoning}"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_single_check_below_floor_holds tests/test_noise_stop.py::test_two_consecutive_checks_with_broken_underlying_stops tests/test_noise_stop.py::test_gate2_suppresses_stop_when_underlying_strong tests/test_noise_stop.py::test_legacy_position_gate2_does_not_fire -v
```
Expected: all `FAILED` (current code stops on first check)

- [ ] **Step 3: Replace the stop_loss decision branch in evaluate_position**

In `agents/position_monitor.py`, find and replace the stop_loss branch (check 4). The current code is:

```python
        # 4. Option P&L stop-loss (thesis-gated threshold)
        elif pnl_pct <= stop_threshold:
            exit_reason = "stop_loss"
            action = "stop"
            dte_note = f" ({dte} DTE)" if dte is not None and dte <= 5 else ""
            reasoning = (
                f"Stop loss — down {pnl_pct:.1%} vs {stop_threshold:.1%} threshold{dte_note}. "
                f"thesis={thesis_score} | momentum={momentum_label} (v={velocity:+.2%}/chk)"
            )
```

Replace with:

```python
        # 4. Multi-confirmation stop — 3 gates must all be true simultaneously:
        #    Gate 1: P&L ≤ stop_threshold (floor armed)
        #    Gate 2: underlying direction broken (score ≤ NOISE_STOP_UNDERLYING_THRESHOLD)
        #    Gate 3: ≥ NOISE_STOP_CONFIRM_CHECKS consecutive checks below floor AND accel ≤ 0
        elif (
            pnl_pct <= stop_threshold
            and thesis_components.get("underlying") is not None
            and thesis_components["underlying"] <= NOISE_STOP_UNDERLYING_THRESHOLD
            and floor_count >= NOISE_STOP_CONFIRM_CHECKS
            and acceleration <= 0
        ):
            exit_reason = "stop_loss"
            action = "stop"
            dte_note = f" ({dte} DTE)" if dte is not None and dte <= 5 else ""
            _u_display = thesis_components.get("underlying", "?")
            reasoning = (
                f"Stop loss (confirmed) — P&L={pnl_pct:+.1%} vs {stop_threshold:.1%}{dte_note}. "
                f"underlying={_u_display}/40 | "
                f"accel={acceleration:+.3f} | gate1={floor_count}/{NOISE_STOP_CONFIRM_CHECKS} confirmed. "
                f"thesis={thesis_score} | momentum={momentum_label} (v={velocity:+.2%}/chk)"
            )

        # 4b. Gate 1 armed but not all confirmation gates met — hold and report gate state
        elif pnl_pct <= stop_threshold:
            action = "hold"
            exit_reason = None
            dte_note = f" ({dte} DTE)" if dte is not None and dte <= 5 else ""
            _u_display = thesis_components.get("underlying", "?")
            reasoning = (
                f"Gate1 armed ({floor_count}/{NOISE_STOP_CONFIRM_CHECKS}) — "
                f"P&L={pnl_pct:+.1%} vs {stop_threshold:.1%}{dte_note}. "
                f"underlying={_u_display}/40 | "
                f"accel={acceleration:+.3f}. Awaiting confirmation. "
                f"thesis={thesis_score} | momentum={momentum_label}"
            )
```

- [ ] **Step 4: Run the new tests**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/test_noise_stop.py::test_single_check_below_floor_holds tests/test_noise_stop.py::test_two_consecutive_checks_with_broken_underlying_stops tests/test_noise_stop.py::test_gate2_suppresses_stop_when_underlying_strong tests/test_noise_stop.py::test_legacy_position_gate2_does_not_fire -v
```
Expected: all `PASSED`

- [ ] **Step 5: Run the full test suite**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```
Expected: all existing tests still pass

- [ ] **Step 6: Commit**

```bash
cd /root/trading_bot
git add agents/position_monitor.py tests/test_noise_stop.py
git commit -m "feat: replace single-threshold stop with 3-gate multi-confirmation noise filter"
```

---

## Task 6: Smoke test with dry-run

**Files:** None modified

- [ ] **Step 1: Run a single dry-run scan**

```bash
cd /root/trading_bot && venv/bin/python main.py --once --dry-run 2>&1 | tail -40
```
Expected: scan completes without errors. If open positions exist, look for log lines like:
```
[SmartMonitor] ...: HOLD | Gate1 armed (1/2) — ...
```
or
```
[SmartMonitor] ...: STOP | stop_loss (confirmed) | gate1=2/2 confirmed ...
```

- [ ] **Step 2: Verify no import errors**

```bash
cd /root/trading_bot && venv/bin/python -c "from agents.position_monitor import SmartPositionMonitor, NOISE_STOP_CONFIRM_CHECKS, NOISE_STOP_UNDERLYING_THRESHOLD; print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Run full test suite one final time**

```bash
cd /root/trading_bot && venv/bin/python -m pytest tests/ -v
```
Expected: all pass

- [ ] **Step 4: Final commit if anything adjusted**

If the smoke test required any fixups:
```bash
cd /root/trading_bot
git add -p
git commit -m "fix: smoke test adjustments to noise stop filter"
```
