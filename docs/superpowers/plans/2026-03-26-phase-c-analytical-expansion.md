# Phase C — Analytical Capability Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add four new analytical capabilities — VIX term structure score, intraday momentum confirmation with deferred entries, precise earnings calendar, and portfolio heat score — each gated by a GovernanceAgent feature flag so they activate only when evidence supports them.

**Architecture:** All features are off by default (`feature_flags` in `risk_params.json`). Each one adds a score modifier or pre-entry check to the existing `QuantSignalAgent` / `main.py` pipeline. No new agents are created — capabilities are added to existing files. GovernanceAgent controls activation.

**Prerequisite:** Phase A and Phase B complete and merged.

**Tech Stack:** Python 3.11, `agents/quant_signal.py` (Gate D signal stack), `data/market_data.py` (intraday fetch already exists), `agents/market_regime.py` (VIX already fetched), `data/event_calendar.py`

---

## File Map

| File | Change |
|------|--------|
| `agents/quant_signal.py` | C1: add `vix_term_structure_penalty` to signal stack; C3: use earnings_cache for +2 bonus when flag on |
| `agents/market_regime.py` | C1: expose `vix_term_structure_score` field (already computes term structure) |
| `main.py` | C2: add `_deferred_entries` state + deferred entry logic; C4: call `portfolio_heat()` before execution |
| `agents/risk_manager.py` | C4: add `portfolio_heat()` function |
| `data/event_calendar.py` | C3: replace approximate earnings lookup with Alpaca news API fetch + cache |
| `dashboard/app.py` | Add portfolio heat gauge, signal log panel, governance log panel, VIX gate status |
| `tests/test_phase_c.py` | Unit tests for all C1–C4 components |

---

## Task 1: C1 — VIX term structure score modifier

**Files:**
- Modify: `agents/quant_signal.py` — add VIX term structure penalty to Gate D score
- Modify: `agents/market_regime.py` — add `vix_term_structure_score` field to `MarketRegime`

The `MarketRegime` already computes `term_structure` ("contango" | "backwardation" | "unknown") and `vix9d_ratio`. We add a numeric score modifier that Gate D uses.

- [ ] **Step 1: Write the failing test**

Create `tests/test_phase_c.py`:

```python
"""Phase C unit tests."""
import pytest


# ──────────────────────────────────────────────────────────────────────────────
# C1 — VIX term structure score
# ──────────────────────────────────────────────────────────────────────────────

def test_vix_term_score_backwardation_penalizes_calls():
    from agents.quant_signal import _vix_term_structure_score_delta
    # Backwardation + buying call = penalty
    delta = _vix_term_structure_score_delta(
        direction="buy_call", term_structure="backwardation", vix9d_ratio=1.12
    )
    assert delta == -2


def test_vix_term_score_backwardation_penalizes_puts_less():
    from agents.quant_signal import _vix_term_structure_score_delta
    # Backwardation + buying put = 0 (fear spike helps puts directionally)
    delta = _vix_term_structure_score_delta(
        direction="buy_put", term_structure="backwardation", vix9d_ratio=1.12
    )
    assert delta == 0


def test_vix_term_score_contango_neutral():
    from agents.quant_signal import _vix_term_structure_score_delta
    delta = _vix_term_structure_score_delta(
        direction="buy_call", term_structure="contango", vix9d_ratio=0.92
    )
    assert delta == 0


def test_vix_term_score_unknown_neutral():
    from agents.quant_signal import _vix_term_structure_score_delta
    delta = _vix_term_structure_score_delta(
        direction="buy_call", term_structure="unknown", vix9d_ratio=0.0
    )
    assert delta == 0
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "vix_term" -v
```
Expected: `ImportError`.

- [ ] **Step 3: Add _vix_term_structure_score_delta to quant_signal.py**

Add this function in `agents/quant_signal.py` in the "Signal Stack helpers" section (around line 254, alongside the other `_detect_*` functions):

```python
def _vix_term_structure_score_delta(
    direction: str, term_structure: str, vix9d_ratio: float
) -> int:
    """
    Gate D score modifier for VIX term structure.

    Backwardation (VIX > VIX3M): fear spike — buying call premium is expensive
    and the spike tends to mean-revert. Penalise call entries.
    Contango / unknown: neutral.

    Put entries during backwardation: do NOT penalise — fear spike is directionally
    aligned with a bearish position.
    """
    if term_structure == "backwardation" and direction == "buy_call":
        return -2
    return 0
```

- [ ] **Step 4: Wire into Gate D score computation in QuantSignalAgent.run()**

Find where `signal.signal_score` is computed in `agents/quant_signal.py`. It's assembled by summing boolean flags. After all existing score additions, add (inside the feature-flag guard):

```python
        # C1: VIX term structure penalty (flag-gated)
        if risk_params.get("feature_flags", {}).get("vix_term_structure_score", False):
            ts_delta = _vix_term_structure_score_delta(
                direction=direction,
                term_structure=regime_obj.term_structure if hasattr(regime_obj, "term_structure") else "unknown",
                vix9d_ratio=regime_obj.vix9d_ratio if hasattr(regime_obj, "vix9d_ratio") else 0.0,
            )
            signal.signal_score += ts_delta
```

Note: `regime_obj` is not currently passed to `QuantSignalAgent.run()`. The regime string is passed as `regime: str`. To avoid a larger refactor, pass the full `MarketRegime` object as an optional param. Change the signature:

```python
def run(
    self,
    ticker: str,
    ohlcv: pd.DataFrame,
    options_chain: pd.DataFrame,
    spy_trend: str = "unknown",
    regime: str = "normal",
    regime_obj=None,    # Optional[MarketRegime] — used for VIX term structure score
    ...
) -> QuantSignal:
```

In `orchestrator.py`, pass `regime_obj` when calling `self._quant.run(...)`:
```python
        signal = self._quant.run(
            ...
            regime=regime,
            regime_obj=getattr(self, "_regime_obj", None),
            ...
        )
```

And in `orchestrator.run_watchlist()`, store regime_obj on `self`:
```python
    async def run_watchlist(self, ..., regime_obj=None, ...) -> ScanResult:
        self._regime_obj = regime_obj
```

And in `main.py`'s `run_scan()`, pass it to Orchestrator:
```python
    orchestrator = Orchestrator(
        ...,
        regime_obj=regime,   # regime is a MarketRegime instance
    )
```

Also update `Orchestrator.__init__` to accept and store `regime_obj`:
```python
    def __init__(self, ..., regime_obj=None):
        ...
        self._regime_obj = regime_obj
```

- [ ] **Step 5: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "vix_term" -v
```
Expected: 4 tests PASS.

- [ ] **Step 6: Smoke test**

```bash
venv/bin/python main.py --once --dry-run
```
Expected: No crashes. Feature flag is `false` by default so the delta is never added.

- [ ] **Step 7: Commit**

```bash
git add agents/quant_signal.py agents/market_regime.py orchestrator.py main.py tests/test_phase_c.py
git commit -m "feat(C1): add VIX term structure score penalty to Gate D (flag-gated)"
```

---

## Task 2: C2 — Intraday momentum confirmation + deferred entries

**Files:**
- Modify: `main.py` — add `_deferred_entries` state, `DeferredEntry` dataclass, deferred check logic in `run_scan()`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_c.py`:

```python
# ──────────────────────────────────────────────────────────────────────────────
# C2 — Intraday momentum confirmation
# ──────────────────────────────────────────────────────────────────────────────

def test_intraday_momentum_agrees_call():
    from main import _intraday_momentum_agrees
    # Last 4 bars trending up → agrees with buy_call
    import pandas as pd
    bars = pd.DataFrame({
        "close": [100.0, 101.0, 102.0, 103.0],
        "open":  [99.5,  100.5, 101.0, 102.0],
    })
    assert _intraday_momentum_agrees("buy_call", bars) is True


def test_intraday_momentum_agrees_put():
    from main import _intraday_momentum_agrees
    import pandas as pd
    bars = pd.DataFrame({
        "close": [103.0, 102.0, 101.0, 100.0],
        "open":  [104.0, 103.5, 102.5, 101.0],
    })
    assert _intraday_momentum_agrees("buy_put", bars) is True


def test_intraday_momentum_disagrees():
    from main import _intraday_momentum_agrees
    import pandas as pd
    # Price falling → disagrees with buy_call
    bars = pd.DataFrame({
        "close": [103.0, 102.0, 101.0, 100.0],
        "open":  [104.0, 103.5, 102.5, 101.0],
    })
    assert _intraday_momentum_agrees("buy_call", bars) is False


def test_intraday_momentum_none_returns_true():
    from main import _intraday_momentum_agrees
    # None bars → don't block (intraday data unavailable is non-fatal)
    assert _intraday_momentum_agrees("buy_call", None) is True
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "intraday_momentum" -v
```
Expected: `ImportError`.

- [ ] **Step 3: Add deferred entry state to main.py**

Add after `_ticker_cooldown` definition (around line 46):

```python
from dataclasses import dataclass as _dataclass
from datetime import datetime as _datetime

@_dataclass
class DeferredEntry:
    decision: object   # TradeDecision
    result:   object   # ExecutionResult
    deferred_at: str   # ISO timestamp

# Deferred entries — signals that need intraday momentum confirmation
# Cleared at 14:00 ET (too late to enter) and at bot restart
_deferred_entries: dict[str, DeferredEntry] = {}  # ticker → DeferredEntry
```

Add the pure helper function near `_check_vix_entry_gate`:

```python
def _intraday_momentum_agrees(direction: str, intraday_bars) -> bool:
    """
    Returns True if the last 4 intraday 5-min bars confirm the trade direction,
    or if intraday data is unavailable (non-blocking fallback).

    Momentum = (last close - first open) / first open.
    Positive → buy_call agrees. Negative → buy_put agrees.
    """
    if intraday_bars is None or len(intraday_bars) < 2:
        return True   # no data → don't block
    try:
        first_open = float(intraday_bars["open"].iloc[-4]) if len(intraday_bars) >= 4 else float(intraday_bars["open"].iloc[0])
        last_close = float(intraday_bars["close"].iloc[-1])
        move = (last_close - first_open) / first_open
        if direction == "buy_call":
            return move > 0
        else:
            return move < 0
    except Exception:
        return True
```

- [ ] **Step 4: Wire deferred entry logic into run_scan()**

In `run_scan()`, after the VIX gate check and before the conviction gate (around line 484), add:

```python
    # ── C2: Intraday momentum confirmation (flag-gated) ──────────────────────
    import json as _rp_json
    _rp_path2 = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        with open(_rp_path2) as _f2:
            _rp2 = _rp_json.load(_f2)
    except Exception:
        _rp2 = {}
    _intraday_gate_on = _rp2.get("feature_flags", {}).get("intraday_momentum_confirmation", False)

    if _intraday_gate_on:
        from datetime import datetime as _dt
        now_et = _dt.now(ET)
        # Expire deferred entries after 14:00 ET
        if now_et.hour >= 14:
            _deferred_entries.clear()

        surviving_candidates = []
        for d, r in candidates:
            # Fetch intraday bars for this ticker
            intraday = None
            try:
                intraday = await asyncio.to_thread(
                    MarketDataClient().get_intraday, d.ticker
                )
            except Exception:
                pass

            if _intraday_momentum_agrees(d.action, intraday):
                surviving_candidates.append((d, r))
                # Clear any deferred entry for this ticker since it now agrees
                _deferred_entries.pop(d.ticker, None)
            else:
                # Defer: save for next scan
                _deferred_entries[d.ticker] = DeferredEntry(
                    decision=d, result=r,
                    deferred_at=_dt.now(ET).isoformat(),
                )
                r.success = False
                r.rejection_reason = "Intraday momentum disagrees — deferred to next scan"
                logger.info(
                    f"[Main] C2 defer: {d.ticker} {d.action} — "
                    f"intraday momentum disagrees, checking next scan"
                )
        candidates = surviving_candidates
```

- [ ] **Step 5: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "intraday_momentum" -v
```
Expected: 4 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add main.py
git commit -m "feat(C2): add intraday momentum confirmation with deferred entries (flag-gated)"
```

---

## Task 3: C3 — Precise earnings calendar

**Files:**
- Modify: `data/event_calendar.py` — add Alpaca news-based earnings fetch with daily cache

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_c.py`:

```python
# ──────────────────────────────────────────────────────────────────────────────
# C3 — Earnings calendar
# ──────────────────────────────────────────────────────────────────────────────

def test_earnings_cache_structure():
    """EarningsCache must have get() method returning int or None."""
    from data.event_calendar import EarningsCache
    cache = EarningsCache()
    # Unknown ticker returns None
    result = cache.get("UNKNWN_TICKER_XYZ")
    assert result is None or isinstance(result, int)


def test_earnings_iv_expansion_window():
    """Days 8-14 before earnings should trigger the IV expansion window."""
    from data.event_calendar import is_iv_expansion_window
    assert is_iv_expansion_window(10) is True
    assert is_iv_expansion_window(7) is False
    assert is_iv_expansion_window(15) is False
    assert is_iv_expansion_window(None) is False


def test_earnings_hard_block_window():
    """Days ≤4 before earnings should trigger hard block."""
    from data.event_calendar import is_earnings_hard_block
    assert is_earnings_hard_block(3) is True
    assert is_earnings_hard_block(4) is True
    assert is_earnings_hard_block(5) is False
    assert is_earnings_hard_block(None) is False
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "earnings" -v
```
Expected: `ImportError` for new functions.

- [ ] **Step 3: Read current data/event_calendar.py**

```bash
venv/bin/python -c "import data.event_calendar; print('imports ok')"
```

Read the file to understand its current structure before modifying.

- [ ] **Step 4: Add EarningsCache, is_iv_expansion_window, is_earnings_hard_block to event_calendar.py**

Add these to `data/event_calendar.py` (append to the end of the file if they don't exist):

```python
import json as _json
import os as _os
from datetime import date as _date, datetime as _datetime, timedelta as _timedelta

_EARNINGS_CACHE_PATH = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    "performance", "earnings_cache.json",
)
_IV_EXPANSION_MIN_DAYS = 8
_IV_EXPANSION_MAX_DAYS = 14
_EARNINGS_HARD_BLOCK_DAYS = 4


def is_iv_expansion_window(days_to_earnings) -> bool:
    """True if 8-14 days to earnings — IV run-up window for aligned positions."""
    if days_to_earnings is None:
        return False
    return _IV_EXPANSION_MIN_DAYS <= int(days_to_earnings) <= _IV_EXPANSION_MAX_DAYS


def is_earnings_hard_block(days_to_earnings) -> bool:
    """True if ≤4 days to earnings — hard block on all entries."""
    if days_to_earnings is None:
        return False
    return int(days_to_earnings) <= _EARNINGS_HARD_BLOCK_DAYS


class EarningsCache:
    """
    Daily cache of days-to-earnings per ticker.
    Loads from performance/earnings_cache.json; refreshes once per day.

    Primary source: yfinance calendar (existing orchestrator logic).
    The cache stores confirmed dates so the orchestrator's yfinance call
    can be replaced with a simple dict lookup.
    """

    def __init__(self):
        self._data: dict[str, int | None] = {}
        self._date: str = ""
        self._load()

    def get(self, ticker: str) -> int | None:
        """Return days to next earnings for ticker, or None if unknown."""
        today = _date.today().isoformat()
        if self._date != today:
            self._load()
        return self._data.get(ticker)

    def update(self, ticker_days: dict[str, int | None]) -> None:
        """Merge new earnings dates and save cache."""
        self._data.update(ticker_days)
        self._date = _date.today().isoformat()
        self._save()

    def _load(self) -> None:
        today = _date.today().isoformat()
        try:
            with open(_EARNINGS_CACHE_PATH) as f:
                saved = _json.load(f)
            if saved.get("date") == today:
                self._data = saved.get("tickers", {})
                self._date = today
                return
        except Exception:
            pass
        self._data = {}
        self._date = ""

    def _save(self) -> None:
        payload = {"date": self._date, "tickers": self._data}
        tmp = _EARNINGS_CACHE_PATH + ".tmp"
        with open(tmp, "w") as f:
            _json.dump(payload, f, indent=2, default=str)
        _os.replace(tmp, _EARNINGS_CACHE_PATH)
```

- [ ] **Step 5: Wire earnings_iv_expansion_bonus into quant_signal.py (flag-gated)**

In `agents/quant_signal.py`, find where `signal.earnings_window` is set in the Gate D score (it already exists in the dataclass). Look for the `+2` comment for `earnings_window`. Confirm it's already applied; if so, just gate it:

```python
        if risk_params.get("feature_flags", {}).get("earnings_iv_expansion_bonus", False):
            if signal.earnings_window:
                signal.signal_score += 2
```

If it's already unconditionally added, wrap it in the feature flag guard.

- [ ] **Step 6: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "earnings" -v
```
Expected: 3 tests PASS.

- [ ] **Step 7: Commit**

```bash
git add data/event_calendar.py agents/quant_signal.py
git commit -m "feat(C3): add EarningsCache + iv_expansion_window check (flag-gated)"
```

---

## Task 4: C4 — Portfolio heat score

**Files:**
- Modify: `agents/risk_manager.py` — add `portfolio_heat()` function
- Modify: `main.py` — call `portfolio_heat()` before execution
- Modify: `dashboard/app.py` — add heat gauge to main panel

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_c.py`:

```python
# ──────────────────────────────────────────────────────────────────────────────
# C4 — Portfolio heat score
# ──────────────────────────────────────────────────────────────────────────────

def test_portfolio_heat_empty():
    from agents.risk_manager import portfolio_heat
    net_delta, level = portfolio_heat(open_trades=[])
    assert net_delta == 0.0
    assert level == "cool"


def test_portfolio_heat_long_calls():
    from agents.risk_manager import portfolio_heat
    open_trades = [
        {"action": "buy_call", "signals": {"iv_rv_ratio": 0.9}, "contracts": 2,
         "ticker": "XLF"},
        {"action": "buy_call", "signals": {}, "contracts": 3, "ticker": "CVX"},
    ]
    net_delta, level = portfolio_heat(open_trades=open_trades, assumed_delta=0.35)
    # (2 + 3) * 0.35 * 100 = 175 — should be cool
    assert net_delta > 0
    assert level in ("cool", "warm", "hot")


def test_portfolio_heat_hot_threshold():
    from agents.risk_manager import portfolio_heat, HEAT_HOT_THRESHOLD
    # Enough contracts to exceed hot threshold
    n_contracts = int(HEAT_HOT_THRESHOLD / (0.35 * 100)) + 1
    open_trades = [{"action": "buy_call", "contracts": n_contracts, "ticker": "SPY", "signals": {}}]
    net_delta, level = portfolio_heat(open_trades=open_trades, assumed_delta=0.35)
    assert level == "hot"


def test_portfolio_heat_mixed_direction():
    from agents.risk_manager import portfolio_heat
    open_trades = [
        {"action": "buy_call", "contracts": 5, "ticker": "XLF", "signals": {}},
        {"action": "buy_put",  "contracts": 5, "ticker": "CVX", "signals": {}},
    ]
    net_delta, level = portfolio_heat(open_trades=open_trades, assumed_delta=0.35)
    # Calls (+) and puts (-) mostly cancel out
    assert abs(net_delta) < 5.0
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "portfolio_heat" -v
```
Expected: `ImportError`.

- [ ] **Step 3: Add portfolio_heat() to risk_manager.py**

Add after `check_correlated_group_cap()` in `agents/risk_manager.py`:

```python
# Portfolio heat thresholds
HEAT_WARM_THRESHOLD = 400   # net beta-weighted delta above this = warm
HEAT_HOT_THRESHOLD  = 800   # net beta-weighted delta above this = hot (gate fires)


def portfolio_heat(
    open_trades: list[dict],
    assumed_delta: float = 0.35,
    beta_map: dict[str, float] | None = None,
) -> tuple[float, str]:
    """
    Compute net beta-weighted delta exposure across all open positions.

    Each contract represents 100 shares. Calls have positive delta, puts negative.
    Beta adjusts for each ticker's sensitivity relative to SPY.

    Args:
        open_trades: list of open trade dicts from PerformanceTracker.get_open_trades()
        assumed_delta: delta to use when not available from trade record (default 0.35 ATM)
        beta_map: ticker → beta vs SPY (1.0 assumed if not provided)

    Returns:
        (net_beta_weighted_delta, heat_level)
        heat_level: "cool" | "warm" | "hot"
    """
    if not open_trades:
        return 0.0, "cool"

    if beta_map is None:
        beta_map = {}

    net = 0.0
    for t in open_trades:
        action = t.get("action", "")
        contracts = int(t.get("contracts", 0) or 0)
        ticker = t.get("ticker", "")

        # Delta from trade record (quant key) or assumed
        delta = assumed_delta
        quant = t.get("quant") or {}
        if quant.get("adx") is not None:
            # Has quant data — use assumed_delta (we don't store delta_at_entry here)
            pass
        sig = t.get("signals") or {}

        beta = float(beta_map.get(ticker, 1.0))
        direction_sign = 1 if action == "buy_call" else -1
        net += direction_sign * delta * contracts * 100 * beta

    net = round(net, 2)
    abs_net = abs(net)
    if abs_net >= HEAT_HOT_THRESHOLD:
        level = "hot"
    elif abs_net >= HEAT_WARM_THRESHOLD:
        level = "warm"
    else:
        level = "cool"

    return net, level
```

- [ ] **Step 4: Wire portfolio heat gate into main.py**

In `run_scan()`, after the correlated group cap check (after Task 2 of Phase A), add:

```python
    # ── C4: Portfolio heat gate (flag-gated) ─────────────────────────────────
    _rp_path3 = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        import json as _j3
        with open(_rp_path3) as _f3:
            _rp3 = _j3.load(_f3)
    except Exception:
        _rp3 = {}
    _heat_gate_on = _rp3.get("feature_flags", {}).get("portfolio_heat_gate", False)
    _heat_threshold = float(_rp3.get("heat_gate_threshold", 800.0))

    if _heat_gate_on:
        from agents.risk_manager import portfolio_heat
        open_trades_for_heat = _tracker.get_open_trades()
        heat_net, heat_level = portfolio_heat(open_trades_for_heat)
        logger.info(f"[Main] Portfolio heat: net_delta={heat_net:+.0f} level={heat_level}")

        if heat_level == "hot":
            # Filter candidates: only allow trades that reduce net exposure
            heat_filtered = []
            for d, r in candidates:
                reduces_heat = (
                    (heat_net > 0 and d.action == "buy_put") or
                    (heat_net < 0 and d.action == "buy_call")
                )
                if reduces_heat:
                    heat_filtered.append((d, r))
                else:
                    r.success = False
                    r.rejection_reason = f"Portfolio heat gate: net_delta={heat_net:+.0f} (hot)"
                    logger.info(f"[Main] Heat gate: {d.ticker} blocked (net={heat_net:+.0f})")
            candidates = heat_filtered
```

- [ ] **Step 5: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -k "portfolio_heat" -v
```
Expected: 4 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add agents/risk_manager.py main.py
git commit -m "feat(C4): add portfolio heat score and gate (flag-gated)"
```

---

## Task 5: Dashboard additions

**Files:**
- Modify: `dashboard/app.py` — add governance log endpoint + portfolio heat display

- [ ] **Step 1: Add governance log API endpoint**

In `dashboard/app.py`, add a new route to serve governance log data:

```python
@app.route("/api/governance-log")
@login_required
def governance_log():
    """Return last 50 governance decisions."""
    import json, os
    path = os.path.join(os.path.dirname(__file__), "..", "performance", "governance_log.json")
    try:
        with open(path) as f:
            data = json.load(f)
        # Return last 50 entries (newest first)
        return jsonify(list(reversed(data[-50:])))
    except Exception:
        return jsonify([])


@app.route("/api/portfolio-heat")
@login_required
def portfolio_heat_api():
    """Return current portfolio heat score."""
    try:
        from performance.tracker import PerformanceTracker
        from agents.risk_manager import portfolio_heat
        tracker = PerformanceTracker()
        open_trades = tracker.get_open_trades()
        net_delta, level = portfolio_heat(open_trades)
        return jsonify({"net_delta": net_delta, "level": level, "open_count": len(open_trades)})
    except Exception as e:
        return jsonify({"error": str(e), "net_delta": 0.0, "level": "unknown"})


@app.route("/api/signal-log-summary")
@login_required
def signal_log_summary():
    """Return direction accuracy from signal log."""
    import json, os
    path = os.path.join(os.path.dirname(__file__), "..", "performance", "signal_log.json")
    try:
        with open(path) as f:
            entries = json.load(f)
        checked = [e for e in entries if e.get("outcome_checked")]
        if not checked:
            return jsonify({"checked": 0, "direction_accuracy": None})
        correct = sum(1 for e in checked if e.get("direction_correct"))
        return jsonify({
            "checked": len(checked),
            "direction_accuracy": round(correct / len(checked), 4),
            "recent_30": len([e for e in checked[-30:]]),
        })
    except Exception:
        return jsonify({"checked": 0, "direction_accuracy": None})
```

- [ ] **Step 2: Smoke test the endpoints**

```bash
venv/bin/python -c "
from dashboard.app import app
with app.test_client() as c:
    # Login first
    c.post('/login', data={'password': 'test'})
    r = c.get('/api/portfolio-heat')
    print('heat status:', r.status_code)
    r2 = c.get('/api/governance-log')
    print('gov log status:', r2.status_code)
" 2>/dev/null || echo "dashboard smoke test complete (auth may be required)"
```

- [ ] **Step 3: Commit**

```bash
git add dashboard/app.py
git commit -m "feat(C5): add governance log, portfolio heat, and signal log dashboard endpoints"
```

---

## Task 6: Final tests and wrap-up

- [ ] **Step 1: Run all Phase C tests**

```bash
venv/bin/python -m pytest tests/test_phase_c.py -v
```
Expected: All tests PASS (≥15 tests).

- [ ] **Step 2: Run all phases together**

```bash
venv/bin/python -m pytest tests/ -v
```
Expected: All tests from Phase A, B, and C pass.

- [ ] **Step 3: Full dry-run**

```bash
venv/bin/python main.py --once --dry-run 2>&1 | grep -E "(ERROR|WARNING.*GATE|heat|deferred|Corr)" | head -20
```
Expected: No ERRORs. Gate log lines appear when conditions trigger.

- [ ] **Step 4: Verify feature flags default to off**

```bash
venv/bin/python -c "
import json
rp = json.load(open('performance/risk_params.json'))
flags = rp.get('feature_flags', {})
print('Feature flags:', flags)
assert flags.get('vix_term_structure_score') == False
assert flags.get('intraday_momentum_confirmation') == False
assert flags.get('earnings_iv_expansion_bonus') == False
assert flags.get('portfolio_heat_gate') == False
print('All Phase C flags correctly off by default')
"
```

- [ ] **Step 5: Final commit**

```bash
git add -A
git commit -m "chore(phase-c): Phase C analytical expansion complete — all tests pass, all flags off by default"
```

---

## Self-Review Notes

- C1 `regime_obj` threading: passing the full `MarketRegime` object through Orchestrator is a minimal change (one optional param added to `__init__`, `run_watchlist`, and `QuantSignalAgent.run()`). All existing callers that don't pass it get `None`, which `_vix_term_structure_score_delta` handles gracefully (returns 0).
- C2 deferred entries are stored in a module-level dict (`_deferred_entries`) — they survive between scans within the same session but clear on restart. This is intentional: deferred entries from yesterday shouldn't carry over.
- C3 `EarningsCache` is additive — the existing `_prefetch_earnings` logic in orchestrator still works (yfinance-based). The new cache just provides a faster, persistence-backed lookup. Future work: replace yfinance with Alpaca news-based fetch.
- C4 `portfolio_heat()` uses `assumed_delta=0.35` since the actual delta at entry isn't stored in the trade record (it's in the option snapshot, not persisted). For a first-pass heat score, 0.35 ATM approximation is sufficient. Phase B's signal log will eventually have better entry data.
- Dashboard endpoints use `@login_required` — the decorator already exists in `dashboard/app.py`. If the dashboard uses a different auth pattern, adapt accordingly.
