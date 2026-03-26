# Phase A — Risk Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy four structural protections that stop catastrophic loss clusters — sector correlation cap, 2-min accelerated stop monitor, full QuantSignal data in trade records, and VIX entry gate — without changing any signal logic.

**Architecture:** A1 adds a portfolio-level correlation check in `main.py` before execution. A2 adds a fast async polling loop in `main.py`. A3 extends the data pipeline from `orchestrator.py` → `tracker.py` → `statistical_engine.py`. A4 uses already-computed VIX data from `MarketRegime` to gate new entries.

**Tech Stack:** Python 3.11, APScheduler (already used), alpaca-py, dataclasses (QuantSignal already uses these)

**Run command throughout:** `venv/bin/python -m pytest tests/test_phase_a.py -v`
**Dry-run smoke test:** `venv/bin/python main.py --once --dry-run`

---

## File Map

| File | Change |
|------|--------|
| `agents/risk_manager.py` | Add `CORRELATED_GROUPS`, `MAX_CORRELATED_GROUP_POSITIONS`, `check_correlated_group_cap()` |
| `main.py` | Wire A1 check; add `_at_risk_hit` state + `accelerated_stop_monitor()`; add scheduler entry; add VIX gate in `run_scan()` |
| `performance/tracker.py` | Extend `record_open()` with `quant_signal=None`; add `_serialize_quant_signal()` helper |
| `orchestrator.py` | Add `_full_signal_cache` dict; store full QuantSignal in `analyze_ticker()`; add `quant_signals` to `ScanResult` |
| `performance/statistical_engine.py` | Extend `numeric_params` list; update param lookup to check `"quant"` key; update `_load_closed_trades_with_params()` |
| `performance/risk_params.json` | Add `vix_entry_gate_threshold`, `vix_entry_gate_enabled`, `feature_flags` block |
| `tests/test_phase_a.py` | Unit tests for all A1–A4 components |

---

## Task 1: A1 — CORRELATED_GROUPS and check function in risk_manager.py

**Files:**
- Modify: `agents/risk_manager.py` (add after the existing imports block, around line 30)

- [ ] **Step 1: Write the failing test**

Create `tests/test_phase_a.py`:

```python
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
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_a.py::test_correlated_cap_blocks_when_full -v
```
Expected: `ImportError` or `AttributeError` — `check_correlated_group_cap` not defined yet.

- [ ] **Step 3: Add CORRELATED_GROUPS and check_correlated_group_cap to risk_manager.py**

Add this block immediately after the `ET = ZoneInfo("America/New_York")` line (around line 30) in `agents/risk_manager.py`:

```python
# ── Correlated group definitions ───────────────────────────────────────────────
# Tickers within the same group have high beta correlation — they fall together.
# Cap: max MAX_CORRELATED_GROUP_POSITIONS same-direction open positions per group.
CORRELATED_GROUPS: dict[str, list[str]] = {
    "energy_industrial": [
        "XLE", "XLI", "XLB", "XOM", "CVX", "COP", "SLB", "HAL",
        "FANG", "MPC", "OXY", "ETN", "GE", "CAT", "DE",
    ],
    "financials": [
        "XLF", "BAC", "C", "JPM", "GS", "MS", "SCHW", "WFC", "AXP",
    ],
    "tech_semis": [
        "XLK", "NVDA", "AVGO", "INTC", "SMCI", "AMAT", "LRCX",
        "AMD", "QCOM", "AAPL", "MSFT", "GOOGL", "META",
    ],
}

MAX_CORRELATED_GROUP_POSITIONS = 3


def check_correlated_group_cap(
    ticker: str,
    direction: str,
    open_trades: list[dict],
) -> tuple[bool, str]:
    """
    Check if adding a new position in `ticker` would exceed the per-group cap.

    Args:
        ticker: candidate ticker to enter
        direction: "buy_call" or "buy_put"
        open_trades: list of open trade dicts from PerformanceTracker.get_open_trades()

    Returns:
        (allowed, reason) — allowed=True means entry is permitted
    """
    candidate_group = None
    for group_name, members in CORRELATED_GROUPS.items():
        if ticker in members:
            candidate_group = group_name
            break

    if candidate_group is None:
        return True, ""

    group_members = set(CORRELATED_GROUPS[candidate_group])
    same_direction_count = sum(
        1
        for t in open_trades
        if t.get("ticker") in group_members and t.get("action") == direction
    )

    if same_direction_count >= MAX_CORRELATED_GROUP_POSITIONS:
        reason = (
            f"Correlated group cap: {same_direction_count}/{MAX_CORRELATED_GROUP_POSITIONS} "
            f"{direction} positions in '{candidate_group}' group already open"
        )
        return False, reason

    return True, ""
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "correlated" -v
```
Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/risk_manager.py tests/test_phase_a.py
git commit -m "feat(A1): add correlated group cap to risk_manager"
```

---

## Task 2: A1 — Wire correlation check into main.py

**Files:**
- Modify: `main.py` (in `run_scan()`, around line 464 where cooldown/dedup filters run)

- [ ] **Step 1: Locate the candidates filter loop**

The section at `main.py:464` reads:
```python
candidates = []
for d, r in analyzed:
    if not r.success:
        continue
    if _ticker_cooldown.get(d.ticker) == today_str:
        ...
    if d.ticker in open_tickers:
        ...
    candidates.append((d, r))
```

- [ ] **Step 2: Add correlated group check after the open_tickers check**

Add these lines immediately before `candidates.append((d, r))`:

```python
        # A1: correlated group cap — check against ALL live open positions (cross-scan)
        from agents.risk_manager import check_correlated_group_cap
        open_trades = _tracker.get_open_trades()
        group_allowed, group_reason = check_correlated_group_cap(d.ticker, d.action, open_trades)
        if not group_allowed:
            logger.info(f"[Main] {d.ticker}: {group_reason}")
            r.success = False
            r.rejection_reason = group_reason
            continue
```

- [ ] **Step 3: Smoke test (dry-run)**

```bash
venv/bin/python main.py --once --dry-run
```
Expected: Bot runs to completion. Look for `[Main] .*: Correlated group cap` lines if any group cap triggers. No crashes.

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "feat(A1): wire correlated group cap check into run_scan"
```

---

## Task 3: A2 — Accelerated stop monitor

**Files:**
- Modify: `main.py` (add module-level state after `_ticker_cooldown`, add new async function, add scheduler entry in `run_scheduler()`)

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_a.py`:

```python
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
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "accel_stop" -v
```
Expected: `AttributeError` — constants not defined.

- [ ] **Step 3: Add module-level state and accelerated_stop_monitor to main.py**

Add immediately after the `_ticker_cooldown` dict definition (around line 46):

```python
# Accelerated stop state — tracks consecutive below-threshold checks per symbol
_at_risk_hit: dict[str, int] = {}
_ACCEL_STOP_THRESHOLD = -0.08   # 8% down triggers monitoring
_ACCEL_STOP_CONFIRM   = 2       # 2 consecutive 2-min checks → fire soft stop
```

Add the `accelerated_stop_monitor` function after `hard_stop_monitor` (around line 745):

```python
async def accelerated_stop_monitor(dry_run: bool = False):
    """
    Every 2 minutes — fire a soft stop on positions confirmed in freefall.

    A position must be down > _ACCEL_STOP_THRESHOLD on TWO consecutive 2-min
    checks before the stop fires. Single-check protection prevents reacting to
    momentary bid/ask blips. This catches the -8% to -35% range that the
    15-min SL/TP monitor is too slow to catch and the hard stop won't yet fire.
    """
    global _at_risk_hit
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return

    alpaca = AlpacaClient()
    positions = alpaca.get_open_positions()
    if not positions:
        _at_risk_hit.clear()
        return

    from performance.entry_context import EntryContextStore
    _entry_store = EntryContextStore()

    current_symbols = {pos.symbol for pos in positions}
    # Evict stale entries for positions that were closed by other monitors
    for stale in [s for s in list(_at_risk_hit) if s not in current_symbols]:
        del _at_risk_hit[stale]

    for pos in positions:
        try:
            pnl_pct = float(pos.unrealized_plpc)
            symbol = pos.symbol

            if pnl_pct <= _ACCEL_STOP_THRESHOLD:
                _at_risk_hit[symbol] = _at_risk_hit.get(symbol, 0) + 1
                logger.info(
                    f"[AccelStop] {symbol}: P&L={pnl_pct:+.1%} "
                    f"≤ {_ACCEL_STOP_THRESHOLD:.0%} "
                    f"(hit {_at_risk_hit[symbol]}/{_ACCEL_STOP_CONFIRM})"
                )
                if _at_risk_hit[symbol] >= _ACCEL_STOP_CONFIRM:
                    logger.warning(
                        f"[AccelStop] {symbol}: Confirmed freefall — "
                        f"{_at_risk_hit[symbol]} consecutive hits at {pnl_pct:+.1%} — closing"
                    )
                    if not dry_run:
                        alpaca.close_position(symbol)
                        _tracker.record_close(
                            symbol, pnl_pct, "accel_stop",
                            close_stock_price=_underlying_price(symbol),
                        )
                        _entry_store.remove(symbol)
                        # Cooldown: block same ticker re-entry today
                        i = 0
                        while i < len(symbol) and symbol[i].isalpha():
                            i += 1
                        _ticker_cooldown[symbol[:i]] = date.today().isoformat()
                    del _at_risk_hit[symbol]
            else:
                # Position recovered above threshold — reset counter
                if symbol in _at_risk_hit:
                    logger.info(f"[AccelStop] {symbol}: Recovered to {pnl_pct:+.1%} — resetting hit counter")
                    del _at_risk_hit[symbol]

        except Exception as e:
            logger.error(f"[AccelStop] Error checking {pos.symbol}: {e}")
```

- [ ] **Step 4: Add scheduler entry in run_scheduler()**

Add after the `hard_stop_monitor` scheduler block (after line 950):

```python
    # Accelerated stop: every 2 minutes — catches freefall positions in the
    # -8% to -35% range that the 15-min monitor misses
    scheduler.add_job(
        accelerated_stop_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*/2",
        kwargs={"dry_run": dry_run},
        id="accel_stop_monitor",
        name="Accelerated Stop Monitor (every 2 min)",
    )
```

Also update the log line at line 1002 to mention the new monitor:
```python
    logger.info("Accel stop monitor: every 2 min  | freefall detection (>8% down × 2 checks)")
```

- [ ] **Step 5: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "accel_stop" -v
```
Expected: 2 tests PASS.

- [ ] **Step 6: Smoke test**

```bash
venv/bin/python main.py --once --dry-run
```
Expected: No crashes. Scheduler log should mention "Accelerated Stop Monitor" if running in scheduled mode.

- [ ] **Step 7: Commit**

```bash
git add main.py
git commit -m "feat(A2): add accelerated stop monitor (2-min freefall detection)"
```

---

## Task 4: A3 — Store full QuantSignal in orchestrator

**Files:**
- Modify: `orchestrator.py` — add `_full_signal_cache` to `__init__`; store full signal in `analyze_ticker()`; add `quant_signals` dict to `ScanResult`

- [ ] **Step 1: Add quant_signals to ScanResult**

In `orchestrator.py`, the `ScanResult.__init__` (around line 41), add one line:

```python
    def __init__(self):
        self.decisions: list[TradeDecision] = []
        self.execution_results: list[ExecutionResult] = []
        self.signals: dict[str, QuantSignal] = {}
        self.quant_signals: dict[str, QuantSignal] = {}   # ← ADD THIS: full QuantSignal per ticker
        self.skipped: list[dict] = []
        self.placed: int = 0
        self.scan_time: str = ""
```

- [ ] **Step 2: Add _full_signal_cache to Orchestrator.__init__**

In `orchestrator.py`, `Orchestrator.__init__` (around line 88), add:

```python
        self._full_signal_cache: dict[str, QuantSignal] = {}  # ticker → full QuantSignal from quant.run()
```

- [ ] **Step 3: Store full signal in analyze_ticker()**

In `analyze_ticker()` (around line 144), after `signal = self._quant.run(...)`, add:

```python
        # Store full QuantSignal for A3 — trade record enrichment
        if signal.direction in ("buy_call", "buy_put"):
            self._full_signal_cache[ticker] = signal
```

- [ ] **Step 4: Populate quant_signals in run_watchlist()**

In `run_watchlist()`, in the loop at around line 245 where `candidates` is assembled:

```python
        for ticker, dec in zip(tickers, decisions):
            if isinstance(dec, Exception):
                ...
                continue
            if dec.action == "skip":
                ...
                continue

            cached_signal = self._get_cached_signal(ticker)
            candidates.append((dec, cached_signal))
            result.decisions.append(dec)
            # A3: store full signal for the caller to pass to tracker
            full_sig = self._full_signal_cache.get(ticker)
            if full_sig:
                result.quant_signals[ticker] = full_sig   # ← ADD THIS
```

- [ ] **Step 5: Smoke test (dry-run)**

```bash
venv/bin/python main.py --once --dry-run
```
Expected: No crashes. `scan_result.quant_signals` is populated.

- [ ] **Step 6: Commit**

```bash
git add orchestrator.py
git commit -m "feat(A3): store full QuantSignal in ScanResult.quant_signals"
```

---

## Task 5: A3 — Extend tracker.record_open() with quant_signal

**Files:**
- Modify: `performance/tracker.py` — add `_serialize_quant_signal()` helper and `quant_signal` param to `record_open()`
- Modify: `main.py` — pass `quant_signal` to `_tracker.record_open()`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_a.py`:

```python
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
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "quant_signal" -v
```
Expected: `ImportError` — `_serialize_quant_signal` not defined.

- [ ] **Step 3: Add _serialize_quant_signal and extend record_open() in tracker.py**

Add `_serialize_quant_signal` as a module-level function just before the `PerformanceTracker` class definition (around line 81):

```python
def _serialize_quant_signal(signal) -> dict | None:
    """
    Serialize a QuantSignal dataclass to a flat dict for trade record storage.
    Called with None when no QuantSignal is available (pre-A3 legacy trades).
    Returns None if signal is None so the "quant" key stores null in JSON.
    """
    if signal is None:
        return None
    fields = [
        # Gate values
        "iv_rv_ratio", "adx", "di_plus", "di_minus", "roc_5d", "roc_10d",
        "volume_ratio", "bb_pct", "atr_pct", "price_vs_ema200_pct",
        # Gate D composite
        "signal_score", "signal_score_gate", "min_signal_score",
        # Trend quality flags
        "adx_rising", "ema_stack_aligned", "macd_accelerating", "macd_histogram",
        # Breakout / squeeze flags
        "breakout_52w", "bb_squeeze_fired", "rsi_divergence",
        # Options flow flags
        "unusual_options_flow", "options_vol_oi_ratio", "pc_oi_ratio", "pc_oi_squeeze",
        # External confirmation flags
        "sector_etf_aligned", "sector_etf_roc_1d", "sector_etf_roc_5d",
        "rs_divergence", "rs_vs_sector", "orb_confirmed", "orb_high", "orb_low",
        # Catalyst / timing
        "days_to_earnings", "earnings_blocked", "earnings_window",
        # Vol environment
        "hv_pct_rank", "hv_low_rank",
        # Thresholds used at entry
        "iv_rv_threshold", "adx_threshold", "roc_threshold", "volume_threshold",
        # Context
        "sector", "spy_trend", "regime",
    ]
    return {f: getattr(signal, f, None) for f in fields}
```

Modify the `record_open()` signature to add `quant_signal=None`:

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
        quant_signal=None,   # Optional[QuantSignal] — avoids circular import with type hint
    ):
```

Inside `record_open()`, add `"quant"` to the `trade` dict (after `"bull_bear_score"`):

```python
        trade = {
            ...existing fields...,
            "bull_bear_score": bull_bear_score,
            "quant":           _serialize_quant_signal(quant_signal),  # ← ADD THIS
            "closed":          False,
            ...
        }
```

- [ ] **Step 4: Update main.py to pass quant_signal**

In `main.py` around line 618, the `_tracker.record_open(...)` call:

```python
            if not dry_run:
                _tracker.record_open(
                    ticker=result.ticker,
                    action=result.action,
                    option_symbol=result.option_symbol,
                    contracts=result.contracts,
                    premium=result.premium_per_contract or 0.0,
                    signals=decision.signals,
                    bull_bear_score=decision.bull_bear_score,
                    quant_signal=scan_result.quant_signals.get(result.ticker),  # ← ADD THIS
                )
```

- [ ] **Step 5: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "quant_signal" -v
```
Expected: 3 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add performance/tracker.py main.py
git commit -m "feat(A3): serialize full QuantSignal into trade records"
```

---

## Task 6: A3 — Extend StatisticalLearningEngine to read quant fields

**Files:**
- Modify: `performance/statistical_engine.py` — extend `numeric_params`, update lookup in `_compute_correlations` and `_compute_buckets`, update `_load_closed_trades_with_params`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_a.py`:

```python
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
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_a.py::test_stat_engine_reads_quant_key -v
```
Expected: FAIL — `signal_score` not in correlations / trades not loaded.

- [ ] **Step 3: Extend _load_closed_trades_with_params**

In `performance/statistical_engine.py` around line 466, update the `has_params` check:

```python
        result = []
        for t in all_trades:
            if t.get("pnl_pct") is None:
                continue
            signals = t.get("signals", {})
            quant = t.get("quant") or {}
            # Accept trade if it has quant params in either signals dict or new quant key
            has_params = any(
                signals.get(p) is not None
                for p in ("iv_rv_ratio", "adx", "roc_5d", "volume_ratio")
            ) or any(
                quant.get(p) is not None
                for p in ("iv_rv_ratio", "adx", "roc_5d", "signal_score")
            )
            if has_params:
                result.append(t)
        return result
```

- [ ] **Step 4: Extend numeric_params list**

In `_build_report()` around line 229, extend `numeric_params`:

```python
        numeric_params = [
            "iv_rv_ratio", "adx", "di_plus", "di_minus",
            "roc_5d", "roc_10d", "volume_ratio",
            "price_vs_ema200_pct", "atr_pct", "bb_pct",
            # Gate D composite score and options flow (from "quant" key — active after A3 deploy)
            "signal_score", "hv_pct_rank", "rs_vs_sector",
            "options_vol_oi_ratio", "pc_oi_ratio",
        ]
```

- [ ] **Step 5: Update param lookup in _compute_correlations and _compute_buckets**

In `_compute_correlations()` around line 271, change the `val` lookup:

```python
            for t, p in zip(trades, pnls):
                val = (
                    t.get("signals", {}).get(param)
                    or (t.get("quant") or {}).get(param)
                    or t.get(param)
                )
```

In `_compute_buckets()` around line 299, change the `val` lookup:

```python
            for t in trades:
                val = (
                    t.get("signals", {}).get(param)
                    or (t.get("quant") or {}).get(param)
                    or t.get(param)
                )
```

- [ ] **Step 6: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_a.py::test_stat_engine_reads_quant_key -v
```
Expected: PASS.

- [ ] **Step 7: Run full test suite**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -v
```
Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
git add performance/statistical_engine.py
git commit -m "feat(A3): extend stat engine to read quant key and signal_score"
```

---

## Task 7: A4 — VIX entry gate

**Files:**
- Modify: `performance/risk_params.json` — add VIX gate config + feature_flags
- Modify: `main.py` — add VIX gate check in `run_scan()`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_a.py`:

```python
# ──────────────────────────────────────────────────────────────────────────────
# A4 — VIX entry gate
# ──────────────────────────────────────────────────────────────────────────────

def test_vix_gate_blocked():
    """_check_vix_entry_gate returns True (blocked) when VIX is high and vix9d rising."""
    from main import _check_vix_entry_gate
    # VIX=25 > threshold=22 AND vix9d_ratio=1.10 > 1.05 → blocked
    assert _check_vix_entry_gate(vix=25.0, vix9d_ratio=1.10, threshold=22.0) is True


def test_vix_gate_clear_low_vix():
    """_check_vix_entry_gate returns False (clear) when VIX is below threshold."""
    from main import _check_vix_entry_gate
    assert _check_vix_entry_gate(vix=18.0, vix9d_ratio=1.15, threshold=22.0) is False


def test_vix_gate_clear_low_ratio():
    """_check_vix_entry_gate returns False when VIX is high but vix9d_ratio is calm."""
    from main import _check_vix_entry_gate
    # VIX=24 > threshold but vix9d_ratio=0.98 < 1.05 → NOT blocked
    assert _check_vix_entry_gate(vix=24.0, vix9d_ratio=0.98, threshold=22.0) is False


def test_vix_gate_zero_vix_clears():
    """When VIX data unavailable (0.0), gate should not block."""
    from main import _check_vix_entry_gate
    assert _check_vix_entry_gate(vix=0.0, vix9d_ratio=0.0, threshold=22.0) is False
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "vix_gate" -v
```
Expected: `ImportError` — `_check_vix_entry_gate` not defined.

- [ ] **Step 3: Add _check_vix_entry_gate to main.py**

Add this pure function near the top of `main.py` (after `market_is_open()`, before `get_sector()`):

```python
def _check_vix_entry_gate(vix: float, vix9d_ratio: float, threshold: float) -> bool:
    """
    Returns True (blocked) if VIX is elevated AND the short-end fear spike is confirmed.

    Conditions:
      - vix > threshold (default 22.0)  — absolute VIX level elevated
      - vix9d_ratio > 1.05              — VIX9D > VIX (near-term fear > 30-day fear)
      - vix > 0                         — data available (0.0 = Yahoo fetch failed)

    Using BOTH conditions avoids blocking on VIX spikes that have already started
    mean-reverting (VIX9D would be falling back below VIX before regime resolves).
    """
    if vix <= 0:
        return False
    return vix > threshold and vix9d_ratio > 1.05
```

- [ ] **Step 4: Update risk_params.json**

Read the current file and add the new keys. The file is at `performance/risk_params.json`. Open it and add (merging with existing content):

```json
{
  "vix_entry_gate_enabled": true,
  "vix_entry_gate_threshold": 22.0,
  "feature_flags": {
    "vix_entry_gate": true,
    "vix_term_structure_score": false,
    "intraday_momentum_confirmation": false,
    "earnings_iv_expansion_bonus": false,
    "portfolio_heat_gate": false
  }
}
```

Add these keys to the existing JSON object — do NOT replace the file, only add the missing keys. Use Python to merge:

```bash
venv/bin/python -c "
import json
path = 'performance/risk_params.json'
with open(path) as f:
    d = json.load(f)
d.setdefault('vix_entry_gate_enabled', True)
d.setdefault('vix_entry_gate_threshold', 22.0)
d.setdefault('feature_flags', {
    'vix_entry_gate': True,
    'vix_term_structure_score': False,
    'intraday_momentum_confirmation': False,
    'earnings_iv_expansion_bonus': False,
    'portfolio_heat_gate': False,
})
with open(path, 'w') as f:
    json.dump(d, f, indent=2, default=str)
print('Done')
"
```

- [ ] **Step 5: Wire VIX gate into run_scan()**

In `run_scan()`, after the regime is loaded and logged (around line 407, after the `logger.info("=" * 60)` block), add:

```python
    # ── A4: VIX entry gate ────────────────────────────────────────────────────
    import json as _json
    _rp_path = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        with open(_rp_path) as _f:
            _rp = _json.load(_f)
    except Exception:
        _rp = {}
    _vix_gate_on = _rp.get("feature_flags", {}).get("vix_entry_gate", True)
    _vix_threshold = float(_rp.get("vix_entry_gate_threshold", 22.0))
    if _vix_gate_on and _check_vix_entry_gate(regime.vix, regime.vix9d_ratio, _vix_threshold):
        logger.warning(
            f"[Main] VIX ENTRY GATE: vix={regime.vix:.1f} > {_vix_threshold:.0f} "
            f"AND vix9d_ratio={regime.vix9d_ratio:.2f} > 1.05 — blocking all new entries this scan"
        )
        return
```

Note: `import os` is already at the top of `main.py`.

- [ ] **Step 6: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -k "vix_gate" -v
```
Expected: 4 tests PASS.

- [ ] **Step 7: Smoke test**

```bash
venv/bin/python main.py --once --dry-run
```
Expected: No crashes. If VIX data was fetched and regime is calm, scan proceeds normally. If VIX is elevated, you'll see the gate log line and the function returns early.

- [ ] **Step 8: Commit**

```bash
git add main.py performance/risk_params.json
git commit -m "feat(A4): add VIX entry gate (blocks new entries when VIX>22 + vix9d_ratio>1.05)"
```

---

## Task 8: Final integration test and cleanup

- [ ] **Step 1: Run all Phase A tests**

```bash
venv/bin/python -m pytest tests/test_phase_a.py -v
```
Expected: All tests PASS. Count should be ≥ 14.

- [ ] **Step 2: Full dry-run smoke test**

```bash
venv/bin/python main.py --once --dry-run 2>&1 | tail -40
```
Expected output contains (in any order):
- `[Orchestrator] Scan start`
- `[Orchestrator] Scan complete`
- No `Exception` or `Traceback` lines

- [ ] **Step 3: Verify risk_params.json is valid JSON**

```bash
venv/bin/python -c "import json; json.load(open('performance/risk_params.json')); print('valid')"
```
Expected: `valid`

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "chore(phase-a): Phase A risk hardening complete — all tests pass"
```

---

## Self-Review Notes

- A1 `check_correlated_group_cap` reads `open_trades` on every candidate in the loop. With 75 tickers and up to 10 open positions, this is ~750 dict iterations — negligible.
- A2 `accelerated_stop_monitor` uses `minute="*/2"` which fires at :00, :02, :04 etc. The 60s hard stop fires at :00 of every minute, so they overlap every 2 min. The hard stop checks for >35% loss; accel stop checks for >8%. No conflict.
- A3 `_serialize_quant_signal` uses `getattr(signal, f, None)` — safe for any QuantSignal version, even if future fields are added before this plan runs.
- A4 VIX gate reads `risk_params.json` on every scan call — intentional, so GovernanceAgent changes take effect immediately without restart.
- `scan_result.quant_signals` is only populated when the ticker's direction is not "skip" (full signal stored in `_full_signal_cache` only for buy_call/buy_put). Skipped tickers return `None` from `.get()` — `record_open` handles `None` gracefully via `_serialize_quant_signal(None) → None`.
