# Bot Upgrade Design: Phases A, B, C
**Date:** 2026-03-26
**Status:** Approved
**Scope:** Risk hardening → backtest validation loop → analytical capability expansion

---

## Context

52 live trades from the legacy multi-agent LLM voting system show -19.1% expectancy, 27% win rate, Sharpe -12.68. The new pure-quant QuantSignalAgent pipeline (Gates A–D) has **never placed a live trade** — all stats are from the decommissioned system. Three root causes identified:

1. **Correlated position explosions** — March 16–19: 12 hard stops in 4 days averaging -31%, all energy/cyclical sector, no cross-sector correlation cap
2. **Stop mechanism too slow** — 15-min poll can't catch intraday options moves; positions lose 28–60% before stop fires
3. **Learning loop broken** — new QuantSignal gate values (iv_rv_ratio, adx, signal_score, etc.) are not written to trades.json, so StatisticalLearningEngine has no data to learn from

**All proposed changes** (threshold updates, parameter changes, new feature flags) must pass through the GovernanceAgent before taking effect.

---

## Phase A: Fix the Bleeding

**Goal:** Structural protection against catastrophic loss clusters. No new signals.

### A1 — Sector Correlation Hard Cap (enforcement)

**Problem:** The orchestrator's 2-per-sector cap applies only to same-scan survivors, not live open positions. Multiple energy positions entered across scans caused the March 16–19 disaster.

**Fix:**
- Before execution, check open positions from `PerformanceTracker` against the incoming ticker's sector
- Enforce: max 2 open positions in the same sector ETF group at any time
- Add `CORRELATED_GROUPS` map for cross-sector beta correlation:
  - Group 1: energy + industrials + materials (XLE, XLI, XLB, XOM, COP, CVX, SLB, etc.)
  - Group 2: financials + real estate (XLF, XLR, BAC, C, SCHW, etc.)
  - Group 3: tech + semiconductors (XLK, NVDA, AVGO, INTC, SMCI, etc.)
- Cap: max 3 open directional positions per correlated group (not per ETF)

**Files:** `agents/risk_manager.py` (new `check_portfolio_correlation()` method), `orchestrator.py` (call before execution)

### A2 — Accelerated Stop Monitor for At-Risk Positions

**Problem:** 15-min SL/TP monitor is too slow. Options can lose 30%+ between checks.

**Fix:**
- New `_accelerated_stop_monitor()` async coroutine in `main.py`
- Runs every **2 minutes** (9:00–15:00 ET), alongside the existing 60s hard-stop monitor
- Only checks positions currently down >8% from entry premium
- If position is down >8% on two consecutive 2-min checks → apply soft stop immediately (same logic as existing SL/TP monitor)
- No changes to existing hard-stop (-35%) or 15-min SL/TP logic — additive only

**Files:** `main.py` (new coroutine + scheduler entry)

### A3 — QuantSignal Gate Data Written to trades.json

**Problem:** StatisticalLearningEngine cannot learn from gate values it never sees.

**Fix:**
- `PerformanceTracker.record_trade()` accepts optional `quant_signal: QuantSignal` param
- Gate values serialized under `"quant"` key in each trade record:
  - `iv_rv_ratio`, `adx`, `di_plus`, `di_minus`, `roc_5d`, `roc_10d`, `volume_ratio`
  - `signal_score`, `signal_score_gate`, `min_signal_score`
  - All boolean signal stack flags (adx_rising, ema_stack_aligned, breakout_52w, etc.)
- `StatisticalLearningEngine` adds Spearman correlation analysis for all new `quant.*` fields vs `pnl_pct`

**Files:** `performance/tracker.py`, `orchestrator.py`, `performance/statistical_engine.py`

### A4 — VIX Entry Gate

**Problem:** Bot buys premium during vol spikes when options are most expensive.

**Fix:**
- At each scan, fetch VIX proxy (VIXY daily bar via Alpaca)
- Gate: skip all new entries if VIX proxy > 22 AND it is up >10% from its 5-day SMA
- Logged in scan output as `vix_gate: blocked/clear`
- VIX threshold (22) is a GovernanceAgent-tunable parameter in `risk_params.json`
- Does not affect position management — only blocks new entries

**Files:** `agents/market_regime.py` or new `_vix_gate()` in `main.py`; `config.py` for default threshold

---

## Phase B: Backtest-Driven Gate Validation

**Goal:** Automated nightly validation loop. Gate thresholds only change when GovernanceAgent approves evidence from the backtester.

### B1 — Nightly Backtester Job

- **Schedule:** cron at 16:30 Mon–Fri (after bot shutdown at 16:05)
- **Scope:** current 75-ticker universe, last 6 months OHLCV, walk-forward with 200-day IS / 21-day OOS windows
- **Output:** `performance/backtest_report.json` — win rate by gate combination, OOS expectancy, Sharpe, per-gate pass rates, signal score distribution
- **Runner:** new `backtester/runner.py` standalone script wrapping `WalkForwardBacktester`

**Files:** `backtester/runner.py`, cron/settings hook

### B2 — Gate Threshold Optimizer

- Runs after `runner.py` completes
- Grid-search over:
  - `iv_rv_threshold`: 0.70–1.40 in 0.10 steps
  - `adx_threshold`: 18–32 in 2-step
  - `roc_threshold`: 0.0–2.0 in 0.5 steps
  - `min_signal_score`: 3–6
- For each combination: evaluate OOS win rate + expectancy across all walk-forward windows
- Writes proposals to `performance/threshold_proposals.json` — does NOT write to `risk_params.json`
- Proposal format: `{param, current_value, proposed_value, oos_win_rate_delta, expectancy_delta, n_oos_trades, significance}`

**Files:** `backtester/optimizer.py`

### B3 — GovernanceAgent (Binding Authority)

**The single authority for all system changes.** Runs nightly after MetaAnalystAgent.

**Input package:**
- `threshold_proposals.json` (from optimizer)
- `stat_analysis.json` (from StatisticalLearningEngine)
- `meta_analyst_report.json` (from MetaAnalystAgent)
- `risk_params.json` (current state)
- Last 30 days of `trades.json`

**Decisions:**
- `accept` → writes change to `risk_params.json` immediately
- `deny` → logs reason, no change
- `defer(days=N)` → re-evaluates after N more days of data

**Scope of authority (tunable):**
- Gate thresholds (iv_rv_threshold, adx_threshold, roc_threshold, min_signal_score)
- SL/TP/breakeven/trail params
- Conviction gates (call/put)
- Hold threshold
- VIX gate level
- Phase C feature flags (when active)

**Hard limits — GovernanceAgent CANNOT override:**
- Max 5% portfolio per trade
- Max 10 open positions
- Earnings hard block (≤4 days)
- Sector correlation hard cap
- Hard stop circuit breaker (-35%)

**Output:** `performance/governance_log.json` — all decisions with full reasoning, visible in dashboard

**Model:** Claude Sonnet (same as EODAnalyst). Receives quant-options-trader skill as system context.

### Nightly Pipeline Order

```
16:05  Bot shuts down
16:05  EOD learning (deterministic SL/TP/breakeven optimization)
16:15  StatisticalLearningEngine (gate param correlations)
16:30  BacktestRunner (walk-forward on 75 tickers)
17:00  BacktestOptimizer (threshold grid search → proposals)
17:15  MetaAnalystAgent (Haiku — plain language diagnosis)
17:30  GovernanceAgent (Sonnet — accept/deny/defer all proposals)
17:35  risk_params.json updated (accepted changes only)
```

### B4 — Dry-Run Signal Tracker

- Each scan logs gate-pass decisions to `performance/signal_log.json` (ticker, direction, gate values, timestamp) even when not executing
- After 2 weeks: `backtester/signal_validator.py` checks underlying 5-day price move vs signaled direction
- Reports direction accuracy rate for the new quant system without risking capital
- GovernanceAgent uses signal_log data as supplementary evidence

**Files:** `orchestrator.py` (log gate-pass events), `backtester/signal_validator.py`

---

## Phase C: Analytical Capability Expansion

**Goal:** New signal sources layered on the validated Phase A+B foundation. All new features are GovernanceAgent-controlled via feature flags in `risk_params.json`.

### C1 — VIX Term Structure (Contango/Backwardation)

- Fetch VIX spot vs VIX1M proxy at each scan (VIXY/VIXM ratio or similar Alpaca-available instrument)
- Contango (spot < futures): calm — neutral
- Backwardation (spot > futures): fear spike — penalize call entries -2 signal stack points
- Integrated into Gate D signal stack score, not a hard gate
- GovernanceAgent tracks whether the penalty improves outcomes and can tune the weight

**Files:** `agents/market_regime.py` (term structure computation), `agents/quant_signal.py` (score integration)

### C2 — Intraday Momentum Confirmation

- At scan time, fetch last 4 × 5-min bars via Alpaca intraday API
- Compute 30-min momentum direction
- If signaled direction disagrees with 30-min intraday momentum: add to `_deferred_entries` dict in `main.py`
- Re-check at next scan — entry only if both daily and intraday momentum agree
- Deferred entries expire at 14:00 ET (no entries in final hour)
- State: module-level `_deferred_entries: dict[str, DeferredEntry]` in `main.py`

**Files:** `main.py`, `orchestrator.py`, `data/market_data.py` (intraday fetch)

### C3 — Precise Earnings Calendar

- Enhanced `data/event_calendar.py`: daily fetch at 9:15 pre-market, stores confirmed earnings dates per ticker in `performance/earnings_cache.json`
- Source: Alpaca news API filtered for earnings keywords + date parsing (free, already authenticated)
- Hard block: ≤4 days to earnings (already exists — make it reliable with confirmed dates)
- IV expansion play: 8–14 days to earnings → +2 signal stack score for direction-aligned setups
- GovernanceAgent tracks earnings-play outcomes vs non-earnings; can disable +2 bonus if data shows no edge

**Files:** `data/event_calendar.py`, `agents/quant_signal.py`

### C4 — Portfolio Heat Score

Real-time aggregate risk metric computed before each new entry.

- `portfolio_heat(open_positions)` in `agents/risk_manager.py`:
  - Sum of (delta × contracts × 100) per position, sign-adjusted for puts
  - Beta-weighted: each position's net delta × ticker beta vs SPY (beta fetched once daily, cached)
  - Returns `net_beta_delta: float` and `heat_level: "cool" | "warm" | "hot"`
- Gate: if `|net_beta_weighted_delta| > 800` (GovernanceAgent-tunable), block new same-direction entries
- Dashboard: live portfolio heat gauge on main panel

**Files:** `agents/risk_manager.py`, `orchestrator.py`, `dashboard/app.py`

---

## Cross-Cutting Concerns

### Feature Flags
All Phase C features (and VIX gate, deferred entries) controlled by flags in `risk_params.json`:
```json
{
  "feature_flags": {
    "vix_entry_gate": true,
    "vix_term_structure_score": false,
    "intraday_momentum_confirmation": false,
    "earnings_iv_expansion_bonus": false,
    "portfolio_heat_gate": false
  }
}
```
GovernanceAgent activates flags as each feature accumulates enough data to evaluate.

### Dashboard Updates
- Governance log panel: last 7 days of accept/deny/defer decisions
- Portfolio heat gauge: live net beta-delta exposure
- Signal log panel: gate pass rate over last 30 days (direction accuracy)
- VIX gate status: blocked/clear at last scan

### Testing
- Phase A: unit tests for `check_portfolio_correlation()` and `_accelerated_stop_monitor()` trigger logic
- Phase B: backtester already has CLI — add `pytest` tests for optimizer proposal format and GovernanceAgent safety rail enforcement
- Phase C: mock intraday data tests for deferred entry state machine

---

## Implementation Sequence

| Phase | Prerequisite | Estimated Trades Needed to Evaluate |
|-------|-------------|--------------------------------------|
| A1–A4 | None — deploy immediately | Immediate protection |
| B1–B3 | Phase A complete | 0 (backtester uses historical data) |
| B4 | Phase B1 deployed | 14 days dry-run |
| C1–C4 | Phase B GovernanceAgent live | GovernanceAgent activates each flag |
