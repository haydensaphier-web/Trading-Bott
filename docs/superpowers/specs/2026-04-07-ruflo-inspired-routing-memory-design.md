# Ruflo-Inspired Intelligent Routing + Pattern Memory

**Date:** 2026-04-07
**Branch:** expand-scan-universe-and-throughput
**Status:** Approved for implementation

## Summary

Implement two Python-native improvements to the trading bot's orchestration and learning systems, inspired by the ruflo agent orchestration platform's architecture. No new runtime dependencies beyond the Python standard library (`sqlite3`). Ruflo itself is not installed.

## Goals

- **(b) Intelligent routing** — cost-weighted, data-driven dispatch that reduces unnecessary LLM calls and escalates to Sonnet only when the data justifies it
- **(c) Pattern memory** — AgentDB-inspired SQLite-backed signal fingerprint store that records setup→outcome pairs, prevents catastrophic forgetting of successful patterns, and feeds context into the routing layer and Sonnet prompt

## Out of Scope

- Ruflo CLI installation (code-review-graph already covers dev-tooling needs)
- Changes to Alpaca broker layer, order manager, or risk manager
- Changes to agent internals (technical, sentiment, options_signals, llm_analysis)
- Dashboard changes

---

## Architecture

Three components, all Python, added to the existing system:

```
┌─────────────────────────────────────────────────┐
│  agents/pattern_memory.py  (new)                │
│  PatternMemory — SQLite-backed fingerprint store │
│  performance/pattern_store.db                   │
└──────────────────┬──────────────────────────────┘
                   ↕ query_edge / record_outcome
┌─────────────────────────────────────────────────┐
│  agents/cost_router.py  (new)                   │
│  CostRouter — dispatch decision per ticker       │
│  AntiDriftValidator — Sonnet output validation  │
└──────────────────┬──────────────────────────────┘
                   ↕ route() / validate()
┌─────────────────────────────────────────────────┐
│  orchestrator.py  (modified)                    │
│  Integrates CostRouter + AntiDriftValidator     │
│  Injects historical edge into Sonnet prompt     │
└─────────────────────────────────────────────────┘
                   ↕ record_outcome() on close
┌─────────────────────────────────────────────────┐
│  performance/tracker.py  (modified)             │
│  Calls pattern_memory.record_outcome() at EOD   │
└─────────────────────────────────────────────────┘
```

---

## Components

### `agents/pattern_memory.py` — PatternMemory

**Purpose:** Persist signal fingerprint→outcome history across sessions. Feed historical edge data to the routing layer and Sonnet prompt.

**Signal fingerprint** (7 dimensions, hashed to string key):
- `sector` — ticker's sector (from `SectorSelectorAgent`, already in scan context)
- `rsi_bucket` — binned from `TechnicalAgent` output: oversold (<30), neutral (30–70), overbought (>70)
- `macd_signal` — from `TechnicalAgent` output: bullish / bearish / neutral
- `iv_rank_bucket` — binned from `OptionsSignalsAgent` output: low (<30), mid (30–60), high (>60)
- `regime` — from `MarketRegimeAgent` cached result: normal / elevated / crisis
- `spy_trend` — from `MarketRegimeAgent` cached result: bull / bear / unknown
- `direction` — buy_call / buy_put (the action being evaluated)

**Schema** (`performance/pattern_store.db`):
```sql
CREATE TABLE pattern_outcomes (
    fingerprint     TEXT PRIMARY KEY,
    win_count       INTEGER DEFAULT 0,
    loss_count      INTEGER DEFAULT 0,
    total_pnl       REAL DEFAULT 0.0,
    weighted_wins   REAL DEFAULT 0.0,   -- decay-weighted
    weighted_total  REAL DEFAULT 0.0,   -- decay-weighted
    last_updated    TEXT
);
```

**Key methods:**
- `build_fingerprint(sector, rsi, macd, iv_rank, regime, spy_trend, direction) → str`
- `query_edge(fingerprint) → dict | None` — returns `{win_rate, avg_pnl, sample_count}` or `None` if < 5 samples
- `record_outcome(fingerprint, pnl_pct, decay_factor=0.95)` — upserts with exponential decay on old records; patterns with ≥ 15 lifetime wins never decay below 0.4× weight
- `close()` — closes DB connection

**Error handling:** All methods catch `sqlite3.Error`, log warning, return `None` / no-op. Never raises.

---

### `agents/cost_router.py` — CostRouter + AntiDriftValidator

**Purpose:** Decide per-ticker which pipeline path to run, based on quant score + historical edge. Validate Sonnet output schema.

#### CostRouter

**Routing decisions:**

| Condition | Action |
|---|---|
| Quant pre-score in neutral zone (0.43–0.57) AND edge win_rate < 0.45 (or no edge data) | `skip` — no LLM calls |
| Quant pre-score in neutral zone AND edge win_rate ≥ 0.45 with ≥ 10 samples | `haiku-only` — run sub-agents, skip Sonnet |
| Quant pre-score outside neutral zone | `full-pipeline` — existing behavior |
| IV rank > 90 (calls) or > 95 (puts) | `skip` — existing early exit, now explicit |

**Dynamic Sonnet escalation:**
Currently hardcoded: escalate if ≥ 3 agents disagree. New behavior: threshold starts at 3, adjusts toward 2 if the last 20 `haiku-only` routed decisions have win_rate < 0.40 in `pattern_store.db`, adjusts toward 4 if win_rate > 0.60. Recalculated once per scan session at bot startup (not mid-scan).

**Key methods:**
- `route(ticker, quant_score, iv_rank, direction, edge) → Literal["skip","haiku-only","full-pipeline"]`
- `should_escalate_to_sonnet(agent_scores) → bool`

#### AntiDriftValidator

**Purpose:** Validate Sonnet's JSON decision output against a strict schema before acting on it.

**Required fields:** `action` (buy_call|buy_put|hold), `confidence` (0.0–1.0), `reasoning` (non-empty string).

**Behavior:**
1. Validate output; if valid, pass through unchanged
2. If invalid: log warning, retry Sonnet once with stricter prompt appended: `"Respond ONLY with valid JSON matching the schema: {action, confidence, reasoning}"`
3. If second attempt also invalid: fall back to agent majority vote (existing logic in `orchestrator.py`)

**Key methods:**
- `validate(raw_output: str) → dict | None`
- `strict_prompt_suffix() → str`

---

### `orchestrator.py` — Modifications

1. Import `CostRouter`, `AntiDriftValidator`, `PatternMemory`
2. At start of `run()`: initialize `PatternMemory`, `CostRouter`, `AntiDriftValidator`
3. Before agent pipeline: call `pattern_memory.query_edge(fingerprint)` → store as `edge`
4. Call `cost_router.route(...)` → branch on result
5. If `full-pipeline`: inject edge into Sonnet prompt as: `"Historical edge: {win_rate:.0%} win rate on {sample_count} similar setups (avg PnL: {avg_pnl:+.1%})"` — omit line if `edge is None`
6. Wrap Sonnet output with `anti_drift_validator.validate()`; handle `None` fallback
7. Replace hardcoded `agent_disagreement >= 3` check with `cost_router.should_escalate_to_sonnet(agent_scores)`

---

### `performance/tracker.py` — Modifications

1. Import `PatternMemory`
2. In `record_trade()` (called at EOD): after existing logic, call `pattern_memory.record_outcome(fingerprint, pnl_pct)`
3. `PatternMemory` instance created once in `orchestrator.py::OrchestratorAgent.__init__()` and passed to `PerformanceTracker` via a new `set_pattern_memory(pm)` method — no global state, no circular imports

---

## Data Flow

**At scan time (per ticker):**
```
pattern_memory.query_edge(fingerprint)
       ↓ {win_rate, avg_pnl, sample_count} | None
cost_router.route(ticker, quant_score, iv_rank, direction, edge)
       ↓ "skip" → return early
       ↓ "haiku-only" → run 4 sub-agents, skip Sonnet
       ↓ "full-pipeline" → run 4 sub-agents + Sonnet
[sub-agents run]
       ↓ agent_scores dict
cost_router.should_escalate_to_sonnet(agent_scores) → bool
       ↓ Sonnet called if escalation warranted
anti_drift_validator.validate(sonnet_output)
       ↓ valid dict | retry | majority-vote fallback
trade decision emitted to execution agent
```

**At trade close (EOD learning):**
```
performance_tracker.record_trade(symbol, pnl_pct, ...)
       ↓ existing EOD logic unchanged
pattern_memory.record_outcome(fingerprint, pnl_pct)
       ↓ SQLite upsert with exponential decay (factor=0.95)
       ↓ lifetime wins ≥ 15 → floor at 0.4× weight
```

---

## Error Handling

| Component | Failure mode | Behavior |
|---|---|---|
| `PatternMemory.query_edge()` | DB error, missing DB | Returns `None`; routing falls back to current behavior |
| `PatternMemory.record_outcome()` | DB error | Logs warning, no-op; trade still recorded by tracker |
| `PatternMemory.__init__` | DB missing or corrupt | Recreates schema; no crash |
| `AntiDriftValidator.validate()` | Invalid JSON on 1st attempt | Retries once with strict prompt |
| `AntiDriftValidator.validate()` | Invalid JSON on 2nd attempt | Returns `None`; orchestrator uses majority vote |
| `CostRouter.route()` | Any exception | Returns `"full-pipeline"` (safe default, no regression) |

---

## Testing

- Unit tests for `PatternMemory`: fingerprint building, decay math, floor behavior, DB recreation on corrupt file
- Unit tests for `CostRouter`: all routing branches, escalation threshold adjustment
- Unit tests for `AntiDriftValidator`: valid pass-through, retry logic, fallback
- Integration test: full orchestrator run with mocked Anthropic client, verify edge injected into prompt when sample_count ≥ 5
- No changes to existing agent tests

---

## File Checklist

| File | Action |
|---|---|
| `agents/pattern_memory.py` | Create |
| `agents/cost_router.py` | Create |
| `orchestrator.py` | Modify |
| `performance/tracker.py` | Modify |
| `performance/pattern_store.db` | Auto-created at runtime |
