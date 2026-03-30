# Trade Throughput & Learning Data Expansion
**Date:** 2026-03-30
**Branch:** expand-scan-universe-and-throughput
**Status:** Approved

## Problem

The bot is executing zero trades per day. With only 52 total trades on record, no agent signal (technical, sentiment, LLM, options) shows statistical correlation with P&L — the dataset is too small to learn from. The primary blocker is Gate D (signal stack score) returning `signal_score: 0` for every ticker that passes Gates A/B/C, because the confirming factors it checks (MACD acceleration, BB squeeze, 52-week breakout, RSI divergence) are not triggering in the current choppy, elevated-regime market. Nothing reaches the orchestrator.

**Goal:** Reach <10 trades/day with up to 10 concurrent positions, maintaining the highest possible win rate on executed trades, while accumulating a labeled dataset rich enough for the learning system to identify which signals actually predict wins.

---

## Design

### 1. Remove Gate D as a Blocker (Keep as Logger)

**What changes:** The `score < min_score → reject` check in `agents/quant_signal.py` is removed. All Gate D factors are still computed in full. The computed score and all individual factor booleans are attached to the `QuantSignal` object and logged, but no longer gate execution.

**What stays:** Gates A, B, C remain fully intact:
- Gate A: IV/RV ratio < threshold (currently 1.40 from `risk_params.json`)
- Gate B: ADX ≥ threshold (currently 20.0), DI direction aligned, EMA200 hard filter, SPY trend filter
- Gate C: ROC directionally correct, volume ratio ≥ 0.80

The 4-agent orchestrator (technical, sentiment, LLM, options) + Sonnet conviction decision, followed by the conviction gate (calls ≥ 0.58, puts ≤ 0.42), becomes the primary quality filter.

**Why:** Gate D was a redundant pre-filter built on the same technical signals already handled by the agents. Removing it as a blocker lets the orchestrator — which has more context and is actually the decision maker — do its job.

---

### 2. Enriched Signal Logging

**What changes:** `QuantSignal` is extended to carry all individual Gate D factor values:
- `adx_rising` (bool)
- `ema_stack` (bool)
- `macd_accel` (bool)
- `rsi_div` (bool)
- `breakout_52w` (bool)
- `bb_squeeze` (bool)
- `unusual_flow` (bool)
- `pc_oi_squeeze` (bool)
- `sector_align` (bool)
- `hv_cheap` (bool)
- `signal_score` (int — Gate D total, kept for reference)

`_build_signal_log_entry` in `orchestrator.py` is updated to include all factor booleans in the JSON log entry. When 5-day outcomes are filled in (`direction_correct`), each entry will carry the full factor fingerprint of the trade. After 30+ labeled trades, correlations between individual factors and win/loss become computable.

---

### 3. Position & Sector Limits

| Parameter | Before | After |
|---|---|---|
| `MAX_OPEN_POSITIONS` (`config.py`) | 5 | 10 |
| `MAX_SECTOR_POSITIONS` (`config.py`) | 2 | 3 |

---

### 4. VIX Entry Gate Threshold

`vix_entry_gate_threshold` in `performance/risk_params.json` raised from **22.0 → 30.0**.

The gate logic (VIX > threshold AND VIX9D/VIX > 1.05) remains intact. The old threshold of 22 was blocking trades in a mildly elevated but not crisis-level market. Raising to 30 lets data accumulate across a wider VIX range, which is necessary to learn whether VIX level is predictive for these setups.

---

## Files Changed

| File | Change |
|---|---|
| `agents/quant_signal.py` | Remove Gate D min_score block; extend `QuantSignal` dataclass with factor fields |
| `orchestrator.py` | Update `_build_signal_log_entry` to include Gate D factor fields from signal |
| `config.py` | `MAX_OPEN_POSITIONS` 5→10, `MAX_SECTOR_POSITIONS` 2→3 |
| `performance/risk_params.json` | `vix_entry_gate_threshold` 22.0→30.0 |

---

## Success Criteria

- Bot executes 3–10 trades per day in normal/elevated market conditions
- Signal log entries contain all Gate D factor booleans per trade
- No regression to conviction gate, EMA200 filter, earnings hard block, or liquidity filters
- After 30+ new trades: meta-analyst can query which Gate D factors correlate with wins
