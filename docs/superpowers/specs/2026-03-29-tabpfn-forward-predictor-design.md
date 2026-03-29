# TabPFN Forward Price Predictor — Design Spec
**Date:** 2026-03-29
**Branch:** expand-scan-universe-and-throughput
**Status:** Approved for implementation

---

## Overview

Integrate [TabPFN](https://github.com/PriorLabs/TabPFN) as a shadow-mode forward price predictor into the trading bot's scan pipeline. For each ticker that clears the conviction gate, `TabPFNPredictorAgent` uses rolling historical OHLCV data to predict the underlying stock's directional movement and return magnitude over 1-day and 5-day horizons. Predictions are logged and displayed on the dashboard but have zero influence on trade decisions until explicitly promoted.

---

## Goals

1. Predict stock price movement direction and magnitude for scan candidates
2. Run in shadow mode — no impact on existing conviction gates, scoring, or agent weights
3. Surface predictions on dashboard alongside actual outcomes for accuracy tracking
4. Validate nightly via walk-forward backtest

## Non-Goals

- Replacing or modifying any existing agent signal
- Changing bull_bear_score, SL/TP, position sizing, or any risk parameter
- Predicting option premium directly (predicts underlying stock movement only)

---

## Architecture

```
scan candidate
    └─ conviction gate passes
        └─ orchestrator.py (existing, unchanged)
            ├─ TechnicalAgent      ─┐
            ├─ SentimentAgent       │  (unchanged)
            ├─ LLMAnalysisAgent     │
            ├─ OptionsSignalsAgent ─┘
            └─ TabPFNPredictorAgent  ← NEW (non-blocking, shadow only)
                  │
                  ├─ fetches last 120 trading days of OHLCV bars (Alpaca, reuses cached data)
                  ├─ computes technical features for each historical day
                  ├─ builds training matrix (120 rows × 14 features)
                  ├─ fits TabPFNClassifier (direction) + TabPFNRegressor (magnitude)
                  │   for both 1-day and 5-day horizons (4 model calls, batched)
                  └─ returns prediction dict attached to trade record
```

`TabPFNPredictorAgent` runs as a 5th concurrent asyncio task in `orchestrator.py`. If it raises any exception or has fewer than 20 training rows, it returns `{"tabpfn_skipped": true, "tabpfn_skip_reason": "<reason>"}` and the orchestrator proceeds unchanged.

---

## New Files

| File | Purpose |
|---|---|
| `agents/tabpfn_predictor.py` | `TabPFNPredictorAgent` — live scan-time predictor |
| `performance/tabpfn_backtest.py` | Nightly walk-forward validation |
| `performance/tabpfn_stats.json` | Nightly accuracy results (auto-created) |

## Modified Files

| File | Change |
|---|---|
| `orchestrator.py` | Add `TabPFNPredictorAgent` as 5th concurrent task; attach output to trade record |
| `dashboard/app.py` | Add TabPFN shadow score card to trade detail view + rolling accuracy widget |
| `requirements.txt` | Add `tabpfn` |

---

## Feature Matrix

Each training row = one calendar day of computed technicals for the ticker being scanned.
Last 120 trading days (~6 months) = ~120 training rows per ticker.

| # | Feature | Description |
|---|---|---|
| 1 | `rsi` | 14-period RSI |
| 2 | `macd` | MACD line value |
| 3 | `macd_signal` | MACD signal line |
| 4 | `macd_hist` | MACD histogram (momentum direction) |
| 5 | `ema20_dist` | % distance from EMA20 |
| 6 | `ema50_dist` | % distance from EMA50 |
| 7 | `ema200_dist` | % distance from EMA200 |
| 8 | `above_vwap` | 0/1 — price above VWAP |
| 9 | `atr_pct` | ATR as % of price |
| 10 | `volume_ratio` | Today vs 20-day avg volume |
| 11 | `bb_position` | Price position within Bollinger Bands (0–1) |
| 12 | `rv_20` | 20-day realized volatility |
| 13 | `day_of_week` | 0–4 (Mon gap-up / Fri decay) |
| 14 | `hour_of_day` | Scan time (captures intraday timing effects) |

### Labels

- **Classification label:** 1 = forward return ≥ +0.5%, 0 = flat or down
- **Regression label:** Actual forward return % (continuous)

### Prediction Horizons

- **1-day:** Next trading day close vs entry close
- **5-day:** 5 trading days forward close vs entry close

Total: 4 model fits per ticker (2 horizons × 2 task types), all batched within one `.fit()` + `.predict()` call per model.

### Missing Features

Any feature absent for a given row (e.g., VWAP not available pre-market) is filled with the column median. TabPFN handles mixed/missing data natively.

---

## Output Schema

Attached to every trade record in `trades.json`:

```json
{
  "tabpfn_1d_dir_prob":   0.68,
  "tabpfn_1d_return_est": 1.4,
  "tabpfn_5d_dir_prob":   0.61,
  "tabpfn_5d_return_est": 3.2,
  "tabpfn_n_train":       98,
  "tabpfn_skipped":       false,
  "tabpfn_skip_reason":   null
}
```

Also written to `alerts_log.json` alongside existing alert fields.

---

## Nightly Walk-Forward Backtest (`performance/tabpfn_backtest.py`)

Runs after EOD learning (called from existing nightly EOD hook).

**Method:** Expanding window over last 60 trading days of bar data per ticker in closed trades. For each day `t`:
- Train on rows 0..t-1
- Predict on row t
- Record predicted vs actual direction and return

**Metrics saved to `performance/tabpfn_stats.json`:**
- `dir_accuracy_1d` — rolling 20-trade directional hit rate (1-day)
- `dir_accuracy_5d` — rolling 20-trade directional hit rate (5-day)
- `mae_1d` — mean absolute error of return estimate (1-day)
- `mae_5d` — mean absolute error of return estimate (5-day)
- `n_evaluated` — number of walk-forward evaluations completed
- `last_run` — timestamp

**Minimum data guard:** Skipped entirely if fewer than 20 closed trades exist.

---

## Dashboard Integration

### Trade Detail Card (existing trade view)
New "TabPFN Shadow" section per trade:
- 1d direction probability + return estimate
- 5d direction probability + return estimate
- Actual 1d/5d outcome (filled in once trade closes + N days pass)
- Training sample size

### Rolling Accuracy Widget (new summary panel)
- 20-trade rolling directional accuracy for 1d and 5d
- MAE trend chart
- "n_train avg" — average training rows across recent predictions

---

## Cold Start & Error Handling

| Condition | Behavior |
|---|---|
| < 20 historical bar rows | `tabpfn_skipped: true`, reason logged |
| TabPFN import fails (not installed) | Agent disabled silently, warning logged once at startup |
| Alpaca bar fetch fails | `tabpfn_skipped: true`, existing scan unaffected |
| Any other exception | Caught, `tabpfn_skipped: true`, error logged, scan continues |

---

## Constraints

- **Read-only:** TabPFN output never modifies `bull_bear_score`, agent weights, SL/TP, or position sizing
- **Non-blocking:** Runs concurrently; timeout of 10s — if exceeded, skipped
- **No new API calls:** Reuses OHLCV bars already fetched by `TechnicalAgent` where possible; fetches independently only when bars aren't in scope
- **Dependency:** `tabpfn` added to `requirements.txt`; GPU optional (CPU sufficient for 120-row datasets)

---

## Promotion Path (future, out of scope for this implementation)

Once shadow accuracy exceeds ~60% directional hit rate over 50+ evaluations, `tabpfn_1d_dir_prob` can be introduced as a weighted signal in `ScoringAgent` by adding it to the agent weight dict. No architectural changes required — the output field is already present in every trade record.
