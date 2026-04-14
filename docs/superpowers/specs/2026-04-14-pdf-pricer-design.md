# Option Price Probability Density Function — Design Spec

**Date:** 2026-04-14  
**Status:** Approved  
**Context:** Added after softening QuantSignal hard gates (ADX, IV/RV, EMA200 → score penalties). The bot now generates more trades; this feature adds expected-value awareness so the scoring system can learn which setups are genuinely mispriced rather than just directionally plausible.

---

## Goals

1. **Entry filter (Phase 1)** — compute expected value of a position before entry; EV contributes to Gate D score
2. **Strike/expiry optimizer (Phase 2)** — use the PDF to pick a better-priced contract than the closest-to-0.35-delta heuristic
3. **Learning signal (both phases)** — record predicted POP and EV at entry, compare to actual outcome at close, build a calibration curve segmented by soft gate penalty flags

---

## Architecture & Data Flow

```
orchestrator.analyze_ticker()
    │
    ├─ [QuantSignal gates pass]
    │
    ├─ ExecutionAgent.select_contract() → chosen_contract (strike, premium, DTE)
    │
    ├─ PDFPricerAgent.price(chain, current_price, direction,
    │                        dte, strike, premium_paid)
    │       │
    │       └─ returns PDFResult(ev_ratio, pop, skew_ratio,
    │                             pdf_edge_score, valid, model)
    │
    ├─ PDFResult.pdf_edge_score passed into QuantSignal.run()
    │       └─ added to Gate D score before min_signal_score check
    │
    └─ PDFResult stored on TradeDecision
            └─ ExecutionAgent Phase 2: EV-weighted re-selection (feature-flagged)

Tracker.record_close()
    └─ stores predicted_pop, predicted_ev_ratio, penalty flags at entry
    └─ updates performance/pdf_calibration.json on every close
```

The options chain is already fetched once per ticker in `orchestrator.analyze_ticker()`. `PDFPricerAgent` receives the same chain object — **no extra API call**.

---

## PDFPricerAgent

**File:** `agents/pdf_pricer.py`  
**Interface:** Stateless. One public method:
```python
price(chain, current_price, direction, dte, strike, premium_paid) -> PDFResult
```
`strike` and `premium_paid` are from the contract selected by `ExecutionAgent.select_contract()`. `premium_paid` is the bid/ask midpoint × 100 (dollars per contract, not per share).

### PDFResult dataclass

```python
@dataclass
class PDFResult:
    valid: bool               # False = fallback or error; downstream ignores score
    model: str                # "hybrid" | "lognormal" | "fallback"
    pop: Optional[float]      # P(in-profit at expiry): P(S>K) calls, P(S<K) puts
    ev_ratio: Optional[float] # E[payoff] / premium_paid. >1.0 = positive expectancy
    skew_ratio: Optional[float]  # left-tail/right-tail mass vs log-normal baseline
    pdf_edge_score: int = 0   # 0–4 pts for Gate D
    model_warn: bool = False  # True if ev_ratio clamped or smile fit degraded
```

### Hybrid model — three steps

**Step 1: Log-normal spine**
```
σ = atm_iv × √(DTE / 252)
μ = ln(S) + (−0.5σ²) × (DTE/252)   # risk-neutral drift, r≈0
```
Evaluate over a discrete grid of 200 price points spanning ±4σ around current price.

**Step 2: Smile adjustment**
Fit a quadratic to per-strike IVs across the chain: `IV(K) = a·K² + b·K + c`. Compute smile delta at each grid point: `smile_delta(K) = IV(K) − ATM_IV`. Rescale log-normal density at each grid point proportionally to `exp(smile_delta(K) × √(DTE/252))`. Re-normalise to sum to 1.

**Step 3: Output metrics**
Integrate the adjusted PDF over the discrete grid:
- `pop` — probability mass in the profit zone at expiry
- `ev_ratio` — `E[max(S−K, 0)] / premium` for calls; `E[max(K−S, 0)] / premium` for puts
- `skew_ratio` — `P(S < S₀ − 1σ) / P(S > S₀ + 1σ)` vs log-normal baseline. >1 = put-skew market

**Gate D scoring**
```
+1 pt  if pop > 0.40
+2 pts if ev_ratio > 1.10
+1 pt  if ev_ratio > 1.30   (stacks with above)
= max 4 pts
```

### Fallback rules (in order)

| Condition | Behaviour |
|-----------|-----------|
| ATM IV missing | `valid=False`, log debug |
| Fewer than 10 IV-valid strikes | Pure log-normal, `model="lognormal"` |
| IV smile fit fails (all strikes same IV) | Log-normal spine only, `model_warn=True` |
| ev_ratio < 0 | Clamp to 0, `model_warn=True` |
| Any unhandled exception | `valid=False`, log warning with ticker + reason |

`valid=False` → `pdf_edge_score=0`, Gate D unaffected, trade not penalised.

---

## Gate D Integration

`PDFResult.pdf_edge_score` is passed into `QuantSignalAgent.run()` as a new keyword parameter alongside existing context params (`regime_obj`, `breadth_weak`, etc.). Applied after all existing score factors, before `min_signal_score` check.

**New fields on `QuantSignal` dataclass:**
```python
pop: Optional[float] = None
ev_ratio: Optional[float] = None
skew_ratio: Optional[float] = None
pdf_edge_score: int = 0
pdf_valid: bool = False
```

---

## Trade Record & Calibration Tracking

### trades.json — new `pdf` field at entry

```json
"pdf": {
  "pop": 0.44,
  "ev_ratio": 1.18,
  "skew_ratio": 0.82,
  "pdf_edge_score": 3,
  "model": "hybrid",
  "valid": true
}
```

### signal_log.json — new fields in `_build_signal_log_entry()`

```json
"predicted_pop": 0.44,
"predicted_ev_ratio": 1.18,
"pdf_valid": true
```

Combined with existing `adx_penalty`, `iv_rv_penalty`, `ema200_penalty` fields, this enables segmented calibration queries: *"win rate for trades with predicted_pop 0.40–0.50 where adx_penalty=True?"*

### pdf_calibration.json — new file, updated on every close

Structure: bucketed by `predicted_pop` (0.30–0.40, 0.40–0.50, 0.50–0.60, 0.60+) × penalty flag combinations.

```json
{
  "buckets": {
    "pop_0.40-0.50|adx_penalty=false|iv_rv_penalty=false": {
      "trades": 14,
      "wins": 7,
      "win_rate": 0.50,
      "avg_pnl": 0.08,
      "avg_ev_ratio": 1.21
    }
  },
  "last_updated": "2026-04-14"
}
```

Buckets with fewer than 10 samples report `"insufficient_data": true`. Dashboard surfaces calibration table once any bucket reaches threshold.

---

## Phase 2: Strike Re-selection in ExecutionAgent

**Feature flag:** `risk_params.json → feature_flags.pdf_strike_reselection` (default `false`)  
**Activation condition:** flip to `true` once 30+ closed trades have `pdf_valid=true` and calibration shows EV estimates are predictive.

**Algorithm**
For each candidate contract in the delta tolerance window (0.20–0.50 delta):
```
contract_score = 0.6 × ev_ratio + 0.4 × contract_quality_score
```
The existing `score_result()` quality score (delta fit, spread, DTE, premium) is preserved at 40% weight to prevent chasing EV at the cost of liquidity.

**Guard rails**
- Only activates when `PDFResult.valid=True` and ≥3 candidate contracts exist in delta window
- Maximum strike deviation from 0.35-delta target: 2 strikes
- If re-selected contract costs >15% more than original, keep original
- Falls back to current delta-targeting logic if PDF unavailable

---

## Testing

### `tests/test_pdf_pricer.py` — unit tests (pure math)
- Log-normal PDF integrates to 1.0 over grid
- Smile adjustment preserves total probability mass
- Known BSM call price reproduced within 2% from EV integral
- `ev_ratio ≈ 1.0` for ATM option under pure log-normal (no-arb baseline)
- `valid=False` returned correctly for each fallback path

### `tests/test_pdf_integration.py` — integration with QuantSignal
- `pdf_edge_score` correctly added to Gate D total
- `PDFResult(valid=False)` adds 0 pts, does not block trade
- Signal log entries include `predicted_pop` and `predicted_ev_ratio`

### `tests/test_calibration.py` — calibration store
- Buckets created correctly on first close
- Win rate computed correctly after 10+ samples
- Bucket with <10 samples reports `insufficient_data`

---

## Implementation Phases

| Phase | Scope | Gate |
|-------|-------|------|
| 1a | `PDFPricerAgent` + `PDFResult` dataclass, unit tests | — |
| 1b | Gate D integration in QuantSignal, signal_log fields | — |
| 1c | Trade record `pdf` field, `pdf_calibration.json` updates in tracker | — |
| 2 | Strike re-selection in ExecutionAgent | `pdf_strike_reselection=true` flag |

---

## Files Changed

| File | Change |
|------|--------|
| `agents/pdf_pricer.py` | **New** — PDFPricerAgent + PDFResult |
| `agents/quant_signal.py` | Add `pop`, `ev_ratio`, `skew_ratio`, `pdf_edge_score`, `pdf_valid` to QuantSignal; accept `pdf_edge_score` param in `run()` |
| `orchestrator.py` | Call `PDFPricerAgent.price()` in `analyze_ticker()`; pass result to QuantSignal and TradeDecision; add fields to `_build_signal_log_entry()` |
| `agents/execution.py` | Phase 2: EV-weighted contract selection (feature-flagged) |
| `performance/tracker.py` | Record `pdf` dict on entry; update `pdf_calibration.json` on close |
| `tests/test_pdf_pricer.py` | **New** |
| `tests/test_pdf_integration.py` | **New** |
| `tests/test_calibration.py` | **New** |
