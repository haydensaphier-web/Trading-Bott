# Recommend Mode — `--recommend` Flag Design

**Date:** 2026-04-01  
**Status:** Approved  
**Branch:** expand-scan-universe-and-throughput

---

## Problem

The bot's full analysis pipeline (4 agents + Sonnet orchestrator + conviction gates + research graph) produces the best possible signal for a trade, but there is no way to query it on-demand for a personal account recommendation. The only output today is the automated scan recap alert.

---

## Goal

Add a `--recommend` flag to `main.py` that runs the full scan pipeline, applies all existing gates, and prints the top 3 ranked candidates to the terminal as a clean human-readable recommendation. No orders are placed.

---

## CLI Interface

```bash
venv/bin/python main.py --recommend              # top 3, min 14 DTE (default)
venv/bin/python main.py --recommend --min-dte 21 # top 3, min 21 DTE
```

- `--recommend` — boolean flag; triggers recommend mode
- `--min-dte` — integer, default 14; post-selection DTE floor applied after contract scoring
- `--dry-run` is implied automatically; no orders placed even if omitted

---

## Architecture

### What changes

**`main.py`** — two targeted additions only:

1. Two new args in `parse_args()`: `--recommend` and `--min-dte`
2. `run_scan()` gets two new parameters: `recommend_mode: bool = False`, `min_dte: int = 14`
3. At the end of `run_scan()`, after winners are selected, a new branch:
   - Filters winners by `r.dte >= min_dte`
   - Sorts by conviction strength (`abs(bull_bear_score - 0.50)` descending)
   - Takes top 3
   - Calls `_print_recommendations(top3)` and returns (skips scan recap alert)
4. New `_print_recommendations(candidates)` function in `main.py` — pure formatting, no LLM calls
5. In `main()`, if `args.recommend`: call `run_scan(dry_run=True, recommend_mode=True, min_dte=args.min_dte)` and return

### What does NOT change

- The entire scan pipeline: sector selection, orchestrator, conviction gates, research graph, execution scoring — all run exactly as in live mode
- `run_scan()` default behavior (no `recommend_mode`) is identical to today
- The scheduler, SL/TP monitors, hard stop monitor — all untouched
- Paper account is never touched (dry_run=True enforced)

---

## Filter & Ranking Logic

```python
if recommend_mode:
    dte_filtered = [
        (d, r) for d, r in winners
        if r.dte is not None and r.dte >= min_dte
    ]
    dte_filtered.sort(
        key=lambda pair: abs(pair[0].bull_bear_score - 0.50),
        reverse=True,
    )
    top3 = dte_filtered[:3]
    _print_recommendations(top3, min_dte)
    return
```

Conviction is `abs(bull_bear_score - 0.50) * 2` displayed as a 0–1 scale (1 = maximum).

---

## Terminal Output Format

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 BOT RECOMMENDATION — Top 3 (min 14 DTE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

#1  NVDA  BUY CALL  |  Conviction: 0.73  |  Score: 84.2
    NVDA260417C00150000  |  Strike $150  |  Expiry 2026-04-17  (16 DTE)
    Premium: $2.45/share ($245/contract)  |  Delta: 0.36
    Reasoning: Strong bullish momentum across technical + sentiment...

#2  AAPL  BUY CALL  |  Conviction: 0.68  |  Score: 77.1
    AAPL260417C00210000  |  Strike $210  |  Expiry 2026-04-17  (16 DTE)
    Premium: $1.80/share ($180/contract)  |  Delta: 0.34
    Reasoning: ...

#3  ...

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## Edge Cases

### No survivors after conviction + research gates
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 BOT RECOMMENDATION — Top 3 (min 14 DTE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

No candidates passed the conviction gate. Market conditions
may not support a trade right now.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### Survivors exist but none meet min DTE
```
3 candidates passed gates but none had contracts with ≥ 14 DTE.
Run with --min-dte 7 to see shorter-dated options.
```

### Crisis regime
Regime filter already blocks all trading. Recommend mode prints:
```
CRISIS REGIME active — no recommendations. SPY vol elevated, all signals suppressed.
```
and exits early (before running any ticker analysis).

---

## Implementation Scope

| File | Change |
|---|---|
| `main.py` | Add `--recommend`, `--min-dte` args; add `recommend_mode`, `min_dte` params to `run_scan()`; add recommend branch at end of `run_scan()`; add `_print_recommendations()` function; wire in `main()` |

No other files change.
