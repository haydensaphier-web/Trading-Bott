# Noise Stop Filter — Multi-Confirmation Stop Design

**Date:** 2026-04-01  
**Status:** Approved  
**Branch:** expand-scan-universe-and-throughput

---

## Problem

Trades are being stopped out too quickly. The adaptive learner tightened `stop_loss_pct` to -10% in response to historically large losses (avg loss -28.6%), but this is too tight for single-leg long options. Options routinely swing 10-20% intraday from bid-ask spread noise, IV fluctuations, and theta decay — all without the underlying reversing. The result is noise-driven stops that exit valid theses early.

---

## Goal

Distinguish **noise drops** (IV, spread, theta) from **real directional reversals** (underlying actually breaking against thesis with accelerating negative momentum). Only stop on confirmed, multi-factor reversal signals.

---

## Approach: Multi-Confirmation Stop

Replace the single P&L threshold stop with three gates that must all be true simultaneously at the same 15-min check before a momentum stop fires.

### Gate 1 — P&L Floor (widened)
```
option_pnl_pct <= -0.20
```
Widens the trigger from -10% to -20%. Noise alone can easily move an option 10-15%; 20% requires a sustained move. Gate 1 alone does not fire the stop — it arms Gates 2 and 3.

### Gate 2 — Underlying Direction Broken
```
thesis_components["underlying"] <= 10 / 40
```
The `SmartPositionMonitor` already computes an underlying direction score (0-40) per check. Score ≤10 means the underlying has moved >0.5% against thesis. This distinguishes IV-driven drops (stock still moving correctly) from real reversals (stock actually going the wrong way).

### Gate 3 — Negative Acceleration Confirmed (2 consecutive checks)
```
consecutive_below_floor >= 2  AND  acceleration <= 0
```
A new per-symbol counter `_below_floor_count` tracks how many consecutive 15-min checks have been below Gate 1. The stop fires only when the counter reaches 2. `acceleration <= 0` is a secondary guard (not a strict threshold) — with only 2 data points acceleration is itself noisy, so the consecutive count is the primary gate. The counter resets when the position recovers above Gate 1.

---

## Stop Cascade After Change

| Monitor | Cadence | Trigger | Change? |
|---|---|---|---|
| `SmartPositionMonitor` | 15 min | All 3 gates: P&L ≤ -20%, underlying ≤ 10/40, 2 consecutive checks + accel < -0.005 | **Modified** |
| `accelerated_stop_monitor` | 2 min | P&L ≤ -8% confirmed twice | Unchanged |
| `hard_stop_monitor` | 60 sec | P&L ≤ -35% | Unchanged |

The accel stop now serves as the medium-speed freefall catcher for the -8% to -20% range. The 15-min stop catches sustained, confirmed directional breaks beyond -20%.

---

## Implementation Scope

### `agents/position_monitor.py`
- Add class-level `_below_floor_count: dict[str, int] = defaultdict(int)`
- In `evaluate_position`: replace the `stop_loss` branch (decision check 4) with three-gate logic
- Pass `acceleration` (already returned by `_compute_momentum`) into the decision block
- Log gate state in reasoning string: `gate1=1/2` or `gate1=2/2 confirmed`
- Clear `_below_floor_count[symbol]` in `evaluate_all` cleanup for closed positions

### `performance/risk_params.json`
- Change `stop_loss_pct`: `-0.10` → `-0.20`
- Add `noise_stop_floor_pct: -0.20` (Gate 1, tunable)
- Add `noise_stop_confirm_checks: 2` (Gate 3 confirmation count, tunable)

### No changes to:
- `agents/risk_manager.py` (not used in the live monitor path)
- `hard_stop_monitor` in `main.py`
- `accelerated_stop_monitor` in `main.py`
- Trailing stop, breakeven stop, thesis-gated stop widening logic

---

## Edge Cases

**Counter cleanup:** `_below_floor_count` cleared in `evaluate_all` for closed symbols — same pattern as `_peak_pnl`.

**Bot restart:** Counter resets to 0. A position at check 1/2 pre-restart starts fresh. Hard stop and accel stop still protect during the gap.

**Legacy positions (no entry context):** Thesis score defaults to 50, underlying component defaults to 15/40. Gate 2 threshold is ≤10, so it won't fire without real underlying data. These positions use the widened -20% floor with Gate 3 only.

**DTE tightening:** `stop_threshold` already incorporates DTE tightening via `_dte_adjusted_stop`. Gate 1 uses `stop_threshold`, so short-DTE positions automatically get tighter treatment.

**Position recovers between checks:** Counter resets to 0. Fresh 2-check confirmation required on next dip.

---

## Log Signatures

Noise stop suppressed (check 1 of 2):
```
[SmartMonitor] AAPL...: HOLD | P&L=-0.18 | gate1=1/2 | underlying=22/40 | ...
```

Real stop fires (check 2 of 2, all gates met):
```
[SmartMonitor] AAPL...: STOP | stop_loss | P&L=-0.22 | underlying=8/40 | accel=-0.008 | gate1=2/2 confirmed
```
