"""
Smart Position Monitor
======================
Thesis-based position evaluation for single-leg long options.

Each 15-min check evaluates THREE separate dimensions:
  1. UNDERLYING THESIS  — is the stock still moving in the entry direction?
  2. OPTION EFFICIENCY  — is the option tracking the underlying as expected?
  3. TIME / THETA       — how much decay has occurred vs. the theta budget?

These produce a THESIS SCORE (0-100). The score governs stop widening/tightening:
  >= 65  Thesis intact   -> use widened stops (hold through theta/IV noise)
  40-64  Thesis unclear  -> use standard stops
  < 40   Thesis broken   -> tighten stops / exit proactively

Hard exits always override score:
  - Option P&L <= hard_stop_pct (default -35%)
  - DTE <= 1 (theta eating everything, no time to recover)
  - Underlying hard reversal (> 1.5% adverse move AND direction score==0 AND checks>=4)
"""

import json
import os as _os
from collections import defaultdict
from datetime import date, datetime
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from utils.logger import get_logger
from utils.options import parse_occ_ticker

logger = get_logger(__name__)

ET = ZoneInfo("America/New_York")

# ── Risk params file ──────────────────────────────────────────────────────────
_RISK_PARAMS_FILE = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), "..", "performance", "risk_params.json"
)


def _load_risk_params() -> dict:
    """Load learned risk parameters, fall back to defaults."""
    try:
        if _os.path.exists(_RISK_PARAMS_FILE):
            with open(_RISK_PARAMS_FILE) as f:
                params = json.load(f)
                logger.info(
                    f"[SmartMonitor] Loaded adaptive params: "
                    f"hard_stop={params.get('hard_stop_pct', -0.35):.0%} "
                    f"SL={params.get('stop_loss_pct', -0.40):.0%} "
                    f"TP={params.get('take_profit_pct', 0.75):.0%} "
                    f"BE={params.get('breakeven_threshold', 0.05):.0%} "
                    f"(updated: {params.get('last_updated', 'never')})"
                )
                return params
    except Exception as e:
        logger.warning(f"[SmartMonitor] Failed to load risk_params.json: {e}")
    return {}


_adaptive = _load_risk_params()

# ── Base thresholds ────────────────────────────────────────────────────────────
HARD_STOP_PCT        = _adaptive.get("hard_stop_pct", -0.35)
BASE_STOP_LOSS_PCT   = _adaptive.get("stop_loss_pct", -0.40)
BASE_TAKE_PROFIT_PCT = _adaptive.get("take_profit_pct", 0.75)
BREAKEVEN_THRESHOLD  = _adaptive.get("breakeven_threshold", 0.05)
BREAKEVEN_MIN_CHECKS = _adaptive.get("breakeven_min_checks", 3)

_dte_raw = _adaptive.get("dte_stop_tighten", {1: -0.20, 2: -0.25, 3: -0.30, 5: -0.35})
DTE_STOP_TIGHTEN = {int(k): v for k, v in _dte_raw.items()}

_eod_raw = _adaptive.get("eod_tp_scale", {15: 0.30, 14: 0.45})
EOD_TP_SCALE = {int(k): v for k, v in _eod_raw.items()}

TRAIL_TRIGGER_RATIO = _adaptive.get("trail_trigger_ratio", 0.52)

NOISE_STOP_UNDERLYING_THRESHOLD = 10   # Gate 2: underlying direction score (out of 40) ≤ this = broken
NOISE_STOP_CONFIRM_CHECKS = int(_adaptive.get("noise_stop_confirm_checks", 2))  # Gate 3: consecutive checks required

# ── Momentum parameters (mirrored from risk_manager) ─────────────────────────
STRONG_MOMENTUM_VELOCITY  =  0.03
FADING_MOMENTUM_VELOCITY  = -0.01
REVERSAL_VELOCITY         = -0.03
MOMENTUM_TARGET_EXTENSION = 1.5
TRAIL_PROTECT_RATIO       = 0.50
MIN_SNAPSHOTS_FOR_MOMENTUM = 2
MIN_HOLD_CHECKS = 6

# ── Underlying momentum thresholds (price velocity, not P&L) ─────────────────
# These are fractional price moves per check (each check ~15 min)
UNDERLYING_STRONG_VELOCITY = 0.003   # +0.3%/check = strong underlying move
UNDERLYING_FADING_VELOCITY = -0.001  # mild pullback
UNDERLYING_REVERSAL_VELOCITY = -0.003  # -0.3%/check = sharp reversal in underlying

# Hard reversal: underlying moved > this % against thesis direction
HARD_REVERSAL_THRESHOLD = 0.015  # 1.5% adverse move


class PositionSignal(BaseModel):
    symbol: str
    action: Literal["hold", "stop", "target", "trail"]
    pnl_pct: float
    stop_threshold: float
    target_threshold: float
    dte: Optional[int] = None
    momentum: Optional[str] = None        # option P&L momentum label
    velocity: Optional[float] = None      # option P&L velocity
    peak_pnl: Optional[float] = None
    thesis_score: Optional[int] = None    # 0-100
    thesis_components: Optional[dict] = None  # breakdown of score components
    underlying_pnl_pct: Optional[float] = None   # how much underlying moved since entry
    expected_option_pnl: Optional[float] = None  # delta-predicted option P&L
    theta_erosion_pct: Optional[float] = None    # cumulative theta cost since entry
    exit_reason: Optional[str] = None
    reasoning: str


class SmartPositionMonitor:
    """
    Thesis-based position monitor that separates "is the trade thesis intact?"
    from "is the option P&L acceptable?".

    Class-level dicts persist across 15-minute check cycles within the process.
    """

    # Per-position state — persists across 15-min checks
    _price_history: dict[str, list[dict]] = defaultdict(list)
    _underlying_history: dict[str, list[dict]] = defaultdict(list)
    _peak_pnl: dict[str, float] = {}
    _peak_underlying: dict[str, float] = {}
    _below_floor_count: dict[str, int] = defaultdict(int)  # Gate 3: consecutive checks below floor

    # ── Public API ─────────────────────────────────────────────────────────────

    def evaluate_position(self, position, entry_context: dict | None) -> PositionSignal:
        """
        Evaluate a single position using thesis-aware TP/SL.

        position      — Alpaca position object (.symbol, .unrealized_plpc,
                        .current_price, .avg_entry_price)
        entry_context — dict from EntryContextStore with keys:
                          underlying_entry_price, entry_delta, entry_theta,
                          entry_option_price, direction, entry_time
                        May be None for legacy positions (falls back to base logic).
        """
        symbol = position.symbol
        pnl_pct = float(position.unrealized_plpc)
        current_price = float(position.current_price)
        entry_price = float(position.avg_entry_price)
        now = datetime.now(ET)

        # ── Record option price snapshot ──────────────────────────────────
        self._price_history[symbol].append({
            "time": now.isoformat(),
            "price": current_price,
            "pnl_pct": pnl_pct,
        })
        snapshots = self._price_history[symbol]
        checks = len(snapshots)

        # Track peak P&L
        prev_peak = self._peak_pnl.get(symbol, pnl_pct)
        self._peak_pnl[symbol] = max(prev_peak, pnl_pct)
        peak = self._peak_pnl[symbol]

        # ── Base thresholds ───────────────────────────────────────────────
        dte = self._parse_dte(symbol)
        base_stop = self._dte_adjusted_stop(dte)
        base_target = self._eod_adjusted_target()

        # ── Option P&L momentum ───────────────────────────────────────────
        velocity, acceleration, momentum_label = self._compute_momentum(snapshots)

        # ── Thesis score computation ───────────────────────────────────────
        ticker = parse_occ_ticker(symbol)
        direction = None
        underlying_pnl_pct = None
        expected_option_pnl = None
        theta_erosion_pct = None
        thesis_score: int
        thesis_components: dict

        if entry_context is None:
            # Legacy position — use neutral thesis, skip underlying/efficiency
            thesis_score = 50
            thesis_components = {
                "underlying": None,
                "efficiency": None,
                "time": self._score_time(dte),
                "momentum": self._score_underlying_momentum(symbol, None),
                "note": "legacy_position_no_context",
            }
        else:
            direction = entry_context.get("direction", "call").lower()  # "call" or "put"
            underlying_entry_price = float(entry_context.get("underlying_entry_price", 0) or 0)
            entry_delta = float(entry_context.get("entry_delta", 0.35) or 0.35)
            entry_theta = float(entry_context.get("entry_theta", -0.01) or -0.01)
            entry_option_price = float(entry_context.get("entry_option_price", entry_price) or entry_price)
            entry_time_raw = entry_context.get("entry_time")

            # ── Fetch current underlying price ────────────────────────────
            current_underlying = self._get_underlying_price(ticker)

            # Record underlying snapshot (even if None, skip)
            if current_underlying is not None:
                self._underlying_history[symbol].append({
                    "time": now.isoformat(),
                    "price": current_underlying,
                })
                # Track peak underlying in favorable direction
                if underlying_entry_price > 0:
                    if direction == "call":
                        favorable = current_underlying
                    else:
                        # For puts, lower underlying is better
                        favorable = 2 * underlying_entry_price - current_underlying
                    prev_peak_u = self._peak_underlying.get(symbol, favorable)
                    self._peak_underlying[symbol] = max(prev_peak_u, favorable)

            # ── Component 1: Underlying Direction Score (0-40) ────────────
            underlying_score, underlying_pnl_pct = self._score_underlying_direction(
                direction, underlying_entry_price, current_underlying
            )

            # ── Component 2: Option Efficiency Score (0-25) ───────────────
            efficiency_score, expected_option_pnl = self._score_option_efficiency(
                direction,
                underlying_pnl_pct,
                underlying_entry_price,
                entry_delta,
                entry_option_price,
                pnl_pct,
            )

            # ── Component 3: Time / DTE Score (0-20) ──────────────────────
            time_score = self._score_time(dte)

            # Compute theta erosion for reporting
            if entry_time_raw:
                try:
                    if isinstance(entry_time_raw, str):
                        entry_dt = datetime.fromisoformat(entry_time_raw)
                        if entry_dt.tzinfo is None:
                            entry_dt = entry_dt.replace(tzinfo=ET)
                    else:
                        entry_dt = entry_time_raw
                    days_held = (now - entry_dt).total_seconds() / 86400
                    # theta is per share per day (negative); entry_option_price in $/share
                    abs_theta = abs(entry_theta) if entry_theta else 0.01
                    if entry_option_price > 0:
                        theta_erosion_pct = abs_theta * days_held / entry_option_price
                    else:
                        theta_erosion_pct = None
                except Exception:
                    theta_erosion_pct = None
            else:
                theta_erosion_pct = None

            # ── Component 4: Underlying Momentum Score (0-15) ─────────────
            underlying_momentum_score = self._score_underlying_momentum(symbol, direction)

            thesis_score = underlying_score + efficiency_score + time_score + underlying_momentum_score
            thesis_score = max(0, min(100, thesis_score))
            thesis_components = {
                "underlying": underlying_score,
                "efficiency": efficiency_score,
                "time": time_score,
                "momentum": underlying_momentum_score,
            }

        # ── Compute effective stop threshold based on thesis ───────────────
        effective_stop = self._thesis_gated_stop(base_stop, thesis_score, checks)

        # ── Momentum-adjusted thresholds ──────────────────────────────────
        stop_threshold, target_threshold, trail_stop = self._momentum_thresholds(
            effective_stop, base_target, peak, pnl_pct, velocity, momentum_label, dte, checks,
            thesis_score,
        )

        # ── Gate 1 counter: track consecutive checks below stop floor ─────
        if pnl_pct <= stop_threshold:
            self._below_floor_count[symbol] = self._below_floor_count.get(symbol, 0) + 1
        else:
            self._below_floor_count[symbol] = 0
        floor_count = self._below_floor_count[symbol]

        # ── Decision logic (priority order) ───────────────────────────────

        exit_reason: Optional[str] = None

        # 1. Hard stop: circuit-breaker on raw option P&L
        if pnl_pct <= HARD_STOP_PCT:
            exit_reason = "hard_stop_pct"
            action = "stop"
            dte_note = f" ({dte} DTE)" if dte is not None and dte <= 5 else ""
            reasoning = (
                f"Hard stop — option P&L {pnl_pct:.1%} <= {HARD_STOP_PCT:.1%} limit{dte_note}. "
                f"thesis={thesis_score}"
            )

        # 2. DTE expiry — no time to recover
        elif dte is not None and dte <= 1:
            exit_reason = "dte_expired"
            action = "stop"
            reasoning = (
                f"DTE={dte} — theta consuming position, no time to recover. "
                f"P&L={pnl_pct:+.1%}"
            )

        # 3. Underlying hard reversal (only after sufficient checks and clear adverse move)
        elif (
            entry_context is not None
            and underlying_pnl_pct is not None
            and underlying_pnl_pct < -HARD_REVERSAL_THRESHOLD
            and thesis_components.get("underlying", 40) == 0
            and checks >= 4
        ):
            exit_reason = "underlying_hard_reversal"
            action = "stop"
            reasoning = (
                f"Underlying hard reversal — {direction} but underlying moved "
                f"{underlying_pnl_pct:+.2%} against thesis. thesis={thesis_score}. Exiting."
            )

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

        # 5. Sharp reversal — was profitable, reversing fast
        # Skip this check when thesis is intact (score >= 65) to avoid exiting on theta/IV noise
        elif (
            momentum_label == "reversing"
            and peak > BREAKEVEN_THRESHOLD
            and pnl_pct < peak * 0.5
            and checks >= MIN_HOLD_CHECKS
            and thesis_score < 65
        ):
            exit_reason = "momentum_reversal"
            action = "stop"
            reasoning = (
                f"Momentum reversal — was {peak:+.1%}, now {pnl_pct:+.1%} "
                f"(v={velocity:+.2%}/chk). thesis={thesis_score}. Closing before gains evaporate."
            )

        # 6. Trailing stop — momentum fading, protect gains
        # Also suppressed when thesis is intact
        elif (
            trail_stop is not None
            and pnl_pct <= trail_stop
            and checks >= BREAKEVEN_MIN_CHECKS
            and (thesis_score < 65 or pnl_pct > 0)  # still fire trailing when profitable
        ):
            exit_reason = "trail_stop"
            action = "stop"
            reasoning = (
                f"Trailing stop — peak was {peak:+.1%}, trail at {trail_stop:+.1%}, "
                f"now {pnl_pct:+.1%}. thesis={thesis_score} | momentum={momentum_label} "
                f"(v={velocity:+.2%}/chk). Locking in gains."
            )

        # 7. Take profit — extend if momentum is strong
        elif pnl_pct >= target_threshold:
            if momentum_label == "strong_up":
                action = "trail"
                exit_reason = None
                reasoning = (
                    f"At target {pnl_pct:+.1%} but momentum STRONG (v={velocity:+.2%}/chk). "
                    f"Letting it run — extended target {target_threshold:.0%}. "
                    f"thesis={thesis_score}"
                    + (f" | trail protecting at {trail_stop:+.1%}" if trail_stop is not None else "")
                )
            else:
                exit_reason = "take_profit"
                action = "target"
                reasoning = (
                    f"Take profit — up {pnl_pct:.1%} vs {target_threshold:.1%} target. "
                    f"thesis={thesis_score} | momentum={momentum_label}. Banking gains."
                )

        # 8. Breakeven protection — was profitable, fading back near zero
        # Suppressed when thesis is intact (score >= 65)
        elif (
            peak >= BREAKEVEN_THRESHOLD
            and pnl_pct < BREAKEVEN_THRESHOLD * 0.25
            and momentum_label in ("fading", "reversing")
            and checks >= MIN_HOLD_CHECKS
            and thesis_score < 65
        ):
            exit_reason = "breakeven_stop"
            action = "stop"
            reasoning = (
                f"Breakeven stop — was {peak:+.1%}, faded to {pnl_pct:+.1%}. "
                f"thesis={thesis_score} | momentum={momentum_label} (v={velocity:+.2%}/chk). "
                f"Protecting capital."
            )

        # 9. Profitable and trailing — tighten stop to protect gains
        elif trail_stop is not None and pnl_pct > 0:
            action = "trail"
            exit_reason = None
            reasoning = (
                f"Trailing — up {pnl_pct:+.1%} (peak {peak:+.1%}). "
                f"thesis={thesis_score} | momentum={momentum_label} (v={velocity:+.2%}/chk). "
                f"Trail stop at {trail_stop:+.1%}."
            )

        # 10. Hold — within bounds
        else:
            action = "hold"
            exit_reason = None
            dte_note = f" | {dte} DTE" if dte is not None else ""
            reasoning = (
                f"Holding — {pnl_pct:+.1%} within [{stop_threshold:.0%}, {target_threshold:.0%}]. "
                f"thesis={thesis_score} | momentum={momentum_label} (v={velocity:+.2%}/chk) | "
                f"peak={peak:+.1%}{dte_note}"
            )

        # ── Structured INFO log ────────────────────────────────────────────
        tc = thesis_components or {}
        if thesis_score is not None and tc:
            comp_str = (
                f"[underlying={tc.get('underlying', '?')}/40, "
                f"efficiency={tc.get('efficiency', '?')}/25, "
                f"time={tc.get('time', '?')}/20, "
                f"momentum={tc.get('momentum', '?')}/15]"
            )
        else:
            comp_str = "[no_context]"

        underlying_str = f" | underlying={underlying_pnl_pct:+.1%}" if underlying_pnl_pct is not None else ""
        expected_str = f" | expected={expected_option_pnl:+.1%}" if expected_option_pnl is not None else ""
        logger.info(
            f"[SmartMonitor] {symbol}: {action.upper()} | "
            f"P&L={pnl_pct:+.1%} | "
            f"thesis={thesis_score} {comp_str}"
            + underlying_str
            + expected_str
            + f" | stop={stop_threshold:.1%}"
            + (f" | DTE={dte}" if dte is not None else "")
            + f" | checks={checks}"
        )

        return PositionSignal(
            symbol=symbol,
            action=action,
            pnl_pct=round(pnl_pct, 4),
            stop_threshold=round(stop_threshold, 4),
            target_threshold=round(target_threshold, 4),
            dte=dte,
            momentum=momentum_label,
            velocity=round(velocity, 4) if velocity else None,
            peak_pnl=round(peak, 4),
            thesis_score=thesis_score,
            thesis_components=thesis_components,
            underlying_pnl_pct=round(underlying_pnl_pct, 4) if underlying_pnl_pct is not None else None,
            expected_option_pnl=round(expected_option_pnl, 4) if expected_option_pnl is not None else None,
            theta_erosion_pct=round(theta_erosion_pct, 4) if theta_erosion_pct is not None else None,
            exit_reason=exit_reason,
            reasoning=reasoning,
        )

    def evaluate_all(self, positions: list, entry_store) -> list[PositionSignal]:
        """
        Evaluate all open positions and return PositionSignals.

        entry_store — EntryContextStore instance; entry_store.read(symbol) -> dict | None
        """
        # Clean up tracking state for positions that are no longer open
        open_symbols = {p.symbol for p in positions}
        for sym in list(self._price_history.keys()):
            if sym not in open_symbols:
                self._price_history.pop(sym, None)
                self._underlying_history.pop(sym, None)
                self._peak_pnl.pop(sym, None)
                self._peak_underlying.pop(sym, None)
                self._below_floor_count.pop(sym, None)
        for sym in list(self._below_floor_count.keys()):
            if sym not in open_symbols:
                self._below_floor_count.pop(sym, None)

        if not positions:
            logger.info("[SmartMonitor] No open positions to evaluate")
            return []

        signals = [
            self.evaluate_position(pos, entry_store.read(pos.symbol))
            for pos in positions
        ]

        return signals

    # ── Thesis score components ────────────────────────────────────────────────

    def _score_underlying_direction(
        self,
        direction: str,
        entry_price: float,
        current_price: Optional[float],
    ) -> tuple[int, Optional[float]]:
        """
        Component 1: Underlying Direction Score (0-40 pts).
        Returns (score, underlying_move_pct).
        underlying_move_pct is positive when the underlying moved in our favor.
        """
        if current_price is None or entry_price <= 0:
            # Cannot fetch price — neutral
            return 15, None

        raw_move = (current_price - entry_price) / entry_price
        if direction == "put":
            # For puts, a downward move is favorable
            move = -raw_move
        else:
            move = raw_move

        if move > 0.02:
            score = 40
        elif move > 0.005:
            # Linear interpolation: +0.5% -> 25 pts, +2% -> 35 pts
            score = int(25 + (move - 0.005) / (0.02 - 0.005) * (35 - 25))
        elif move >= -0.005:
            score = 15
        elif move >= -0.015:
            # Linear: -0.5% -> 12 pts, -1.5% -> 5 pts
            score = int(12 - (abs(move) - 0.005) / (0.015 - 0.005) * (12 - 5))
        else:
            score = 0

        return max(0, min(40, score)), move

    def _score_option_efficiency(
        self,
        direction: str,
        underlying_move: Optional[float],
        underlying_entry_price: float,
        entry_delta: float,
        entry_option_price: float,
        actual_option_pnl: float,
    ) -> tuple[int, Optional[float]]:
        """
        Component 2: Option Efficiency vs. Expected (0-25 pts).
        Returns (score, expected_option_pnl_pct).

        If the underlying hasn't moved (or we can't tell), use a neutral score.
        If option is underperforming expected due to IV crush, we detect that here.
        """
        if underlying_move is None or underlying_move <= 0 or underlying_entry_price <= 0:
            # Underlying flat or adverse — skip efficiency calc, use neutral
            return 12, None

        if entry_option_price <= 0:
            return 12, None

        # Expected option move (per share) = delta * underlying_$ move
        underlying_dollar_move = underlying_move * underlying_entry_price
        expected_option_dollar = entry_delta * underlying_dollar_move

        # Convert to pct of option entry price
        expected_pnl_pct = expected_option_dollar / entry_option_price

        if expected_pnl_pct == 0:
            return 12, None

        efficiency = actual_option_pnl / expected_pnl_pct

        if efficiency > 0.8:
            score = 25
        elif efficiency >= 0.5:
            # Linear: 0.5 -> 15 pts, 0.8 -> 20 pts
            score = int(15 + (efficiency - 0.5) / (0.8 - 0.5) * (20 - 15))
        elif efficiency >= 0.0:
            # Linear: 0.0 -> 8 pts, 0.5 -> 12 pts
            score = int(8 + efficiency / 0.5 * (12 - 8))
        else:
            # Efficiency negative but underlying positive = IV crush
            score = 5

        return max(0, min(25, score)), expected_pnl_pct

    def _score_time(self, dte: Optional[int]) -> int:
        """
        Component 3: Time Remaining Score (0-20 pts).
        Higher score when more DTE remains.
        """
        if dte is None:
            return 14  # neutral / unknown
        if dte >= 14:
            return 20
        if dte >= 7:
            return 14
        if dte >= 4:
            return 7
        if dte >= 2:
            return 3
        return 0  # DTE <= 1 — hard exit will fire

    def _score_underlying_momentum(self, symbol: str, direction: Optional[str]) -> int:
        """
        Component 4: Underlying Momentum Score (0-15 pts).
        Uses the _underlying_history snapshots to compute underlying velocity.
        Positive score when underlying is moving in our direction.
        """
        snapshots = self._underlying_history.get(symbol, [])
        if len(snapshots) < 2 or direction is None:
            return 8  # neutral

        recent = snapshots[-6:]
        prices = [s["price"] for s in recent]
        changes = [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))]
        if not changes:
            return 8

        # Weighted velocity (same weighting as risk_manager)
        weights = [1.0] * len(changes)
        if len(weights) >= 2:
            weights[-1] = 2.0
            weights[-2] = 1.5
        total_w = sum(weights)
        velocity = sum(c * w for c, w in zip(changes, weights)) / total_w

        # For puts, negative underlying velocity is favorable
        if direction == "put":
            velocity = -velocity

        if velocity >= UNDERLYING_STRONG_VELOCITY:
            return 15
        elif velocity > 0.001:
            return 10
        elif velocity >= UNDERLYING_FADING_VELOCITY:
            return 7
        elif velocity >= UNDERLYING_REVERSAL_VELOCITY:
            return 3
        else:
            return 0

    # ── Thesis-gated stop selection ────────────────────────────────────────────

    def _thesis_gated_stop(self, base_stop: float, thesis_score: int, checks: int) -> float:
        """
        Adjust the effective stop threshold based on thesis score.
        High thesis score -> widen stop (hold through theta/IV noise).
        Low thesis score -> tighten stop (exit faster).

        Sign convention: stop triggers when pnl_pct <= threshold.
          Wider stop  = more negative threshold (e.g. -0.45 allows bigger loss)
          Tighter stop = less negative threshold (e.g. -0.20 stops sooner)
          min() widens (picks more negative), max() tightens (picks less negative).
        """
        # Don't apply thesis adjustments until we have ≥3 checks (≥2 underlying snapshots)
        # to avoid acting on unreliable early-entry thesis scores.
        if checks < 3:
            return base_stop

        if thesis_score >= 65:
            # Thesis intact — widen stop: at minimum keep -0.40, wider than DTE-tightened base
            # min() picks the more-negative value
            return min(base_stop, -0.40)
        elif thesis_score >= 40:
            # Thesis unclear — standard stops apply
            return base_stop
        else:
            # Thesis broken — tighten stop: cap at -0.20 so we exit before deeper losses
            # max() picks the less-negative value
            return max(base_stop, -0.20)

    # ── Option P&L momentum (copied from RiskManagementAgent) ─────────────────

    def _compute_momentum(self, snapshots: list[dict]) -> tuple[float, float, str]:
        """
        Compute velocity and acceleration from option P&L snapshots.
        Returns (velocity, acceleration, label).
        """
        if len(snapshots) < MIN_SNAPSHOTS_FOR_MOMENTUM:
            return 0.0, 0.0, "flat"

        recent = snapshots[-6:]
        pnls = [s["pnl_pct"] for s in recent]

        changes = [pnls[i] - pnls[i - 1] for i in range(1, len(pnls))]
        if not changes:
            return 0.0, 0.0, "flat"

        weights = [1.0] * len(changes)
        if len(weights) >= 2:
            weights[-1] = 2.0
            weights[-2] = 1.5
        total_w = sum(weights)
        velocity = sum(c * w for c, w in zip(changes, weights)) / total_w

        acceleration = 0.0
        if len(changes) >= 3:
            mid = len(changes) // 2
            v_early = sum(changes[:mid]) / mid
            v_late = sum(changes[mid:]) / (len(changes) - mid)
            acceleration = v_late - v_early

        if velocity >= STRONG_MOMENTUM_VELOCITY:
            label = "strong_up"
        elif velocity > 0.005:
            label = "up"
        elif velocity >= FADING_MOMENTUM_VELOCITY:
            label = "flat"
        elif velocity >= REVERSAL_VELOCITY:
            label = "fading"
        else:
            label = "reversing"

        return velocity, acceleration, label

    # ── Momentum-adjusted thresholds ──────────────────────────────────────────

    def _momentum_thresholds(
        self,
        base_stop: float,
        base_target: float,
        peak: float,
        pnl_pct: float,
        velocity: float,
        momentum: str,
        dte: Optional[int],
        checks: int,
        thesis_score: int,
    ) -> tuple[float, float, Optional[float]]:
        """
        Adjust stop/target/trail based on momentum and thesis score.
        Returns (stop_threshold, target_threshold, trail_stop_or_None).

        When thesis is intact (score >= 65), reversal/breakeven momentum stops
        are suppressed — the thesis gates them in the decision logic. Trailing
        profit protection still fires when profitable.
        """
        stop = base_stop
        target = base_target
        trail_stop = None

        # Suppress trailing logic during early hold window
        if checks < MIN_HOLD_CHECKS:
            return stop, target, None

        # Extend target when momentum is strong
        if momentum == "strong_up" and pnl_pct > 0:
            target = base_target * MOMENTUM_TARGET_EXTENSION

        # Trailing stop: once profitable, protect gains regardless of thesis
        if peak > BREAKEVEN_THRESHOLD and checks >= BREAKEVEN_MIN_CHECKS:
            if momentum in ("strong_up", "up"):
                trail_stop = peak * 0.40
            elif momentum == "flat":
                trail_stop = peak * TRAIL_PROTECT_RATIO
            elif momentum == "fading":
                trail_stop = peak * 0.65
            elif momentum == "reversing":
                trail_stop = peak * 0.80

            # Never trail below breakeven once meaningfully profitable
            if trail_stop is not None and peak > 0.10:
                trail_stop = max(trail_stop, 0.01)

            # Lock in large gains
            if trail_stop is not None:
                if peak >= 0.25:
                    trail_stop = max(trail_stop, peak * 0.65)
                elif peak >= 0.15:
                    trail_stop = max(trail_stop, peak * 0.55)

        # DTE urgency: tighten near expiry
        if dte is not None:
            if dte <= 2:
                target = min(target, 0.15)
                if trail_stop is not None:
                    trail_stop = max(trail_stop, peak * 0.70)
            elif dte <= 10:
                if trail_stop is not None:
                    trail_stop = max(trail_stop, peak * 0.55)

        return stop, target, trail_stop

    # ── Static threshold helpers ───────────────────────────────────────────────

    def _dte_adjusted_stop(self, dte: Optional[int]) -> float:
        """Tighten stop loss as expiry approaches."""
        if dte is not None:
            for threshold_dte, tighter_stop in sorted(DTE_STOP_TIGHTEN.items()):
                if dte <= threshold_dte:
                    return tighter_stop
        return BASE_STOP_LOSS_PCT

    def _eod_adjusted_target(self) -> float:
        """Scale take profit down near end of day."""
        now_et = datetime.now(ET)
        for hour, scaled_tp in sorted(EOD_TP_SCALE.items(), reverse=True):
            if now_et.hour >= hour:
                return scaled_tp
        return BASE_TAKE_PROFIT_PCT

    # ── Underlying price fetch ─────────────────────────────────────────────────

    def _get_underlying_price(self, ticker: str) -> Optional[float]:
        """Fetch the latest price for the underlying stock."""
        try:
            from data.market_data import MarketDataClient
            return MarketDataClient().get_latest_price(ticker)
        except Exception:
            return None

    # ── Utilities ──────────────────────────────────────────────────────────────

    def _parse_dte(self, occ_symbol: str) -> Optional[int]:
        """Parse DTE from OCC symbol: TICKER + YYMMDD + C/P + strike."""
        try:
            i = len(parse_occ_ticker(occ_symbol))
            date_str = occ_symbol[i:i + 6]
            expiry = datetime.strptime(date_str, "%y%m%d").date()
            return max((expiry - date.today()).days, 0)
        except Exception:
            return None
