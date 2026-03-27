"""
Risk Management Sub-Agent
=========================
Momentum-aware TP/SL for single-leg long options.

Every 15-min check builds a price history per position. Decisions are based on:
  - Momentum (velocity)  — is the option moving in our favor or against?
  - Acceleration         — is momentum increasing or fading?
  - Peak drawdown        — how far has the position pulled back from its high?
  - DTE theta pressure   — tighten everything as expiry approaches

Key behaviors:
  RUNNING UP:   widen target, hold through — let winners run
  MOMENTUM FADING: tighten stop to lock in gains (trailing stop)
  REVERSING:    close immediately — momentum has flipped against us
  LOSING:       static stop + DTE tightening — cut losses at threshold
"""

import json
from collections import defaultdict
from datetime import date, datetime
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel
from utils.logger import get_logger

logger = get_logger(__name__)

ET = ZoneInfo("America/New_York")

# ── Correlated group definitions ───────────────────────────────────────────────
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


# ── Portfolio heat score ───────────────────────────────────────────────────────
HEAT_WARM_THRESHOLD = 400   # net beta-weighted delta above this = warm
HEAT_HOT_THRESHOLD  = 800   # net beta-weighted delta above this = hot (gate fires)


def portfolio_heat(
    open_trades: list,
    assumed_delta: float = 0.35,
    beta_map: dict | None = None,
) -> tuple:
    """
    Compute net beta-weighted delta exposure across all open positions.

    Each contract represents 100 shares. Calls have positive delta, puts negative.
    Beta adjusts for each ticker's sensitivity relative to SPY (defaults to 1.0).

    Args:
        open_trades: list of open trade dicts from PerformanceTracker.get_open_trades()
        assumed_delta: delta to use when not available from trade record (default 0.35)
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
        beta = float(beta_map.get(ticker, 1.0))
        direction_sign = 1 if action == "buy_call" else -1
        net += direction_sign * assumed_delta * contracts * 100 * beta

    net = round(net, 2)
    abs_net = abs(net)
    if abs_net >= HEAT_HOT_THRESHOLD:
        level = "hot"
    elif abs_net >= HEAT_WARM_THRESHOLD:
        level = "warm"
    else:
        level = "cool"

    return net, level


# ── Adaptive risk params (written by PerformanceTracker.run_eod_learning) ─────
import os as _os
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
                    f"[RiskAgent] Loaded adaptive params: "
                    f"BE={params.get('breakeven_threshold', 0.05):.0%} "
                    f"SL={params.get('stop_loss_pct', -0.40):.0%} "
                    f"TP={params.get('take_profit_pct', 0.75):.0%} "
                    f"trail={params.get('trail_trigger_ratio', 0.52):.0%} "
                    f"(updated: {params.get('last_updated', 'never')})"
                )
                return params
    except Exception as e:
        logger.warning(f"[RiskAgent] Failed to load risk_params.json: {e}")
    return {}


_adaptive = _load_risk_params()

# ── Base thresholds (overridden by learned values) ────────────────────────────
BASE_STOP_LOSS_PCT   = _adaptive.get("stop_loss_pct", -0.40)
BASE_TAKE_PROFIT_PCT = _adaptive.get("take_profit_pct", 0.75)
BREAKEVEN_THRESHOLD  = _adaptive.get("breakeven_threshold", 0.05)
BREAKEVEN_MIN_CHECKS = _adaptive.get("breakeven_min_checks", 3)

_dte_raw = _adaptive.get("dte_stop_tighten", {1: -0.20, 2: -0.25, 3: -0.30, 5: -0.35})
DTE_STOP_TIGHTEN = {int(k): v for k, v in _dte_raw.items()}

_eod_raw = _adaptive.get("eod_tp_scale", {15: 0.30, 14: 0.45})
EOD_TP_SCALE = {int(k): v for k, v in _eod_raw.items()}

TRAIL_TRIGGER_RATIO = _adaptive.get("trail_trigger_ratio", 0.52)

# ── Momentum parameters ──────────────────────────────────────────────────────
# Velocity = change in P&L% per check (each check ≈ 15 min)
STRONG_MOMENTUM_VELOCITY  =  0.03   # +3%/check = strong move in our favor
FADING_MOMENTUM_VELOCITY  = -0.01   # pulling back slightly
REVERSAL_VELOCITY         = -0.03   # -3%/check = sharp reversal

# When momentum is strong, extend target by this multiplier
MOMENTUM_TARGET_EXTENSION = 1.5     # let target float 50% higher during runs

# Trailing stop: protect this fraction of peak gains when momentum fades
TRAIL_PROTECT_RATIO       = 0.50    # keep at least 50% of peak gains

# Minimum snapshots before momentum calculations are meaningful
MIN_SNAPSHOTS_FOR_MOMENTUM = 2

# Minimum checks before momentum-based exits fire (≈ 90 min at 15-min cadence).
# Options are noisy in the first hour: theta decay and IV changes can move the option
# ±10–15% without the underlying reversing. Give positions time to develop before
# applying reversal stops, breakeven protection, or trailing logic.
MIN_HOLD_CHECKS = 6


class RiskSignal(BaseModel):
    symbol: str
    action: Literal["hold", "stop", "target", "trail"]
    pnl_pct: float
    stop_threshold: float
    target_threshold: float
    dte: Optional[int] = None
    atr_pct: Optional[float] = None
    momentum: Optional[str] = None   # "strong_up", "up", "flat", "fading", "reversing"
    velocity: Optional[float] = None
    peak_pnl: Optional[float] = None
    reasoning: str


class RiskManagementAgent:
    # Per-position state — persists within the running process (across 15-min checks)
    _price_history: dict[str, list[dict]] = defaultdict(list)
    _peak_pnl: dict[str, float] = {}

    def evaluate_position(self, position) -> RiskSignal:
        """
        Evaluate a single position using momentum-aware TP/SL.
        Tracks price snapshots each check to compute velocity & acceleration.
        """
        symbol = position.symbol
        pnl_pct = float(position.unrealized_plpc)
        current_price = float(position.current_price)
        entry_price = float(position.avg_entry_price)
        now = datetime.now(ET)

        # ── Record snapshot ──────────────────────────────────────────────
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

        # ── Compute momentum ─────────────────────────────────────────────
        velocity, acceleration, momentum_label = self._compute_momentum(snapshots)

        # ── Base thresholds ──────────────────────────────────────────────
        dte = self._parse_dte(symbol)
        base_stop = self._dte_adjusted_stop(dte)
        base_target = self._eod_adjusted_target()

        # ── Momentum-adjusted thresholds ─────────────────────────────────
        stop_threshold, target_threshold, trail_stop = self._momentum_thresholds(
            base_stop, base_target, peak, pnl_pct, velocity, momentum_label, dte, checks,
        )

        # ── Decision logic (priority order) ──────────────────────────────

        # 1. Hard stop-loss — always respected
        if pnl_pct <= stop_threshold:
            dte_note = f" ({dte} DTE)" if dte is not None and dte <= 5 else ""
            action = "stop"
            reasoning = (
                f"Stop loss — down {pnl_pct:.1%} vs {stop_threshold:.1%} threshold{dte_note}. "
                f"Momentum: {momentum_label} (v={velocity:+.2%}/chk)"
            )

        # 2. Sharp reversal — was profitable, now reversing fast
        # Require MIN_HOLD_CHECKS before firing: early price action is noisy
        # (theta + IV changes can cause -50% of peak swings that later recover).
        elif (momentum_label == "reversing" and peak > BREAKEVEN_THRESHOLD
              and pnl_pct < peak * 0.5 and checks >= MIN_HOLD_CHECKS):
            action = "stop"
            reasoning = (
                f"Momentum reversal — was {peak:+.1%}, now {pnl_pct:+.1%} "
                f"(v={velocity:+.2%}/chk). Closing before gains evaporate."
            )

        # 3. Trailing stop — momentum fading, protect gains
        elif (trail_stop is not None and pnl_pct <= trail_stop
              and checks >= BREAKEVEN_MIN_CHECKS):
            action = "stop"
            reasoning = (
                f"Trailing stop hit — peak was {peak:+.1%}, trail at {trail_stop:+.1%}, "
                f"now {pnl_pct:+.1%}. Momentum: {momentum_label} (v={velocity:+.2%}/chk). "
                f"Locking in gains."
            )

        # 4. Take profit — but extend if momentum is strong
        elif pnl_pct >= target_threshold:
            if momentum_label == "strong_up":
                # Don't take profit yet — momentum is strong, let it run
                action = "trail"
                reasoning = (
                    f"At target {pnl_pct:+.1%} but momentum STRONG (v={velocity:+.2%}/chk). "
                    f"Letting it run — extended target {target_threshold:.0%}, "
                    f"trail protecting at {trail_stop:+.1%}"
                )
            else:
                action = "target"
                reasoning = (
                    f"Take profit — up {pnl_pct:.1%} vs {target_threshold:.1%} target. "
                    f"Momentum: {momentum_label}. Banking gains."
                )

        # 5. Breakeven protection — was profitable, fading back near zero
        # * Require MIN_HOLD_CHECKS (≈ 90 min) — early retracements are theta/IV noise.
        # * Fade threshold lowered to 0.25× peak (was 0.40×): only stop when the gain
        #   is nearly gone, not when it's pulled back by 60%.
        elif (peak >= BREAKEVEN_THRESHOLD
              and pnl_pct < BREAKEVEN_THRESHOLD * 0.25
              and momentum_label in ("fading", "reversing")
              and checks >= MIN_HOLD_CHECKS):
            action = "stop"
            reasoning = (
                f"Breakeven stop — was {peak:+.1%}, faded to {pnl_pct:+.1%}. "
                f"Momentum: {momentum_label} (v={velocity:+.2%}/chk). Protecting capital."
            )

        # 6. Profitable and trailing — tighten stop to protect gains
        elif trail_stop is not None and pnl_pct > 0:
            action = "trail"
            reasoning = (
                f"Trailing — up {pnl_pct:+.1%} (peak {peak:+.1%}). "
                f"Momentum: {momentum_label} (v={velocity:+.2%}/chk). "
                f"Trail stop at {trail_stop:+.1%}."
            )

        # 7. Hold — within bounds
        else:
            dte_note = f" | {dte} DTE" if dte is not None else ""
            action = "hold"
            reasoning = (
                f"Holding — {pnl_pct:+.1%} within [{stop_threshold:.0%}, {target_threshold:.0%}]. "
                f"Momentum: {momentum_label} (v={velocity:+.2%}/chk) | "
                f"peak={peak:+.1%}{dte_note}"
            )

        logger.info(
            f"[RiskAgent] {symbol}: {action.upper()} | P&L={pnl_pct:+.1%} | "
            f"peak={peak:+.1%} | v={velocity:+.3f} | {momentum_label} | "
            f"stop={stop_threshold:.0%} | target={target_threshold:.0%}"
            + (f" | trail={trail_stop:+.1%}" if trail_stop is not None else "")
            + (f" | DTE={dte}" if dte is not None else "")
            + f" | checks={checks}"
        )

        return RiskSignal(
            symbol=symbol,
            action=action,
            pnl_pct=round(pnl_pct, 4),
            stop_threshold=round(stop_threshold, 4),
            target_threshold=round(target_threshold, 4),
            dte=dte,
            momentum=momentum_label,
            velocity=round(velocity, 4) if velocity else None,
            peak_pnl=round(peak, 4),
            reasoning=reasoning,
        )

    def evaluate_all(self, positions: list) -> list[RiskSignal]:
        """Evaluate all open positions and return risk signals."""
        if not positions:
            logger.info("[RiskAgent] No open positions to evaluate")
            return []
        signals = [self.evaluate_position(p) for p in positions]
        # Clean up tracking for positions no longer open
        open_symbols = {p.symbol for p in positions}
        for sym in list(self._price_history.keys()):
            if sym not in open_symbols:
                self._price_history.pop(sym, None)
                self._peak_pnl.pop(sym, None)
        return signals

    # ── Momentum calculation ──────────────────────────────────────────────────

    def _compute_momentum(self, snapshots: list[dict]) -> tuple[float, float, str]:
        """
        Compute velocity and acceleration from P&L snapshots.
        Returns (velocity, acceleration, label).

        velocity     = avg P&L change per check (recent 3 checks weighted more)
        acceleration = change in velocity (is momentum building or fading?)
        label        = "strong_up" | "up" | "flat" | "fading" | "reversing"
        """
        if len(snapshots) < MIN_SNAPSHOTS_FOR_MOMENTUM:
            return 0.0, 0.0, "flat"

        # Use last 6 snapshots max (90 min of data)
        recent = snapshots[-6:]
        pnls = [s["pnl_pct"] for s in recent]

        # Weighted velocity: recent changes matter more
        changes = [pnls[i] - pnls[i - 1] for i in range(1, len(pnls))]
        if not changes:
            return 0.0, 0.0, "flat"

        # Weight recent changes 2x
        weights = [1.0] * len(changes)
        if len(weights) >= 2:
            weights[-1] = 2.0
            weights[-2] = 1.5
        total_w = sum(weights)
        velocity = sum(c * w for c, w in zip(changes, weights)) / total_w

        # Acceleration: change in velocity between first half and second half
        acceleration = 0.0
        if len(changes) >= 3:
            mid = len(changes) // 2
            v_early = sum(changes[:mid]) / mid
            v_late = sum(changes[mid:]) / (len(changes) - mid)
            acceleration = v_late - v_early

        # Classify momentum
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
    ) -> tuple[float, float, Optional[float]]:
        """
        Adjust stop/target/trail based on momentum and position state.
        Returns (stop_threshold, target_threshold, trail_stop_or_None).
        """
        stop = base_stop
        target = base_target
        trail_stop = None

        # ── Early hold window — suppress trailing until position settles ─────
        # Options oscillate ±10–15% in the first 90 min from theta and IV noise.
        # Only apply trailing/momentum logic once we have enough price history.
        if checks < MIN_HOLD_CHECKS:
            return stop, target, None

        # ── Extend target when momentum is strong ────────────────────────
        if momentum == "strong_up" and pnl_pct > 0:
            target = base_target * MOMENTUM_TARGET_EXTENSION

        # ── Trailing stop: once profitable, protect gains ────────────────
        if peak > BREAKEVEN_THRESHOLD and checks >= BREAKEVEN_MIN_CHECKS:
            if momentum in ("strong_up", "up"):
                # Momentum in our favor — give wide trailing room
                # Protect 40% of peak gains (let it breathe)
                trail_stop = peak * 0.40
            elif momentum == "flat":
                # Flat momentum — standard protection
                trail_stop = peak * TRAIL_PROTECT_RATIO
            elif momentum == "fading":
                # Fading — tighten trail to protect 65% of peak
                trail_stop = peak * 0.65
            elif momentum == "reversing":
                # Reversing hard — protect 80% of peak (very tight)
                trail_stop = peak * 0.80

            # Trail stop floor: never trail below breakeven once profitable
            if trail_stop is not None and peak > 0.10:
                trail_stop = max(trail_stop, 0.01)

            # ── Lock in more gains as they grow (don't give back big wins) ──
            # When peak gains are large, tighten the floor regardless of momentum.
            # A +20% position should not be allowed to fade back to +8%.
            if trail_stop is not None:
                if peak >= 0.25:
                    trail_stop = max(trail_stop, peak * 0.65)
                elif peak >= 0.15:
                    trail_stop = max(trail_stop, peak * 0.55)

        # ── DTE urgency: tighten everything near expiry ──────────────────
        if dte is not None:
            if dte <= 2:
                # With 0-2 DTE, theta is eating the position alive
                # Lower target to grab any gain, tighten trail hard
                target = min(target, 0.15)
                if trail_stop is not None:
                    trail_stop = max(trail_stop, peak * 0.70)
            elif dte <= 10:
                # Short-DTE: high gamma means fast reversals are common.
                # Enforce a 55% floor to protect majority of peak gains.
                if trail_stop is not None:
                    trail_stop = max(trail_stop, peak * 0.55)

        return stop, target, trail_stop

    # ── Static threshold helpers ──────────────────────────────────────────────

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

    # ── Utility ───────────────────────────────────────────────────────────────

    def check_correlation(self, positions: list) -> bool:
        from collections import Counter
        tickers = [self._parse_ticker(p.symbol) for p in positions]
        prefix_counts = Counter(t[:2] for t in tickers if len(t) >= 2)
        for prefix, count in prefix_counts.items():
            if count > 3:
                logger.warning(
                    f"[RiskAgent] Correlation warning: {count} positions share prefix '{prefix}'"
                )
                return True
        return False

    def _parse_ticker(self, occ_symbol: str) -> str:
        i = 0
        while i < len(occ_symbol) and occ_symbol[i].isalpha():
            i += 1
        return occ_symbol[:i]

    def _parse_dte(self, occ_symbol: str) -> Optional[int]:
        """Parse DTE from OCC symbol: TICKER + YYMMDD + C/P + strike."""
        try:
            i = 0
            while i < len(occ_symbol) and occ_symbol[i].isalpha():
                i += 1
            date_str = occ_symbol[i:i + 6]
            expiry = datetime.strptime(date_str, "%y%m%d").date()
            return max((expiry - date.today()).days, 0)
        except Exception:
            return None
