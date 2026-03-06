"""
Risk Management Sub-Agent
=========================
Evaluates each open position and returns a structured action decision:
  - HOLD   — within acceptable risk/reward bounds
  - STOP   — cut the loss now
  - TARGET — take profit now
  - TRAIL  — profitable but not at full target; tighten stop to protect gains

Calibrated for SINGLE-LEG LONG OPTIONS:
  Options have high leverage (~10x stock). The P&L % reported by Alpaca
  (unrealized_plpc) is relative to the premium paid, not the underlying.

  Example: paid $1.00/share ($100/contract). If option drops to $0.60,
  unrealized_plpc = -0.40 (-40%). A -10% threshold would stop out on
  normal bid/ask spread noise — catastrophically wrong for options.

Correct single-leg thresholds:
  Stop:   -40% of premium — you still recover 60%, not a wipeout
  Target: +75% — nearly 2x on premium, excellent for weekly options
  Trail:  at +40% gain, tighten stop to protect half of that gain
  DTE-aware: tighten everything as expiry approaches (theta acceleration)
  EOD-aware: reduce targets near close to guarantee gains
"""

from datetime import date, datetime
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from utils.logger import get_logger

logger = get_logger(__name__)

ET = ZoneInfo("America/New_York")

# ── Single-leg long options thresholds ────────────────────────────────────────
# All values are % of option premium cost basis (not underlying stock price).

BASE_STOP_LOSS_PCT   = -0.40   # -40%: cut at 60 cents on the dollar
BASE_TAKE_PROFIT_PCT =  0.75   # +75%: near-double — the target for weeklies

# DTE tightening — theta decay accelerates exponentially near expiry.
# These override BASE_STOP_LOSS_PCT when DTE is low.
DTE_STOP_TIGHTEN = {
    1: -0.20,   # 1 DTE: options can go to zero in hours — cut fast
    2: -0.25,   # 2 DTE: very little time value left
    3: -0.30,   # 3 DTE: theta eating ~10%/day of remaining value
}

# Time-of-day profit scaling — lock in gains before end of session.
# After these hours (ET), accept lower profit to guarantee close.
EOD_TP_SCALE = {
    15: 0.30,   # After 3:00 PM: take any 30%+ gain and close
    14: 0.45,   # After 2:00 PM: accept 45% gain to close
}

# Trail trigger: protect gains once we hit this % of base target
# At 75% target, trail kicks in at 75% * 0.52 ≈ +39% gain
TRAIL_TRIGGER_RATIO = 0.52


class RiskSignal(BaseModel):
    symbol: str
    action: Literal["hold", "stop", "target", "trail"]
    pnl_pct: float
    stop_threshold: float
    target_threshold: float
    dte: Optional[int] = None
    reasoning: str


class RiskManagementAgent:
    def evaluate_position(self, position) -> RiskSignal:
        """
        Evaluate a single Alpaca position object and return a risk decision.
        position.unrealized_plpc is the % P&L of the option premium (not underlying).
        """
        symbol = position.symbol
        pnl_pct = float(position.unrealized_plpc)

        dte = self._parse_dte(symbol)
        stop_threshold   = self._dynamic_stop(dte)
        target_threshold = self._dynamic_target()
        trail_trigger    = target_threshold * TRAIL_TRIGGER_RATIO

        # ── Decision logic ─────────────────────────────────────────────────

        if pnl_pct <= stop_threshold:
            dte_note = f" (tightened: {dte} DTE)" if dte is not None and dte <= 3 else ""
            reasoning = (
                f"Stop loss triggered — premium down {pnl_pct:.1%} "
                f"vs {stop_threshold:.1%} threshold{dte_note}. "
                f"Cutting loss to preserve remaining premium value."
            )
            action = "stop"

        elif pnl_pct >= target_threshold:
            reasoning = (
                f"Take profit triggered — premium up {pnl_pct:.1%} "
                f"vs {target_threshold:.1%} target. Banking gains."
            )
            action = "target"

        elif pnl_pct >= trail_trigger:
            reasoning = (
                f"Trailing — premium up {pnl_pct:.1%} ({pnl_pct/target_threshold:.0%} of "
                f"{target_threshold:.0%} target). Stop raised to breakeven to protect gains."
            )
            action = "trail"

        else:
            dte_note = f" | {dte} DTE remaining" if dte is not None else ""
            reasoning = (
                f"Holding — premium {pnl_pct:+.1%} within bounds "
                f"[stop: {stop_threshold:.0%} | target: {target_threshold:.0%}]{dte_note}"
            )
            action = "hold"

        logger.info(
            f"[RiskAgent] {symbol}: {action.upper()} | P&L={pnl_pct:.1%} | "
            f"stop={stop_threshold:.0%} | target={target_threshold:.0%}"
            + (f" | DTE={dte}" if dte is not None else "")
        )

        return RiskSignal(
            symbol=symbol,
            action=action,
            pnl_pct=round(pnl_pct, 4),
            stop_threshold=stop_threshold,
            target_threshold=target_threshold,
            dte=dte,
            reasoning=reasoning,
        )

    def evaluate_all(self, positions: list) -> list[RiskSignal]:
        """Evaluate all open positions and return risk signals."""
        if not positions:
            logger.info("[RiskAgent] No open positions to evaluate")
            return []
        return [self.evaluate_position(p) for p in positions]

    def _dynamic_stop(self, dte: Optional[int]) -> float:
        """Tighten stop loss as expiry approaches (theta acceleration)."""
        if dte is not None:
            for threshold_dte, tighter_stop in sorted(DTE_STOP_TIGHTEN.items()):
                if dte <= threshold_dte:
                    return tighter_stop
        return BASE_STOP_LOSS_PCT

    def _dynamic_target(self) -> float:
        """Scale take profit down near end of day to guarantee realized gains."""
        now_et = datetime.now(ET)
        for hour, scaled_tp in sorted(EOD_TP_SCALE.items(), reverse=True):
            if now_et.hour >= hour:
                return scaled_tp
        return BASE_TAKE_PROFIT_PCT

    def _parse_dte(self, occ_symbol: str) -> Optional[int]:
        """
        Parse days to expiry from OCC option symbol format:
        TICKER + YYMMDD + C/P + strike (e.g. AAPL260313C00185000)
        """
        try:
            i = 0
            while i < len(occ_symbol) and occ_symbol[i].isalpha():
                i += 1
            date_str = occ_symbol[i:i + 6]   # YYMMDD
            expiry = datetime.strptime(date_str, "%y%m%d").date()
            return max((expiry - date.today()).days, 0)
        except Exception:
            return None
