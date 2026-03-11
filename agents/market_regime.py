"""
Market Regime Filter
====================
Runs once per day before the first scan (9:15 ET) to assess macro conditions.
Gates the entire day's trading based on SPY volatility and daily move.

Regimes:
  normal   — standard conditions, full position sizing
  elevated — above-average volatility, 50% size reduction, tighten stops
  crisis   — extreme conditions, skip all trading today

Uses SPY daily OHLCV as proxy (always available via IEX feed).
No LLM calls — pure deterministic math.
"""

from dataclasses import dataclass

from data.market_data import MarketDataClient
from utils.logger import get_logger

logger = get_logger(__name__)

# Thresholds for regime classification
SPY_CRISIS_DROP_PCT   = 0.025   # SPY down 2.5% from prior close
SPY_ELEVATED_DROP_PCT = 0.010   # SPY down 1.0% from prior close
CRISIS_REALIZED_VOL   = 0.40    # Annualized 5-day realized vol > 40%
ELEVATED_REALIZED_VOL = 0.25    # Annualized 5-day realized vol > 25%

# Position size multipliers per regime
REGIME_SIZE_MULTIPLIER = {
    "normal":   1.0,
    "elevated": 0.5,
    "crisis":   0.0,   # No trades
}


@dataclass
class MarketRegime:
    regime: str              # "normal" | "elevated" | "crisis"
    spy_change_pct: float    # SPY % change from prior close
    realized_vol: float      # Annualized 5-day realized volatility
    size_multiplier: float   # Position sizing multiplier (0.0 = no trades)
    skip_trading: bool       # True → bot should skip all scans today
    reason: str              # Human-readable explanation


class MarketRegimeFilter:
    def __init__(self):
        self._data = MarketDataClient()

    def assess(self) -> MarketRegime:
        """
        Assess current market regime using SPY.
        Called once per day at the 9:15 pre-market scan.
        """
        try:
            spy_df = self._data.get_ohlcv("SPY", days=15)
        except Exception as e:
            logger.warning(f"[RegimeFilter] SPY data fetch failed: {e} — defaulting to normal")
            return self._default("SPY data unavailable")

        if len(spy_df) < 3:
            return self._default("Insufficient SPY history")

        # SPY daily % change (latest close vs prior close)
        spy_close_today = float(spy_df["close"].iloc[-1])
        spy_close_prev  = float(spy_df["close"].iloc[-2])
        spy_change = (spy_close_today - spy_close_prev) / spy_close_prev

        # 5-day realized volatility (annualized, uses daily returns std dev)
        returns = spy_df["close"].pct_change().dropna().tail(5)
        realized_vol = float(returns.std() * (252 ** 0.5)) if len(returns) >= 2 else 0.0

        reasons: list[str] = []

        if spy_change <= -SPY_CRISIS_DROP_PCT or realized_vol >= CRISIS_REALIZED_VOL:
            regime = "crisis"
            if spy_change <= -SPY_CRISIS_DROP_PCT:
                reasons.append(f"SPY down {spy_change:.1%} (>={SPY_CRISIS_DROP_PCT:.1%} threshold)")
            if realized_vol >= CRISIS_REALIZED_VOL:
                reasons.append(f"realized vol {realized_vol:.0%} (>={CRISIS_REALIZED_VOL:.0%})")

        elif spy_change <= -SPY_ELEVATED_DROP_PCT or realized_vol >= ELEVATED_REALIZED_VOL:
            regime = "elevated"
            if spy_change <= -SPY_ELEVATED_DROP_PCT:
                reasons.append(f"SPY down {spy_change:.1%}")
            if realized_vol >= ELEVATED_REALIZED_VOL:
                reasons.append(f"realized vol {realized_vol:.0%}")

        else:
            regime = "normal"
            reasons.append(f"SPY {spy_change:+.1%}, vol {realized_vol:.0%} — within normal bounds")

        size_mult = REGIME_SIZE_MULTIPLIER[regime]
        skip = regime == "crisis"
        reason = f"{regime.upper()} — {', '.join(reasons)}"

        logger.info(
            f"[RegimeFilter] Regime={regime.upper()} | SPY={spy_change:+.2%} | "
            f"vol={realized_vol:.1%} | size_mult={size_mult:.1f} | skip={skip}"
        )

        return MarketRegime(
            regime=regime,
            spy_change_pct=round(spy_change, 4),
            realized_vol=round(realized_vol, 4),
            size_multiplier=size_mult,
            skip_trading=skip,
            reason=reason,
        )

    @staticmethod
    def _default(reason: str) -> MarketRegime:
        return MarketRegime(
            regime="normal",
            spy_change_pct=0.0,
            realized_vol=0.0,
            size_multiplier=1.0,
            skip_trading=False,
            reason=f"Defaulting to normal — {reason}",
        )
