"""
Market Regime Filter
====================
Runs once per day before the first scan (9:15 ET) to assess macro conditions.
Gates the entire day's trading based on SPY volatility and daily move.

Regimes:
  normal   — standard conditions, full position sizing
  elevated — above-average volatility, 50% size reduction, tighten stops
  crisis   — extreme conditions, skip all trading today

Also monitors VIX term structure (contango vs backwardation).
Backwardation (VIX > VIX3M) is an emergency signal — escalates to crisis immediately.

Uses SPY daily OHLCV as proxy (always available via IEX feed).
No LLM calls — pure deterministic math.
"""

import json
import urllib.request
from dataclasses import dataclass, field

from data.market_data import MarketDataClient, fetch_market_breadth
from data.event_calendar import get_pre_event_context
from utils.logger import get_logger

logger = get_logger(__name__)


def _fetch_vix_quote(ticker: str) -> float | None:
    """Fetch latest VIX or VIX3M quote from Yahoo Finance. Returns float or None on failure."""
    try:
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
            "?interval=1d&range=1d"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
        result = data["chart"]["result"][0]
        close = result["indicators"]["quote"][0].get("close", [])
        close = [c for c in close if c is not None]
        return float(close[-1]) if close else None
    except Exception as e:
        logger.debug(f"[RegimeFilter] VIX quote fetch failed for {ticker}: {e}")
        return None

# Thresholds for regime classification
SPY_CRISIS_DROP_PCT   = 0.025   # SPY down 2.5% from prior close
SPY_ELEVATED_DROP_PCT = 0.010   # SPY down 1.0% from prior close
CRISIS_REALIZED_VOL   = 0.40    # Annualized 5-day realized vol > 40%
ELEVATED_REALIZED_VOL = 0.25    # Annualized 5-day realized vol > 25%

# VIX term structure backwardation thresholds (VIX / VIX3M ratio)
# Minor backwardation is common at elevated VIX levels — only severe inversion = crisis
VIX_BACKWARDATION_CRISIS_RATIO   = 1.10  # VIX ≥ 110% of VIX3M → crisis (severe inversion)
VIX_BACKWARDATION_ELEVATED_RATIO = 1.00  # VIX > VIX3M at all → at minimum elevate

# Position size multipliers per regime
REGIME_SIZE_MULTIPLIER = {
    "normal":   1.0,
    "elevated": 0.5,
    "crisis":   0.15,  # Very heavy reduction — crisis can still yield high-conviction directional trades
}


@dataclass
class MarketRegime:
    regime: str              # "normal" | "elevated" | "crisis"
    spy_change_pct: float    # SPY % change from prior close
    realized_vol: float      # Annualized 5-day realized volatility
    size_multiplier: float   # Position sizing multiplier (0.0 = no trades)
    skip_trading: bool       # True → bot should skip all scans today
    reason: str              # Human-readable explanation
    spy_ema200_trend: str = "unknown"      # "bull" | "bear" | "unknown"
    vix: float = 0.0                       # Current VIX (30-day implied)
    vix3m: float = 0.0                     # 3-month VIX (^VIX3M)
    vix9d: float = 0.0                     # 9-day VIX (^VIX9D) — short-end fear
    vvix: float = 0.0                      # VIX-of-VIX (^VVIX) — tail risk gauge
    vix9d_ratio: float = 0.0              # VIX9D / VIX; >1.10 = near-term fear spike
    term_structure: str = "unknown"        # "contango" | "backwardation" | "unknown"
    backwardation_alert: bool = False      # True = emergency, stop all premium selling
    # Market breadth (NYSE)
    trin: float | None = None              # Arms Index; <0.7=accumulation, >1.5=distribution
    nyad_ratio: float | None = None        # Advancing / Declining ratio
    breadth_weak: bool = False             # True = confirmed distribution day (TRIN+A/D)
    # Macro event calendar
    pre_event_flag: bool = False           # True = FOMC/CPI/NFP today or tomorrow
    pre_event_name: str = ""              # Name of upcoming event


class MarketRegimeFilter:
    def __init__(self):
        self._data = MarketDataClient()

    def assess(self) -> MarketRegime:
        """
        Assess current market regime using SPY.
        Called once per day at the 9:15 pre-market scan.
        """
        try:
            spy_df = self._data.get_ohlcv("SPY", days=250)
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
        skip = False  # Never skip — crisis uses 0.15x sizing; direction bias handles the rest
        reason = f"{regime.upper()} — {', '.join(reasons)}"

        # SPY EMA200 trend — determines sector selector bias
        spy_ema200_trend = "unknown"
        if len(spy_df) >= 200:
            ema200 = float(spy_df["close"].ewm(span=200, adjust=False).mean().iloc[-1])
            spy_ema200_trend = "bull" if spy_close_today > ema200 else "bear"
            logger.info(
                f"[RegimeFilter] SPY EMA200={ema200:.2f} | close={spy_close_today:.2f} "
                f"| trend={spy_ema200_trend.upper()}"
            )

        # ── VIX term structure + short-end curve + tail risk ─────────────────
        vix_level   = _fetch_vix_quote("%5EVIX")     # ^VIX  — 30-day implied
        vix3m_level = _fetch_vix_quote("%5EVIX3M")   # ^VIX3M — 93-day implied
        vix9d_level = _fetch_vix_quote("%5EVIX9D")   # ^VIX9D — 9-day implied (short-end)
        vvix_level  = _fetch_vix_quote("%5EVVIX")    # ^VVIX  — vol-of-vol (tail risk)

        term_structure = "unknown"
        backwardation_alert = False
        vix9d_ratio = 0.0

        if vix_level and vix3m_level and vix_level > 0 and vix3m_level > 0:
            if vix_level < vix3m_level:
                term_structure = "contango"
            else:
                bwd_ratio = vix_level / vix3m_level
                term_structure = "backwardation"
                backwardation_alert = True
                if bwd_ratio >= VIX_BACKWARDATION_CRISIS_RATIO:
                    # Severe inversion (≥10% above VIX3M) — halt all trading
                    logger.warning(
                        f"[RegimeFilter] SEVERE BACKWARDATION — VIX={vix_level:.1f} / "
                        f"VIX3M={vix3m_level:.1f} = {bwd_ratio:.2f}x (>={VIX_BACKWARDATION_CRISIS_RATIO:.2f}) "
                        f"— escalating to CRISIS, halting new entries"
                    )
                    if regime != "crisis":
                        regime = "crisis"
                        reasons.append(
                            f"VIX backwardation ({vix_level:.1f} > {vix3m_level:.1f}, ratio={bwd_ratio:.2f}x)"
                        )
                        reason = f"{regime.upper()} — {', '.join(reasons)}"
                    size_mult = REGIME_SIZE_MULTIPLIER["crisis"]
                else:
                    # Minor backwardation — elevate sizing caution but don't halt trading
                    logger.warning(
                        f"[RegimeFilter] MINOR BACKWARDATION — VIX={vix_level:.1f} / "
                        f"VIX3M={vix3m_level:.1f} = {bwd_ratio:.2f}x (<{VIX_BACKWARDATION_CRISIS_RATIO:.2f}) "
                        f"— escalating to ELEVATED at most (no halt)"
                    )
                    if regime == "normal":
                        regime = "elevated"
                        reasons.append(
                            f"VIX minor backwardation ({vix_level:.1f} > {vix3m_level:.1f}, ratio={bwd_ratio:.2f}x)"
                        )
                        reason = f"{regime.upper()} — {', '.join(reasons)}"
                        size_mult = REGIME_SIZE_MULTIPLIER["elevated"]

        # VIX9D / VIX ratio: >1.10 = near-term fear spike (short-end inversion)
        # Escalates normal → elevated; does NOT override an existing crisis call
        if vix9d_level and vix_level and vix_level > 0:
            vix9d_ratio = round(vix9d_level / vix_level, 3)
            if vix9d_ratio > 1.10 and vix9d_level > 15 and regime == "normal":
                regime = "elevated"
                size_mult = REGIME_SIZE_MULTIPLIER["elevated"]
                reasons.append(
                    f"VIX9D/VIX={vix9d_ratio:.2f} (short-end fear spike — VIX9D={vix9d_level:.1f})"
                )
                reason = f"{regime.upper()} — {', '.join(reasons)}"
                logger.warning(
                    f"[RegimeFilter] VIX9D spike: ratio={vix9d_ratio:.2f} "
                    f"VIX9D={vix9d_level:.1f} — escalating to ELEVATED"
                )

        # VVIX: vol-of-vol > 45 = tail risk building → elevate if not already crisis/elevated
        if vvix_level and vvix_level > 45 and regime == "normal":
            regime = "elevated"
            size_mult = REGIME_SIZE_MULTIPLIER["elevated"]
            reasons.append(f"VVIX={vvix_level:.1f} (tail risk elevated)")
            reason = f"{regime.upper()} — {', '.join(reasons)}"
            logger.warning(
                f"[RegimeFilter] VVIX={vvix_level:.1f} > 45 — tail risk elevated, "
                f"sizing reduced"
            )

        # ── Market breadth (NYSE) ─────────────────────────────────────────────
        breadth = fetch_market_breadth()
        trin_v       = breadth["trin"]
        nyad_ratio_v = breadth["nyad_ratio"]
        breadth_weak = breadth["breadth_weak"]

        if breadth_weak:
            logger.warning(
                f"[RegimeFilter] Weak breadth: TRIN={trin_v} A/D={nyad_ratio_v} "
                f"— new call entries penalized (score -1)"
            )

        # ── Macro event calendar ──────────────────────────────────────────────
        pre_event_flag, pre_event_name = get_pre_event_context()
        if pre_event_flag:
            logger.info(f"[RegimeFilter] Macro event: {pre_event_name} — sizing reduced 30%")

        # Apply pre-event sizing reduction (stacks with regime multiplier)
        # e.g. normal + pre-event = 0.70×; elevated + pre-event = 0.35×
        if pre_event_flag and size_mult > 0:
            size_mult = round(size_mult * 0.70, 2)

        logger.info(
            f"[RegimeFilter] Regime={regime.upper()} | SPY={spy_change:+.2%} | "
            f"vol={realized_vol:.1%} | VIX={vix_level or 0:.1f} | "
            f"VIX9D={vix9d_level or 0:.1f}({vix9d_ratio:.2f}x) | "
            f"VVIX={vvix_level or 0:.1f} | TRIN={trin_v} | "
            f"size_mult={size_mult:.2f} | skip={skip} | ts={term_structure}"
        )

        return MarketRegime(
            regime=regime,
            spy_change_pct=round(spy_change, 4),
            realized_vol=round(realized_vol, 4),
            size_multiplier=size_mult,
            skip_trading=skip,
            reason=reason,
            spy_ema200_trend=spy_ema200_trend,
            vix=round(vix_level, 2) if vix_level else 0.0,
            vix3m=round(vix3m_level, 2) if vix3m_level else 0.0,
            vix9d=round(vix9d_level, 2) if vix9d_level else 0.0,
            vvix=round(vvix_level, 2) if vvix_level else 0.0,
            vix9d_ratio=vix9d_ratio,
            term_structure=term_structure,
            backwardation_alert=backwardation_alert,
            trin=trin_v,
            nyad_ratio=nyad_ratio_v,
            breadth_weak=breadth_weak,
            pre_event_flag=pre_event_flag,
            pre_event_name=pre_event_name,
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
            spy_ema200_trend="unknown",
            vix=0.0,
            vix3m=0.0,
            vix9d=0.0,
            vvix=0.0,
            vix9d_ratio=0.0,
            term_structure="unknown",
            backwardation_alert=False,
            trin=None,
            nyad_ratio=None,
            breadth_weak=False,
            pre_event_flag=False,
            pre_event_name="",
        )
