"""
Order Flow Analysis Agent
=========================
Deterministic order flow signals tailored for single-leg options trading
(buy_call / buy_put only). No LLM — pure quantitative computation.

Signals computed:
  1. Gamma Exposure (GEX)
       Net dealer gamma across the chain. Negative GEX = dealers net short gamma
       → they delta-hedge in the price direction → amplifies moves → GOOD for
       long option buyers. Positive GEX = moves dampened → bad for option buyers.
       GEX flip level = zero-cross of per-strike GEX profile (key level to watch).

  2. Net Delta Open Interest (DEX)
       Delta-weighted OI skew. Positive = market positioned net-long (bullish).
       More informative than raw P/C ratio (corrects for delta differences).

  3. Options Premium Flow Imbalance
       Dollar value flowing into calls vs puts today (using daily-bar volume).
       Reveals actual money direction vs stale OI-based P/C ratios.
       flow_imbalance ∈ [-1, +1]: +1 = 100% call-flow, -1 = 100% put-flow.

  4. Intraday Bar Aggression
       Where did price close relative to the day's range?
       Exponentially-weighted over last 5 days. Score 0–1 (1 = pure buying).
       Proxy for institutional order flow on the stock itself.

  5. Composite direction/confidence
       Votes from all 4 sub-signals → direction + confidence.

Regime integration:
  normal  → flow imbalance threshold ±0.15 (loose)
  elevated → threshold ±0.25 (require stronger conviction)
  crisis  → threshold ±0.30 for calls, ±0.10 for puts (only bearish flow counts)

Usage:
  signal = OrderFlowAgent().run(ticker, chain, current_price, ohlcv, regime)
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Regime-aware flow imbalance thresholds ────────────────────────────────────
# flow_imbalance = (call_flow - put_flow) / total, range -1..+1
# Only count as a signal if |imbalance - 0| exceeds threshold
_FLOW_THRESHOLD = {
    "normal":   0.15,   # 57.5% call / 42.5% put split minimum
    "elevated": 0.25,   # 62.5%/37.5% — require stronger conviction
    "crisis":   0.30,   # 65%/35% — only overwhelming flow counts
}

# In crisis regime, suppress call signals (selling pressure dominates)
_CRISIS_SUPPRESS_CALLS = True


class OrderFlowSignal(BaseModel):
    ticker: str
    direction: Literal["bull", "bear", "neutral"] = "neutral"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    # ── Gamma Exposure ────────────────────────────────────────────────────────
    gex_total: Optional[float] = None       # positive = dealers net long gamma (dampens)
    gex_flip_price: Optional[float] = None  # strike where GEX profile crosses zero
    gex_regime: str = "unknown"             # "positive" | "negative" | "neutral"

    # ── Net Delta OI ──────────────────────────────────────────────────────────
    net_delta_oi: Optional[float] = None    # positive = market positioned long
    dex_directional: str = "neutral"        # "bull" | "bear" | "neutral"

    # ── Premium Flow ──────────────────────────────────────────────────────────
    call_premium_flow: Optional[float] = None   # USD thousands
    put_premium_flow: Optional[float] = None    # USD thousands
    flow_imbalance: Optional[float] = None      # -1 to +1
    flow_available: bool = False                 # volume data available?

    # ── Bar Aggression ────────────────────────────────────────────────────────
    bar_aggression: float = 0.5    # 0=pure selling, 1=pure buying, 0.5=neutral

    # ── Regime ────────────────────────────────────────────────────────────────
    regime: str = "normal"
    regime_threshold_met: bool = False  # did flow pass the regime-adjusted threshold?

    reasoning: str = ""


class OrderFlowAgent:
    """
    Deterministic order flow analyzer for single-leg options trading.
    Runs in Tier 1 (parallel with TechnicalAgent and OptionsSignalsAgent).
    No LLM calls. Falls back gracefully when data is unavailable.
    """

    def run(
        self,
        ticker: str,
        chain: pd.DataFrame,
        current_price: float,
        ohlcv: Optional[pd.DataFrame] = None,
        regime: str = "normal",
    ) -> OrderFlowSignal:
        """
        Compute order flow signals from chain + OHLCV.

        Parameters
        ----------
        ticker        : stock symbol
        chain         : options chain DataFrame from OptionsChainClient.get_chain()
                        Expected columns: symbol, type, strike, open_interest,
                        delta, gamma, bid, ask, volume (optional)
        current_price : latest underlying price
        ohlcv         : 60-day daily OHLCV DataFrame (open, high, low, close, volume)
        regime        : market regime "normal" | "elevated" | "crisis"
        """
        if chain.empty:
            return OrderFlowSignal(
                ticker=ticker,
                regime=regime,
                reasoning="No options chain data — order flow unavailable",
            )

        calls = chain[chain["type"] == "call"].copy()
        puts  = chain[chain["type"] == "put"].copy()

        # ── 1. Gamma Exposure (GEX) ───────────────────────────────────────────
        gex_total, gex_flip, gex_regime = self._compute_gex(calls, puts, current_price)

        # ── 2. Net Delta OI (DEX) ─────────────────────────────────────────────
        net_dex, dex_dir = self._compute_dex(calls, puts)

        # ── 3. Premium Flow Imbalance ─────────────────────────────────────────
        call_flow, put_flow, flow_imbalance, flow_available = self._compute_premium_flow(
            calls, puts
        )

        # ── 4. Bar Aggression ─────────────────────────────────────────────────
        bar_aggression = self._compute_bar_aggression(ohlcv)

        # ── 5. Regime-adjusted threshold check ───────────────────────────────
        threshold = _FLOW_THRESHOLD.get(regime, 0.15)
        regime_threshold_met = (
            flow_available and flow_imbalance is not None
            and abs(flow_imbalance) >= threshold
        )

        # ── 6. Composite signal synthesis ─────────────────────────────────────
        direction, confidence, reasoning = self._synthesize(
            ticker=ticker,
            current_price=current_price,
            gex_total=gex_total,
            gex_flip=gex_flip,
            gex_regime=gex_regime,
            net_dex=net_dex,
            dex_dir=dex_dir,
            flow_imbalance=flow_imbalance,
            flow_available=flow_available,
            bar_aggression=bar_aggression,
            regime=regime,
            threshold=threshold,
            regime_threshold_met=regime_threshold_met,
        )

        logger.info(
            f"[OrderFlow] {ticker}: {direction}({confidence:.0%}) | "
            f"GEX={gex_total:.0f}({gex_regime}) | "
            f"DEX={net_dex:.0f}({dex_dir}) | "
            f"flow={flow_imbalance:.2f}" if flow_imbalance is not None else
            f"[OrderFlow] {ticker}: {direction}({confidence:.0%}) | "
            f"GEX={gex_total}({gex_regime}) | flow=N/A"
        )

        return OrderFlowSignal(
            ticker=ticker,
            direction=direction,
            confidence=round(confidence, 4),
            gex_total=round(gex_total, 0) if gex_total is not None else None,
            gex_flip_price=round(gex_flip, 2) if gex_flip is not None else None,
            gex_regime=gex_regime,
            net_delta_oi=round(net_dex, 0) if net_dex is not None else None,
            dex_directional=dex_dir,
            call_premium_flow=round(call_flow / 1000, 1) if call_flow else None,
            put_premium_flow=round(put_flow / 1000, 1) if put_flow else None,
            flow_imbalance=round(flow_imbalance, 4) if flow_imbalance is not None else None,
            flow_available=flow_available,
            bar_aggression=round(bar_aggression, 4),
            regime=regime,
            regime_threshold_met=regime_threshold_met,
            reasoning=reasoning,
        )

    # ── GEX ──────────────────────────────────────────────────────────────────

    def _compute_gex(
        self,
        calls: pd.DataFrame,
        puts: pd.DataFrame,
        current_price: float,
    ) -> tuple[float, Optional[float], str]:
        """
        Dealer-centric Gamma Exposure.

        Formula (from dealer perspective, assuming retail buys options):
          GEX = Σ(call_gamma × call_OI × 100) - Σ(put_gamma × put_OI × 100)

        Positive GEX → dealers net long gamma → they DAMPEN moves
                       (sell into rallies, buy dips to delta-hedge)
                       → BAD for long option buyers
        Negative GEX → dealers net short gamma → they AMPLIFY moves
                       (buy into rallies, sell dips to delta-hedge)
                       → GOOD for long option buyers

        GEX flip level = strike where per-strike GEX profile crosses zero.
        Price approaching the flip level from below → resistance (dealers switch
        from amplifying to dampening behavior).
        """
        call_gamma = calls["gamma"].fillna(0)
        call_oi    = calls["open_interest"].fillna(0)
        put_gamma  = puts["gamma"].fillna(0)
        put_oi     = puts["open_interest"].fillna(0)

        call_gex = (call_gamma * call_oi * 100).sum()
        put_gex  = (put_gamma  * put_oi  * 100).sum()
        total_gex = float(call_gex - put_gex)

        # Classify regime
        if abs(total_gex) < 1:
            gex_regime = "neutral"
        elif total_gex > 0:
            gex_regime = "positive"   # dealers long gamma → dampens
        else:
            gex_regime = "negative"   # dealers short gamma → amplifies

        # GEX flip price — strike where cumulative GEX crosses zero
        gex_flip = self._find_gex_flip(calls, puts, current_price)

        return total_gex, gex_flip, gex_regime

    @staticmethod
    def _find_gex_flip(
        calls: pd.DataFrame,
        puts: pd.DataFrame,
        current_price: float,
    ) -> Optional[float]:
        """
        Find the strike price closest to the zero crossing of the GEX profile.
        The GEX flip is a key support/resistance level — it's where dealer
        hedging pressure reverses direction.
        """
        all_strikes = sorted(
            set(calls["strike"].tolist()) | set(puts["strike"].tolist())
        )
        if len(all_strikes) < 3:
            return None

        gex_by_strike = {}
        for strike in all_strikes:
            c = calls[calls["strike"] == strike]
            p = puts[puts["strike"] == strike]
            c_gex = float((c["gamma"].fillna(0) * c["open_interest"].fillna(0) * 100).sum())
            p_gex = float((p["gamma"].fillna(0) * p["open_interest"].fillna(0) * 100).sum())
            gex_by_strike[strike] = c_gex - p_gex

        # Find zero crossing nearest to current price
        sorted_strikes = sorted(gex_by_strike.keys())
        prev_gex   = None
        best_flip  = None
        best_dist  = float("inf")
        for s in sorted_strikes:
            g = gex_by_strike[s]
            if prev_gex is not None and prev_gex * g < 0:
                # Zero crossing between prev and s
                flip = (s + prev_s) / 2
                dist = abs(flip - current_price)
                if dist < best_dist:
                    best_dist = dist
                    best_flip = flip
            prev_gex = g
            prev_s   = s

        return best_flip

    # ── DEX ───────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_dex(
        calls: pd.DataFrame,
        puts: pd.DataFrame,
    ) -> tuple[float, str]:
        """
        Net Delta Open Interest (DEX).

        Measures where the market is positioned directionally:
          DEX = Σ(call_delta × call_OI) - Σ(|put_delta| × put_OI)

        Positive DEX → market positioned net long (bullish bias)
        Negative DEX → market positioned net short (bearish bias)

        This improves on raw P/C OI ratio by correcting for delta:
          a deep ITM call has 10x the directional exposure of an OTM call
          with the same OI, but raw P/C treats them equally.
        """
        call_delta = calls["delta"].fillna(0.3)
        call_oi    = calls["open_interest"].fillna(0)
        put_delta  = puts["delta"].fillna(-0.3).abs()
        put_oi     = puts["open_interest"].fillna(0)

        call_dex = float((call_delta * call_oi).sum())
        put_dex  = float((put_delta  * put_oi).sum())
        net_dex  = call_dex - put_dex

        if abs(net_dex) < 100:
            dex_dir = "neutral"
        elif net_dex > 0:
            dex_dir = "bull"
        else:
            dex_dir = "bear"

        return net_dex, dex_dir

    # ── Premium Flow ──────────────────────────────────────────────────────────

    @staticmethod
    def _compute_premium_flow(
        calls: pd.DataFrame,
        puts: pd.DataFrame,
    ) -> tuple[float, float, Optional[float], bool]:
        """
        Dollar-value premium flow: calls vs puts today.

        Uses daily_bar volume (today's option volume) × midpoint price.
        This is the key distinction from OI-based P/C: OI reflects cumulative
        historical positioning; flow reflects TODAY's money direction.

        High call flow on a bullish day = smart money betting up.
        High put flow on a bearish day = smart money hedging down.
        """
        has_volume = (
            "volume" in calls.columns
            and calls["volume"].sum() > 0
        )

        if not has_volume:
            return 0.0, 0.0, None, False

        call_mid = (calls["bid"].fillna(0) + calls["ask"].fillna(0)) / 2
        put_mid  = (puts["bid"].fillna(0)  + puts["ask"].fillna(0))  / 2

        call_vol = calls.get("volume", pd.Series(0, index=calls.index)).fillna(0)
        put_vol  = puts.get("volume",  pd.Series(0, index=puts.index)).fillna(0)

        call_flow = float((call_vol * call_mid * 100).sum())
        put_flow  = float((put_vol  * put_mid  * 100).sum())
        total     = call_flow + put_flow

        if total < 1000:  # less than $1k total — not meaningful
            return call_flow, put_flow, None, False

        imbalance = (call_flow - put_flow) / total  # -1 to +1
        return call_flow, put_flow, imbalance, True

    # ── Bar Aggression ────────────────────────────────────────────────────────

    @staticmethod
    def _compute_bar_aggression(ohlcv: Optional[pd.DataFrame]) -> float:
        """
        Intraday bar location = (close - low) / (high - low).

        Measures where price settled relative to the day's range.
        1.0 = closed at the high (maximum buying pressure)
        0.0 = closed at the low  (maximum selling pressure)
        0.5 = closed mid-range   (indecision)

        Exponentially weighted over last 5 days (most recent gets 3x weight).
        This proxies order flow on the underlying — institutions tend to
        accumulate near highs (high aggression) and distribute near lows.
        """
        if ohlcv is None or len(ohlcv) < 2:
            return 0.5

        recent = ohlcv.tail(5).copy()
        high  = recent["high"].values
        low   = recent["low"].values
        close = recent["close"].values

        ranges = high - low
        # Avoid division by zero on inside days
        location = np.where(
            ranges > 0,
            (close - low) / ranges,
            0.5,
        )

        # Exponential weights: [0.10, 0.15, 0.20, 0.25, 0.30] most recent = 0.30
        n = len(location)
        raw_weights = np.linspace(1, 3, n)
        weights = raw_weights / raw_weights.sum()
        return float(np.dot(location, weights))

    # ── Synthesis ─────────────────────────────────────────────────────────────

    def _synthesize(
        self,
        ticker: str,
        current_price: float,
        gex_total: float,
        gex_flip: Optional[float],
        gex_regime: str,
        net_dex: float,
        dex_dir: str,
        flow_imbalance: Optional[float],
        flow_available: bool,
        bar_aggression: float,
        regime: str,
        threshold: float,
        regime_threshold_met: bool,
    ) -> tuple[str, float, str]:
        """
        Aggregate sub-signals into direction + confidence using a vote system.

        Vote weights (total possible = 10.0 bull or 10.0 bear):
          Premium flow      : ±4.0 (most reliable, real $$ direction)
          Bar aggression    : ±2.0 (underlying stock pressure)
          DEX direction     : ±2.0 (structural delta positioning)
          GEX regime        : ±1.5 (amplification environment context)
          GEX flip proximity: ±0.5 (local support/resistance)

        Crisis regime: call votes capped at 3.0 (selling environment, don't fight tape)
        """
        bull_votes = 0.0
        bear_votes = 0.0
        notes      = []

        # ── Flow imbalance (most important: 4.0 pts) ───────────────────────
        if flow_available and flow_imbalance is not None:
            if regime_threshold_met:
                if flow_imbalance > 0:
                    bull_votes += 4.0
                    notes.append(f"Call flow dominant ({flow_imbalance:+.2f})")
                else:
                    bear_votes += 4.0
                    notes.append(f"Put flow dominant ({flow_imbalance:+.2f})")
            else:
                scaled = abs(flow_imbalance) / threshold * 2.0  # partial credit
                if flow_imbalance > 0:
                    bull_votes += scaled
                    notes.append(f"Mild call flow ({flow_imbalance:+.2f}, below threshold {threshold:.2f})")
                else:
                    bear_votes += scaled
                    notes.append(f"Mild put flow ({flow_imbalance:+.2f}, below threshold {threshold:.2f})")
        else:
            notes.append("Volume data unavailable — flow signal absent")

        # ── Bar aggression (2.0 pts) ────────────────────────────────────────
        if bar_aggression > 0.70:
            bull_votes += 2.0
            notes.append(f"Strong buy aggression (bar location {bar_aggression:.2f})")
        elif bar_aggression > 0.60:
            bull_votes += 1.0
            notes.append(f"Mild buy aggression (bar location {bar_aggression:.2f})")
        elif bar_aggression < 0.30:
            bear_votes += 2.0
            notes.append(f"Strong sell aggression (bar location {bar_aggression:.2f})")
        elif bar_aggression < 0.40:
            bear_votes += 1.0
            notes.append(f"Mild sell aggression (bar location {bar_aggression:.2f})")
        else:
            notes.append(f"Neutral bar aggression ({bar_aggression:.2f})")

        # ── DEX direction (2.0 pts) ─────────────────────────────────────────
        if dex_dir == "bull":
            bull_votes += 2.0
            notes.append(f"Net bullish delta positioning (DEX={net_dex:.0f})")
        elif dex_dir == "bear":
            bear_votes += 2.0
            notes.append(f"Net bearish delta positioning (DEX={net_dex:.0f})")

        # ── GEX regime (1.5 pts) ───────────────────────────────────────────
        # Negative GEX = dealers short gamma = moves amplified = GOOD for buyers
        # Positive GEX = dealers long gamma = moves dampened = BAD for buyers
        if gex_regime == "negative":
            # Amplification helps whichever direction is winning
            if bull_votes > bear_votes:
                bull_votes += 1.5
            else:
                bear_votes += 1.5
            notes.append(f"Negative GEX ({gex_total:.0f}) — moves amplified, favors directional buyers")
        elif gex_regime == "positive":
            # Dampening hurts option buyers regardless of direction
            # Slightly reduce conviction
            bull_votes *= 0.85
            bear_votes *= 0.85
            notes.append(f"Positive GEX ({gex_total:.0f}) — moves dampened, reduces option buyer edge")

        # ── GEX flip proximity (0.5 pts) ────────────────────────────────────
        if gex_flip is not None:
            flip_pct = (gex_flip - current_price) / current_price
            if 0 < flip_pct < 0.02:
                # Flip just above: resistance zone, slightly bearish
                bear_votes += 0.5
                notes.append(f"GEX flip at ${gex_flip:.2f} just above price (+{flip_pct:.1%}) — resistance")
            elif -0.02 < flip_pct < 0:
                # Flip just below: support zone, slightly bullish
                bull_votes += 0.5
                notes.append(f"GEX flip at ${gex_flip:.2f} just below price ({flip_pct:.1%}) — support")
            else:
                notes.append(f"GEX flip at ${gex_flip:.2f} ({flip_pct:+.1%} from price)")

        # ── Crisis regime: suppress calls ──────────────────────────────────
        if regime == "crisis" and _CRISIS_SUPPRESS_CALLS:
            bull_votes = min(bull_votes, 3.0)
            notes.append("Crisis regime: call conviction capped")

        # ── Direction determination ─────────────────────────────────────────
        max_votes = 10.0
        net_votes = bull_votes - bear_votes

        if abs(net_votes) < 1.5:
            direction  = "neutral"
            confidence = 0.0
        elif net_votes > 0:
            direction  = "bull"
            confidence = min(bull_votes / max_votes, 1.0)
        else:
            direction  = "bear"
            confidence = min(bear_votes / max_votes, 1.0)

        reasoning = (
            f"OrderFlow {direction.upper()} ({confidence:.0%}) | "
            + " | ".join(notes)
        )
        return direction, confidence, reasoning
