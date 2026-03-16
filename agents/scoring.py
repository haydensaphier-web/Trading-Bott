"""
Scoring Agent
=============
Uses Claude Haiku to compute a weighted bull/bear conviction score (0.00-1.00)
from all 4 analytical sub-agent signals.

  0.00 = extreme bearish conviction
  0.50 = neutral / no clear direction
  1.00 = extreme bullish conviction

LLM determines the weighting — it considers which signals are most reliable
given current market context (e.g. high-IV environments weight technicals
more than sentiment; strong patterns get elevated weight over RSI alone).

Returns:
  score   : float 0.00-1.00
  weights : per-agent contribution breakdown
  summary : 1-2 sentence plain-English explanation
"""

from typing import TYPE_CHECKING, Optional
from pydantic import BaseModel
from agents.technical import TechnicalSignal
from agents.options_signals import OptionsSignal
from agents.sentiment import SentimentSignal
from agents.llm_analysis import LLMSignal
if TYPE_CHECKING:
    from agents.orderflow import OrderFlowSignal
from utils.logger import get_logger

logger = get_logger(__name__)

# Default weights used when tracker has no history yet
_DEFAULT_WEIGHTS = {
    "technical":    0.30,
    "options":      0.20,
    "sentiment":    0.20,
    "llm_analysis": 0.30,
}


def _build_perf_section(ctx: dict) -> str:
    trades = ctx.get("all_time_trades", 0)
    if trades < 5:
        return ""
    wr = ctx.get("all_time_winrate", 0) * 100
    pf = ctx.get("profit_factor", 0)
    s = f"\n━━━ RECENT PERFORMANCE ━━━\n  Win rate: {wr:.0f}% ({trades} trades)\n  Profit factor: {pf:.2f}\n"
    if wr < 40:
        s += "  ⚠ LOW WIN RATE — be MORE selective. Require 3+ confluences.\n"
    regime = ctx.get("regime", "neutral")
    if regime != "neutral":
        s += f"  Regime: {regime}\n"
    return s


SCORING_SYSTEM_TEMPLATE = """\
You are a quantitative trading signal scorer. Compute a bull/bear conviction score (0.00–1.00).

  0.00 = maximum bearish conviction
  0.50 = neutral / no clear edge
  1.00 = maximum bullish conviction

━━━ PRIMARY FACTOR: EMA200 TREND (most important single input) ━━━
  Price ABOVE EMA200 = structural uptrend  → bias score bullish by at least +0.15
  Price BELOW EMA200 = structural downtrend → bias score bearish by at least +0.15
  Never give a score > 0.60 for a buy_call signal when price is below EMA200.
  Never give a score < 0.40 for a buy_put signal when price is above EMA200.

━━━ PATTERN CONFIRMATION (second most important) ━━━
  CONFIRMED (price above neckline) = strong signal — treat as major confluence
  PENDING   (price below neckline) = weak signal  — treat as potential only, minimal weight
  A pending pattern must NOT score the same as a confirmed one.

━━━ VOLATILITY REGIME ━━━
  In high_vol or extreme regimes, require 1 additional confluence before trading.
  Bias the score toward 0.50 (reduce conviction) in volatile markets.
  RSI/MACD divergence detected → strong reversal signal, weight technical heavily
{perf_section}
━━━ CURRENT ADAPTIVE WEIGHTS (learned from past outcomes — follow closely) ━━━
  LLM Price Action : {w_llm:.0%}
  Technical        : {w_tech:.0%}
  Sentiment        : {w_sent:.0%}
  Options Signals  : {w_opts:.0%}

Fine-tune weights based on signal quality:
  - Sentiment < 3 headlines → reduce sentiment weight by half
  - IV rank > 60 → reduce options weight (premium distortion)
  - RSI extreme (< 25 or > 75) → increase technical weight
  - LLM confidence > 75% → increase LLM weight modestly
  - Relative volume > 1.5x → increase technical weight (volume confirms)
  - LLM says options_suitable=False → cap score at 0.45 (bull) or 0.55 (bear) max
  - PENDING pattern with no volume confirmation → do not boost score

Respond with valid JSON only — no markdown:
{{
  "score": <float 0.00-1.00>,
  "weights": {{
    "technical": <float 0.0-1.0>,
    "options": <float 0.0-1.0>,
    "sentiment": <float 0.0-1.0>,
    "llm_analysis": <float 0.0-1.0>
  }},
  "summary": "<1-2 sentence explanation — lead with EMA200 trend and pattern status>"
}}
"""

SCORING_USER_TEMPLATE = """\
Ticker: {ticker}
Current Price: ${current_price:.2f}

=== SUB-AGENT SIGNALS ===

[1] Technical Analysis:
  Direction: {tech_direction} | Confidence: {tech_confidence:.0%}
  EMA200 Trend: {ema200_trend} (price ${current_price:.2f} vs EMA200 ${ema200:.2f})
  RSI={rsi:.1f} | MACD hist={macd:.4f}
  Price vs EMA50: {price_vs_ema50} | Price vs VWAP: {price_vs_vwap}
  Relative Volume: {rv:.2f}x avg (>1.5 = elevated, volume confirms direction)
  Pattern: {bottom_pattern} | Confirmed: {pattern_confirmed}
  Confluences ({confluence_count}): {confluences}
  RSI Divergence: {rsi_divergence} | MACD Divergence: {macd_divergence}
  Volatility Regime: {vol_regime}

[2] Options Signals:
  Strategy: {options_strategy} | IV Rank: {iv_rank:.1f}
  Put/Call Ratio: {pc_ratio}
  Max Pain vs Price: {max_pain_direction}

[3] Sentiment:
  Score: {sentiment_score:.2f} (-1=bearish, 0=neutral, 1=bullish)
  Headlines: {headline_count}
  Summary: {sentiment_summary}

[4] LLM Price Action:
  Bias: {llm_bias} | Confidence: {llm_confidence:.0%}
  Pattern: {llm_pattern}
  Analysis: {llm_analysis}
  Options Suitable: {options_suitable}

{perf_user_section}
Compute the bull/bear score now.
"""


class ScoreResult(BaseModel):
    score: float                      # 0.00-1.00
    weight_technical: float = 0.30
    weight_options: float   = 0.20
    weight_sentiment: float = 0.20
    weight_llm: float       = 0.30
    summary: str = ""


class ScoringAgent:
    def __init__(self, weights: Optional[dict] = None):
        self._weights = weights or _DEFAULT_WEIGHTS.copy()

    def score(
        self,
        ticker: str,
        current_price: float,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
        flow: "Optional[OrderFlowSignal]" = None,
    ) -> ScoreResult:
        """Compute weighted bull/bear score using Claude Haiku."""
        return self.score_with_context(
            ticker, current_price, tech, opts, sent, llm, flow=flow,
        )

    def score_with_context(
        self,
        ticker: str,
        current_price: float,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
        vol_regime: str = "normal",
        perf_context: dict | None = None,
        flow: "Optional[OrderFlowSignal]" = None,
    ) -> ScoreResult:
        """
        Compute bull/bear score deterministically from weighted agent signals.
        Uses LLM only for the summary explanation, not the score itself.
        This avoids LLM rounding bias (scores always landing on even numbers).
        """
        vol_regime = tech.indicators.get("vol_regime", vol_regime)
        loss_streak = perf_context.get("loss_streak", 0) if perf_context else 0

        # ── Deterministic score from weighted agent signals ────────────────
        score, component_scores = self._compute_deterministic_score(
            tech, opts, sent, llm, vol_regime, loss_streak, flow=flow,
        )

        # ── Deterministic summary (no LLM call — score is already computed) ──
        summary = self._build_summary(ticker, current_price, tech, opts, sent, llm, score)

        result = ScoreResult(
            score=score,
            weight_technical=self._weights.get("technical", 0.30),
            weight_options=self._weights.get("options", 0.20),
            weight_sentiment=self._weights.get("sentiment", 0.20),
            weight_llm=self._weights.get("llm_analysis", 0.30),
            summary=summary,
        )

        logger.info(
            f"[ScoringAgent] {ticker}: score={result.score:.4f} | "
            f"tech={component_scores['technical']:.3f} sent={component_scores['sentiment']:.3f} "
            f"llm={component_scores['llm_analysis']:.3f} opts={component_scores['options']:.3f} | "
            f"{result.summary[:80]}"
        )
        return result

    def _compute_deterministic_score(
        self,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
        vol_regime: str,
        loss_streak: int,
        flow: "Optional[OrderFlowSignal]" = None,
    ) -> tuple[float, dict]:
        """
        Deterministic bull/bear score from weighted agent signals.
        Returns (score, component_scores_dict).

        Each agent maps to 0.0-1.0 where 0.0=max bear, 0.5=neutral, 1.0=max bull.
        """
        w = self._weights

        # ── Technical component (confidence-weighted) ──────────────────────
        tech_s = 0.5
        if tech.direction == "bull":
            tech_s = 0.5 + tech.confidence * 0.5
        elif tech.direction == "bear":
            tech_s = 0.5 - tech.confidence * 0.5

        # RSI extremes push score further
        rsi = tech.indicators.get("rsi", 50)
        if rsi < 25:
            tech_s = min(tech_s + 0.08, 1.0)   # oversold → bullish bias
        elif rsi > 75:
            tech_s = max(tech_s - 0.08, 0.0)   # overbought → bearish bias

        # Divergence bonus (strong reversal signal)
        rsi_div = tech.indicators.get("rsi_divergence", "none")
        macd_div = tech.indicators.get("macd_divergence", "none")
        if rsi_div == "bullish" or macd_div == "bullish":
            tech_s = min(tech_s + 0.06, 1.0)
        elif rsi_div == "bearish" or macd_div == "bearish":
            tech_s = max(tech_s - 0.06, 0.0)

        # Confluence count bonus — more confluences = stronger signal
        confluences = tech.indicators.get("confluences", [])
        conf_bonus = min(len(confluences) * 0.015, 0.06)
        if tech.direction == "bull":
            tech_s = min(tech_s + conf_bonus, 1.0)
        elif tech.direction == "bear":
            tech_s = max(tech_s - conf_bonus, 0.0)

        # Relative volume confirmation
        rv = tech.indicators.get("rv", 1.0)
        if rv > 1.5:
            # Volume confirms direction — push further from 0.5
            tech_s = tech_s + (tech_s - 0.5) * 0.1

        # ── EMA200 structural bias (most important single factor) ──────────
        ema200 = tech.indicators.get("ema200")
        close = tech.indicators.get("close")
        ema200_bias = 0.0
        if ema200 and close:
            if close > ema200:
                ema200_bias = 0.15   # structural uptrend
            else:
                ema200_bias = -0.15  # structural downtrend

        # ── Sentiment component ────────────────────────────────────────────
        sent_s = (sent.score + 1.0) / 2.0  # -1..1 → 0..1
        # Low headline count → pull toward neutral (less reliable)
        if sent.headline_count < 3:
            sent_s = sent_s + (0.5 - sent_s) * 0.5

        # ── LLM analysis component (confidence-weighted) ──────────────────
        llm_s = 0.5
        if llm.bias == "bull":
            llm_s = 0.5 + llm.confidence * 0.5
        elif llm.bias == "bear":
            llm_s = 0.5 - llm.confidence * 0.5

        # LLM says options not suitable → cap conviction
        if not getattr(llm, "options_suitable", True):
            llm_s = llm_s * 0.7 + 0.5 * 0.3  # pull 30% toward neutral

        # ── Options component ──────────────────────────────────────────────
        opts_s = 0.5
        if opts.strategy == "buy_call":
            opts_s = 0.70
        elif opts.strategy == "buy_put":
            opts_s = 0.30
        # High IV rank → pull toward neutral (premium distortion)
        if opts.iv_rank is not None and opts.iv_rank > 60:
            opts_s = opts_s + (0.5 - opts_s) * 0.3

        # ── Weighted combination ───────────────────────────────────────────
        component_scores = {
            "technical": tech_s,
            "sentiment": sent_s,
            "llm_analysis": llm_s,
            "options": opts_s,
        }
        score = (
            w.get("technical", 0.30) * tech_s
            + w.get("sentiment", 0.20) * sent_s
            + w.get("llm_analysis", 0.30) * llm_s
            + w.get("options", 0.20) * opts_s
        )

        # Apply EMA200 structural bias
        score += ema200_bias

        # ── Pattern confirmation adjustment ────────────────────────────────
        pattern = tech.indicators.get("bottom_pattern", "none")
        confirmed = tech.indicators.get("pattern_confirmed", False)
        if pattern != "none":
            if confirmed:
                # Confirmed pattern = strong bullish signal
                score = min(score + 0.05, 1.0)
            else:
                # Pending pattern = weak, pull toward neutral
                score = score + (0.5 - score) * 0.05

        # ── Volatility regime dampening ────────────────────────────────────
        if vol_regime in ("high_vol", "extreme"):
            score = score + (0.50 - score) * 0.20

        # ── Loss streak → bias toward neutral (be more selective) ──────────
        if loss_streak >= 3:
            streak_above_2 = loss_streak - 2
            bias_pct = min(0.05 * streak_above_2, 0.15)
            score = score + (0.50 - score) * bias_pct

        # ── Order flow modifier ─────────────────────────────────────────────
        # Flow acts as a confirmation/contradiction overlay (max ±0.10).
        # Regime-aware: in elevated/crisis, only confirmed flow counts.
        # GEX regime: negative GEX (amplifies moves) strengthens flow signal.
        if flow and flow.direction != "neutral":
            trade_direction = "bull" if score > 0.5 else "bear"
            flow_matches = flow.direction == trade_direction

            # Base modifier from flow confidence
            base_modifier = flow.confidence * 0.08  # 0–0.08

            # GEX amplification bonus: negative GEX = moves amplified = edge stronger
            if flow.gex_regime == "negative":
                base_modifier = min(base_modifier + 0.02, 0.10)

            # Only apply if regime threshold met (elevated/crisis require stronger flow)
            if flow.regime_threshold_met:
                if flow_matches:
                    score += base_modifier    # flow confirms → boost conviction
                else:
                    score -= base_modifier    # flow contradicts → reduce conviction
            elif flow.flow_available and flow.flow_imbalance is not None:
                # Sub-threshold: apply 40% of modifier (partial confirmation)
                partial = base_modifier * 0.40
                if flow_matches:
                    score += partial
                else:
                    score -= partial

        score = round(max(0.0, min(1.0, score)), 4)
        return score, component_scores

    def _build_summary(
        self,
        ticker: str,
        current_price: float,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
        score: float,
    ) -> str:
        """Build a deterministic score summary — no LLM call needed."""
        ema200 = tech.indicators.get("ema200", current_price)
        ema_trend = "above" if current_price > ema200 else "below"
        pattern = tech.indicators.get("bottom_pattern", "none")
        confirmed = tech.indicators.get("pattern_confirmed", False)
        confluences = tech.indicators.get("confluences", [])

        parts = [
            f"Price ${current_price:.2f} {ema_trend} EMA200 ${ema200:.2f}.",
            f"Tech={tech.direction}({tech.confidence:.0%})",
            f"LLM={llm.bias}({llm.confidence:.0%})",
            f"opts={opts.strategy}",
            f"sent={sent.score:+.2f}",
        ]
        if pattern != "none":
            parts.append(f"pattern={pattern}({'confirmed' if confirmed else 'pending'})")
        if confluences:
            parts.append(f"confluences={len(confluences)}")

        return " | ".join(parts)
