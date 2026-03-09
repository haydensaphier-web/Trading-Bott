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

import json
from typing import Optional
import anthropic
from pydantic import BaseModel
from agents.technical import TechnicalSignal
from agents.options_signals import OptionsSignal
from agents.sentiment import SentimentSignal
from agents.llm_analysis import LLMSignal
from config import config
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
        self._claude  = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self._weights = weights or _DEFAULT_WEIGHTS.copy()

    def score(
        self,
        ticker: str,
        current_price: float,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
    ) -> ScoreResult:
        """Compute weighted bull/bear score using Claude Haiku."""
        return self.score_with_context(
            ticker, current_price, tech, opts, sent, llm,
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
    ) -> ScoreResult:
        """Compute weighted bull/bear score with volatility regime and performance context."""
        tech_close  = tech.indicators.get("close", current_price)
        tech_ema50  = tech.indicators.get("ema50", current_price)
        vwap        = tech.indicators.get("vwap", current_price)
        confluences = tech.indicators.get("confluences", [])
        max_pain    = opts.max_pain or current_price

        rsi_divergence  = tech.indicators.get("rsi_divergence", "none")
        macd_divergence = tech.indicators.get("macd_divergence", "none")
        vol_regime      = tech.indicators.get("vol_regime", vol_regime)

        # Build performance sections for prompts
        perf_section = ""
        perf_user_section = ""
        loss_streak = 0
        if perf_context:
            perf_section = _build_perf_section(perf_context)
            loss_streak = perf_context.get("loss_streak", 0)
            if loss_streak >= 3:
                perf_user_section = (
                    f"\n⚠ LOSS STREAK: {loss_streak} consecutive losses. "
                    f"Be extra selective — bias toward 0.50.\n"
                )
            recent_pf = perf_context.get("profit_factor", 0)
            if recent_pf and recent_pf < 0.8:
                perf_user_section += (
                    f"  Profit factor {recent_pf:.2f} is weak — require strong confluence.\n"
                )

        if max_pain > current_price * 1.01:
            max_pain_direction = f"below price — gravitates up (max pain ${max_pain:.2f})"
        elif max_pain < current_price * 0.99:
            max_pain_direction = f"above price — gravitates down (max pain ${max_pain:.2f})"
        else:
            max_pain_direction = f"at-the-money (max pain ${max_pain:.2f})"

        user_prompt = SCORING_USER_TEMPLATE.format(
            ticker=ticker,
            current_price=current_price,
            tech_direction=tech.direction,
            tech_confidence=tech.confidence,
            ema200=tech.indicators.get("ema200", current_price),
            ema200_trend=tech.indicators.get("ema200_trend", "unknown"),
            rsi=tech.indicators.get("rsi", 50),
            macd=tech.indicators.get("macd_histogram", 0),
            price_vs_ema50="above" if tech_close > tech_ema50 else "below",
            price_vs_vwap="above" if tech.indicators.get("above_vwap", False) else "below",
            rv=tech.indicators.get("rv", 1.0),
            bottom_pattern=tech.indicators.get("bottom_pattern", "none"),
            pattern_confirmed="YES" if tech.indicators.get("pattern_confirmed") else "NO — awaiting neckline break",
            confluence_count=len(confluences),
            confluences=", ".join(confluences) if confluences else "none",
            rsi_divergence=rsi_divergence,
            macd_divergence=macd_divergence,
            vol_regime=vol_regime,
            options_strategy=opts.strategy,
            iv_rank=opts.iv_rank,
            pc_ratio=opts.put_call_ratio or "N/A",
            max_pain_direction=max_pain_direction,
            sentiment_score=sent.score,
            headline_count=sent.headline_count,
            sentiment_summary=sent.summary,
            llm_bias=llm.bias,
            llm_confidence=llm.confidence,
            llm_pattern=llm.pattern,
            llm_analysis=llm.analysis[:300],
            options_suitable=getattr(llm, "options_suitable", True),
            perf_user_section=perf_user_section,
        )

        system_prompt = SCORING_SYSTEM_TEMPLATE.format(
            w_tech=self._weights.get("technical",    0.30),
            w_opts=self._weights.get("options",      0.20),
            w_sent=self._weights.get("sentiment",    0.20),
            w_llm =self._weights.get("llm_analysis", 0.30),
            perf_section=perf_section,
        )

        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_FAST_MODEL,
                max_tokens=220,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = message.content[0].text.strip()
            from utils.json_repair import repair_json
            data = repair_json(raw)
            weights = data.get("weights", {})
            result = ScoreResult(
                score=round(float(data["score"]), 2),
                weight_technical=weights.get("technical", 0.30),
                weight_options=weights.get("options", 0.20),
                weight_sentiment=weights.get("sentiment", 0.20),
                weight_llm=weights.get("llm_analysis", 0.30),
                summary=data.get("summary", ""),
            )

            # Post-process: loss streak bias toward neutral
            if loss_streak >= 3:
                streak_above_2 = loss_streak - 2
                bias_pct = min(0.05 * streak_above_2, 0.15)
                result.score = round(result.score + (0.50 - result.score) * bias_pct, 2)

            logger.info(
                f"[ScoringAgent] {ticker}: score={result.score:.2f} | "
                f"{result.summary[:80]}"
            )
            return result

        except Exception as e:
            logger.error(f"[ScoringAgent] {ticker}: scoring failed — {e}")
            # Fallback: deterministic score from available signals
            return self._fallback_score(ticker, tech, opts, sent, llm, vol_regime, loss_streak)

    def _fallback_score(
        self,
        ticker: str,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
        vol_regime: str = "normal",
        loss_streak: int = 0,
    ) -> ScoreResult:
        """Deterministic fallback if LLM call fails."""
        tech_s = 0.5 + (tech.confidence * 0.5 if tech.direction == "bull" else
                        -tech.confidence * 0.5 if tech.direction == "bear" else 0)
        sent_s = (sent.score + 1) / 2  # -1..1 → 0..1
        llm_s  = 0.5 + (llm.confidence * 0.5 if llm.bias == "bull" else
                        -llm.confidence * 0.5 if llm.bias == "bear" else 0)
        opts_s = 0.5
        if opts.strategy == "buy_call":
            opts_s = 0.70
        elif opts.strategy == "buy_put":
            opts_s = 0.30

        w = self._weights
        score = round(
            w.get("technical",    0.30) * tech_s +
            w.get("llm_analysis", 0.30) * llm_s  +
            w.get("sentiment",    0.20) * sent_s  +
            w.get("options",      0.20) * opts_s,
            2,
        )

        # RSI extremes bonus/penalty
        rsi = tech.indicators.get("rsi", 50)
        if rsi < 25:
            score += 0.05
        elif rsi > 75:
            score -= 0.05

        # Volatility regime: pull score 20% toward neutral
        if vol_regime in ("high_vol", "extreme"):
            score = score + (0.50 - score) * 0.20

        # Loss streak: same neutral bias as LLM path
        if loss_streak >= 3:
            streak_above_2 = loss_streak - 2
            bias_pct = min(0.05 * streak_above_2, 0.15)
            score = score + (0.50 - score) * bias_pct

        score = round(score, 2)
        return ScoreResult(
            score=max(0.0, min(1.0, score)),
            summary=f"Fallback score — technical={tech.direction}, sentiment={sent.score:.2f}, llm={llm.bias}",
        )
