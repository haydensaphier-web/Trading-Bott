"""
LLM Price Action Analysis Agent
================================
Uses Claude Haiku to perform a qualitative price action analysis from raw OHLCV data.
Complements the deterministic TechnicalAgent by recognizing:
  - Candle-level patterns (hammer, engulfing, doji, etc.)
  - Narrative context (is the move a breakout, failed breakout, or consolidation?)
  - Momentum character (acceleration, deceleration, distribution)
  - Key levels from multiple timeframes
  - Single-leg options suitability assessment

Returns a directional bias (bull/bear/neutral) with confidence and key levels.
"""

from typing import Literal, Optional
import json
import pandas as pd
import anthropic
from pydantic import BaseModel
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

ANALYSIS_PROMPT = """\
You are a quantitative options trader. Analyze this daily OHLCV data for {ticker} \
and estimate the PROBABILITY of a significant directional move — not just the direction.

Recent 20-day OHLCV (oldest first, newest last):
{ohlcv_text}

Context:
- Current price: ${current_price:.2f}
- 20-day high: ${high_20:.2f} | 20-day low: ${low_20:.2f}
- 5-day avg volume: {avg_vol_5:.0f} | 20-day avg volume: {avg_vol_20:.0f}
- Relative volume today: {rv:.2f}x (>1.5 = elevated, >2.0 = surge)
- 5-day price change: {chg_5d:+.2%}
- 10-day price change: {chg_10d:+.2%}

Your task:
1. Determine the primary direction: bull, bear, or neutral
2. Estimate the probability (0.0–1.0) that this stock moves ≥3% in that direction
   within the next 10 trading days
3. Identify candle-level patterns in the last 5 bars
4. Find 3–5 key support/resistance levels
5. Assess whether buying a single-leg call or put is suitable now

Probability calibration — be conservative and discriminating:
- Ranging / no clear trend, low volume: 0.20–0.35
- Mild directional lean, moderate confirmation: 0.35–0.50
- Clear trend with volume confirmation: 0.50–0.62
- Strong momentum, breakout, multiple confirmations: 0.62–0.72
- Avoid defaulting to 0.50–0.55 for everything — that produces no signal
- A 3% move in 10 days requires roughly 0.3%/day sustained — most stocks don't do this

Respond with valid JSON only — no markdown:
{{
  "bias": "bull" | "bear" | "neutral",
  "probability": <0.0 to 1.0, probability of ≥3% move in bias direction within 10 days>,
  "analysis": "<2-3 sentences — lead with momentum character and what would need to happen for the move>",
  "key_levels": [<price1>, <price2>, <price3>],
  "pattern": "<specific pattern name or 'none'>",
  "confidence": <0.0 to 1.0, how certain you are in the probability estimate>,
  "options_suitable": true | false,
  "options_note": "<1 sentence on why call/put is or isn't suitable here>"
}}
"""


class LLMSignal(BaseModel):
    ticker: str
    bias: Literal["bull", "bear", "neutral"]
    analysis: str
    key_levels: list[float]
    pattern: str = "none"
    confidence: float = 0.5
    probability: Optional[float] = None  # P(≥3% move in bias direction within 10 days)
    options_suitable: bool = True
    options_note: str = ""


class LLMAnalysisAgent:
    def __init__(self):
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    def run(self, ticker: str, ohlcv: pd.DataFrame) -> LLMSignal:
        recent = ohlcv.tail(20).copy()

        current_price = float(recent["close"].iloc[-1])
        high_20       = float(recent["high"].max())
        low_20        = float(recent["low"].min())
        avg_vol_5     = float(recent["volume"].tail(5).mean())
        avg_vol_20    = float(recent["volume"].mean())
        rv            = avg_vol_5 / avg_vol_20 if avg_vol_20 > 0 else 1.0

        # Momentum: compare current price to 5 and 10 bars ago
        chg_5d  = (current_price / float(recent["close"].iloc[-6])  - 1) if len(recent) >= 6  else 0.0
        chg_10d = (current_price / float(recent["close"].iloc[-11]) - 1) if len(recent) >= 11 else 0.0

        ohlcv_text = self._format_ohlcv(recent)
        prompt = ANALYSIS_PROMPT.format(
            ticker=ticker,
            ohlcv_text=ohlcv_text,
            current_price=current_price,
            high_20=high_20,
            low_20=low_20,
            avg_vol_5=avg_vol_5,
            avg_vol_20=avg_vol_20,
            rv=rv,
            chg_5d=chg_5d,
            chg_10d=chg_10d,
        )

        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_FAST_MODEL,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)

            raw_prob = data.get("probability")
            probability = float(raw_prob) if raw_prob is not None else None

            signal = LLMSignal(
                ticker=ticker,
                bias=data.get("bias", "neutral"),
                analysis=data.get("analysis", ""),
                key_levels=[float(x) for x in data.get("key_levels", [])],
                pattern=data.get("pattern", "none"),
                confidence=float(data.get("confidence", 0.5)),
                probability=probability,
                options_suitable=bool(data.get("options_suitable", True)),
                options_note=data.get("options_note", ""),
            )
            prob_str = f" | p(move)={signal.probability:.2f}" if signal.probability is not None else ""
            logger.info(
                f"[LLMAnalysisAgent] {ticker}: {signal.bias} ({signal.confidence:.2f})"
                f"{prob_str} | pattern={signal.pattern} | options_suitable={signal.options_suitable}"
            )
            return signal

        except Exception as e:
            logger.error(f"[LLMAnalysisAgent] Analysis failed for {ticker}: {e}")
            return LLMSignal(
                ticker=ticker,
                bias="neutral",
                analysis=f"Analysis failed: {e}",
                key_levels=[current_price],
                confidence=0.0,
            )

    def _format_ohlcv(self, df: pd.DataFrame) -> str:
        lines = ["Date        | Open    | High    | Low     | Close   | Volume    | Change"]
        lines.append("-" * 75)
        prev_close = None
        for idx, row in df.iterrows():
            dt     = str(idx)[:10]
            chg    = f"{(row['close']/prev_close-1):+.2%}" if prev_close else "  —  "
            lines.append(
                f"{dt} | {row['open']:7.2f} | {row['high']:7.2f} | "
                f"{row['low']:7.2f} | {row['close']:7.2f} | {int(row['volume']):>9} | {chg}"
            )
            prev_close = row["close"]
        return "\n".join(lines)
