"""
Dynamically selects the most volatile sector and returns a focused watchlist.
Runs once before each morning scan to update the active ticker list.
"""
import json
import anthropic
from pydantic import BaseModel
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

SECTOR_PROMPT = """\
You are a quant strategist selecting the optimal sector for single-leg options trading \
(long calls or long puts only — no spreads) over the next 7-14 days.

Criteria for selection (in order of importance):
1. DIRECTIONAL CLARITY — sector must have a clear bull or bear bias, not choppy/sideways
2. CATALYST PRESENCE — upcoming earnings, macro data, policy decisions, regulatory events
3. OPTIONS LIQUIDITY — sector must have tickers with high open interest, tight bid/ask spreads
4. VOLATILITY EXPECTATION — elevated but not extreme IV (we buy premium, so IV < 80 rank)
5. TREND ALIGNMENT — prefer sectors with clear EMA structure (trending, not ranging)

Select 5 tickers that are:
- Highly liquid and optionable (S&P 500 components or major sector ETFs preferred)
- Currently trading with clear directional bias and upcoming catalysts
- Avoid tickers near earnings if IV is already elevated (we'd be paying too much premium)

CRITICAL: Use official US exchange ticker symbols only (e.g. NVDA, AVGO, INTC, MSFT, TSLA).
Do NOT use company names, full names, or non-US symbols. Each ticker must be a valid Alpaca-tradable symbol.

Respond with valid JSON only:
{
  "sector": "<sector name>",
  "reasoning": "<2-3 sentences: why this sector, what catalyst, and why good for single-leg options>",
  "tickers": ["TICK1", "TICK2", "TICK3", "TICK4", "TICK5"],
  "bias": "bull" | "bear" | "neutral"
}
"""


class SectorSelection(BaseModel):
    sector: str
    reasoning: str
    tickers: list[str]
    bias: str


class SectorSelectorAgent:
    def __init__(self):
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    def select(self) -> SectorSelection:
        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_FAST_MODEL,
                max_tokens=256,
                temperature=1,
                system="You are an expert market analyst. Respond with valid JSON only.",
                messages=[{"role": "user", "content": SECTOR_PROMPT}],
            )
            raw = message.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
            selection = SectorSelection(
                sector=data["sector"],
                reasoning=data["reasoning"],
                tickers=data["tickers"][:5],
                bias=data.get("bias", "neutral"),
            )
            logger.info(
                f"[SectorSelector] Focus sector: {selection.sector} ({selection.bias}) | "
                f"Tickers: {selection.tickers}"
            )
            logger.info(f"[SectorSelector] Reasoning: {selection.reasoning}")
            return selection
        except Exception as e:
            logger.error(f"[SectorSelector] Failed, falling back to default watchlist: {e}")
            return SectorSelection(
                sector="Default",
                reasoning="Sector selection failed, using configured watchlist",
                tickers=config.WATCHLIST,
                bias="neutral",
            )
