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
You are a quant strategist selecting tickers for single-leg options trading \
(long calls or long puts only — no spreads) over the next 7-14 days.

Criteria for selection (in order of importance):
1. DIRECTIONAL CLARITY — tickers must have a clear bull or bear bias, not choppy/sideways
2. CATALYST PRESENCE — upcoming earnings, macro data, policy decisions, regulatory events
3. OPTIONS LIQUIDITY — tickers must have high open interest, tight bid/ask spreads
4. MODERATE VOLATILITY — we BUY premium, so avoid stocks with extremely elevated IV.
   Prefer stocks where IV is moderate (not in a post-earnings or panic spike).
   Tech/growth stocks naturally have higher IV — that's fine. Avoid IV blowouts.
5. TREND ALIGNMENT — prefer tickers with clear EMA structure (trending, not ranging)

IMPORTANT: You MUST diversify across AT LEAST 2-3 different sectors. Do NOT put all 12 tickers \
in one sector — if that sector has elevated IV, we'd skip everything. Mix sectors like:
  - 4-5 from the primary hot sector (strongest catalyst/trend)
  - 3-4 from a secondary sector with different dynamics
  - 2-3 from a stable/defensive sector (healthcare, consumer staples, utilities, financials)
    to ensure we always have some lower-IV tradeable names

Select 12 tickers that are:
- Highly liquid and optionable (S&P 500 components or major sector ETFs preferred)
- Currently trading with clear directional bias and upcoming catalysts
- Avoid tickers near earnings if IV is already elevated (we'd be paying too much premium)
- Include sector ETFs (XLF, XLE, XLV, XLK, XLI, etc.) as they tend to have lower IV

CRITICAL: Use official US exchange ticker symbols only (e.g. NVDA, AVGO, INTC, MSFT, TSLA, XLF, XLE).
Do NOT use company names, full names, or non-US symbols. Each ticker must be a valid Alpaca-tradable symbol.

Respond with valid JSON only:
{
  "sector": "<primary sector name> + <secondary sector>",
  "reasoning": "<2-3 sentences: why these sectors, what catalysts, and why good for single-leg options>",
  "tickers": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"],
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
                tickers=data["tickers"][:12],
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
