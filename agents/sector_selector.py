"""
Dynamically selects the most volatile sector and returns a focused watchlist.
Runs once before each morning scan to update the active ticker list.
"""
import json
import anthropic
from pydantic import BaseModel
from config import config
from utils.logger import get_logger
from utils.json_repair import repair_json

logger = get_logger(__name__)

SECTOR_PROMPT = """\
You are a quant strategist selecting tickers for single-leg options trading \
(long calls or long puts only — no spreads) over the next 7-14 days.

MARKET CONTEXT: {market_context}

{sector_momentum_block}

Criteria for selection (in order of importance):
1. DIRECTIONAL CLARITY — tickers must have a clear bull or bear bias, not choppy/sideways
2. CATALYST PRESENCE — upcoming earnings, macro data, policy decisions, regulatory events
3. OPTIONS LIQUIDITY — tickers must have HIGH open interest (OI ≥ 500 on near-term strikes) \
   and tight bid/ask spreads. Reject illiquid names — we need fills at mid or better.
4. MODERATE VOLATILITY — we BUY premium, so avoid stocks with extremely elevated IV.
   Prefer stocks where IV is moderate (not in a post-earnings or panic spike).
   Tech/growth stocks naturally have higher IV — that's fine. Avoid IV blowouts.
5. TREND ALIGNMENT — prefer tickers with clear EMA structure (trending, not ranging)
6. PRICE RANGE — prefer stocks priced $20–$800. Very cheap stocks (<$10) have wide spreads; \
   very expensive stocks (>$800) have high premium costs that eat into returns.

{directional_guidance}

IMPORTANT: You MUST diversify across AT LEAST 5 different sectors to maximize scan coverage. \
Do NOT concentrate tickers in one sector. Mix sectors like:
  - 14-16 from the 2 hottest sectors (strongest catalysts/trends, ~7-8 each)
  - 10-12 from 2 secondary sectors with different dynamics (~5-6 each)
  - 8-10 from 2 tertiary sectors
  - 10-12 from stable/defensive sectors (healthcare, consumer staples, utilities, financials, industrials)
    to ensure we always have lower-IV tradeable names when hot sectors spike IV
  - 8-10 broad market / sector ETFs (SPY, QQQ, IWM, XLF, XLE, XLV, XLK, XLI, XLP, XLU)
    ETFs always have liquid options and moderate IV — include multiple as a floor

Select 75 tickers total that are:
- Highly liquid and optionable — S&P 500 components, Nasdaq 100, or major sector/broad ETFs ONLY
- Currently trading with clear directional bias or upcoming catalyst
- Avoid tickers with earnings within 3 days if IV is already elevated
- At least 15 must be ETFs (sector or broad market) for guaranteed liquidity
- No duplicate tickers, no ADRs, no OTC stocks, no penny stocks

CRITICAL: Use official US exchange ticker symbols only (e.g. NVDA, AVGO, INTC, MSFT, TSLA, XLF, XLE).
Do NOT use company names, full names, or non-US symbols. Each ticker must be a valid Alpaca-tradable symbol.

Respond with valid JSON only:
{{
  "sector": "<primary sector> + <secondary sector> + <tertiary sector>",
  "reasoning": "<2-3 sentences: why these sectors, what catalysts, and why good for single-leg options>",
  "tickers": ["T1", "T2", ..., "T75"],
  "bias": "bull" | "bear" | "neutral"
}}
"""


class SectorSelection(BaseModel):
    sector: str
    reasoning: str
    tickers: list[str]
    bias: str


_BEAR_GUIDANCE = """\
BEAR MARKET MODE (SPY below EMA200 — structural downtrend):
- Prioritize tickers in clear DISTRIBUTION phases: breaking below key moving averages, \
  rolling over from recent highs, failed breakout patterns, sector rotation outflows.
- AVOID tickers sitting at strong multi-timeframe support (weekly + monthly confluence) — \
  these have poor risk/reward for puts; a bounce can erase the trade instantly.
- Look for tickers with: price < EMA20 < EMA50 < EMA200 (strong downtrend confirmed), \
  declining volume on bounces, sector/index underperformance, negative momentum.
- Good put candidates: recent earnings disappointments, guidance cuts, rate-sensitive names \
  under pressure, sectors with structural headwinds (e.g. regional banks in credit stress, \
  high-multiple tech in rising-rate environments, consumer discretionary in recession fears).
- Include INVERSE ETFs (SQQQ, SPXS, SOXS, SDS) as high-conviction bear plays with liquid options.
- Still include some bull candidates (oversold bounces off EMA200 for individual names that \
  held up well in the selloff), but weight 60-70% toward bear/put setups."""

_BULL_GUIDANCE = """\
BULL MARKET MODE (SPY above EMA200 — structural uptrend):
- Prioritize tickers in clear ACCUMULATION phases: holding above key moving averages, \
  breaking out from consolidation, showing relative strength vs. the broad market.
- Good call candidates: momentum leaders, sector rotation beneficiaries, breakouts on volume, \
  post-earnings winners with continued institutional buying.
- Weight 60-70% toward bull/call setups but include some counter-trend put candidates \
  for sector laggards or overextended names showing topping patterns."""

_NEUTRAL_GUIDANCE = """\
NEUTRAL MARKET (SPY trend unknown or near EMA200):
- Select an even mix of bull and bear candidates across sectors.
- Favor high-volatility names with clear near-term catalysts in either direction."""


# Known LLM hallucination corrections: company name / wrong symbol → correct ticker
_TICKER_CORRECTIONS: dict[str, str] = {
    "LULULEMON": "LULU",
    "EATON":     "ETN",
    "MMP":       "",       # Magellan Midstream delisted (acquired by OKE in 2023)
    "TWTR":      "",       # Twitter delisted
    "FB":        "META",
    "GOOGL2":    "GOOGL",
}


def _clean_tickers(raw: list) -> list[str]:
    """
    Normalize and validate ticker symbols from LLM output.
    - Uppercases and strips whitespace
    - Applies known corrections (e.g. LULULEMON → LULU)
    - Removes tickers longer than 5 chars (company names, not symbols)
    - Deduplicates while preserving order
    """
    import re
    seen: set[str] = set()
    out: list[str] = []
    for t in raw:
        if not isinstance(t, str):
            continue
        t = t.strip().upper()
        # Apply known corrections
        corrected = _TICKER_CORRECTIONS.get(t, t)
        if not corrected:                           # empty string = delisted, skip
            continue
        t = corrected
        # Valid US ticker: 1-5 uppercase letters (no digits, no dots, no slashes)
        if not re.match(r'^[A-Z]{1,5}$', t):
            logger.warning(f"[SectorSelector] Skipping invalid ticker '{t}' from LLM response")
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


class SectorSelectorAgent:
    def __init__(self):
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    def select(
        self,
        spy_trend: str = "unknown",
        sector_momentum: dict[str, float] | None = None,
    ) -> SectorSelection:
        """
        Parameters
        ----------
        spy_trend        : "bull" | "bear" | "unknown" from MarketRegimeFilter
        sector_momentum  : dict mapping ETF symbol → 5-day return (e.g. {"XLK": 2.1, "XLE": -0.8})
                           Injected into the prompt so Haiku uses actual data, not training priors.
        """
        if spy_trend == "bear":
            market_context = "SPY is BELOW its 200-day EMA — the market is in a structural downtrend."
            directional_guidance = _BEAR_GUIDANCE
        elif spy_trend == "bull":
            market_context = "SPY is ABOVE its 200-day EMA — the market is in a structural uptrend."
            directional_guidance = _BULL_GUIDANCE
        else:
            market_context = "SPY EMA200 trend is unknown — treat as neutral."
            directional_guidance = _NEUTRAL_GUIDANCE

        # Build sector momentum block from actual ETF returns (replaces LLM guessing)
        if sector_momentum:
            sorted_sectors = sorted(sector_momentum.items(), key=lambda x: x[1], reverse=True)
            lines = [f"  {etf}: {ret:+.1f}%" for etf, ret in sorted_sectors]
            sector_momentum_block = (
                "SECTOR MOMENTUM (actual 5-day ETF returns — use this to weight your selections):\n"
                + "\n".join(lines)
            )
        else:
            sector_momentum_block = ""

        prompt = SECTOR_PROMPT.format(
            market_context=market_context,
            sector_momentum_block=sector_momentum_block,
            directional_guidance=directional_guidance,
        )

        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_FAST_MODEL,
                max_tokens=700,
                temperature=0,
                system="You are an expert market analyst. Respond with valid JSON only.",
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            data = repair_json(raw)
            tickers = _clean_tickers(data["tickers"])
            selection = SectorSelection(
                sector=data["sector"],
                reasoning=data["reasoning"],
                tickers=tickers[:75],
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
