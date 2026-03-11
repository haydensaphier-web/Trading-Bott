"""
Sentiment Agent (Risk Filter)
==============================
Transformed from a general sentiment scorer into a targeted risk filter.

Academic research shows headline sentiment has very weak short-term predictive
power (R² ~0.01 for next-day returns). For single-leg options with 1-5 day
holding periods, nuanced sentiment is noise.

New behavior:
  1. Fetch up to 20 headlines (same as before)
  2. Keyword scan for deal-breaker events: earnings, FDA, SEC, recall, etc.
  3. If NO red flag found: return neutral score (0.0), no LLM call
  4. If RED FLAG detected: call Haiku once to assess severity and direction

This turns the agent from an expensive signal generator into a cheap risk gate.
Cost reduction: ~80% fewer Haiku calls (only triggered by actual red flags).
"""

import json
from typing import Optional
import anthropic
from alpaca.data.historical import NewsClient
from alpaca.data.requests import NewsRequest
from pydantic import BaseModel, Field
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

# Keywords that indicate binary event risk — unpredictable premium expansion/contraction
# Split into tiers: hard_block (immediate skip) vs soft_flag (assess severity with LLM)
HARD_BLOCK_KEYWORDS = [
    "earnings", "quarterly results", "revenue miss", "eps miss", "profit warning",
    "guidance cut", "guidance raised",
    "fda approval", "fda rejection", "clinical trial results", "pdufa",
    "bankruptcy", "chapter 11", "chapter 7", "default",
    "merger", "acquisition", "takeover", "buyout",
]

SOFT_FLAG_KEYWORDS = [
    "sec investigation", "sec subpoena", "doj investigation",
    "class action", "lawsuit", "litigation", "legal action",
    "recall", "safety warning", "product defect",
    "ceo resign", "cfo resign", "executive departure",
    "fraud", "accounting irregularity", "restatement",
    "downgrade", "price target cut",
    "short seller", "short report",
]

RISK_ASSESSMENT_PROMPT = """\
You are a financial risk analyst. A potential red-flag event was detected in news for {ticker}.

Headlines:
{headlines}

Detected keywords: {detected_keywords}

Assess:
1. Is this a binary event that makes options trading unpredictable? (earnings tomorrow, FDA decision, merger vote)
2. Is this a directional risk that should block or strongly bias the trade?
3. Score the sentiment impact: -1.0 (very bearish) to 1.0 (very bullish)

Respond with valid JSON only:
{{
  "score": <float -1 to 1>,
  "blocks_trade": <true if this is a binary event or imminent risk that makes directional options unreliable>,
  "summary": "<one sentence on the risk>",
  "key_themes": ["theme1", "theme2"]
}}
"""


class SentimentSignal(BaseModel):
    ticker: str
    score: float = Field(ge=-1.0, le=1.0)
    summary: str
    headline_count: int
    key_themes: list[str] = []
    red_flag: bool = False
    red_flag_type: Optional[str] = None   # "hard_block" | "soft_flag" | None
    blocks_trade: bool = False            # True = binary event, skip this ticker


class SentimentAgent:
    def __init__(self):
        self._news_client = NewsClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    def run(self, ticker: str) -> SentimentSignal:
        headlines = self._fetch_headlines(ticker)

        if not headlines:
            logger.info(f"[SentimentAgent] {ticker}: no news — returning neutral")
            return SentimentSignal(
                ticker=ticker,
                score=0.0,
                summary="No recent news available",
                headline_count=0,
            )

        # Step 1: Keyword scan — O(n) string match, zero LLM cost
        hard_matches = self._scan_keywords(headlines, HARD_BLOCK_KEYWORDS)
        soft_matches = self._scan_keywords(headlines, SOFT_FLAG_KEYWORDS)

        if not hard_matches and not soft_matches:
            # No red flags — return neutral, no LLM call
            logger.info(
                f"[SentimentAgent] {ticker}: {len(headlines)} headlines, no red flags — neutral"
            )
            return SentimentSignal(
                ticker=ticker,
                score=0.0,
                summary="No event risk detected",
                headline_count=len(headlines),
            )

        # Step 2: Red flag detected — call LLM to assess severity
        detected = hard_matches or soft_matches
        flag_type = "hard_block" if hard_matches else "soft_flag"
        logger.info(
            f"[SentimentAgent] {ticker}: RED FLAG ({flag_type}) — "
            f"{detected[:3]} — calling LLM for severity assessment"
        )

        result = self._assess_with_claude(ticker, headlines, detected)
        result.red_flag = True
        result.red_flag_type = flag_type

        # Hard block events always block the trade (earnings, FDA, M&A, bankruptcy)
        if hard_matches:
            result.blocks_trade = True

        logger.info(
            f"[SentimentAgent] {ticker}: score={result.score:.2f} | "
            f"blocks_trade={result.blocks_trade} | {result.summary}"
        )
        return result

    def _scan_keywords(self, headlines: list[str], keywords: list[str]) -> list[str]:
        """Return matching keywords found in any headline (case-insensitive)."""
        all_text = " ".join(headlines).lower()
        return [kw for kw in keywords if kw.lower() in all_text]

    def _fetch_headlines(self, ticker: str, limit: int = 20) -> list[str]:
        try:
            request = NewsRequest(symbols=ticker, limit=limit)
            news = self._news_client.get_news(request)
            articles = news.data.get("news", []) if hasattr(news, "data") else []
            return [a.headline for a in articles if hasattr(a, "headline") and a.headline]
        except Exception as e:
            logger.error(f"[SentimentAgent] Failed to fetch news for {ticker}: {e}")
            return []

    def _assess_with_claude(
        self, ticker: str, headlines: list[str], detected_keywords: list[str]
    ) -> SentimentSignal:
        headlines_text = "\n".join(f"- {h[:120]}" for h in headlines[:15])
        prompt = RISK_ASSESSMENT_PROMPT.format(
            ticker=ticker,
            headlines=headlines_text,
            detected_keywords=", ".join(detected_keywords[:5]),
        )

        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_FAST_MODEL,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
            return SentimentSignal(
                ticker=ticker,
                score=float(data.get("score", -0.5)),
                summary=data.get("summary", ""),
                headline_count=len(headlines),
                key_themes=data.get("key_themes", []),
                blocks_trade=bool(data.get("blocks_trade", False)),
            )
        except Exception as e:
            logger.error(f"[SentimentAgent] LLM assessment failed for {ticker}: {e}")
            # On failure, return conservative bearish signal for the detected flag
            kw_summary = f"Event risk detected: {', '.join(detected_keywords[:3])}"
            return SentimentSignal(
                ticker=ticker,
                score=-0.5,
                summary=kw_summary,
                headline_count=len(headlines),
                blocks_trade=True,   # Be conservative on LLM failure
            )
