import json
from typing import Optional
import anthropic
from alpaca.data.historical import NewsClient
from alpaca.data.requests import NewsRequest
from pydantic import BaseModel, Field
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

SENTIMENT_PROMPT = """\
You are a financial sentiment analyst. Below are recent news headlines for {ticker}.

Headlines:
{headlines}

Score the overall market sentiment for {ticker} on a scale from -1.0 (very bearish) to 1.0 (very bullish).
Consider: tone, impact, recency weight (more recent = more weight).

Respond with valid JSON only:
{{
  "score": <float -1 to 1>,
  "summary": "<one sentence summary of sentiment>",
  "key_themes": ["theme1", "theme2"]
}}
"""


class SentimentSignal(BaseModel):
    ticker: str
    score: float = Field(ge=-1.0, le=1.0)
    summary: str
    headline_count: int
    key_themes: list[str] = []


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
            logger.warning(f"[SentimentAgent] {ticker}: no news found, returning neutral")
            return SentimentSignal(
                ticker=ticker,
                score=0.0,
                summary="No recent news available",
                headline_count=0,
            )

        result = self._score_with_claude(ticker, headlines)
        logger.info(f"[SentimentAgent] {ticker}: score={result.score:.2f} | {result.summary}")
        return result

    def _fetch_headlines(self, ticker: str, limit: int = 20) -> list[str]:
        try:
            request = NewsRequest(symbols=ticker, limit=limit)
            news = self._news_client.get_news(request)
            articles = news.data.get("news", []) if hasattr(news, "data") else []
            return [a.headline for a in articles if hasattr(a, "headline") and a.headline]
        except Exception as e:
            logger.error(f"[SentimentAgent] Failed to fetch news for {ticker}: {e}")
            return []

    def _score_with_claude(self, ticker: str, headlines: list[str]) -> SentimentSignal:
        headlines_text = "\n".join(f"- {h[:120]}" for h in headlines[:20])
        prompt = SENTIMENT_PROMPT.format(ticker=ticker, headlines=headlines_text)

        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_FAST_MODEL,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
            return SentimentSignal(
                ticker=ticker,
                score=float(data.get("score", 0.0)),
                summary=data.get("summary", ""),
                headline_count=len(headlines),
                key_themes=data.get("key_themes", []),
            )
        except Exception as e:
            logger.error(f"[SentimentAgent] Claude scoring failed for {ticker}: {e}")
            return SentimentSignal(
                ticker=ticker,
                score=0.0,
                summary="Sentiment scoring failed",
                headline_count=len(headlines),
            )
