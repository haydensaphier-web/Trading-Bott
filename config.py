import os
from dotenv import load_dotenv
from zoneinfo import ZoneInfo

load_dotenv()

ET = ZoneInfo("America/New_York")


class Config:
    ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
    ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
    ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

    WATCHLIST: list[str] = [
        t.strip() for t in os.getenv("WATCHLIST", "AAPL,MSFT,TSLA,SPY,QQQ").split(",")
    ]

    MAX_POSITION_PCT: float = float(os.getenv("MAX_POSITION_PCT", "0.03"))  # 3% (tightened from 5%)
    DAILY_LOSS_LIMIT_PCT: float = float(os.getenv("DAILY_LOSS_LIMIT_PCT", "0.025"))  # 2.5% daily loss → halt

    # Options-specific
    MIN_DTE: int = 10            # raised from 5 — theta destroys short-DTE options before thesis plays out
    MAX_DTE: int = 30
    MAX_OPEN_POSITIONS: int = 10  # paper trading — maximise learning data
    MAX_SECTOR_POSITIONS: int = 3  # max positions in same sector at once

    # Quant signal gate defaults — overridden at runtime by statistical_engine learned values in risk_params.json
    IV_RV_THRESHOLD: float = 1.00    # tightened from 1.20: buyers need IV ≤ RV for positive vol edge
    ADX_THRESHOLD: float = 25.0      # min ADX — below = ranging market, directional options fail
    ROC_THRESHOLD: float = 1.5       # tightened from 0.0: require +1.5% 5d move, not just direction
    VOLUME_THRESHOLD: float = 0.8    # min volume ratio vs 20-day avg

    # Claude models — Sonnet/Haiku kept for meta-analyst (not in trade path)
    CLAUDE_MODEL: str = "claude-sonnet-4-6"
    CLAUDE_FAST_MODEL: str = "claude-haiku-4-5-20251001"

    # Email notifications
    EMAIL_SENDER: str = os.getenv("EMAIL_SENDER", "")
    EMAIL_PASSWORD: str = os.getenv("EMAIL_PASSWORD", "")
    EMAIL_RECIPIENT: str = os.getenv("EMAIL_RECIPIENT", "")
    EMAIL_SMTP_SERVER: str = os.getenv("EMAIL_SMTP_SERVER", "smtp.gmail.com")
    EMAIL_SMTP_PORT: int = int(os.getenv("EMAIL_SMTP_PORT", "587"))


config = Config()
