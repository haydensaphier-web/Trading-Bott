import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
    ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
    ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

    WATCHLIST: list[str] = [
        t.strip() for t in os.getenv("WATCHLIST", "AAPL,MSFT,TSLA,SPY,QQQ").split(",")
    ]

    MAX_POSITION_PCT: float = float(os.getenv("MAX_POSITION_PCT", "0.05"))
    MAX_OPEN_POSITIONS: int = int(os.getenv("MAX_OPEN_POSITIONS", "5"))

    # Options-specific
    MIN_DTE: int = 5
    MAX_DTE: int = 30
    MAX_IV_RANK: float = 90.0  # absolute ceiling for early exit (only blocks calls; puts pass through)
    MIN_AGENT_AGREEMENT: int = 2  # out of 4 sub-agents (with strong conviction required)

    # Claude models — Sonnet for orchestrator decisions, Haiku for cheap sub-tasks
    CLAUDE_MODEL: str = "claude-sonnet-4-6"
    CLAUDE_FAST_MODEL: str = "claude-haiku-4-5-20251001"

    # Email notifications
    EMAIL_SENDER: str = os.getenv("EMAIL_SENDER", "")
    EMAIL_PASSWORD: str = os.getenv("EMAIL_PASSWORD", "")
    EMAIL_RECIPIENT: str = os.getenv("EMAIL_RECIPIENT", "")
    EMAIL_SMTP_SERVER: str = os.getenv("EMAIL_SMTP_SERVER", "smtp.gmail.com")
    EMAIL_SMTP_PORT: int = int(os.getenv("EMAIL_SMTP_PORT", "587"))


config = Config()
