"""
Pre-Market Context
==================
Captured at 9:15 AM ET and injected into every market-hours scan.
Provides overnight gap, bar aggression, and sector rotation data
that the scoring agent uses to confirm or dampen trade direction.
"""
from dataclasses import dataclass, field


@dataclass
class PremarketContext:
    """
    Pre-market intelligence snapshot.

    Collected once at 9:15 AM, cached for the day, and passed through
    orchestrator → scoring for every intraday scan.

    Score impact (max ±0.06):
      +0.04 / −0.04  market_tone aligns / contradicts trade direction
      +0.02 / −0.02  ticker overnight gap aligns / contradicts trade direction
    """
    date: str = ""
    available: bool = False

    # ── Market-level (index ETF consensus) ───────────────────────────────────
    market_tone: str = "neutral"     # "bull" | "bear" | "neutral"
    spy_pm_change: float = 0.0       # SPY % change vs yesterday close
    spy_bar_agg: float = 0.5         # SPY bar aggression from pre-market / yesterday

    # ── Sector rotation ───────────────────────────────────────────────────────
    sector_changes: dict = field(default_factory=dict)   # "XLF" → +0.012
    sector_ohlcv: dict = field(default_factory=dict)     # "XLK" → pd.DataFrame (20d OHLCV)

    # ── Per-ticker ────────────────────────────────────────────────────────────
    ticker_gaps: dict = field(default_factory=dict)      # ticker → gap% vs yesterday close
    ticker_bar_agg: dict = field(default_factory=dict)   # ticker → bar aggression 0–1
    ticker_pm_vol: dict = field(default_factory=dict)    # ticker → vol ratio vs 10-day avg
