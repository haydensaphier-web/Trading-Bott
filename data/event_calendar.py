"""
Macro Event Calendar — 2026
============================
Hardcoded FOMC, CPI, PPI, NFP dates for 2026.

Used by MarketRegimeFilter to reduce position sizing 30% on event days and the
day before.  Update quarterly from:
  FOMC : https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
  CPI  : https://www.bls.gov/schedule/news_release/cpi.htm
  NFP  : https://www.bls.gov/schedule/news_release/empsit.htm
  PPI  : https://www.bls.gov/schedule/news_release/ppi.htm
"""
from datetime import date, timedelta

# ---------------------------------------------------------------------------
# 2026 macro event dates
# ---------------------------------------------------------------------------
MACRO_EVENTS: dict[date, str] = {
    # ── FOMC rate decisions (announcement at 2:00 PM ET) ───────────────────
    date(2026, 1, 29): "FOMC",
    date(2026, 3, 19): "FOMC",
    date(2026, 5,  7): "FOMC",
    date(2026, 6, 18): "FOMC",
    date(2026, 7, 30): "FOMC",
    date(2026, 9, 17): "FOMC",
    date(2026, 11, 5): "FOMC",
    date(2026, 12, 17): "FOMC",

    # ── CPI releases (8:30 AM ET) ───────────────────────────────────────────
    date(2026, 1, 14): "CPI",
    date(2026, 2, 11): "CPI",
    date(2026, 3, 11): "CPI",
    date(2026, 4, 10): "CPI",
    date(2026, 5, 13): "CPI",
    date(2026, 6, 10): "CPI",
    date(2026, 7, 14): "CPI",
    date(2026, 8, 12): "CPI",
    date(2026, 9, 11): "CPI",
    date(2026, 10, 14): "CPI",
    date(2026, 11, 12): "CPI",
    date(2026, 12, 10): "CPI",

    # ── PPI releases (8:30 AM ET, day after CPI) ───────────────────────────
    date(2026, 1, 15): "PPI",
    date(2026, 2, 12): "PPI",
    date(2026, 3, 12): "PPI",
    date(2026, 4, 11): "PPI",
    date(2026, 5, 14): "PPI",
    date(2026, 6, 11): "PPI",
    date(2026, 7, 15): "PPI",
    date(2026, 8, 13): "PPI",
    date(2026, 9, 12): "PPI",
    date(2026, 10, 15): "PPI",
    date(2026, 11, 13): "PPI",
    date(2026, 12, 11): "PPI",

    # ── NFP / Non-Farm Payrolls (first Friday, 8:30 AM ET) ─────────────────
    date(2026, 1,  9): "NFP",
    date(2026, 2,  6): "NFP",
    date(2026, 3,  6): "NFP",
    date(2026, 4,  3): "NFP",
    date(2026, 5,  1): "NFP",
    date(2026, 6,  5): "NFP",
    date(2026, 7,  2): "NFP",   # moved from Jul 3 (holiday)
    date(2026, 8,  7): "NFP",
    date(2026, 9,  4): "NFP",
    date(2026, 10, 2): "NFP",
    date(2026, 11, 6): "NFP",
    date(2026, 12, 4): "NFP",
}


import json as _json
import os as _os
from datetime import date as _date

_EARNINGS_CACHE_PATH = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    "performance", "earnings_cache.json",
)
_IV_EXPANSION_MIN_DAYS = 8
_IV_EXPANSION_MAX_DAYS = 14
_EARNINGS_HARD_BLOCK_DAYS = 4


def is_iv_expansion_window(days_to_earnings) -> bool:
    """True if 8-14 days to earnings — IV run-up window for aligned positions."""
    if days_to_earnings is None:
        return False
    return _IV_EXPANSION_MIN_DAYS <= int(days_to_earnings) <= _IV_EXPANSION_MAX_DAYS


def is_earnings_hard_block(days_to_earnings) -> bool:
    """True if ≤4 days to earnings — hard block on all entries."""
    if days_to_earnings is None:
        return False
    return int(days_to_earnings) <= _EARNINGS_HARD_BLOCK_DAYS


class EarningsCache:
    """
    Daily cache of days-to-earnings per ticker.
    Loads from performance/earnings_cache.json; refreshes once per day.

    Primary source: yfinance calendar (existing orchestrator logic).
    The cache stores confirmed dates so the orchestrator's yfinance call
    can be replaced with a simple dict lookup.
    """

    def __init__(self):
        self._data: dict = {}
        self._date: str = ""
        self._load()

    def get(self, ticker: str):
        """Return days to next earnings for ticker, or None if unknown."""
        today = _date.today().isoformat()
        if self._date != today:
            self._load()
        return self._data.get(ticker)

    def update(self, ticker_days: dict) -> None:
        """Merge new earnings dates and save cache."""
        self._data.update(ticker_days)
        self._date = _date.today().isoformat()
        self._save()

    def _load(self) -> None:
        today = _date.today().isoformat()
        try:
            with open(_EARNINGS_CACHE_PATH) as f:
                saved = _json.load(f)
            if saved.get("date") == today:
                self._data = saved.get("tickers", {})
                self._date = today
                return
        except Exception:
            pass
        self._data = {}
        self._date = ""

    def _save(self) -> None:
        payload = {"date": self._date, "tickers": self._data}
        tmp = _EARNINGS_CACHE_PATH + ".tmp"
        with open(tmp, "w") as f:
            _json.dump(payload, f, indent=2, default=str)
        _os.replace(tmp, _EARNINGS_CACHE_PATH)


def get_pre_event_context() -> tuple[bool, str]:
    """
    Returns (pre_event_flag, description).

    pre_event_flag is True when today OR tomorrow is a major macro release.
    Used to reduce position sizing 30% before known catalysts — the move
    happens on the release; entering the day before means holding through it.

    Returns (False, "") when no event is imminent.
    """
    today = date.today()
    if today in MACRO_EVENTS:
        return True, f"{MACRO_EVENTS[today]} release today"
    tomorrow = today + timedelta(days=1)
    if tomorrow in MACRO_EVENTS:
        return True, f"{MACRO_EVENTS[tomorrow]} tomorrow"
    return False, ""
