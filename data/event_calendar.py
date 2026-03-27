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
