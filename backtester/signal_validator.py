"""
Signal Validator
================
Reads performance/signal_log.json, fetches 5-day underlying price outcomes
for unchecked entries, and reports direction accuracy.

Usage:
  venv/bin/python -m backtester.signal_validator
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.market_data import MarketDataClient
from utils.logger import get_logger

logger = get_logger(__name__)

_LOG_PATH = os.path.join(_ROOT, "performance", "signal_log.json")
HOLD_DAYS = 5


def validate(max_entries: int = 200) -> dict:
    """
    Check 5-day outcomes for unchecked signal log entries.
    Updates signal_log.json in place. Returns accuracy summary.
    """
    try:
        with open(_LOG_PATH) as f:
            entries = json.load(f)
    except Exception:
        logger.info("[SignalValidator] No signal_log.json found.")
        return {}

    data_client = MarketDataClient()
    cutoff = (date.today() - timedelta(days=HOLD_DAYS + 1)).isoformat()
    updated = 0

    for entry in entries[-max_entries:]:
        if entry.get("outcome_checked"):
            continue
        logged_date = entry.get("logged_at", "")[:10]
        if logged_date > cutoff:
            continue   # too recent — 5 days haven't elapsed

        ticker = entry.get("ticker")
        direction = entry.get("direction")
        if not ticker or not direction:
            continue

        try:
            ohlcv = data_client.get_ohlcv(ticker, days=HOLD_DAYS + 10)
            if len(ohlcv) < HOLD_DAYS + 1:
                continue
            # Find bar closest to logged_date
            dates = ohlcv.index.astype(str).tolist()
            try:
                idx = next(i for i, d in enumerate(dates) if d >= logged_date)
            except StopIteration:
                continue
            if idx + HOLD_DAYS >= len(ohlcv):
                continue
            entry_price = float(ohlcv["close"].iloc[idx])
            exit_price  = float(ohlcv["close"].iloc[idx + HOLD_DAYS])
            move = (exit_price - entry_price) / entry_price
            correct = (move > 0) if direction == "buy_call" else (move < 0)
            entry["underlying_move_5d"] = round(move, 4)
            entry["direction_correct"]  = correct
            entry["outcome_checked"]    = True
            updated += 1
        except Exception as e:
            logger.debug(f"[SignalValidator] {ticker}: {e}")

    if updated:
        tmp = _LOG_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(entries, f, indent=2, default=str)
        os.replace(tmp, _LOG_PATH)
        logger.info(f"[SignalValidator] Updated {updated} entries.")

    # Summary
    checked = [e for e in entries if e.get("outcome_checked")]
    if not checked:
        return {"checked": 0, "direction_accuracy": None}
    correct = sum(1 for e in checked if e.get("direction_correct"))
    return {
        "checked": len(checked),
        "direction_accuracy": round(correct / len(checked), 4),
        "correct": correct,
        "wrong": len(checked) - correct,
    }


if __name__ == "__main__":
    summary = validate()
    print(json.dumps(summary, indent=2))
