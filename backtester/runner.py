"""
Nightly Backtester Runner
=========================
CLI wrapper around WalkForwardBacktester. Saves results to
performance/backtest_report.json for the optimizer and GovernanceAgent.

Usage:
  venv/bin/python -m backtester.runner              # full 75-ticker universe
  venv/bin/python -m backtester.runner XLF CVX      # specific tickers
  venv/bin/python -m backtester.runner --months 3   # shorter lookback
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backtester.backtest import WalkForwardBacktester
from backtester.results import WalkForwardResult
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

_REPORT_PATH = os.path.join(_ROOT, "performance", "backtest_report.json")


def _result_to_report(results: list[WalkForwardResult], tickers: list[str], months: int = 6) -> dict:
    """Serialize a list of WalkForwardResult (one per ticker) to a JSON-safe report dict."""
    # Flatten all OOS trades across all tickers
    all_trades = [
        t
        for r in results
        for w in r.oos_windows
        for t in w.trades
        if not t.skip_reason
    ]
    all_signals = [
        t
        for r in results
        for w in r.oos_windows
        for t in w.trades
    ]

    wins = [t for t in all_trades if t.won]
    oos_win_rate = len(wins) / len(all_trades) if all_trades else 0.0
    oos_expectancy = (
        sum(t.option_pnl_pct for t in all_trades) / len(all_trades)
        if all_trades
        else 0.0
    )

    # Gate pass rate: fraction of scanned bars that produced a tradeable signal
    gate_pass_rate = len(all_trades) / len(all_signals) if all_signals else 0.0

    # Per-direction stats
    calls = [t.option_pnl_pct for t in all_trades if t.direction == "buy_call"]
    puts = [t.option_pnl_pct for t in all_trades if t.direction == "buy_put"]

    # Sharpe: annualized (assume 1 trade per week ≈ 52 per year)
    if len(all_trades) >= 2:
        import statistics
        pnls = [t.option_pnl_pct for t in all_trades]
        stdev_pnl = statistics.stdev(pnls)
        sharpe = ((sum(pnls) / len(pnls)) / stdev_pnl * (52 ** 0.5)) if stdev_pnl > 0 else 0.0
    else:
        sharpe = 0.0

    # Count OOS windows across all tickers
    oos_windows_count = sum(len(r.oos_windows) for r in results)

    return {
        "generated_at": datetime.now(ET).isoformat(),
        "tickers": tickers,
        "lookback_months": months,
        "total_oos_trades": len(all_trades),
        "oos_win_rate": round(oos_win_rate, 4),
        "oos_expectancy": round(oos_expectancy, 4),
        "oos_sharpe": round(sharpe, 3),
        "gate_pass_rate": round(gate_pass_rate, 4),
        "call_win_rate": round(len([p for p in calls if p > 0]) / len(calls), 4) if calls else 0.0,
        "put_win_rate": round(len([p for p in puts if p > 0]) / len(puts), 4) if puts else 0.0,
        "call_expectancy": round(sum(calls) / len(calls), 4) if calls else 0.0,
        "put_expectancy": round(sum(puts) / len(puts), 4) if puts else 0.0,
        "n_oos_windows": oos_windows_count,
        "avg_win": round(
            sum(t.option_pnl_pct for t in wins) / len(wins) if wins else 0.0, 4
        ),
        "per_ticker": [
            {
                "ticker": r.ticker,
                "oos_win_rate": round(r.oos_win_rate, 4),
                "oos_expectancy": round(r.oos_expectancy, 4),
                "oos_n_trades": r.oos_n_trades,
            }
            for r in results
        ],
    }


def run(tickers: list[str] | None = None, months: int = 6, spy_trend: str = "bull") -> dict:
    """
    Run walk-forward backtest on tickers, save report, return report dict.
    Uses config.WATCHLIST if tickers is None.
    """
    if not tickers:
        tickers = list(config.WATCHLIST) if hasattr(config, "WATCHLIST") else []
    if not tickers:
        logger.error("[Runner] No tickers provided and WATCHLIST is empty.")
        return {}

    logger.info(f"[Runner] Starting backtest | {len(tickers)} tickers | {months}mo lookback")
    bt = WalkForwardBacktester(spy_trend=spy_trend)
    results = bt.run(tickers=tickers, lookback_months=months)
    bt.print_summary(results)

    report = _result_to_report(results, tickers, months)
    tmp = _REPORT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2, default=str)
    os.replace(tmp, _REPORT_PATH)
    logger.info(f"[Runner] Saved backtest report → {_REPORT_PATH}")
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="*", help="Tickers to backtest (default: WATCHLIST)")
    p.add_argument("--months", type=int, default=6)
    p.add_argument("--spy-trend", default="bull", choices=["bull", "bear", "unknown"])
    args = p.parse_args()
    run(tickers=args.tickers or None, months=args.months, spy_trend=args.spy_trend)
