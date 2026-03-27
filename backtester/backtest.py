"""
Walk-Forward Backtester
========================
Validates the quant signal gates on historical OHLCV data.

Strategy:
  - Rolling 3-month in-sample window to compute signal, 1-month OOS to evaluate
  - Simulates directional signal (buy_call / buy_put) using QuantSignalAgent gates
  - Options P&L estimated via: underlying_move × delta − theta_cost
    (Black-Scholes proxy; can't get historical IV from Alpaca)
  - Theta cost: assumed 0.5% per DTE day (conservative ATM decay estimate)
  - Hold period: 5 trading days (1 week) from entry

Usage:
  from backtester.backtest import WalkForwardBacktester
  bt = WalkForwardBacktester()
  results = bt.run(tickers=["AAPL", "MSFT"], lookback_months=6)
  bt.print_summary(results)

Or CLI:
  python -m backtester.backtest --tickers AAPL MSFT TSLA --months 6
"""

from __future__ import annotations

import sys
import os

# Ensure trading_bot root is on the path when run as __main__
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from agents.quant_signal import QuantSignalAgent
from backtester.results import TradeResult, WindowResult, WalkForwardResult
from data.market_data import MarketDataClient
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
HOLD_DAYS        = 5      # hold period in trading days
DELTA_CALL       = 0.35   # assumed ATM call delta
DELTA_PUT        = -0.35  # assumed ATM put delta (absolute 0.35)
THETA_DAILY_PCT  = 0.005  # 0.5% of underlying per DTE day (proxy theta cost)
# In-sample must be ≥200 so EMA200 is computable on the first OOS bar.
# Signals on bars 0..IS_START are computed using all preceding data (grows each bar).
IN_SAMPLE_DAYS   = 200    # enough for EMA200 initialization
OOS_DAYS         = 21     # ~1 calendar month of trading days
MIN_BARS_NEEDED  = IN_SAMPLE_DAYS + OOS_DAYS + HOLD_DAYS + 5


class WalkForwardBacktester:
    """
    Walk-forward backtest of the QuantSignalAgent gates on historical OHLCV.

    For each ticker:
      1. Fetch 260 days of OHLCV
      2. Roll windows: [in_sample_start : in_sample_end] → evaluate gates
         then [oos_start : oos_end] → simulate trades
      3. Aggregate OOS results across all windows
    """

    def __init__(self, spy_trend: str = "bull"):
        self._market_data = MarketDataClient()
        self._quant = QuantSignalAgent()
        self._spy_trend = spy_trend

    def run(
        self,
        tickers: list[str],
        lookback_months: int = 6,
        regime: str = "normal",
        risk_params: Optional[dict] = None,
    ) -> list[WalkForwardResult]:
        """
        Run walk-forward backtest for each ticker.
        Returns list of WalkForwardResult (one per ticker).
        """
        results = []
        for ticker in tickers:
            try:
                result = self._run_ticker(ticker, lookback_months, regime, risk_params or {})
                results.append(result)
                logger.info(
                    f"[Backtest] {ticker}: OOS win_rate={result.oos_win_rate:.0%} "
                    f"expectancy={result.oos_expectancy:+.1%} n={result.oos_n_trades}"
                )
            except Exception as e:
                logger.warning(f"[Backtest] {ticker}: failed — {e}")
        return results

    def print_summary(self, results: list[WalkForwardResult]) -> None:
        """Print a formatted summary table to stdout."""
        if not results:
            print("No backtest results.")
            return

        print(f"\n{'Ticker':<8} {'OOS WR':>8} {'Expectancy':>12} {'N Trades':>10} {'Grade':>6}")
        print("-" * 50)
        for r in sorted(results, key=lambda x: -x.oos_expectancy):
            grade = _grade(r.oos_win_rate, r.oos_expectancy)
            print(
                f"{r.ticker:<8} {r.oos_win_rate:>7.0%} "
                f"{r.oos_expectancy:>+11.1%} "
                f"{r.oos_n_trades:>10} "
                f"{grade:>6}"
            )

        # Overall aggregate
        all_trades = [t for r in results for w in r.oos_windows for t in w.trades if not t.skip_reason]
        if all_trades:
            total_wr = sum(1 for t in all_trades if t.won) / len(all_trades)
            total_exp = sum(t.option_pnl_pct for t in all_trades) / len(all_trades)
            print("-" * 50)
            print(
                f"{'TOTAL':<8} {total_wr:>7.0%} {total_exp:>+11.1%} {len(all_trades):>10}"
            )

    # ── Private ───────────────────────────────────────────────────────────────

    def _run_ticker(
        self,
        ticker: str,
        lookback_months: int,
        regime: str,
        risk_params: dict,
    ) -> WalkForwardResult:
        # Fetch 400 calendar days → ~280 trading bars (need ≥226 for IS+OOS+hold)
        ohlcv = self._market_data.get_ohlcv(ticker, days=400)
        if ohlcv is None or len(ohlcv) < MIN_BARS_NEEDED:
            raise ValueError(f"Insufficient OHLCV data ({len(ohlcv) if ohlcv is not None else 0} rows)")

        ohlcv = ohlcv.reset_index(drop=True)
        n = len(ohlcv)

        result = WalkForwardResult(ticker=ticker, thresholds_tested={
            "iv_rv_threshold":  risk_params.get("iv_rv_threshold",  config.IV_RV_THRESHOLD),
            "adx_threshold":    risk_params.get("adx_threshold",    config.ADX_THRESHOLD),
            "roc_threshold":    risk_params.get("roc_threshold",    config.ROC_THRESHOLD),
            "volume_threshold": risk_params.get("volume_threshold", config.VOLUME_THRESHOLD),
        })

        # Roll walk-forward windows
        # IS starts at index 0; OOS follows immediately after IS
        window_start = 0
        while True:
            is_end   = window_start + IN_SAMPLE_DAYS
            oos_start = is_end
            oos_end   = oos_start + OOS_DAYS

            if oos_end + HOLD_DAYS > n:
                break

            is_data  = ohlcv.iloc[window_start:is_end].copy()
            oos_data = ohlcv.iloc[oos_start:oos_end].copy()

            # In-sample window (just logged, not traded)
            is_window = WindowResult(
                window_type="in_sample",
                start_date=str(is_data.iloc[0].get("timestamp", is_data.index[0]))[:10],
                end_date=str(is_data.iloc[-1].get("timestamp", is_data.index[-1]))[:10],
            )

            # OOS: evaluate signals and simulate trades
            oos_window = WindowResult(
                window_type="out_of_sample",
                start_date=str(oos_data.iloc[0].get("timestamp", oos_data.index[0]))[:10],
                end_date=str(oos_data.iloc[-1].get("timestamp", oos_data.index[-1]))[:10],
            )

            # For each day in OOS window, run signal on data up to that day
            for i in range(len(oos_data)):
                bar_idx = oos_start + i
                # Use all data up to (but not including) entry bar for signal
                hist = ohlcv.iloc[:bar_idx].copy()
                if len(hist) < 50:
                    continue

                # In backtest we have no historical options chain, so IV is
                # unavailable. Disable the IV/RV gate (set threshold to 999)
                # and test only directional gates (ADX + momentum).
                bt_risk_params = dict(risk_params)
                bt_risk_params["iv_rv_threshold"] = 999.0
                signal = self._quant.run(
                    ticker=ticker,
                    ohlcv=hist,
                    options_chain=pd.DataFrame(),   # no historical options chain
                    spy_trend=self._spy_trend,
                    regime=regime,
                    sector=None,
                    scan_time="",
                    risk_params=bt_risk_params,
                )

                entry_bar = ohlcv.iloc[bar_idx]
                entry_price = float(entry_bar.get("close", entry_bar.iloc[-1]))

                if signal.direction in ("buy_call", "buy_put"):
                    # Simulate hold for HOLD_DAYS
                    exit_idx = bar_idx + HOLD_DAYS
                    if exit_idx >= n:
                        continue
                    exit_bar = ohlcv.iloc[exit_idx]
                    exit_price = float(exit_bar.get("close", exit_bar.iloc[-1]))

                    underlying_move = (exit_price - entry_price) / entry_price
                    delta = DELTA_CALL if signal.direction == "buy_call" else -DELTA_PUT
                    theta_cost = THETA_DAILY_PCT * HOLD_DAYS

                    # Options P&L proxy: delta × underlying_move − theta_cost
                    # Normalized to option price (assume option = delta × underlying)
                    # This is a first-order approximation; ignores gamma, vega
                    option_pnl = delta * underlying_move / abs(delta) - theta_cost
                    # Simplified: directional gain ratio
                    if signal.direction == "buy_call":
                        directional_gain = underlying_move
                    else:
                        directional_gain = -underlying_move
                    option_pnl_pct = directional_gain * (1 / abs(delta)) - theta_cost

                    won = option_pnl_pct > 0

                    trade = TradeResult(
                        ticker=ticker,
                        date=str(entry_bar.get("timestamp", ""))[:10],
                        direction=signal.direction,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        underlying_move_pct=underlying_move,
                        delta_at_entry=delta,
                        option_pnl_pct=option_pnl_pct,
                        won=won,
                        iv_rv_ratio=signal.iv_rv_ratio,
                        adx=signal.adx,
                        roc_5d=signal.roc_5d,
                        volume_ratio=signal.volume_ratio,
                    )
                    oos_window.trades.append(trade)
                else:
                    # Record skip for analysis
                    trade = TradeResult(
                        ticker=ticker,
                        date=str(entry_bar.get("timestamp", ""))[:10],
                        direction="skip",
                        entry_price=entry_price,
                        exit_price=entry_price,
                        underlying_move_pct=0.0,
                        delta_at_entry=0.0,
                        option_pnl_pct=0.0,
                        won=False,
                        skip_reason=signal.skip_reason,
                    )
                    oos_window.trades.append(trade)

            result.windows.append(is_window)
            result.windows.append(oos_window)

            # Slide window forward by OOS_DAYS
            window_start += OOS_DAYS

        return result


def _grade(win_rate: float, expectancy: float) -> str:
    if expectancy > 0.10 and win_rate > 0.55:
        return "A"
    if expectancy > 0.05 and win_rate > 0.45:
        return "B"
    if expectancy > 0.0:
        return "C"
    if expectancy > -0.05:
        return "D"
    return "F"


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Walk-forward backtest for quant signal gates")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "TSLA", "SPY", "QQQ"],
                        help="Tickers to backtest")
    parser.add_argument("--months", type=int, default=6,
                        help="Lookback months (default: 6)")
    parser.add_argument("--regime", default="normal", choices=["normal", "elevated", "crisis"],
                        help="Market regime to simulate")
    parser.add_argument("--spy-trend", default="bull", choices=["bull", "bear", "unknown"],
                        help="SPY EMA200 trend context")
    args = parser.parse_args()

    bt = WalkForwardBacktester(spy_trend=args.spy_trend)
    results = bt.run(
        tickers=args.tickers,
        lookback_months=args.months,
        regime=args.regime,
    )
    bt.print_summary(results)
