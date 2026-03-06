"""
Options Trading Bot — Entry Point
Usage:
  python main.py            # live paper trading
  python main.py --dry-run  # simulate decisions without placing orders
  python main.py --dry-run --once  # single run and exit
"""
import argparse
import asyncio
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from broker.alpaca_client import AlpacaClient
from broker.order_manager import OrderManager
from agents.execution import ExecutionAgent
from agents.alerts import AlertsAgent, ScanEntry
from config import config
from orchestrator import Orchestrator
from agents.sector_selector import SectorSelectorAgent
from performance.tracker import PerformanceTracker
from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

# Sector selection cached daily — picked once at 9:35, reused for all 4 scans
_sector_cache: dict = {"date": None, "selection": None}

# Single tracker instance — persists across all scans in a session
_tracker = PerformanceTracker()

# 3 scans per day — spaced to avoid overlap, bot runs ~10s each then stops
SCAN_TIMES = [
    (9, 45),   # After open settles — direction established
    (12, 0),   # Midday — morning trend confirmed
    (14, 30),  # Power hour setup — 90 min before close
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Options Trading Bot")
    parser.add_argument("--dry-run", action="store_true", help="Run without placing orders")
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    return parser.parse_args()


def market_is_open() -> bool:
    """Check Alpaca's clock — handles weekends and market holidays."""
    try:
        from alpaca.trading.client import TradingClient
        clock = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
            paper=True,
        ).get_clock()
        return clock.is_open
    except Exception as e:
        logger.error(f"[Main] Clock check failed: {e}")
        return False


async def get_sector():
    """Return today's sector selection, cached so it only runs once per day."""
    from datetime import date
    today = date.today().isoformat()
    if _sector_cache["date"] != today or _sector_cache["selection"] is None:
        _sector_cache["selection"] = await asyncio.to_thread(SectorSelectorAgent().select)
        _sector_cache["date"] = today
        logger.info("[Main] Sector cache refreshed")
    else:
        logger.info("[Main] Using cached sector selection")
    return _sector_cache["selection"]


async def run_scan(dry_run: bool = False, opening_scan: bool = False):
    """Select hot sector, analyze tickers, place trades, email summary."""
    if not dry_run and not await asyncio.to_thread(market_is_open):
        logger.info("[Main] Market is closed — skipping scan")
        return

    sector = await get_sector()
    watchlist = sector.tickers

    logger.info("=" * 60)
    logger.info(f"SCAN | {'DRY RUN' if dry_run else 'LIVE'}{' | OPENING' if opening_scan else ''}")
    logger.info(f"SECTOR: {sector.sector} ({sector.bias}) | {watchlist}")
    logger.info(f"REASON: {sector.reasoning}")
    logger.info("=" * 60)

    orchestrator = Orchestrator(weights=_tracker.get_weights())
    execution_agent = ExecutionAgent()
    alerts_agent = AlertsAgent()
    alpaca = AlpacaClient()
    order_mgr = OrderManager(alpaca)

    decisions = await orchestrator.run_watchlist(watchlist)

    # ── Analyze all decisions (dry run) to score candidates ──
    analyzed = []
    for decision in decisions:
        result = await asyncio.to_thread(execution_agent.execute, decision, dry_run=True)
        result.score = execution_agent.score_result(result)
        analyzed.append((decision, result))

    # ── Pick the single best trade this period ──
    candidates = [(d, r) for d, r in analyzed if r.success]
    winner_decision, winner_result = None, None
    if candidates:
        winner_decision, winner_result = max(candidates, key=lambda x: x[1].score)
        logger.info(
            f"[Main] Best trade: {winner_result.ticker} | score={winner_result.score:.1f} | "
            f"Δ={winner_result.delta} | DTE={winner_result.dte} | "
            f"premium=${winner_result.premium_per_contract}"
        )

    # ── Build entries — execute only the winner ──
    entries = []
    placed = 0
    for decision, result in analyzed:
        is_winner = (winner_result is not None and decision.ticker == winner_result.ticker
                     and result.success)

        if is_winner and not dry_run:
            result = execution_agent.place_winner(result)

        if is_winner and result.success:
            placed += 1
            logger.info(
                f"[Main] Executed winner: {result.ticker} {result.action} | "
                f"symbol={result.option_symbol} | contracts={result.contracts} | "
                f"cost=${result.total_cost} | score={result.score:.1f}"
            )
            if not dry_run:
                _tracker.record_open(
                    ticker=result.ticker,
                    action=result.action,
                    option_symbol=result.option_symbol,
                    contracts=result.contracts,
                    premium=result.premium_per_contract or 0.0,
                    signals=winner_decision.signals,
                    bull_bear_score=winner_decision.bull_bear_score,
                )
        elif result.success and not is_winner:
            # Runner-up — was valid but not the best this period
            result.action = "passed"
            result.success = False
            result.rejection_reason = (
                f"Runner-up (score {result.score:.1f}) — "
                f"{winner_result.ticker} selected as best trade this period "
                f"(score {winner_result.score:.1f})"
            )
            logger.info(f"[Main] Passed: {result.ticker} — runner-up score={result.score:.1f}")
        elif result.action == "rejected":
            logger.warning(f"[Main] Rejected: {result.ticker} — {result.rejection_reason}")

        entries.append(ScanEntry(
            decision=decision,
            result=result,
            score=result.score,
            selected=is_winner,
        ))

    logger.info(f"Scan complete. Tickers: {len(decisions)}, Orders placed: {placed}")

    await asyncio.to_thread(
        alerts_agent.send_scan_recap,
        sector.sector,
        sector.bias,
        sector.reasoning,
        entries,
        dry_run,
        opening_scan,
    )


async def sl_tp_monitor(dry_run: bool = False):
    """Every 15 min — dynamic SL/TP via RiskManagementAgent (DTE-aware, time-scaled)."""
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return
    from agents.risk_manager import RiskManagementAgent
    alpaca = AlpacaClient()
    order_mgr = OrderManager(alpaca)
    alerts_agent = AlertsAgent()

    positions = alpaca.get_open_positions()
    if positions:
        signals = RiskManagementAgent().evaluate_all(positions)
        if not dry_run:
            for sig in signals:
                if sig.action in ("stop", "target"):
                    _tracker.record_close(sig.symbol, sig.pnl_pct, sig.action)
        order_mgr.check_sl_tp(dry_run=dry_run)
        await asyncio.to_thread(alerts_agent.send_sl_tp_alert, signals, dry_run)
    else:
        order_mgr.check_sl_tp(dry_run=dry_run)


async def eod_monitor(dry_run: bool = False):
    """3:45 PM ET — close ALL remaining positions before market close."""
    if not dry_run and not await asyncio.to_thread(market_is_open):
        logger.info("[Main] Market is closed — skipping EOD monitor")
        return

    logger.info("=" * 60)
    logger.info(f"EOD MONITOR | {'DRY RUN' if dry_run else 'LIVE'}")
    logger.info("=" * 60)
    alpaca = AlpacaClient()
    order_mgr = OrderManager(alpaca)
    alerts_agent = AlertsAgent()

    positions = alpaca.get_open_positions()
    if not dry_run:
        for pos in positions:
            _tracker.record_close(pos.symbol, float(pos.unrealized_plpc), "eod")
    order_mgr.close_all_positions(dry_run=dry_run)
    stats = _tracker.get_daily_stats()
    await asyncio.to_thread(alerts_agent.send_eod_recap, positions, dry_run, stats)


async def run_scheduler(dry_run: bool = False):
    scheduler = AsyncIOScheduler(timezone=ET)

    for i, (hour, minute) in enumerate(SCAN_TIMES):
        scheduler.add_job(
            run_scan,
            trigger="cron",
            day_of_week="mon-fri",
            hour=hour,
            minute=minute,
            kwargs={"dry_run": dry_run, "opening_scan": i == 0},
            id=f"scan_{hour:02d}{minute:02d}",
            name=f"Market Scan {hour:02d}:{minute:02d} ET",
        )

    # SL/TP check every 15 minutes during market hours
    scheduler.add_job(
        sl_tp_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*/15",
        kwargs={"dry_run": dry_run},
        id="sl_tp_monitor",
        name="SL/TP Monitor (every 15 min)",
    )

    # EOD — close all remaining positions at 3:45 PM
    scheduler.add_job(
        eod_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour=15,
        minute=45,
        kwargs={"dry_run": dry_run},
        id="eod_monitor",
        name="EOD Close All Positions",
    )

    scheduler.start()
    logger.info(f"Scheduler started | {'DRY RUN' if dry_run else 'LIVE MODE'}")
    logger.info(f"Scan times (ET):   {[f'{h:02d}:{m:02d}' for h, m in SCAN_TIMES]}")
    logger.info("SL/TP monitor:     every 15 min | -40% stop / +75% target (DTE-aware)")
    logger.info("EOD close all:     15:45 ET")

    try:
        while True:
            await asyncio.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler shutting down...")
        scheduler.shutdown()


async def main():
    args = parse_args()
    if args.once:
        await run_scan(dry_run=args.dry_run, opening_scan=True)
        return
    await run_scheduler(dry_run=args.dry_run)


if __name__ == "__main__":
    asyncio.run(main())
