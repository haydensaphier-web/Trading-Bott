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
from agents.market_regime import MarketRegimeFilter, MarketRegime
from agents.overnight_hold import OvernightHoldAgent
from config import config
from orchestrator import Orchestrator
from agents.sector_selector import SectorSelectorAgent
from performance.tracker import PerformanceTracker
from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

# Sector selection cached daily — picked once before first scan, reused for all scans
_sector_cache: dict = {"date": None, "selection": None}

# Market regime cached daily — assessed once at 9:15, reused for all scans
_regime_cache: dict = {"date": None, "regime": None}

# Overnight hold decisions — populated at 3:30 PM, consumed by EOD at 3:45 PM
# Maps OCC symbol → "hold" | "close"
_hold_decisions: dict[str, str] = {}

# Single tracker instance — persists across all scans in a session
_tracker = PerformanceTracker()

# Ticker cooldown — no re-entry on a ticker that lost today
_ticker_cooldown: dict[str, str] = {}  # ticker -> date when it was cooled down

# Hard stop threshold for the 60-second fast monitor (loaded from risk params)
_HARD_STOP_PCT = -0.40   # fallback; overridden by adaptive risk_params at startup

def _load_hard_stop() -> float:
    """Load the hard stop threshold from adaptive risk params."""
    import json, os
    path = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        with open(path) as f:
            params = json.load(f)
            return float(params.get("stop_loss_pct", -0.40))
    except Exception:
        return -0.40

_HARD_STOP_PCT = _load_hard_stop()

# 6 scans per day — pre-market + tightened high-volatility windows
SCAN_TIMES = [
    (9, 15),   # Pre-market — catches overnight movers before open (dry-run safe, market may not be open)
    (9, 45),   # After open settles — direction established
    (10, 15),  # Early momentum confirmation
    (11, 0),   # Late morning — trend solidified
    (12, 15),  # Midday — lunch-hour momentum / consolidation breakouts
    (13, 15),  # Early afternoon — pre-final-hour setups
    (14, 0),   # Post-lunch — reversal or continuation signal
    # 14:30 kept removed — only 75 min to EOD; hold decisions at 15:30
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


async def get_regime() -> MarketRegime:
    """Return today's market regime, cached so it only runs once per day."""
    from datetime import date
    today = date.today().isoformat()
    if _regime_cache["date"] != today or _regime_cache["regime"] is None:
        _regime_cache["regime"] = await asyncio.to_thread(MarketRegimeFilter().assess)
        _regime_cache["date"] = today
        logger.info(f"[Main] Regime cache refreshed: {_regime_cache['regime'].regime.upper()}")
    return _regime_cache["regime"]


def reconcile_open_trades():
    """
    On startup: cancel any tracker-open trades with no live Alpaca position.
    Catches ghost trades (orders placed but never filled — e.g. pre-market options).
    Safe to call even with no positions (overnight / weekend startup).
    """
    try:
        alpaca = AlpacaClient()
        live_symbols = {p.symbol for p in alpaca.get_open_positions()}
        trades = _tracker.get_open_trades()
        for trade in trades:
            sym = trade["option_symbol"]
            if sym not in live_symbols:
                logger.warning(
                    f"[Reconcile] {sym} is open in tracker but not in Alpaca — "
                    f"marking as unfilled/cancelled"
                )
                _tracker.cancel_ghost_trade(sym)
    except Exception as e:
        logger.error(f"[Reconcile] Failed: {e}")


async def run_scan(dry_run: bool = False, opening_scan: bool = False, pre_market: bool = False):
    """Select hot sector, analyze tickers, place trades, email summary."""
    from datetime import datetime as _dt
    logger.info(f"[Main] run_scan fired at {_dt.now(ET).strftime('%H:%M:%S')} ET | dry_run={dry_run} pre_market={pre_market}")
    if not dry_run and not pre_market:
        try:
            is_open = await asyncio.wait_for(asyncio.to_thread(market_is_open), timeout=10)
        except asyncio.TimeoutError:
            logger.error("[Main] market_is_open timed out after 10s — assuming open to avoid scan loss")
            is_open = True
        if not is_open:
            logger.info("[Main] Market is closed — skipping scan")
            return

    # ── Market regime gate ───────────────────────────────────────────────────
    regime = await get_regime()
    if regime.skip_trading and not dry_run:
        logger.warning(
            f"[Main] CRISIS REGIME — skipping all trading today | {regime.reason}"
        )
        return
    if regime.regime == "elevated":
        logger.warning(
            f"[Main] ELEVATED REGIME — position sizes reduced 50% | {regime.reason}"
        )

    sector = await get_sector()
    watchlist = sector.tickers

    logger.info("=" * 60)
    logger.info(f"SCAN | {'DRY RUN' if dry_run else 'LIVE'}{' | OPENING' if opening_scan else ''}")
    logger.info(f"REGIME: {regime.regime.upper()} | size_mult={regime.size_multiplier:.1f}")
    logger.info(f"SECTOR: {sector.sector} ({sector.bias}) | {watchlist}")
    logger.info(f"REASON: {sector.reasoning}")
    logger.info("=" * 60)

    orchestrator = Orchestrator(weights=_tracker.get_weights())
    execution_agent = ExecutionAgent()
    alerts_agent = AlertsAgent()
    alpaca = AlpacaClient()
    order_mgr = OrderManager(alpaca)

    decisions = await orchestrator.run_watchlist(watchlist, regime=regime.regime)

    # ── Analyze all decisions (dry run) to score candidates ──
    analyzed = []
    for decision in decisions:
        result = await asyncio.to_thread(
            execution_agent.execute, decision, True, regime.size_multiplier
        )
        result.score = execution_agent.score_result(result)
        analyzed.append((decision, result))

    # ── Pick the top trades this period (if quality is there) ──
    MAX_TRADES_PER_SCAN = 3

    # Cap by available position slots (never exceed 5 open positions)
    open_count = len(alpaca.get_open_positions()) if not dry_run else 0
    available_slots = max(0, config.MAX_OPEN_POSITIONS - open_count)
    max_new_trades = min(MAX_TRADES_PER_SCAN, available_slots) if not dry_run else MAX_TRADES_PER_SCAN

    # Filter out tickers on cooldown (lost today — no re-entry)
    from datetime import date as _date
    today_str = _date.today().isoformat()
    candidates = []
    for d, r in analyzed:
        if not r.success:
            continue
        if _ticker_cooldown.get(d.ticker) == today_str:
            logger.info(f"[Main] Cooldown: {d.ticker} lost today — skipping re-entry")
            r.success = False
            r.rejection_reason = "Ticker cooldown — lost earlier today"
            continue
        candidates.append((d, r))

    # Rank by conviction strength (primary), contract quality (tiebreaker)
    # Conviction = how far the bull/bear score is from 0.50 (neutral)
    # This ensures the highest bull/bear score always wins
    candidates.sort(
        key=lambda pair: (abs(pair[0].bull_bear_score - 0.50), pair[1].score),
        reverse=True,
    )
    winners = candidates[:max_new_trades]
    winner_tickers = {d.ticker for d, r in winners}
    for wd, wr in winners:
        conviction = abs(wd.bull_bear_score - 0.50) * 2
        logger.info(
            f"[Main] Selected trade: {wr.ticker} | "
            f"conviction={wd.bull_bear_score:.4f} ({conviction:.2f}) | "
            f"contract={wr.score:.1f} | "
            f"Δ={wr.delta} | DTE={wr.dte} | "
            f"premium=${wr.premium_per_contract}"
        )

    # ── Build entries — execute only the winners ──
    entries = []
    placed = 0
    for decision, result in analyzed:
        is_winner = (decision.ticker in winner_tickers and result.success)

        if is_winner and not dry_run and not pre_market:
            result = execution_agent.place_winner(result)
            # Note: size_multiplier already applied in the dry-run analysis pass above

        if is_winner and result.success:
            placed += 1
            logger.info(
                f"[Main] Executed: {result.ticker} {result.action} | "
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
                    signals=decision.signals,
                    bull_bear_score=decision.bull_bear_score,
                )
        elif result.success and not is_winner:
            # Runner-up — was valid but not selected
            best_ticker = winners[0][1].ticker if winners else "none"
            best_score = winners[0][1].score if winners else 0
            result.action = "passed"
            result.success = False
            result.rejection_reason = (
                f"Runner-up (score {result.score:.1f}) — "
                f"top {MAX_TRADES_PER_SCAN} trades already selected"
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


async def hard_stop_monitor(dry_run: bool = False):
    """
    Lightweight 60-second price check — no LLM, no risk agent.
    Triggers on:
      1. Extreme losses breaching the hard stop threshold.
      2. Fast trail reversals: profitable positions that have given back
         too much of their peak gain (uses peak tracked by sl_tp_monitor).
    The full 15-min SL/TP cycle handles nuanced momentum-aware decisions.
    """
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return

    alpaca = AlpacaClient()
    positions = alpaca.get_open_positions()
    if not positions:
        return

    from agents.risk_manager import RiskManagementAgent, BREAKEVEN_THRESHOLD

    for pos in positions:
        try:
            pnl_pct = float(pos.unrealized_plpc)

            # 1. Hard stop: extreme loss
            if pnl_pct <= _HARD_STOP_PCT:
                logger.warning(
                    f"[HardStop] {pos.symbol}: P&L={pnl_pct:+.1%} hit hard stop "
                    f"{_HARD_STOP_PCT:.0%} — closing immediately"
                )
                if not dry_run:
                    alpaca.close_position(pos.symbol)
                    _tracker.record_close(pos.symbol, pnl_pct, "hard_stop")
                    # Cooldown: block re-entry today
                    from datetime import date as _date
                    today_str = _date.today().isoformat()
                    ticker = pos.symbol
                    i = 0
                    while i < len(ticker) and ticker[i].isalpha():
                        i += 1
                    _ticker_cooldown[ticker[:i]] = today_str

            # 2. Fast trail: was profitable, reversing sharply
            # Mirrors the gain-scaled trail floors in risk_manager._momentum_thresholds.
            # Peak is populated by the 15-min sl_tp_monitor (class-level state).
            elif pnl_pct > 0:
                peak = RiskManagementAgent._peak_pnl.get(pos.symbol)
                if peak is not None and peak > BREAKEVEN_THRESHOLD:
                    # Match the gain-scaled trail floor from _momentum_thresholds
                    if peak >= 0.25:
                        trail_floor = peak * 0.65
                    elif peak >= 0.15:
                        trail_floor = peak * 0.55
                    else:
                        trail_floor = peak * 0.40  # baseline strong_up floor
                    if pnl_pct <= trail_floor:
                        logger.warning(
                            f"[HardStop] {pos.symbol}: Fast trail breach — "
                            f"peak={peak:+.1%} floor={trail_floor:+.1%} now={pnl_pct:+.1%} "
                            f"— locking in gains"
                        )
                        if not dry_run:
                            alpaca.close_position(pos.symbol)
                            _tracker.record_close(pos.symbol, pnl_pct, "trail_stop")

        except Exception as e:
            logger.error(f"[HardStop] Error checking {pos.symbol}: {e}")


async def sl_tp_monitor(dry_run: bool = False):
    """Every 15 min — dynamic SL/TP via RiskManagementAgent (DTE-aware, time-scaled)."""
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return
    from agents.risk_manager import RiskManagementAgent
    alpaca = AlpacaClient()
    alerts_agent = AlertsAgent()

    positions = alpaca.get_open_positions()
    if not positions:
        logger.info("[OrderManager] SL/TP check: no open positions")
        return

    # Single evaluation — record_close and position close use the same signal
    # (previously two separate evaluate_all calls caused mismatches: e.g. TRAIL
    # on first pass, TARGET on second, so record_close was never called for TARGET)
    signals = RiskManagementAgent().evaluate_all(positions)

    from datetime import date as _date
    today_str = _date.today().isoformat()

    for sig in signals:
        if sig.action in ("stop", "target"):
            logger.info(f"[OrderManager] {sig.action.upper()} — {sig.symbol} | {sig.reasoning}")
            if not dry_run:
                _tracker.record_close(sig.symbol, sig.pnl_pct, sig.action)
                alpaca.close_position(sig.symbol)
                if sig.action == "stop" and sig.pnl_pct < 0:
                    ticker = sig.symbol
                    i = 0
                    while i < len(ticker) and ticker[i].isalpha():
                        i += 1
                    ticker = ticker[:i]
                    _ticker_cooldown[ticker] = today_str
                    logger.info(f"[Main] Cooldown set: {ticker} — no re-entry today")
        elif sig.action == "trail":
            logger.info(f"[OrderManager] TRAIL — {sig.symbol} | {sig.reasoning}")
        else:
            logger.info(f"[OrderManager] HOLD — {sig.symbol} | {sig.reasoning}")

    await asyncio.to_thread(alerts_agent.send_sl_tp_alert, signals, dry_run)


async def auto_shutdown():
    """4:05 PM ET — gracefully exit after EOD tasks complete."""
    logger.info("[Main] 16:05 ET — market day complete. Shutting down until tomorrow.")
    import os
    os._exit(0)


async def hold_decision_monitor(dry_run: bool = False):
    """
    3:30 PM ET — score each open position for overnight hold suitability.
    Populates _hold_decisions before EOD at 3:45 PM.
    All scoring is deterministic; LLM only if sentiment finds a red flag.
    """
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return

    alpaca = AlpacaClient()
    positions = alpaca.get_open_positions()
    if not positions:
        logger.info("[Main] Hold decisions: no open positions")
        return

    # Load adaptive hold threshold from risk_params
    hold_threshold = _tracker.get_risk_params().get("hold_threshold", 55)
    hold_agent = OvernightHoldAgent(hold_threshold=hold_threshold)

    logger.info("=" * 60)
    logger.info(f"HOLD DECISIONS (3:30 PM) | threshold={hold_threshold} | {len(positions)} positions")
    logger.info("=" * 60)

    decisions = await asyncio.to_thread(hold_agent.evaluate_all, positions)

    holds, closes = 0, 0
    for d in decisions:
        _hold_decisions[d.symbol] = d.action
        if d.action == "hold":
            holds += 1
            logger.info(f"[Main] HOLD overnight: {d.ticker} ({d.symbol[-12:]}) | {d.reason}")
        else:
            closes += 1
            logger.info(f"[Main] CLOSE at EOD:   {d.ticker} ({d.symbol[-12:]}) | {d.reason}")

        if not dry_run and d.action == "hold":
            # Record the hold decision in tracker for overnight P&L tracking
            pnl_at_decision = float(next(
                (float(p.unrealized_plpc) for p in positions if p.symbol == d.symbol), 0.0
            ))
            _tracker.mark_overnight_hold(d.symbol, d.hold_score, pnl_at_decision)

    logger.info(f"[Main] Hold decisions: {holds} hold overnight, {closes} close at EOD")


async def eod_monitor(dry_run: bool = False):
    """3:45 PM ET — close positions not held overnight; run EOD learning."""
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

    # Split: positions to close vs. positions held overnight
    to_close = [p for p in positions if _hold_decisions.get(p.symbol, "close") != "hold"]
    to_hold  = [p for p in positions if _hold_decisions.get(p.symbol) == "hold"]

    if to_hold:
        logger.info(f"[Main] Holding overnight ({len(to_hold)}): {[p.symbol for p in to_hold]}")
    if to_close:
        logger.info(f"[Main] Closing at EOD ({len(to_close)}): {[p.symbol for p in to_close]}")

    if not dry_run:
        for pos in to_close:
            _tracker.record_close(pos.symbol, float(pos.unrealized_plpc), "eod")
        for pos in to_close:
            alpaca.close_position(pos.symbol)
    elif to_close:
        # Dry-run: log what would be closed
        for pos in to_close:
            logger.info(f"[Main] DRY RUN — would close {pos.symbol} at EOD")

    # Run EOD learning — optimize risk params based on all trade history
    risk_params = _tracker.run_eod_learning()
    logger.info(
        f"[Main] EOD learning applied — "
        f"BE={risk_params.get('breakeven_threshold', 0):.0%} "
        f"SL={risk_params.get('stop_loss_pct', 0):.0%} "
        f"TP={risk_params.get('take_profit_pct', 0):.0%}"
    )
    for note in risk_params.get("learning_notes", []):
        logger.info(f"[Main] Learning insight: {note}")

    stats = _tracker.get_daily_stats()
    stats["risk_params"] = risk_params
    await asyncio.to_thread(alerts_agent.send_eod_recap, positions, dry_run, stats)


async def run_scheduler(dry_run: bool = False):
    scheduler = AsyncIOScheduler(timezone=ET)

    for i, (hour, minute) in enumerate(SCAN_TIMES):
        is_pre_market = (hour, minute) == (9, 15)
        scheduler.add_job(
            run_scan,
            trigger="cron",
            day_of_week="mon-fri",
            hour=hour,
            minute=minute,
            kwargs={
                "dry_run": dry_run,
                "opening_scan": i == 1,   # 9:45 is the true opening scan (post-open)
                "pre_market": is_pre_market,
            },
            id=f"scan_{hour:02d}{minute:02d}",
            name=f"{'Pre-Market' if is_pre_market else 'Market'} Scan {hour:02d}:{minute:02d} ET",
        )

    # Hard stop check every 60 seconds — lightweight, no LLM
    scheduler.add_job(
        hard_stop_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*",
        second="0",
        kwargs={"dry_run": dry_run},
        id="hard_stop_monitor",
        name="Hard Stop Monitor (every 60s)",
    )

    # Full SL/TP cycle every 15 minutes — momentum-aware, DTE-sensitive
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

    # Hold decision scoring at 3:30 PM — populates _hold_decisions before EOD
    scheduler.add_job(
        hold_decision_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour=15,
        minute=30,
        kwargs={"dry_run": dry_run},
        id="hold_decision_monitor",
        name="Overnight Hold Decisions (3:30 PM ET)",
    )

    # EOD — close positions not held overnight at 3:45 PM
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

    # Auto-shutdown at 4:05 PM ET — 20 min after EOD, process exits cleanly
    scheduler.add_job(
        auto_shutdown,
        trigger="cron",
        day_of_week="mon-fri",
        hour=16,
        minute=5,
        id="auto_shutdown",
        name="Auto Shutdown (4:05 PM ET)",
    )

    scheduler.start()
    logger.info(f"Scheduler started | {'DRY RUN' if dry_run else 'LIVE MODE'}")
    logger.info(f"Scan times (ET):   {[f'{h:02d}:{m:02d}' for h, m in SCAN_TIMES]} (9:15 = pre-market)")
    logger.info("Hard stop monitor: every 60s  | immediate close on extreme loss")
    logger.info("SL/TP monitor:     every 15 min | momentum-aware, DTE-sensitive")
    logger.info("Hold decisions:    15:30 ET    | score each position, hold or close")
    logger.info("EOD selective:     15:45 ET    | close non-held positions only")
    logger.info("Auto shutdown:     16:05 ET")

    try:
        while True:
            await asyncio.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler shutting down...")
        scheduler.shutdown()


async def main():
    args = parse_args()
    reconcile_open_trades()
    if args.once:
        await run_scan(dry_run=args.dry_run, opening_scan=True)
        return
    await run_scheduler(dry_run=args.dry_run)


if __name__ == "__main__":
    asyncio.run(main())
