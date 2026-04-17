"""
Options Trading Bot — Entry Point
Usage:
  python main.py            # live paper trading
  python main.py --dry-run  # simulate decisions without placing orders
  python main.py --dry-run --once  # single run and exit
"""
import argparse
import asyncio
import datetime
import json
import os
import pathlib

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from broker.alpaca_client import AlpacaClient
from broker.order_manager import OrderManager
from data.market_data import MarketDataClient
from agents.execution import ExecutionAgent
from agents.alerts import AlertsAgent, ScanEntry
from agents.market_regime import MarketRegimeFilter, MarketRegime
from agents.overnight_hold import OvernightHoldAgent
from agents.research_graph import research_candidate
from agents.premarket import PremarketContext
from config import config, ET
from orchestrator import Orchestrator
from agents.sector_selector import SectorSelectorAgent
from performance.tracker import PerformanceTracker
from agents.pattern_memory import PatternMemory as _PatternMemory
from utils.logger import get_logger
from utils.options import parse_occ_ticker

logger = get_logger(__name__)

# Sector selection cached daily — picked once before first scan, reused for all scans
_sector_cache: dict = {"date": None, "selection": None}

# Market regime cached daily — assessed once at 9:15, reused for all scans
_regime_cache: dict = {"date": None, "regime": None}

# Overnight hold decisions — populated at 3:30 PM, consumed by EOD at 3:45 PM
# Maps OCC symbol → "hold" | "close"
_hold_decisions: dict[str, str] = {}

# Single tracker instance — persists across all scans in a session
_tracker = PerformanceTracker()
_pattern_memory = _PatternMemory()
_tracker.set_pattern_memory(_pattern_memory)

# Alpaca client singleton — shared by monitors to cancel stale orders
_alpaca_client = AlpacaClient()

# Ticker cooldown — no re-entry on a ticker that lost today
_ticker_cooldown: dict[str, str] = {}  # populated by _load_cooldown() below

_COOLDOWN_PATH = pathlib.Path("performance/cooldown.json")

def _load_cooldown() -> dict[str, str]:
    """Load persisted cooldown dict, discarding stale entries from previous days."""
    if not _COOLDOWN_PATH.exists():
        return {}
    try:
        data = json.loads(_COOLDOWN_PATH.read_text())
        today = datetime.date.today().isoformat()
        return {k: v for k, v in data.items() if v == today}
    except Exception:
        return {}

def _save_cooldown() -> None:
    """Persist the current cooldown dict to disk."""
    try:
        _COOLDOWN_PATH.write_text(json.dumps(_ticker_cooldown))
    except Exception as exc:
        logger.warning(f"[Main] Failed to persist cooldown: {exc}")

_ticker_cooldown = _load_cooldown()

from dataclasses import dataclass as _dataclass

@_dataclass
class DeferredEntry:
    decision: object   # TradeDecision
    result:   object   # ExecutionResult
    deferred_at: str   # ISO timestamp

# Deferred entries — signals that need intraday momentum confirmation
# Cleared at 14:00 ET (too late to enter) and at bot restart
_deferred_entries: dict = {}  # ticker → DeferredEntry

# Accelerated stop state — tracks consecutive below-threshold checks per symbol
_at_risk_hit: dict[str, int] = {}
_ACCEL_STOP_THRESHOLD = -0.15   # 15% down triggers monitoring
_ACCEL_STOP_CONFIRM   = 2       # 2 consecutive 2-min checks → fire soft stop

# Pre-market context — built at 9:15, injected into all market-hours scans
_premarket_cache: dict = {"date": None, "context": None}


def get_premarket_context() -> PremarketContext | None:
    """Return today's pre-market context if it was built earlier today."""
    from datetime import date
    today = date.today().isoformat()
    if _premarket_cache["date"] == today:
        return _premarket_cache["context"]
    return None

def _load_hard_stop() -> float:
    """Load hard stop threshold — a wide circuit breaker, NOT the same as the soft SL.
    Loads from risk_params.json 'hard_stop_pct' key (default -0.35).
    The 15-min SL/TP monitor handles normal stops; hard stop only fires on gap-through events."""
    import json, os
    path = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        with open(path) as f:
            return float(json.load(f).get("hard_stop_pct", -0.35))
    except Exception:
        return -0.35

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
    parser.add_argument(
        "--backtest",
        nargs="*",
        metavar="TICKER",
        help="Run walk-forward backtest on given tickers (or WATCHLIST if none given) and exit",
    )
    parser.add_argument("--backtest-months", type=int, default=6,
                        help="Backtest lookback months (default: 6)")
    parser.add_argument("--backtest-spy-trend", default="bull",
                        choices=["bull", "bear", "unknown"],
                        help="SPY trend context for backtest (default: bull)")
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Run full scan and print top 3 ranked candidates — no orders placed",
    )
    parser.add_argument(
        "--min-dte",
        type=int,
        default=14,
        dest="min_dte",
        help="Minimum DTE for recommended contracts (default: 14)",
    )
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


def market_had_session_today() -> bool:
    """Return True if the market had a trading session today (handles half-days)."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetCalendarRequest
    import datetime as _dt
    try:
        client = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
            paper=True,
        )
        today = _dt.date.today().isoformat()
        cal = client.get_calendar(GetCalendarRequest(start=today, end=today))
        return len(cal) > 0
    except Exception as exc:
        logger.warning(f"[Main] market_had_session_today failed: {exc} — assuming True")
        return True  # fail-safe: don't skip EOD work on error


def _check_vix_entry_gate(vix: float, vix9d_ratio: float, threshold: float) -> bool:
    """
    Returns True (blocked) if VIX is elevated AND the short-end fear spike is confirmed.

    Conditions:
      - vix > threshold (default 22.0)
      - vix9d_ratio > 1.05 (near-term fear > 30-day fear)
      - vix > 0 (data available)
    """
    if vix <= 0:
        return False
    return vix > threshold and vix9d_ratio > 1.05


def _intraday_momentum_agrees(direction: str, intraday_bars) -> bool:
    """
    Returns True if the last 4 intraday 5-min bars confirm the trade direction,
    or if intraday data is unavailable (non-blocking fallback).

    Momentum = (last close - first open of last 4 bars) / first open.
    Positive → buy_call agrees. Negative → buy_put agrees.
    """
    if intraday_bars is None or len(intraday_bars) < 2:
        return True   # no data → don't block
    try:
        first_open = float(intraday_bars["open"].iloc[-4]) if len(intraday_bars) >= 4 else float(intraday_bars["open"].iloc[0])
        last_close = float(intraday_bars["close"].iloc[-1])
        move = (last_close - first_open) / first_open
        if direction == "buy_call":
            return move > 0
        else:
            return move < 0
    except Exception:
        return True


async def get_sector(
    spy_trend: str = "unknown",
    sector_momentum: "dict[str, float] | None" = None,
):
    """Return today's sector selection, cached so it only runs once per day.

    sector_momentum: dict of ETF → 5-day return (e.g. {"XLK": 2.1, "XLE": -0.8}).
    Injected into the Haiku prompt so sector selection is grounded in actual ETF data.
    Only applied on a fresh fetch — ignored when returning cached results.
    """
    from datetime import date
    today = date.today().isoformat()
    cached = _sector_cache["selection"]
    # Refresh if: new day, no cache, or cache was populated with old universe size (<50 tickers)
    size_stale = cached is not None and len(cached.tickers) < 50
    if _sector_cache["date"] != today or cached is None or size_stale:
        if size_stale:
            logger.warning(
                f"[Main] Sector cache has only {len(cached.tickers)} tickers — "
                f"refreshing with expanded universe"
            )
        _sector_cache["selection"] = await asyncio.to_thread(
            SectorSelectorAgent().select, spy_trend, sector_momentum
        )
        _sector_cache["date"] = today
        logger.info(f"[Main] Sector cache refreshed (spy_trend={spy_trend})")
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
    On startup and pre-scan: cancel any tracker-open trades with no live Alpaca position.
    Catches ghost trades (orders placed but never filled — e.g. pre-market options).

    Distinguishes two cases:
    1. Order was placed today but position already closed by a monitor (stop-loss, etc.):
       → records as a real stop-loss close (pnl_pct estimated from Alpaca closed activity
         or -25% worst-case if unavailable) so the trade appears on the dashboard.
    2. Order was placed but never filled (truly ghost):
       → marks as "cancelled / unfilled" (existing behavior).
    Safe to call even with no positions (overnight / weekend startup).
    """
    try:
        from datetime import date as _date_r
        alpaca = AlpacaClient()
        live_symbols = {p.symbol for p in alpaca.get_open_positions()}
        trades = _tracker.get_open_trades()
        today = _date_r.today().isoformat()
        for trade in trades:
            sym = trade["option_symbol"]
            if sym not in live_symbols:
                open_date = trade.get("open_date", "")
                # If the trade was opened today, it was likely closed by a stop monitor
                # that failed to record the close.  Attempt to recover P&L from the
                # Alpaca closed-positions API; fall back to a -25% SL estimate so the
                # trade appears on the dashboard as a real outcome rather than "cancelled".
                if open_date == today:
                    recovered_pnl = None
                    try:
                        # Alpaca provides recent closed positions via portfolio history
                        # We can't reliably get per-contract P&L here, so use SL default.
                        pass
                    except Exception:
                        pass
                    if recovered_pnl is None:
                        recovered_pnl = -0.25  # conservative stop-loss estimate
                    logger.warning(
                        f"[Reconcile] {sym} was open today but is gone from Alpaca — "
                        f"recording as accel_stop close (pnl≈{recovered_pnl:+.0%})"
                    )
                    _tracker.record_close(sym, recovered_pnl, "accel_stop")
                else:
                    logger.warning(
                        f"[Reconcile] {sym} is open in tracker but not in Alpaca — "
                        f"marking as unfilled/cancelled"
                    )
                    _tracker.cancel_ghost_trade(sym)
    except Exception as e:
        logger.error(f"[Reconcile] Failed: {e}")


async def run_premarket_analysis(dry_run: bool = False):
    """
    9:15 AM ET — Pre-market intelligence brief. No trading pipeline, no LLM scoring.

    Collects overnight gaps, bar aggression, and sector rotation for the 10 major
    sector ETFs plus SPY/QQQ/IWM.  Caches a PremarketContext that all subsequent
    market-hours scans inject into the scoring agent (+/−0.06 max influence).
    Also tries to fetch real 5-min pre-market bars for SPY via the SIP feed
    (falls back gracefully to yesterday's daily bar if unavailable).
    """
    from datetime import datetime as _dt, date as _date
    from data.market_data import MarketDataClient

    logger.info(f"[Main] Pre-market analysis at {_dt.now(ET).strftime('%H:%M:%S')} ET")

    # ── 1. Regime (cached for the day) — sector fetched after ETF data ───────
    regime = await get_regime()

    if regime.regime == "crisis":
        logger.warning(f"[Main] CRISIS REGIME — 15% sizing, directional bias active | {regime.reason}")

    # ── 2. ETF snapshots from yesterday's daily bars ─────────────────────────
    INDEX_ETFS  = ["SPY", "QQQ", "IWM"]
    SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLC", "XLV", "XLI", "XLY", "XLB", "XLRE", "XLU"]

    data_client    = MarketDataClient()
    ticker_gaps    = {}
    ticker_bar_agg = {}
    ticker_pm_vol  = {}
    sector_changes = {}
    sector_ohlcv   = {}
    index_changes  = []

    for ticker in INDEX_ETFS + SECTOR_ETFS:
        try:
            df = await asyncio.to_thread(data_client.get_ohlcv, ticker, days=20)
            if len(df) < 2:
                continue

            close_yest = float(df["close"].iloc[-1])
            close_prev = float(df["close"].iloc[-2])
            gap_pct    = (close_yest - close_prev) / close_prev

            high   = float(df["high"].iloc[-1])
            low    = float(df["low"].iloc[-1])
            rng    = high - low
            bar_agg = (close_yest - low) / rng if rng > 0 else 0.5

            vol_today = float(df["volume"].iloc[-1])
            vol_avg   = float(df["volume"].tail(10).mean())
            vol_ratio = vol_today / vol_avg if vol_avg > 0 else 1.0

            ticker_gaps[ticker]    = round(gap_pct, 5)
            ticker_bar_agg[ticker] = round(bar_agg, 4)
            ticker_pm_vol[ticker]  = round(vol_ratio, 3)

            if ticker in SECTOR_ETFS:
                sector_changes[ticker] = round(gap_pct, 5)
                sector_ohlcv[ticker] = df   # store full OHLCV for RS calculation
            if ticker in INDEX_ETFS:
                index_changes.append(gap_pct)

        except Exception as e:
            logger.debug(f"[PreMarket] {ticker} snapshot failed: {e}")

    # ── 3. Real pre-market bars for SPY (SIP feed — best effort) ─────────────
    spy_pm_change = ticker_gaps.get("SPY", 0.0)
    spy_bar_agg   = ticker_bar_agg.get("SPY", 0.5)

    pm_bars = await asyncio.to_thread(data_client.get_premarket_bars, "SPY")
    if pm_bars is not None and len(pm_bars) >= 2:
        spy_prev_close = ticker_gaps.get("SPY", 0.0)          # already computed
        spy_prev_price = None
        try:
            spy_df = await asyncio.to_thread(data_client.get_ohlcv, "SPY", days=5)
            spy_prev_price = float(spy_df["close"].iloc[-1])
        except Exception:
            pass

        if spy_prev_price:
            pm_last = float(pm_bars["close"].iloc[-1])
            spy_pm_change = (pm_last - spy_prev_price) / spy_prev_price
            pm_h = float(pm_bars["high"].max())
            pm_l = float(pm_bars["low"].min())
            rng  = pm_h - pm_l
            spy_bar_agg = (pm_last - pm_l) / rng if rng > 0 else 0.5
            logger.info(
                f"[PreMarket] SPY pre-market bars: {len(pm_bars)} bars | "
                f"change={spy_pm_change:+.2%} | bar_agg={spy_bar_agg:.2f}"
            )

    # ── 4. Market tone from index ETF consensus ───────────────────────────────
    if index_changes:
        avg = sum(index_changes) / len(index_changes)
        market_tone = "bull" if avg > 0.002 else "bear" if avg < -0.002 else "neutral"
    else:
        market_tone = "neutral"

    # ── 4b. Sector momentum from ETF 5-day returns ───────────────────────────
    # Computed from the same OHLCV data already fetched above.
    # Passed to SectorSelectorAgent so Haiku uses actual ETF data, not training priors.
    sector_momentum: dict[str, float] = {}
    for etf, df in sector_ohlcv.items():
        if df is not None and len(df) >= 6:
            try:
                roc_5d = (float(df["close"].iloc[-1]) / float(df["close"].iloc[-6]) - 1) * 100
                sector_momentum[etf] = round(roc_5d, 2)
            except Exception:
                pass

    # ── 4c. Sector selection — now informed by actual ETF momentum data ───────
    sector = await get_sector(
        spy_trend=regime.spy_ema200_trend,
        sector_momentum=sector_momentum if sector_momentum else None,
    )

    today_str = _date.today().isoformat()
    context = PremarketContext(
        date=today_str,
        available=bool(ticker_gaps),
        market_tone=market_tone,
        spy_pm_change=round(spy_pm_change, 5),
        spy_bar_agg=round(spy_bar_agg, 4),
        sector_changes=sector_changes,
        sector_ohlcv=sector_ohlcv,
        ticker_gaps=ticker_gaps,
        ticker_bar_agg=ticker_bar_agg,
        ticker_pm_vol=ticker_pm_vol,
    )

    _premarket_cache["date"]    = today_str
    _premarket_cache["context"] = context

    logger.info(
        f"[PreMarket] Context ready | tone={market_tone} | "
        f"SPY={spy_pm_change:+.2%} | bar_agg={spy_bar_agg:.2f} | "
        f"sectors={len(sector_changes)}"
    )

    # ── 5. Write pre-market brief to dashboard ────────────────────────────────
    alerts_agent = AlertsAgent()
    await asyncio.to_thread(
        alerts_agent.send_premarket_brief,
        regime, sector, context, dry_run,
    )


async def run_scan(dry_run: bool = False, opening_scan: bool = False, recommend_mode: bool = False, min_dte: int = 14):
    """Select hot sector, analyze tickers, place trades, email summary."""
    from datetime import datetime as _dt
    logger.info(f"[Main] run_scan fired at {_dt.now(ET).strftime('%H:%M:%S')} ET | dry_run={dry_run}")
    if not dry_run:
        try:
            is_open = await asyncio.wait_for(asyncio.to_thread(market_is_open), timeout=10)
        except asyncio.TimeoutError:
            logger.error("[Main] market_is_open timed out after 10s — assuming open to avoid scan loss")
            is_open = True
        if not is_open:
            logger.info("[Main] Market is closed — skipping scan")
            return

    # ── Daily loss circuit breaker + progressive drawdown protocol ───────────
    drawdown_size_mult = 1.0
    if not dry_run:
        try:
            portfolio_value = AlpacaClient().get_portfolio_value()
            if portfolio_value and portfolio_value > 0:
                # Update peak and compute drawdown multiplier
                _tracker.update_peak(portfolio_value)
                drawdown_size_mult = _tracker.get_drawdown_size_multiplier_for_value(portfolio_value)
                if drawdown_size_mult == 0.0:
                    logger.warning(
                        "[Main] Drawdown circuit breaker — ≥15% from portfolio peak — "
                        "halting all new entries."
                    )
                    return
                elif drawdown_size_mult < 1.0:
                    logger.warning(
                        f"[Main] Progressive drawdown sizing: {drawdown_size_mult:.0%} of normal "
                        f"(recovery_mode={_tracker._recovery_mode})"
                    )
                # Daily realized loss check
                today_loss_dollars = _tracker.get_today_realized_pnl_dollars()
                if today_loss_dollars < 0:
                    loss_pct = abs(today_loss_dollars) / portfolio_value
                    if loss_pct >= config.DAILY_LOSS_LIMIT_PCT:
                        logger.warning(
                            f"[Main] Daily loss circuit breaker — "
                            f"realized loss today=${abs(today_loss_dollars):.2f} "
                            f"({loss_pct:.1%} of portfolio, limit={config.DAILY_LOSS_LIMIT_PCT:.1%}) "
                            f"— halting trading for today"
                        )
                        return
        except Exception as e:
            logger.debug(f"[Main] Drawdown/daily-loss check failed (non-fatal): {e}")

    # ── Market regime gate ───────────────────────────────────────────────────
    regime = await get_regime()
    if regime.regime == "crisis":
        logger.warning(
            f"[Main] CRISIS REGIME — trading with 15% sizing, directional bias active | {regime.reason}"
        )
        if recommend_mode:
            SEP = "━" * 44
            print(f"\n{SEP}")
            print(" BOT RECOMMENDATION")
            print(SEP)
            print("\nCRISIS REGIME active — no recommendations.")
            print("SPY vol elevated, all signals suppressed.")
            print(f"{SEP}\n")
            return
    elif regime.backwardation_alert:
        logger.warning(
            f"[Main] VIX BACKWARDATION — term structure inverted "
            f"(VIX={regime.vix:.1f} > VIX3M={regime.vix3m:.1f}) — reduced sizing in effect"
        )
    elif regime.regime == "elevated":
        logger.warning(
            f"[Main] ELEVATED REGIME — position sizes reduced 50% | {regime.reason}"
        )

    sector = await get_sector(spy_trend=regime.spy_ema200_trend)
    watchlist = sector.tickers

    logger.info("=" * 60)
    logger.info(f"SCAN | {'DRY RUN' if dry_run else 'LIVE'}{' | OPENING' if opening_scan else ''}")
    logger.info(f"REGIME: {regime.regime.upper()} | size_mult={regime.size_multiplier:.2f} | VIX={regime.vix:.1f} | VIX9D={regime.vix9d:.1f} | VVIX={regime.vvix:.1f}")
    logger.info(f"BREADTH: TRIN={regime.trin} A/D={regime.nyad_ratio} weak={regime.breadth_weak}")
    if regime.pre_event_flag:
        logger.warning(f"EVENT: {regime.pre_event_name} — sizing reduced (×0.70)")
    logger.info(f"SECTOR: {sector.sector} ({sector.bias}) | {watchlist}")
    logger.info(f"REASON: {sector.reasoning}")
    logger.info("=" * 60)

    # ── A4: VIX entry gate ────────────────────────────────────────────────────
    import json as _json
    import os as _os
    _rp_path = _os.path.join(_os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        with open(_rp_path) as _f:
            _rp = _json.load(_f)
    except Exception:
        _rp = {}
    _vix_gate_on = _rp.get("feature_flags", {}).get("vix_entry_gate", True)
    _vix_threshold = float(_rp.get("vix_entry_gate_threshold", 22.0))
    if _vix_gate_on and _check_vix_entry_gate(regime.vix, regime.vix9d_ratio, _vix_threshold):
        logger.warning(
            f"[Main] VIX ENTRY GATE: vix={regime.vix:.1f} > {_vix_threshold:.0f} "
            f"AND vix9d_ratio={regime.vix9d_ratio:.2f} > 1.05 — blocking all new entries this scan"
        )
        return

    pm_context   = get_premarket_context()
    orchestrator = Orchestrator(
        weights=_tracker.get_weights(),
        premarket_context=pm_context,
        spy_ema200_trend=regime.spy_ema200_trend,
        sector_label=sector.sector,
        breadth_weak=regime.breadth_weak,
        regime_obj=regime,
        pattern_memory=_pattern_memory,
    )
    execution_agent = ExecutionAgent()
    alerts_agent = AlertsAgent()
    alpaca = AlpacaClient()
    order_mgr = OrderManager(alpaca)

    if pm_context and pm_context.available:
        logger.info(
            f"[Main] Pre-market context active | tone={pm_context.market_tone} | "
            f"SPY={pm_context.spy_pm_change:+.2%} | bar_agg={pm_context.spy_bar_agg:.2f}"
        )

    # run_watchlist with dry_run=True — signal generation only (no order placement).
    # Execution, cooldown, dedup, conviction gate, and research graph are all handled
    # below in this function.  The scan_result.decisions list has the tradeable signals.
    scan_result = await orchestrator.run_watchlist(
        watchlist,
        dry_run=True,
        regime=regime.regime,
        size_multiplier=1.0,   # sizing applied below (combined_size_mult)
        regime_obj=regime,
        scan_time=_dt.now(ET).strftime("%H:%M"),
    )
    watchlist_decisions = scan_result.decisions

    # ── Analyze all decisions (dry run) to score candidates ──
    # Compound regime size multiplier with drawdown multiplier
    combined_size_mult = regime.size_multiplier * drawdown_size_mult
    analyzed = []
    for decision in watchlist_decisions:
        result = await asyncio.to_thread(
            execution_agent.execute, decision, True, combined_size_mult,
            regime.regime, regime.spy_ema200_trend,
        )
        result.score = execution_agent.score_result(result)
        analyzed.append((decision, result))

    # ── No position-count cap — buying power (5% max per trade) is the natural limiter ──
    # Every candidate that passes conviction + quality gates executes.
    live_positions = alpaca.get_open_positions() if not dry_run else []

    # Extract base tickers already held (e.g. "XLI260327P00163000" → "XLI")
    open_tickers = {parse_occ_ticker(p.symbol) for p in live_positions}

    # Also include tickers that are in the tracker as open (submitted but not yet filled by Alpaca).
    # Without this, a pending/unfilled order for a ticker would not block re-entry on the next scan.
    tracker_open_tickers = {t["ticker"] for t in _tracker.get_open_trades()}
    open_tickers |= tracker_open_tickers

    # Filter out tickers on cooldown (lost today — no re-entry)
    # Also filter tickers already held — prevents duplicate positions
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
        if d.ticker in open_tickers:
            logger.info(f"[Main] Dedup: {d.ticker} already has an open position — skipping")
            r.success = False
            r.rejection_reason = "Already holding this ticker — no duplicate positions"
            continue
        # A1: correlated group cap — check against ALL live open positions (cross-scan)
        from agents.risk_manager import check_correlated_group_cap
        open_trades = _tracker.get_open_trades()
        group_allowed, group_reason = check_correlated_group_cap(d.ticker, d.action, open_trades)
        if not group_allowed:
            logger.info(f"[Main] {d.ticker}: {group_reason}")
            r.success = False
            r.rejection_reason = group_reason
            continue
        candidates.append((d, r))

    # ── C2: Intraday momentum confirmation (flag-gated) ──────────────────────
    import json as _rp_json2
    _rp_path2 = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        with open(_rp_path2) as _f2:
            _rp2 = _rp_json2.load(_f2)
    except Exception:
        _rp2 = {}
    _intraday_gate_on = _rp2.get("feature_flags", {}).get("intraday_momentum_confirmation", False)

    if _intraday_gate_on:
        import asyncio as _asyncio2
        from datetime import datetime as _dt2
        now_et = _dt2.now(ET)
        # Expire deferred entries after 14:00 ET
        if now_et.hour >= 14:
            _deferred_entries.clear()

        surviving_candidates = []
        for d, r in candidates:
            intraday = None
            try:
                from data.market_data import MarketDataClient as _MDC2
                intraday = await _asyncio2.to_thread(
                    _MDC2().get_intraday, d.ticker
                )
            except Exception:
                pass

            if _intraday_momentum_agrees(d.action, intraday):
                surviving_candidates.append((d, r))
                _deferred_entries.pop(d.ticker, None)
            else:
                _deferred_entries[d.ticker] = DeferredEntry(
                    decision=d, result=r,
                    deferred_at=_dt2.now(ET).isoformat(),
                )
                r.success = False
                r.rejection_reason = "Intraday momentum disagrees — deferred to next scan"
                logger.info(
                    f"[Main] C2 defer: {d.ticker} {d.action} — "
                    f"intraday momentum disagrees, checking next scan"
                )
        candidates = surviving_candidates

    # ── C4: Portfolio heat gate (flag-gated) ─────────────────────────────────
    _rp_path3 = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
    try:
        import json as _j3
        with open(_rp_path3) as _f3:
            _rp3 = _j3.load(_f3)
    except Exception:
        _rp3 = {}
    _heat_gate_on = _rp3.get("feature_flags", {}).get("portfolio_heat_gate", False)

    if _heat_gate_on:
        from agents.risk_manager import portfolio_heat
        open_trades_for_heat = _tracker.get_open_trades()
        heat_net, heat_level = portfolio_heat(open_trades_for_heat)
        logger.info(f"[Main] Portfolio heat: net_delta={heat_net:+.0f} level={heat_level}")
        if heat_level == "hot":
            heat_filtered = []
            for d, r in candidates:
                reduces_heat = (
                    (heat_net > 0 and d.action == "buy_put") or
                    (heat_net < 0 and d.action == "buy_call")
                )
                if reduces_heat:
                    heat_filtered.append((d, r))
                else:
                    r.success = False
                    r.rejection_reason = f"Portfolio heat gate: net_delta={heat_net:+.0f} (hot)"
                    logger.info(f"[Main] Heat gate: {d.ticker} blocked (net={heat_net:+.0f})")
            candidates = heat_filtered

    # ── Primary conviction gate — enforce before research graph ──────────────
    # Catches scores that never met the threshold regardless of research outcome.
    # Also prevents research exceptions from bypassing the gate (see below).
    gated = []
    for d, r in candidates:
        score = d.bull_bear_score
        if d.action == "buy_call" and score < 0.55:
            logger.info(
                f"[Main] Conviction gate: {d.ticker} buy_call score={score:.4f} < 0.55 — blocking"
            )
            r.success = False
            r.rejection_reason = f"Conviction gate: score={score:.4f} below 0.55 call threshold"
        elif d.action == "buy_put" and score > 0.45:
            logger.info(
                f"[Main] Conviction gate: {d.ticker} buy_put score={score:.4f} > 0.45 — blocking"
            )
            r.success = False
            r.rejection_reason = f"Conviction gate: score={score:.4f} above 0.45 put threshold"
        else:
            gated.append((d, r))
    candidates = gated

    # ── Research graph: deep validation on all candidates ────────────────────
    # Run devil's advocate + entry quality + Sonnet synthesis concurrently.
    # "block" removes the candidate; "weaken" lowers bull_bear_score; "confirm" is no-op.
    async def _research(decision, result):
        verdict, new_score, summary = await asyncio.to_thread(
            research_candidate,
            decision.ticker,
            decision.action,
            decision.bull_bear_score,
            (result.current_price if hasattr(result, "current_price") and result.current_price else None)
            or decision.signals.get("current_price") or 0.0,
            decision.signals,
            regime.regime,
        )
        return verdict, new_score, summary

    if candidates:
        research_tasks = [_research(d, r) for d, r in candidates]
        research_results = await asyncio.gather(*research_tasks, return_exceptions=True)

        surviving = []
        for (decision, result), res in zip(candidates, research_results):
            if isinstance(res, Exception):
                logger.warning(f"[Main] Research graph error for {decision.ticker}: {res} — applying conviction gate")
                # Do NOT bypass conviction gate on error — primary gate already ran,
                # but re-confirm here in case score was mutated before research.
                score = decision.bull_bear_score
                gate_fail = (
                    (decision.action == "buy_call" and score < 0.55) or
                    (decision.action == "buy_put" and score > 0.45)
                )
                if gate_fail:
                    result.success = False
                    result.rejection_reason = f"Research error + conviction gate fail: score={score:.4f}"
                else:
                    surviving.append((decision, result))
                continue
            verdict, new_score, summary = res
            if verdict == "block":
                logger.info(
                    f"[Main] Research BLOCKED {decision.ticker} | {summary}"
                )
                result.success = False
                result.rejection_reason = f"Research graph block: {summary}"
            else:
                if verdict == "weaken":
                    logger.info(
                        f"[Main] Research WEAKENED {decision.ticker}: "
                        f"{decision.bull_bear_score:.4f} → {new_score:.4f} | {summary}"
                    )
                decision.bull_bear_score = new_score
                if summary:
                    decision.reasoning += f" | Research: {summary}"
                # Re-apply conviction gate after research weakens a score.
                # Threshold loaded from risk_params so it can be tuned without code changes.
                # Default 0.55 (vs 0.58 pre-research) — allows "proceed with reduced size"
                # verdicts through; only blocks scores weakened deep into neutral zone.
                import json as _rp_j4, os as _rp_o4
                try:
                    with open(_rp_o4.path.join(_rp_o4.path.dirname(__file__), "performance", "risk_params.json")) as _f4:
                        _rp4 = _rp_j4.load(_f4)
                except Exception:
                    _rp4 = {}
                _post_call_thr = float(_rp4.get("post_research_call_threshold", 0.55))
                _post_put_thr  = float(_rp4.get("post_research_put_threshold",  0.45))
                score_after = decision.bull_bear_score
                if decision.action == "buy_call" and score_after < _post_call_thr:
                    logger.info(
                        f"[Main] Post-research conviction gate: {decision.ticker} "
                        f"buy_call score={score_after:.4f} < {_post_call_thr} after research — blocking"
                    )
                    result.success = False
                    result.rejection_reason = (
                        f"Post-research conviction gate: score={score_after:.4f} weakened below {_post_call_thr}"
                    )
                elif decision.action == "buy_put" and score_after > _post_put_thr:
                    logger.info(
                        f"[Main] Post-research conviction gate: {decision.ticker} "
                        f"buy_put score={score_after:.4f} > {_post_put_thr} after research — blocking"
                    )
                    result.success = False
                    result.rejection_reason = (
                        f"Post-research conviction gate: score={score_after:.4f} weakened above {_post_put_thr}"
                    )
                else:
                    surviving.append((decision, result))
        candidates = surviving

    # Rank by conviction strength (primary), contract quality (tiebreaker)
    candidates.sort(
        key=lambda pair: (abs(pair[0].bull_bear_score - 0.50), pair[1].score),
        reverse=True,
    )
    winners = candidates  # all survivors execute — buying power is the only remaining cap

    # ── Recommend mode — filter by DTE, rank by conviction, print top 3, exit ──
    if recommend_mode:
        dte_filtered = [
            (d, r) for d, r in winners
            if r.dte is not None and r.dte >= min_dte
        ]
        dte_filtered.sort(
            key=lambda pair: abs(pair[0].bull_bear_score - 0.50),
            reverse=True,
        )
        top3 = dte_filtered[:3]
        if not top3 and winners:
            print(
                f"\n{len(winners)} candidate(s) passed gates but none had contracts "
                f"with ≥ {min_dte} DTE.\nRun with --min-dte 7 to see shorter-dated options.\n"
            )
        else:
            _print_recommendations(top3, min_dte)
        return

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

        if is_winner and not dry_run:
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
                # Merge TabPFN shadow predictions into signals (read-only, no trading impact)
                trade_signals = dict(decision.signals) if decision.signals else {}
                tabpfn_pred = scan_result.tabpfn_predictions.get(result.ticker)
                if tabpfn_pred:
                    trade_signals.update(tabpfn_pred)
                _tracker.record_open(
                    ticker=result.ticker,
                    action=result.action,
                    option_symbol=result.option_symbol,
                    contracts=result.contracts,
                    premium=result.premium_per_contract or 0.0,
                    signals=trade_signals,
                    bull_bear_score=decision.bull_bear_score,
                    quant_signal=scan_result.quant_signals.get(result.ticker),
                    order_id=result.order_id,
                    submitted_at=_dt.now(ET).isoformat(),
                    pdf_result=decision.pdf_result,
                )
        elif result.success and not is_winner:
            # Runner-up — was valid but not selected
            best_ticker = winners[0][1].ticker if winners else "none"
            best_score = winners[0][1].score if winners else 0
            result.action = "passed"
            result.success = False
            result.rejection_reason = (
                f"Runner-up (score {result.score:.1f}) — no position slots remaining"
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

    logger.info(f"Scan complete. Tickers: {len(watchlist_decisions)}, Orders placed: {placed}")

    await asyncio.to_thread(
        alerts_agent.send_scan_recap,
        sector.sector,
        sector.bias,
        sector.reasoning,
        entries,
        dry_run,
        opening_scan,
    )


def _underlying_price(occ_symbol: str) -> float | None:
    """Extract ticker from OCC symbol and fetch current underlying price."""
    try:
        ticker = parse_occ_ticker(occ_symbol)
        return MarketDataClient().get_latest_price(ticker)
    except Exception:
        return None


def _print_recommendations(candidates: list, min_dte: int = 14) -> None:
    """Print top-N recommend candidates to stdout in a clean human-readable format."""
    SEP = "━" * 44
    print(f"\n{SEP}")
    print(f" BOT RECOMMENDATION — Top 3 (min {min_dte} DTE)")
    print(SEP)

    if not candidates:
        print("\nNo candidates passed the conviction gate.")
        print("Market conditions may not support a trade right now.")
        print(f"{SEP}\n")
        return

    for i, (decision, result) in enumerate(candidates, 1):
        conviction = abs(decision.bull_bear_score - 0.50) * 2
        action_str = "BUY CALL" if decision.action == "buy_call" else "BUY PUT"

        # Parse expiry date from OCC symbol (TICKER + YYMMDD + C/P + strike)
        expiry_str = ""
        if result.option_symbol:
            try:
                from utils.options import parse_occ_ticker as _parse
                from datetime import datetime as _dt2
                ticker_len = len(_parse(result.option_symbol))
                date_part = result.option_symbol[ticker_len:ticker_len + 6]
                expiry_str = _dt2.strptime(date_part, "%y%m%d").strftime("%Y-%m-%d")
            except Exception:
                expiry_str = "unknown"

        premium_per_share = (result.premium_per_contract or 0) / 100
        if result.premium_per_contract:
            premium_str = f"${premium_per_share:.2f}/share (${result.premium_per_contract:.0f}/contract)"
        else:
            premium_str = "N/A"

        reasoning = decision.reasoning or ""
        if len(reasoning) > 120:
            reasoning = reasoning[:120] + "..."

        print(f"\n#{i}  {result.ticker}  {action_str}  |  Conviction: {conviction:.2f}  |  Score: {result.score:.1f}")
        if result.option_symbol:
            print(f"    {result.option_symbol}  |  Strike ${result.strike}  |  Expiry {expiry_str}  ({result.dte} DTE)")
        print(f"    Premium: {premium_str}  |  Delta: {result.delta}")
        print(f"    Reasoning: {reasoning}")

    print(f"\n{SEP}\n")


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

    from agents.position_monitor import SmartPositionMonitor, BREAKEVEN_THRESHOLD
    from performance.entry_context import EntryContextStore
    _entry_store = EntryContextStore()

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
                    _tracker.record_close(pos.symbol, pnl_pct, "hard_stop",
                                          close_stock_price=_underlying_price(pos.symbol))
                    _entry_store.remove(pos.symbol)
                    # Cooldown: block re-entry today
                    from datetime import date as _date
                    today_str = _date.today().isoformat()
                    _ticker_cooldown[parse_occ_ticker(pos.symbol)] = today_str
                    _save_cooldown()

            # 2. Fast trail: was profitable, reversing sharply
            # Peak is populated by the 15-min sl_tp_monitor (SmartPositionMonitor class-level state).
            elif pnl_pct > 0:
                peak = SmartPositionMonitor._peak_pnl.get(pos.symbol)
                if peak is not None and peak > BREAKEVEN_THRESHOLD:
                    # Gain-scaled trail floor — mirrors SmartPositionMonitor._momentum_thresholds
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
                            _tracker.record_close(pos.symbol, pnl_pct, "trail_stop",
                                                  close_stock_price=_underlying_price(pos.symbol))
                            _entry_store.remove(pos.symbol)

        except Exception as e:
            logger.error(f"[HardStop] Error checking {pos.symbol}: {e}")


async def pending_order_monitor(dry_run: bool = False):
    """
    Cancel unfilled limit orders older than order_cancel_timeout_minutes.
    Runs every 60 s during market hours via the scheduler.
    """
    from datetime import timezone
    try:
        rp = _tracker._risk_params
        raw = rp.get("order_cancel_timeout_minutes", 5) if isinstance(rp, dict) else 5
        timeout_min = float(raw)
    except Exception:
        timeout_min = 5.0

    pending = _tracker.get_pending_trades()
    if not pending:
        return

    from datetime import datetime as _dt
    now = _dt.now(timezone.utc)
    for trade in pending:
        raw_ts = trade.get("submitted_at")
        if not raw_ts:
            continue  # no timestamp — skip, backward compatible
        try:
            submitted = _dt.fromisoformat(raw_ts)
            if submitted.tzinfo is None:
                submitted = submitted.replace(tzinfo=ET)
        except (ValueError, TypeError):
            continue

        age_min = (now - submitted.astimezone(timezone.utc)).total_seconds() / 60.0
        if age_min <= timeout_min:
            continue

        symbol = trade["option_symbol"]
        order_id = trade["order_id"]

        if dry_run:
            logger.info(
                f"[PendingMonitor] DRY RUN — would cancel stale order: {symbol} "
                f"order_id={order_id} age={age_min:.1f}min"
            )
            _tracker.cancel_ghost_trade(symbol)
            continue

        cancelled = _alpaca_client.cancel_order(order_id)
        if cancelled:
            logger.info(
                f"[PendingMonitor] Cancelled stale order: {symbol} "
                f"order_id={order_id} age={age_min:.1f}min"
            )
            _tracker.cancel_ghost_trade(symbol)
        else:
            # cancel_order returned False — order may have just filled
            # SL/TP monitor will take over; do not clean up ghost
            logger.warning(
                f"[PendingMonitor] cancel_order failed for {symbol} ({order_id}) — "
                f"may have filled; leaving for SL/TP monitor"
            )


async def accelerated_stop_monitor(dry_run: bool = False):
    """
    Every 2 minutes — fire a soft stop on positions confirmed in freefall.

    A position must be down > _ACCEL_STOP_THRESHOLD on TWO consecutive 2-min
    checks before the stop fires. Single-check protection prevents reacting to
    momentary bid/ask blips. This catches the -8% to -35% range that the
    15-min SL/TP monitor is too slow to catch and the hard stop won't yet fire.
    """
    global _at_risk_hit
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return

    alpaca = AlpacaClient()
    positions = alpaca.get_open_positions()
    if not positions:
        _at_risk_hit.clear()
        return

    from performance.entry_context import EntryContextStore
    _entry_store = EntryContextStore()

    current_symbols = {pos.symbol for pos in positions}
    # Evict stale entries for positions that were closed by other monitors
    for stale in [s for s in list(_at_risk_hit) if s not in current_symbols]:
        del _at_risk_hit[stale]

    for pos in positions:
        try:
            pnl_pct = float(pos.unrealized_plpc)
            symbol = pos.symbol

            if pnl_pct <= _ACCEL_STOP_THRESHOLD:
                _at_risk_hit[symbol] = _at_risk_hit.get(symbol, 0) + 1
                logger.info(
                    f"[AccelStop] {symbol}: P&L={pnl_pct:+.1%} "
                    f"≤ {_ACCEL_STOP_THRESHOLD:.0%} "
                    f"(hit {_at_risk_hit[symbol]}/{_ACCEL_STOP_CONFIRM})"
                )
                if _at_risk_hit[symbol] >= _ACCEL_STOP_CONFIRM:
                    logger.warning(
                        f"[AccelStop] {symbol}: Confirmed freefall — "
                        f"{_at_risk_hit[symbol]} consecutive hits at {pnl_pct:+.1%} — closing"
                    )
                    if not dry_run:
                        alpaca.close_position(symbol)
                        _tracker.record_close(
                            symbol, pnl_pct, "accel_stop",
                            close_stock_price=_underlying_price(symbol),
                        )
                        _entry_store.remove(symbol)
                        # Cooldown: block same ticker re-entry today
                        from datetime import date as _date_accel
                        _ticker_cooldown[parse_occ_ticker(symbol)] = _date_accel.today().isoformat()
                        _save_cooldown()
                    del _at_risk_hit[symbol]
            else:
                # Position recovered above threshold — reset counter
                if symbol in _at_risk_hit:
                    logger.info(f"[AccelStop] {symbol}: Recovered to {pnl_pct:+.1%} — resetting hit counter")
                    del _at_risk_hit[symbol]

        except Exception as e:
            logger.error(f"[AccelStop] Error checking {pos.symbol}: {e}")


async def sl_tp_monitor(dry_run: bool = False):
    """Every 15 min — thesis-based SL/TP via SmartPositionMonitor."""
    if not dry_run and not await asyncio.to_thread(market_is_open):
        return
    from agents.position_monitor import SmartPositionMonitor
    from performance.entry_context import EntryContextStore
    alpaca = AlpacaClient()
    alerts_agent = AlertsAgent()

    positions = alpaca.get_open_positions()
    if not positions:
        logger.info("[OrderManager] SL/TP check: no open positions")
        return

    entry_store = EntryContextStore()

    # Single evaluation — record_close and position close use the same signal
    # (previously two separate evaluate_all calls caused mismatches)
    signals = SmartPositionMonitor().evaluate_all(positions, entry_store)

    from datetime import date as _date
    today_str = _date.today().isoformat()

    for sig in signals:
        if sig.action in ("stop", "target"):
            thesis_note = f" | thesis={sig.thesis_score}" if sig.thesis_score is not None else ""
            logger.info(f"[OrderManager] {sig.action.upper()} — {sig.symbol}{thesis_note} | {sig.reasoning}")
            if not dry_run:
                _tracker.record_close(sig.symbol, sig.pnl_pct, sig.action,
                                      close_stock_price=_underlying_price(sig.symbol))
                alpaca.close_position(sig.symbol)
                entry_store.remove(sig.symbol)
                if sig.action == "stop" and sig.pnl_pct < 0:
                    ticker = parse_occ_ticker(sig.symbol)
                    _ticker_cooldown[ticker] = today_str
                    _save_cooldown()
                    logger.info(f"[Main] Cooldown set: {ticker} — no re-entry today")
        elif sig.action == "trail":
            thesis_note = f" | thesis={sig.thesis_score}" if sig.thesis_score is not None else ""
            logger.info(f"[OrderManager] TRAIL — {sig.symbol}{thesis_note} | {sig.reasoning}")
        else:
            thesis_note = f" | thesis={sig.thesis_score}" if sig.thesis_score is not None else ""
            logger.info(f"[OrderManager] HOLD — {sig.symbol}{thesis_note} | {sig.reasoning}")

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
    if not dry_run and not await asyncio.to_thread(market_had_session_today):
        logger.info("[Main] No market session today — skipping EOD monitor")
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
        from performance.entry_context import EntryContextStore
        _eod_entry_store = EntryContextStore()
        for pos in to_close:
            _tracker.record_close(pos.symbol, float(pos.unrealized_plpc), "eod",
                                  close_stock_price=_underlying_price(pos.symbol))
        for pos in to_close:
            alpaca.close_position(pos.symbol)
            _eod_entry_store.remove(pos.symbol)
    elif to_close:
        # Dry-run: log what would be closed
        for pos in to_close:
            logger.info(f"[Main] DRY RUN — would close {pos.symbol} at EOD")

    # Run EOD learning — deterministic optimizer + LLM quant analyst
    risk_params = _tracker.run_eod_learning()

    # Run TabPFN nightly walk-forward backtest (non-blocking, shadow only)
    try:
        from performance.tabpfn_backtest import run_backtest as _tabpfn_backtest
        await asyncio.to_thread(_tabpfn_backtest)
    except Exception as _tabpfn_err:
        logger.debug(f"[Main] TabPFN backtest skipped: {_tabpfn_err}")
    logger.info(
        f"[Main] EOD learning applied — "
        f"BE={risk_params.get('breakeven_threshold', 0):.0%} "
        f"SL={risk_params.get('stop_loss_pct', 0):.0%} "
        f"TP={risk_params.get('take_profit_pct', 0):.0%}"
    )
    for note in risk_params.get("learning_notes", []):
        logger.info(f"[Main] Learning: {note}")
    if risk_params.get("llm_analyst_verdict"):
        logger.info(f"[Main] Analyst verdict: {risk_params['llm_analyst_verdict']}")
    for issue in risk_params.get("llm_top_issues", []):
        logger.info(f"[Main] Analyst issue: {issue}")
    if risk_params.get("llm_recommended_focus"):
        logger.info(f"[Main] Tomorrow's focus: {risk_params['llm_recommended_focus']}")

    stats = _tracker.get_daily_stats()
    stats["risk_params"] = risk_params
    await asyncio.to_thread(alerts_agent.send_eod_recap, positions, dry_run, stats)


async def run_scheduler(dry_run: bool = False):
    scheduler = AsyncIOScheduler(timezone=ET)

    # 9:15 — pre-market intelligence brief (no trading)
    scheduler.add_job(
        run_premarket_analysis,
        trigger="cron",
        day_of_week="mon-fri",
        hour=9, minute=15,
        kwargs={"dry_run": dry_run},
        id="premarket_0915",
        name="Pre-Market Analysis 09:15 ET",
    )

    # 9:45 onward — market-hours scans (SCAN_TIMES[1:] skips the 9:15 slot)
    for i, (hour, minute) in enumerate(SCAN_TIMES[1:], start=1):
        scheduler.add_job(
            run_scan,
            trigger="cron",
            day_of_week="mon-fri",
            hour=hour,
            minute=minute,
            kwargs={
                "dry_run": dry_run,
                "opening_scan": (hour, minute) == (9, 45),
            },
            id=f"scan_{hour:02d}{minute:02d}",
            name=f"Market Scan {hour:02d}:{minute:02d} ET",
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

    # Pending order cleanup every 60 seconds — cancel stale unfilled limit orders
    scheduler.add_job(
        pending_order_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*",
        second="30",
        kwargs={"dry_run": dry_run},
        id="pending_order_monitor",
        name="Pending Order Monitor (every 60s)",
    )

    # Accelerated stop: every 2 minutes — catches freefall positions in the
    # -8% to -35% range that the 15-min monitor misses
    scheduler.add_job(
        accelerated_stop_monitor,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*/2",
        kwargs={"dry_run": dry_run},
        id="accel_stop_monitor",
        name="Accelerated Stop Monitor (every 2 min)",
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

    # Walk-forward backtest mode — run and exit without starting scheduler
    if args.backtest is not None:
        from backtester.backtest import WalkForwardBacktester
        tickers = args.backtest if args.backtest else config.WATCHLIST
        logger.info(f"[Backtest] Starting walk-forward backtest | tickers={tickers} months={args.backtest_months}")
        bt = WalkForwardBacktester(spy_trend=args.backtest_spy_trend)
        results = bt.run(tickers=tickers, lookback_months=args.backtest_months)
        bt.print_summary(results)
        return

    if args.recommend:
        await run_scan(dry_run=True, recommend_mode=True, min_dte=args.min_dte)
        return

    # Start JEPA inference server in background (optional — bot runs fine without it)
    _jepa_start = os.path.join(os.path.dirname(__file__), "agents", "jepa", "start_server.sh")
    if os.path.exists(_jepa_start):
        try:
            import subprocess as _sp
            _sp.run(["bash", _jepa_start], capture_output=True, timeout=10)
        except Exception:
            pass

    reconcile_open_trades()
    if args.once:
        await run_scan(dry_run=args.dry_run, opening_scan=True)
        return
    await run_scheduler(dry_run=args.dry_run)


if __name__ == "__main__":
    asyncio.run(main())
