"""
Performance Tracker
===================
Tracks trade outcomes and adaptively adjusts ScoringAgent weights based on
which analytical agents correctly predicted the outcome of each closed trade.

Files written to trading_bot/performance/:
  trades.json   — full trade history (open + closed)
  weights.json  — current adaptive weights + per-trade adjustment log

Weight adjustment logic:
  After each closed trade, each agent is scored with a confidence-weighted
  alignment value (float) based on whether its signal aligned with the
  profitable direction.
    buy_call + win  -> bullish signals were correct
    buy_put  + win  -> bearish signals were correct
    buy_call + loss -> bullish signals were wrong
    buy_put  + loss -> bearish signals were wrong
  Neutral signals (e.g. sentiment ~0, options=sell_spread) score 0 — no adjustment.
  Learning rate is adaptive: decays with experience, boosted on loss streaks,
  reduced on win streaks. Weight updates are scaled by P&L magnitude.
  Regime detection (bull/bear/neutral) provides bonus adjustments to relevant agents.
"""

import json
import math
import os
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

from agents.pattern_memory import PatternMemory as _PatternMemory
from utils.logger import get_logger
from utils.options import parse_occ_ticker

logger = get_logger(__name__)

ET = ZoneInfo("America/New_York")

_BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE  = os.path.join(_BASE_DIR, "trades.json")
WEIGHTS_FILE = os.path.join(_BASE_DIR, "weights.json")
RISK_PARAMS_FILE = os.path.join(_BASE_DIR, "risk_params.json")

DEFAULT_WEIGHTS: dict[str, float] = {
    "technical":    0.30,
    "options":      0.20,
    "sentiment":    0.20,
    "llm_analysis": 0.30,
}

BASE_LR       = 0.12    # base learning rate, decays with experience
MIN_WEIGHT    = 0.05    # floor  — agent is never fully ignored
MAX_WEIGHT    = 0.45    # ceiling — no single agent dominates
# Per-agent caps: options agent gets a lower ceiling (binary signal, less reliable)
AGENT_MAX_WEIGHT = {
    "technical":    0.45,
    "options":      0.25,  # options signal is binary (buy_call/buy_put/skip), cap it
    "sentiment":    0.35,
    "llm_analysis": 0.45,
}

MAX_TRADES_HISTORY  = 500
MAX_WEIGHT_HISTORY  = 500

# Default risk parameters — overridden by learned values in risk_params.json
DEFAULT_RISK_PARAMS: dict = {
    "breakeven_threshold": 0.05,     # don't stop winners below this gain %
    "breakeven_min_checks": 3,       # must have been checked N times before breakeven stop
    "stop_loss_pct": -0.15,          # 3:1 R/R target: SL=-15% / TP=+45% breaks even at ~25% win rate
    "take_profit_pct": 0.45,
    "trail_trigger_ratio": 0.35,
    "hold_threshold": 55,            # overnight hold score threshold (0-100)
    "eod_tp_scale": {15: 0.20, 14: 0.35},
    "dte_stop_tighten": {1: -0.12, 2: -0.15, 3: -0.20, 5: -0.25},
    "last_updated": None,
    "learning_notes": [],
    # Drawdown circuit breaker state — persisted so it survives restarts
    "peak_portfolio_value": 0.0,
    "drawdown_recovery_mode": False,
}


def _serialize_quant_signal(signal) -> dict | None:
    """
    Serialize a QuantSignal dataclass to a flat dict for trade record storage.
    Returns None if signal is None.
    """
    if signal is None:
        return None
    fields = [
        # Gate values
        "iv_rv_ratio", "adx", "di_plus", "di_minus", "roc_5d", "roc_10d",
        "volume_ratio", "bb_pct", "atr_pct", "price_vs_ema200_pct",
        # Gate D composite
        "signal_score", "signal_score_gate", "min_signal_score",
        # Trend quality flags
        "adx_rising", "ema_stack_aligned", "macd_accelerating", "macd_histogram",
        # Breakout / squeeze flags
        "breakout_52w", "bb_squeeze_fired", "rsi_divergence",
        # Options flow flags
        "unusual_options_flow", "options_vol_oi_ratio", "pc_oi_ratio", "pc_oi_squeeze",
        # External confirmation flags
        "breadth_weak", "sector_etf_aligned", "sector_etf_roc_1d", "sector_etf_roc_5d",
        "rs_divergence", "rs_vs_sector", "orb_confirmed", "orb_high", "orb_low",
        # Catalyst / timing
        "days_to_earnings", "earnings_blocked", "earnings_window",
        # Vol environment
        "hv_pct_rank", "hv_low_rank",
        # Thresholds used at entry
        "iv_rv_threshold", "adx_threshold", "roc_threshold", "volume_threshold",
        # Context
        "sector", "spy_trend", "regime",
    ]
    return {f: getattr(signal, f, None) for f in fields}


class PerformanceTracker:

    def __init__(self):
        os.makedirs(_BASE_DIR, exist_ok=True)
        self._trades  = self._load_json(TRADES_FILE, default=[])
        self._wdata   = self._load_json(
            WEIGHTS_FILE,
            default={"weights": DEFAULT_WEIGHTS.copy(), "history": []},
        )
        self._risk_params = self._load_json(
            RISK_PARAMS_FILE, default=DEFAULT_RISK_PARAMS.copy(),
        )
        # Drawdown tracking: peak is persisted in risk_params so it survives restarts.
        self._peak_portfolio_value: float = float(
            self._risk_params.get("peak_portfolio_value", 0.0) or 0.0
        )
        # Recovery mode: True when drawdown hit >=15% and has not yet recovered to -7%
        self._recovery_mode: bool = bool(
            self._risk_params.get("drawdown_recovery_mode", False)
        )
        self._pattern_memory = None  # set via set_pattern_memory() after construction

    def set_pattern_memory(self, pm) -> None:
        """Wire a PatternMemory instance for outcome recording. Call once after construction."""
        self._pattern_memory = pm

    # ── Public API ─────────────────────────────────────────────────────────────

    def update_peak(self, current_portfolio_value: float) -> None:
        """
        Update the peak portfolio value if the current value is a new high.
        Also clears recovery mode once portfolio recovers to within -7% of peak.
        Call this once per scan before get_drawdown_size_multiplier_for_value().
        """
        if current_portfolio_value <= 0:
            return

        changed = False

        # Update peak if new high
        if current_portfolio_value > self._peak_portfolio_value:
            self._peak_portfolio_value = current_portfolio_value
            changed = True
            logger.info(
                f"[Tracker] New portfolio peak: ${self._peak_portfolio_value:,.2f}"
            )

        # Check recovery mode exit: drawdown has recovered to -7% watermark
        if self._recovery_mode and self._peak_portfolio_value > 0:
            dd = (self._peak_portfolio_value - current_portfolio_value) / self._peak_portfolio_value
            if dd <= 0.07:
                self._recovery_mode = False
                changed = True
                logger.info(
                    f"[Tracker] Drawdown recovery complete — drawdown now {dd:.1%} <= 7% "
                    f"watermark. Returning to normal sizing."
                )

        if changed:
            self._persist_drawdown_state()

    def get_drawdown_size_multiplier_for_value(self, current_portfolio_value: float) -> float:
        """
        Progressive drawdown reduction protocol (call after update_peak):

          < 5%   drawdown  -> 1.0  (full size)
          5-10%  drawdown  -> 0.75 (25% reduction)
          10-15% drawdown  -> 0.50 (half size)
          >= 15% drawdown  -> 0.0  (circuit breaker — halt all new trades)
          recovery mode    -> 0.5  (half size until recovered to -7% watermark)

        Returns a float multiplier to compound with the regime size_multiplier.
        """
        if current_portfolio_value <= 0 or self._peak_portfolio_value <= 0:
            return 1.0

        # Recovery mode overrides normal drawdown calculation
        if self._recovery_mode:
            logger.warning(
                f"[Tracker] Recovery mode active — position sizes at 50% until "
                f"drawdown recovers to <=7% of peak ${self._peak_portfolio_value:,.2f}"
            )
            return 0.5

        dd = (self._peak_portfolio_value - current_portfolio_value) / self._peak_portfolio_value

        if dd < 0.05:
            return 1.0
        elif dd < 0.10:
            logger.warning(
                f"[Tracker] Drawdown {dd:.1%} (5-10% band) — "
                f"reducing new position sizes by 25% (0.75x)"
            )
            return 0.75
        elif dd < 0.15:
            logger.warning(
                f"[Tracker] Drawdown {dd:.1%} (10-15% band) — "
                f"reducing new position sizes by 50% (0.50x)"
            )
            return 0.50
        else:
            # >= 15% — trigger circuit breaker and enter recovery mode
            logger.error(
                f"[Tracker] DRAWDOWN CIRCUIT BREAKER TRIGGERED: {dd:.1%} from peak "
                f"${self._peak_portfolio_value:,.2f} — halting all new trades. "
                f"Entering recovery mode (half sizing until drawdown <= 7%)."
            )
            self._recovery_mode = True
            self._persist_drawdown_state()
            return 0.0

    def _persist_drawdown_state(self) -> None:
        """Save peak_portfolio_value and recovery_mode to risk_params.json."""
        self._risk_params["peak_portfolio_value"] = round(self._peak_portfolio_value, 4)
        self._risk_params["drawdown_recovery_mode"] = self._recovery_mode
        self._save_json(RISK_PARAMS_FILE, self._risk_params)

    def record_open(
        self,
        ticker: str,
        action: str,
        option_symbol: str,
        contracts: int,
        premium: float,
        signals: dict,
        bull_bear_score: float,
        quant_signal=None,
        order_id: str | None = None,
        submitted_at: str | None = None,
        pdf_result: dict | None = None,
    ):
        """Save a newly opened trade with its agent signals."""
        closed_count = sum(1 for t in self._trades if t["closed"])
        # Extract stock price at entry from signals for directional accuracy tracking
        entry_stock_price = signals.get("tech_close") if signals else None

        trade = {
            "id":            f"{option_symbol}_{datetime.now(ET).strftime('%Y%m%d%H%M%S')}",
            "trade_number":  closed_count + len([t for t in self._trades if not t["closed"]]) + 1,
            "ticker":        ticker,
            "action":        action,
            "option_symbol": option_symbol,
            "contracts":     contracts,
            "premium":       premium,
            "open_date":     date.today().isoformat(),
            "open_time":     datetime.now(ET).isoformat(),
            "entry_stock_price": entry_stock_price,  # underlying price at entry
            "signals":       signals,
            "bull_bear_score": bull_bear_score,
            "quant":         _serialize_quant_signal(quant_signal),
            "pdf":           pdf_result,
            "closed":        False,
            "order_id":      order_id,
            "submitted_at":  submitted_at if submitted_at else (datetime.now(ET).isoformat() if order_id else None),
            "pnl_pct":       None,
            "outcome":       None,
            "close_reason":  None,
            "close_date":    None,
        }
        self._trades.append(trade)
        self._cap_trades()
        self._save_json(TRADES_FILE, self._trades)
        logger.info(
            f"[Tracker] Opened: {option_symbol} | {action} | {contracts} contracts"
        )

    def mark_overnight_hold(
        self, option_symbol: str, hold_score: int, pnl_at_decision: float
    ):
        """
        Mark an open trade as held overnight at 3:30 PM.
        Stores the hold score and P&L at decision time so the nightly
        calibration can evaluate whether the hold was profitable.
        """
        trade = self._find_open_trade(option_symbol)
        if trade is None:
            logger.warning(f"[Tracker] mark_overnight_hold: no open trade for {option_symbol}")
            return
        trade["held_overnight"]     = True
        trade["hold_score"]         = hold_score
        trade["pnl_at_hold_pct"]    = round(pnl_at_decision, 4)
        trade["hold_date"]          = date.today().isoformat()
        self._save_json(TRADES_FILE, self._trades)
        logger.info(
            f"[Tracker] Marked overnight hold: {option_symbol} | "
            f"hold_score={hold_score} | P&L at decision={pnl_at_decision:+.1%}"
        )

    def record_close(
        self,
        option_symbol: str,
        pnl_pct: float,
        close_reason: str,
        close_stock_price: Optional[float] = None,
    ):
        """
        Mark a trade as closed, record P&L, and trigger weight adjustment.
        Falls back to ticker-based lookup if exact symbol doesn't match.

        close_stock_price: underlying price at exit — used to compute
        underlying_direction_correct (did the stock move the right way?).
        """
        trade = self._find_open_trade(option_symbol)
        if trade is None:
            logger.warning(f"[Tracker] No open trade found for {option_symbol} — skipping")
            return

        outcome = "win" if pnl_pct > 0 else "loss"

        # Directional accuracy: did the underlying move in the predicted direction?
        direction_correct = None
        entry_px = trade.get("entry_stock_price")
        if entry_px and close_stock_price and entry_px > 0:
            underlying_moved_up = close_stock_price > entry_px
            predicted_up = trade.get("action") == "buy_call"
            direction_correct = (underlying_moved_up == predicted_up)

        update = {
            "closed":       True,
            "pnl_pct":      round(pnl_pct, 4),
            "outcome":      outcome,
            "close_reason": close_reason,
            "close_date":   date.today().isoformat(),
        }
        if close_stock_price is not None:
            update["close_stock_price"] = round(close_stock_price, 4)
        if direction_correct is not None:
            update["underlying_direction_correct"] = direction_correct
        trade.update(update)
        self._save_json(TRADES_FILE, self._trades)
        logger.info(
            f"[Tracker] Closed: {trade['option_symbol']} | {outcome} | "
            f"P&L={pnl_pct:+.1%} | reason={close_reason}"
        )
        self._update_weights(trade)
        self._run_stat_engine_if_ready()
        self._update_pdf_calibration(trade, outcome)

        # ── Pattern memory outcome recording ──────────────────────────────────────
        if self._pattern_memory is not None:
            qs = trade.get("quant") or {}
            if qs:
                fp = _PatternMemory.build_fingerprint(
                    sector=qs.get("sector"),
                    adx=qs.get("adx"),
                    iv_rv_ratio=qs.get("iv_rv_ratio"),
                    regime=qs.get("regime", "normal"),
                    spy_trend=qs.get("spy_trend", "unknown"),
                    direction=trade.get("action", ""),
                )
                self._pattern_memory.record_outcome(fp, pnl_pct)

    def get_open_trades(self) -> list[dict]:
        """Return all trades currently marked as open (closed=False)."""
        return [t for t in self._trades if not t["closed"]]

    def get_today_realized_pnl_dollars(self) -> float:
        """
        Return total realized P&L in dollars for today's closed trades.
        Used by the daily loss circuit breaker in main.py.
        Returns a negative number on net losses, positive on net gains.
        Note: premium is stored as $/contract (midpoint * 100 shares), so
        cost basis = premium * contracts (no additional *100 needed).
        """
        today = date.today().isoformat()
        today_closed = [
            t for t in self._trades
            if t.get("close_date") == today
            and t["closed"]
            and t.get("outcome") not in ("cancelled", None)
            and t.get("pnl_pct") is not None
        ]
        total_dollars = 0.0
        for t in today_closed:
            # pnl_pct is the fractional P&L on the option premium
            # premium is already stored as $/contract (midpoint × 100 shares)
            premium = t.get("premium", 0.0) or 0.0
            contracts = t.get("contracts", 1) or 1
            pnl_pct = t.get("pnl_pct", 0.0) or 0.0
            # cost basis = premium * contracts (premium is already per-contract dollars)
            cost_basis = premium * contracts
            total_dollars += pnl_pct * cost_basis
        return round(total_dollars, 2)

    def cancel_ghost_trade(self, option_symbol: str):
        """
        Mark ALL open trades for this option_symbol as cancelled (order never filled).
        Used during startup reconciliation when tracker has open trades
        but no matching Alpaca position exists.
        Cancels all matching entries (not just the first) to handle duplicate placements.
        """
        cancelled = 0
        for trade in self._trades:
            if trade["option_symbol"] == option_symbol and not trade["closed"]:
                trade.update({
                    "closed":       True,
                    "pnl_pct":      0.0,
                    "outcome":      "cancelled",
                    "close_reason": "unfilled",
                    "close_date":   date.today().isoformat(),
                })
                cancelled += 1
        if cancelled == 0:
            logger.warning(f"[Tracker] cancel_ghost_trade: no open trade for {option_symbol}")
            return
        self._save_json(TRADES_FILE, self._trades)
        logger.info(
            f"[Tracker] Cancelled {cancelled} ghost trade(s): {option_symbol} (order never filled)"
        )

    def get_pending_trades(self) -> list[dict]:
        """Return open trades that have an order_id — submitted but not yet confirmed filled."""
        return [
            t for t in self._trades
            if not t.get("closed") and t.get("order_id")
        ]

    def get_open_trades(self) -> list[dict]:
        """Return all trades currently marked as open (closed=False)."""
        return [t for t in self._trades if not t["closed"]]

    def cancel_ghost_trade(self, option_symbol: str):
        """
        Mark an open trade as cancelled (order never filled).
        Used during startup reconciliation when tracker has an open trade
        but no matching Alpaca position exists.
        """
        trade = self._find_open_trade(option_symbol)
        if trade is None:
            logger.warning(f"[Tracker] cancel_ghost_trade: no open trade for {option_symbol}")
            return
        trade.update({
            "closed":       True,
            "pnl_pct":      0.0,
            "outcome":      "cancelled",
            "close_reason": "unfilled",
            "close_date":   date.today().isoformat(),
        })
        self._save_json(TRADES_FILE, self._trades)
        logger.info(f"[Tracker] Cancelled ghost trade: {option_symbol} (order never filled)")

    def get_weights(self) -> dict[str, float]:
        return self._wdata["weights"].copy()

    def get_daily_stats(self) -> dict:
        today        = date.today().isoformat()
        today_closed = [t for t in self._trades if t.get("close_date") == today and t["closed"]
                        and t.get("outcome") != "cancelled"]
        today_opened = [t for t in self._trades if t.get("open_date") == today
                        and t.get("outcome") != "cancelled"]
        wins         = [t for t in today_closed if t["outcome"] == "win"]
        losses       = [t for t in today_closed if t["outcome"] == "loss"]

        all_closed   = [t for t in self._trades if t["closed"] and t["pnl_pct"] is not None
                        and t.get("outcome") != "cancelled"]
        all_wins     = [t for t in all_closed if t["outcome"] == "win"]
        all_losses   = [t for t in all_closed if t["outcome"] == "loss"]

        # P&L series for advanced stats
        pnl_series  = [t["pnl_pct"] for t in all_closed]
        win_pnls    = [t["pnl_pct"] for t in all_wins]
        loss_pnls   = [t["pnl_pct"] for t in all_losses]

        # Sharpe ratio (annualized, assume 252 trading days)
        sharpe_ratio = 0.0
        if len(pnl_series) >= 2:
            mean_pnl = sum(pnl_series) / len(pnl_series)
            variance = sum((p - mean_pnl) ** 2 for p in pnl_series) / (len(pnl_series) - 1)
            std_pnl  = math.sqrt(variance)
            if std_pnl > 0:
                sharpe_ratio = (mean_pnl / std_pnl) * math.sqrt(252)

        # Max drawdown (peak-to-trough in cumulative P&L)
        max_drawdown = 0.0
        if pnl_series:
            cumulative = 0.0
            peak       = 0.0
            for pnl in pnl_series:
                cumulative += pnl
                if cumulative > peak:
                    peak = cumulative
                dd = peak - cumulative
                if dd > max_drawdown:
                    max_drawdown = dd

        # Profit factor
        sum_wins   = sum(win_pnls) if win_pnls else 0.0
        sum_losses = sum(abs(p) for p in loss_pnls) if loss_pnls else 0.0
        profit_factor = (sum_wins / sum_losses) if sum_losses > 0 else (float("inf") if sum_wins > 0 else 0.0)

        # Averages
        avg_win_pct  = _avg(win_pnls)
        avg_loss_pct = _avg(loss_pnls)

        # Streaks
        win_streak, loss_streak = _current_streaks(all_closed)

        # Expectancy
        win_rate  = len(all_wins) / len(all_closed) if all_closed else 0.0
        loss_rate = 1.0 - win_rate
        expectancy = (win_rate * avg_win_pct) - (loss_rate * abs(avg_loss_pct))

        # Regime
        regime = _detect_regime(all_closed)

        # Trades today detail
        trades_today_detail = [
            {
                "ticker":   t.get("ticker", ""),
                "action":   t.get("action", ""),
                "pnl_pct":  t.get("pnl_pct", 0.0),
                "reason":   t.get("close_reason", ""),
            }
            for t in today_closed
        ]

        return {
            "today_opened":       len(today_opened),
            "today_closed":       len(today_closed),
            "today_wins":         len(wins),
            "today_losses":       len(losses),
            "today_avg_win":      _avg([t["pnl_pct"] for t in wins]),
            "today_avg_loss":     _avg([t["pnl_pct"] for t in losses]),
            "all_time_trades":    len(all_closed),
            "all_time_wins":      len(all_wins),
            "all_time_winrate":   len(all_wins) / len(all_closed) if all_closed else 0.0,
            "current_weights":    self.get_weights(),
            "today_trades":       today_closed,
            "weight_history":     self._wdata["history"][-5:],
            "sharpe_ratio":       round(sharpe_ratio, 4),
            "max_drawdown":       round(max_drawdown, 4),
            "profit_factor":      round(profit_factor, 4) if profit_factor != float("inf") else "inf",
            "avg_win_pct":        round(avg_win_pct, 4),
            "avg_loss_pct":       round(avg_loss_pct, 4),
            "win_streak":         win_streak,
            "loss_streak":        loss_streak,
            "expectancy":         round(expectancy, 4),
            "total_pnl_pct":      round(sum(pnl_series), 4) if pnl_series else 0.0,
            "regime":             regime,
            "trades_today_detail": trades_today_detail,
        }

    def get_risk_params(self) -> dict:
        """Return current adaptive risk parameters for the RiskManagementAgent."""
        return self._risk_params.copy()

    def run_eod_learning(self) -> dict:
        """
        End-of-day learning: analyze all historical trades and optimize risk
        parameters. Called after EOD close so all today's trades are recorded.

        Optimizes:
          1. Breakeven threshold — stop killing winners too early
          2. Stop-loss level — based on actual loss distribution
          3. Take-profit level — based on actual win distribution
          4. Trail trigger — when to start protecting gains
        Returns the updated risk params dict.
        """
        all_closed = [t for t in self._trades if t["closed"] and t["pnl_pct"] is not None
                      and t.get("outcome") != "cancelled"]
        if len(all_closed) < 3:
            logger.info("[Tracker] EOD learning: not enough trades yet for optimization")
            return self._risk_params

        wins  = [t for t in all_closed if t["outcome"] == "win"]
        losses = [t for t in all_closed if t["outcome"] == "loss"]
        notes = []

        # ── 1. Optimize breakeven threshold ──────────────────────────────────
        stop_wins = [t for t in wins if t.get("close_reason") == "stop"]
        target_wins = [t for t in wins if t.get("close_reason") == "target"]
        eod_wins = [t for t in wins if t.get("close_reason") == "eod"]

        old_be = self._risk_params.get("breakeven_threshold", 0.05)

        if stop_wins:
            avg_stop_win = _avg([t["pnl_pct"] for t in stop_wins])
            max_stop_win = max(t["pnl_pct"] for t in stop_wins)

            if avg_stop_win < 0.08:
                sorted_pnls = sorted([t["pnl_pct"] for t in stop_wins])
                p75_idx = int(len(sorted_pnls) * 0.75)
                new_be = max(sorted_pnls[p75_idx] + 0.02, 0.08)
                new_be = min(new_be, 0.20)
                notes.append(
                    f"Breakeven raised {old_be:.0%} -> {new_be:.0%}: "
                    f"stop-wins avg {avg_stop_win:.1%} (too small), "
                    f"max {max_stop_win:.1%}"
                )
            elif avg_stop_win > 0.15 and len(target_wins) > len(stop_wins):
                new_be = max(old_be - 0.02, 0.05)
                notes.append(
                    f"Breakeven lowered {old_be:.0%} -> {new_be:.0%}: "
                    f"stop-wins healthy at {avg_stop_win:.1%}"
                )
            else:
                new_be = old_be
        else:
            new_be = max(old_be, 0.08)
            if new_be != old_be:
                notes.append(f"Breakeven raised to {new_be:.0%} (no stop-wins to analyze)")

        # ── 2. Optimize stop-loss ────────────────────────────────────────────
        old_sl = self._risk_params.get("stop_loss_pct", -0.40)

        if losses:
            loss_pnls = sorted([t["pnl_pct"] for t in losses])
            avg_loss = _avg(loss_pnls)
            median_loss = loss_pnls[len(loss_pnls) // 2]

            if avg_loss < old_sl - 0.10:
                new_sl = max(old_sl + 0.05, -0.50)
                notes.append(
                    f"Stop tightened {old_sl:.0%} -> {new_sl:.0%}: "
                    f"avg loss {avg_loss:.1%} gaps through stop"
                )
            elif median_loss > old_sl + 0.10 and len(wins) > len(losses):
                new_sl = max(old_sl - 0.03, -0.35)
                notes.append(
                    f"Stop loosened {old_sl:.0%} -> {new_sl:.0%}: "
                    f"median loss {median_loss:.1%} above stop, win rate positive"
                )
            else:
                new_sl = old_sl
        else:
            new_sl = old_sl

        SL_FLOOR = -0.10
        SL_CEIL  = -0.35
        new_sl = min(new_sl, SL_FLOOR)
        new_sl = max(new_sl, SL_CEIL)

        # ── 3. Optimize take-profit ──────────────────────────────────────────
        old_tp = self._risk_params.get("take_profit_pct", 0.75)

        if target_wins:
            avg_target = _avg([t["pnl_pct"] for t in target_wins])
            if len(target_wins) >= 3 and avg_target >= old_tp * 0.9:
                new_tp = min(old_tp + 0.05, 1.50)
                notes.append(
                    f"Target raised {old_tp:.0%} -> {new_tp:.0%}: "
                    f"hitting targets consistently ({len(target_wins)} hits, avg {avg_target:.1%})"
                )
            else:
                new_tp = old_tp
        elif wins and not target_wins:
            max_win = max(t["pnl_pct"] for t in wins)
            if max_win < old_tp * 0.5:
                new_tp = max(max_win * 1.5, 0.30)
                new_tp = min(new_tp, old_tp)
                notes.append(
                    f"Target lowered {old_tp:.0%} -> {new_tp:.0%}: "
                    f"no target hits, best win was {max_win:.1%}"
                )
            else:
                new_tp = old_tp
        else:
            new_tp = old_tp

        # ── 4. Optimize trail trigger ────────────────────────────────────────
        old_trail = self._risk_params.get("trail_trigger_ratio", 0.52)

        if wins:
            win_pnls = sorted([t["pnl_pct"] for t in wins])
            median_win = win_pnls[len(win_pnls) // 2]
            if median_win < 0.10:
                new_trail = max(old_trail - 0.05, 0.30)
                notes.append(
                    f"Trail trigger lowered {old_trail:.0%} -> {new_trail:.0%}: "
                    f"median win only {median_win:.1%}"
                )
            elif median_win > 0.30:
                new_trail = min(old_trail + 0.03, 0.65)
                notes.append(
                    f"Trail trigger raised {old_trail:.0%} -> {new_trail:.0%}: "
                    f"median win healthy {median_win:.1%}"
                )
            else:
                new_trail = old_trail
        else:
            new_trail = old_trail

        # ── 5. Win/loss asymmetry check ──────────────────────────────────────
        if wins and losses:
            avg_win = _avg([t["pnl_pct"] for t in wins])
            avg_loss = _avg([abs(t["pnl_pct"]) for t in losses])
            if avg_loss > avg_win * 3:
                notes.append(
                    f"CRITICAL: Loss/win asymmetry — avg loss {avg_loss:.1%} "
                    f"vs avg win {avg_win:.1%} ({avg_loss/avg_win:.1f}x). "
                    f"Tightening stops and raising breakeven."
                )
                new_sl = max(new_sl + 0.05, old_sl + 0.05)
                new_sl = max(new_sl, -0.50)
                new_sl = min(new_sl, SL_FLOOR)
                new_be = min(new_be + 0.03, 0.20)

        # ── 6. Calibrate overnight hold threshold ────────────────────────────
        new_hold_threshold = self._calibrate_hold_threshold(all_closed)
        if new_hold_threshold != self._risk_params.get("hold_threshold", 55):
            notes.append(
                f"Hold threshold adjusted -> {new_hold_threshold} "
                f"(was {self._risk_params.get('hold_threshold', 55)})"
            )

        # ── 7. Generate quantstats performance report ─────────────────────────
        self._generate_quantstats_report(all_closed)

        # ── 8. Run statistical significance analysis ──────────────────────────
        self._run_strategy_analysis(all_closed, notes)

        # ── 9. LLM analyst pass — quant trading lens on performance ─────────
        today_str = date.today().isoformat()
        today_closed = [t for t in all_closed if t.get("close_date") == today_str]
        llm_analysis = {}
        try:
            from agents.eod_analyst import EODAnalystAgent
            analyst = EODAnalystAgent()
            llm_analysis = analyst.analyze(
                all_closed=all_closed,
                today_closed=today_closed,
                deterministic_params={
                    "breakeven_threshold": round(new_be, 4),
                    "stop_loss_pct":       round(new_sl, 4),
                    "take_profit_pct":     round(new_tp, 4),
                    "trail_trigger_ratio": round(new_trail, 4),
                    "hold_threshold":      new_hold_threshold,
                    "learning_notes":      notes,
                },
                current_weights=self._wdata["weights"].copy(),
            )
            # Merge LLM parameter overrides (already safety-rail validated)
            overrides = llm_analysis.get("parameter_overrides", {})
            if overrides.get("stop_loss_pct") is not None:
                new_sl = overrides["stop_loss_pct"]
                notes.append(f"LLM override stop_loss → {new_sl:.0%}: {llm_analysis.get('analyst_verdict', '')[:80]}")
            if overrides.get("take_profit_pct") is not None:
                new_tp = overrides["take_profit_pct"]
                notes.append(f"LLM override take_profit → {new_tp:.0%}")
            if overrides.get("breakeven_threshold") is not None:
                new_be = overrides["breakeven_threshold"]
                notes.append(f"LLM override breakeven → {new_be:.0%}")
            if overrides.get("trail_trigger_ratio") is not None:
                new_trail = overrides["trail_trigger_ratio"]
                notes.append(f"LLM override trail_trigger → {new_trail:.0%}")
            if overrides.get("hold_threshold") is not None:
                new_hold_threshold = int(overrides["hold_threshold"])
                notes.append(f"LLM override hold_threshold → {new_hold_threshold}")

            # Apply agent weight nudges
            nudges = llm_analysis.get("agent_weight_nudges", {})
            if nudges:
                w = self._wdata["weights"]
                MIN_W, MAX_W = 0.05, 0.45
                AGENT_MAX = {"technical": 0.45, "options": 0.25, "sentiment": 0.35, "llm_analysis": 0.45}
                for agent, delta in nudges.items():
                    if agent in w:
                        new_w = max(MIN_W, min(AGENT_MAX.get(agent, MAX_W), w[agent] + delta))
                        notes.append(f"LLM weight nudge {agent}: {w[agent]:.3f} → {new_w:.3f} (Δ{delta:+.3f})")
                        w[agent] = round(new_w, 4)
                # Re-normalize so weights sum to 1.0
                total = sum(w.values())
                if total > 0:
                    for k in w:
                        w[k] = round(w[k] / total, 4)
                self._wdata["weights"] = w
                self._save_json(WEIGHTS_FILE, self._wdata)
                logger.info(f"[Tracker] LLM weight nudges applied: {nudges}")

        except Exception as e:
            logger.error(f"[Tracker] LLM analyst error (non-fatal, using deterministic): {e}")

        # ── Save updated params ──────────────────────────────────────────────
        self._risk_params.update({
            "breakeven_threshold": round(new_be, 4),
            "breakeven_min_checks": 3,
            "stop_loss_pct": round(new_sl, 4),
            "take_profit_pct": round(new_tp, 4),
            "trail_trigger_ratio": round(new_trail, 4),
            "hold_threshold": new_hold_threshold,
            "last_updated": date.today().isoformat(),
            "learning_notes": notes,
            "llm_analyst_verdict":   llm_analysis.get("analyst_verdict", ""),
            "llm_top_issues":        llm_analysis.get("top_issues", []),
            "llm_recommended_focus": llm_analysis.get("recommended_focus", ""),
            "stats_snapshot": {
                "total_trades": len(all_closed),
                "win_rate": len(wins) / len(all_closed),
                "avg_win": round(_avg([t["pnl_pct"] for t in wins]), 4) if wins else 0,
                "avg_loss": round(_avg([t["pnl_pct"] for t in losses]), 4) if losses else 0,
                "stop_wins": len(stop_wins) if stop_wins else 0,
                "target_wins": len(target_wins) if target_wins else 0,
                "eod_wins": len(eod_wins) if eod_wins else 0,
            },
            # Preserve drawdown state across EOD learning
            "peak_portfolio_value": round(self._peak_portfolio_value, 4),
            "drawdown_recovery_mode": self._recovery_mode,
        })
        self._save_json(RISK_PARAMS_FILE, self._risk_params)

        # ── 10. Meta-analyst (quant-aware LLM — reads stat engine report) ────────
        try:
            from agents.meta_analyst import MetaAnalystAgent
            MetaAnalystAgent().run()
        except Exception as e:
            logger.warning(f"[Tracker] MetaAnalyst failed (non-fatal): {e}")

        logger.info(
            f"[Tracker] EOD Learning complete | "
            f"BE={new_be:.0%} SL={new_sl:.0%} TP={new_tp:.0%} trail={new_trail:.0%}"
        )
        for note in notes:
            logger.info(f"[Tracker] Learning: {note}")

        return self._risk_params

    def _calibrate_hold_threshold(self, all_closed: list) -> int:
        """
        Nightly calibration: find the Hold Score threshold where overnight holds
        become net-positive by comparing P&L at hold decision vs. final close P&L.

        Requires >= 10 completed overnight holds to calibrate; otherwise returns
        the current threshold unchanged.
        """
        current_threshold = self._risk_params.get("hold_threshold", 55)
        overnight = [
            t for t in all_closed
            if t.get("held_overnight") and t.get("pnl_at_hold_pct") is not None
        ]

        if len(overnight) < 10:
            return current_threshold

        buckets: dict[int, list[float]] = {}
        for t in overnight:
            score  = t.get("hold_score", 50)
            gain   = (t["pnl_pct"] or 0.0) - t["pnl_at_hold_pct"]
            bucket = (score // 10) * 10
            buckets.setdefault(bucket, []).append(gain)

        optimal = current_threshold
        for bucket in sorted(buckets.keys()):
            avg_gain = _avg(buckets[bucket])
            if avg_gain > 0:
                optimal = bucket
                break

        optimal = max(40, min(75, optimal))

        if optimal != current_threshold:
            logger.info(
                f"[Tracker] Hold threshold calibrated: {current_threshold} -> {optimal} "
                f"(from {len(overnight)} overnight holds)"
            )
        return optimal

    def _run_strategy_analysis(self, all_closed: list, notes: list):
        """
        Run full statistical significance analysis on closed trades.
        Appends key actionable findings to learning notes and saves
        detailed results to performance/strategy_stats.json.
        """
        try:
            from performance.strategy_analyzer import StrategyAnalyzer
            analyzer = StrategyAnalyzer()
            result   = analyzer.analyze(all_closed)
            if result.get("insufficient_data"):
                return
            grade   = result.get("grade", "?")
            signals = result.get("actionable_signals", [])
            notes.append(f"[StatAnalysis] Strategy grade: {grade} | {len(signals)} signals")
            critical = [s for s in signals if s.startswith("CRITICAL") or s.startswith("AGENT EDGE")]
            for sig in critical[:3]:
                notes.append(f"[StatAnalysis] {sig}")
        except Exception as exc:
            logger.warning(f"[Tracker] Strategy analysis failed (non-fatal): {exc}")

    def _generate_quantstats_report(self, all_closed: list):
        """
        Generate a quantstats HTML tearsheet from closed trade history.
        Requires: pip install quantstats
        Output: performance/report.html
        """
        if len(all_closed) < 5:
            return

        try:
            import quantstats as qs
            import pandas as pd

            daily: dict[str, list] = {}
            for t in all_closed:
                d = t.get("close_date")
                if d and t["pnl_pct"] is not None:
                    daily.setdefault(d, []).append(t["pnl_pct"])

            if len(daily) < 3:
                return

            dates = sorted(daily.keys())
            returns_data = {d: sum(v) / len(v) for d, v in daily.items()}
            returns = pd.Series(returns_data)
            returns.index = pd.to_datetime(returns.index)
            returns = returns.sort_index()

            report_path = os.path.join(_BASE_DIR, "report.html")
            qs.reports.html(
                returns,
                output=report_path,
                title="Trading Bot Performance",
                download_filename=report_path,
            )
            logger.info(f"[Tracker] Quantstats report written -> {report_path}")

        except ImportError:
            logger.debug("[Tracker] quantstats not installed — skipping report generation")
        except Exception as e:
            logger.warning(f"[Tracker] Quantstats report failed: {e}")

    # ── Weight adjustment ──────────────────────────────────────────────────────

    def _update_weights(self, trade: dict):
        """
        Shift each agent's weight based on whether its signal aligned with the
        profitable direction of the just-closed trade.
        """
        action  = trade["action"]
        outcome = trade["outcome"]
        signals = trade.get("signals", {})
        pnl_pct = trade.get("pnl_pct", 0.0)

        if (action == "buy_call" and outcome == "win") or \
           (action == "buy_put"  and outcome == "loss"):
            correct = "bull"
        else:
            correct = "bear"

        # Map quant signal fields to alignment scores.
        # trade["quant"] holds the serialized QuantSignal written at record_open().
        quant = trade.get("quant") or {}

        # technical ← DI+/DI- trend direction vs trade outcome
        di_plus  = quant.get("di_plus")  or 0.0
        di_minus = quant.get("di_minus") or 0.0
        adx_val  = quant.get("adx")      or 25.0
        di_direction = "bull" if di_plus > di_minus else "bear"
        di_confidence = min(0.9, abs(di_plus - di_minus) / max(adx_val, 1.0))

        # options ← unusual options flow (directional if detected, skip otherwise)
        flow_strategy = action if quant.get("unusual_options_flow") else "skip"

        # sentiment ← sector ETF alignment + breadth headwind
        sector_score = (
            (0.6  if quant.get("sector_etf_aligned") else 0.0) +
            (-0.3 if quant.get("breadth_weak")       else 0.0)
        )

        # llm_analysis ← overall signal quality: was a high-scoring setup correct?
        signal_score = quant.get("signal_score") or 0
        min_score    = quant.get("min_signal_score") or 4
        excess       = max(0, signal_score - min_score)
        score_confidence = min(0.9, 0.3 + excess * 0.1)
        # llm_analysis proxy: direction always matches trade action (buy_call=bull, buy_put=bear).
        # Confidence scales with signal quality (score excess above min_signal_score).
        # This slot tracks "did high-confidence setups win?" — not a live LLM prediction.
        score_bias = "bull" if action == "buy_call" else "bear"

        alignment = {
            "technical":    _tech_align(di_direction, correct, di_confidence),
            "sentiment":    _sentiment_align(sector_score, correct),
            "llm_analysis": _llm_align(score_bias, correct, score_confidence),
            "options":      _options_align(flow_strategy, correct),
        }

        closed_count = sum(1 for t in self._trades if t["closed"])
        lr = BASE_LR * (1.0 / (1.0 + 0.02 * closed_count))

        magnitude = min(abs(pnl_pct) * 2, 1.0)
        lr *= magnitude

        all_closed = [t for t in self._trades if t["closed"] and t["pnl_pct"] is not None]
        win_streak, loss_streak = _current_streaks(all_closed)
        if loss_streak >= 3:
            lr *= 0.5
        elif win_streak >= 5:
            lr *= 0.7

        regime = _detect_regime(all_closed)

        weights = self._wdata["weights"].copy()

        for agent, score in alignment.items():
            if score == 0:
                continue
            weights[agent] *= (1 + lr * score)

        if regime == "bear":
            weights["technical"] *= 1.10
        elif regime == "bull":
            weights["sentiment"] *= 1.10

        weights = _normalize(weights)
        weights = {
            k: max(MIN_WEIGHT, min(AGENT_MAX_WEIGHT.get(k, MAX_WEIGHT), v))
            for k, v in weights.items()
        }
        weights = _normalize(weights)
        weights = {k: round(v, 4) for k, v in weights.items()}

        self._wdata["history"].append({
            "date":              date.today().isoformat(),
            "trade":             trade["option_symbol"],
            "outcome":           outcome,
            "pnl_pct":           trade.get("pnl_pct", 0.0),
            "correct_direction": correct,
            "alignment":         alignment,
            "learning_rate":     round(lr, 6),
            "regime":            regime,
            "win_streak":        win_streak,
            "loss_streak":       loss_streak,
            "weights_before":    self._wdata["weights"].copy(),
            "weights_after":     weights,
        })
        self._wdata["weights"] = weights
        self._cap_weight_history()
        self._save_json(WEIGHTS_FILE, self._wdata)

        logger.info(
            f"[Tracker] Weights updated — {trade['ticker']} {outcome} ({correct} was correct) | "
            f"lr={lr:.4f} | regime={regime} | "
            + " | ".join(f"{k}={v:.3f}" for k, v in weights.items())
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _run_stat_engine_if_ready(self) -> None:
        """
        After each trade close, run the statistical learning engine if we have
        enough closed trades. Updates gate thresholds in risk_params.json.
        Non-fatal — failures are logged and suppressed.
        """
        closed = [t for t in self._trades if t.get("closed") and t.get("pnl_pct") is not None]
        if len(closed) < 20:
            return
        try:
            from performance.statistical_engine import StatisticalLearningEngine
            engine = StatisticalLearningEngine()
            updated = engine.run_and_update()
            if updated:
                logger.info("[Tracker] StatEngine: threshold update written to risk_params.json")
        except Exception as e:
            logger.warning(f"[Tracker] StatEngine run failed (non-fatal): {e}")

    def _find_open_trade(self, option_symbol: str) -> Optional[dict]:
        # Exact symbol match first
        for t in reversed(self._trades):
            if t["option_symbol"] == option_symbol and not t["closed"]:
                return t
        # Fallback: ticker prefix match
        ticker = _ticker_from_occ(option_symbol)
        for t in reversed(self._trades):
            if t["ticker"] == ticker and not t["closed"]:
                return t

        # Last-resort: re-read from disk in case concurrent scan wrote a newer version.
        # This handles the edge case where an async scan's record_open overwrote the
        # in-memory list (e.g. via _cap_trades rewrite) before an accel_stop/hard_stop
        # tries to record_close.
        on_disk = self._load_json(TRADES_FILE, default=[])
        if on_disk is not None and on_disk != self._trades:
            logger.debug(
                f"[Tracker] _find_open_trade: {option_symbol} not in memory "
                f"({len(self._trades)} trades) — reloading from disk ({len(on_disk)} trades)"
            )
            self._trades = on_disk
            # Retry exact match
            for t in reversed(self._trades):
                if t["option_symbol"] == option_symbol and not t["closed"]:
                    return t
            # Retry ticker match
            for t in reversed(self._trades):
                if t["ticker"] == ticker and not t["closed"]:
                    return t

        return None

    def _cap_trades(self):
        if len(self._trades) > MAX_TRADES_HISTORY:
            self._trades = self._trades[-MAX_TRADES_HISTORY:]

    def _cap_weight_history(self):
        if len(self._wdata["history"]) > MAX_WEIGHT_HISTORY:
            self._wdata["history"] = self._wdata["history"][-MAX_WEIGHT_HISTORY:]

    @staticmethod
    def _load_json(path: str, default):
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    _PDF_CAL_FILE = os.path.join(os.path.dirname(__file__), "pdf_calibration.json")
    _CAL_MIN_SAMPLES = 10

    def _update_pdf_calibration(self, trade: dict, outcome: str) -> None:
        """
        Update pdf_calibration.json with the closed trade.
        Buckets by predicted_pop band × penalty flags.
        """
        pdf = trade.get("pdf")
        if not pdf or not pdf.get("valid"):
            return

        quant = trade.get("quant") or {}
        pop   = pdf.get("pop")
        if pop is None:
            return

        # Bucket by POP band
        if   pop < 0.30: band = "pop_<0.30"
        elif pop < 0.40: band = "pop_0.30-0.40"
        elif pop < 0.50: band = "pop_0.40-0.50"
        elif pop < 0.60: band = "pop_0.50-0.60"
        else:            band = "pop_0.60+"

        adx_pen    = quant.get("adx_penalty", False)
        iv_pen     = quant.get("iv_rv_penalty", False)
        ema_pen    = quant.get("ema200_penalty", False)
        bucket_key = f"{band}|adx={adx_pen}|iv_rv={iv_pen}|ema200={ema_pen}"

        try:
            try:
                with open(self._PDF_CAL_FILE) as f:
                    cal = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                cal = {"buckets": {}, "last_updated": ""}

            b = cal["buckets"].setdefault(bucket_key, {
                "trades": 0, "wins": 0, "win_rate": None,
                "avg_pnl": None, "avg_ev_ratio": None,
                "pnl_sum": 0.0, "ev_sum": 0.0,
                "insufficient_data": True,
            })
            b["trades"] += 1
            if outcome == "win":
                b["wins"] += 1
            pnl = trade.get("pnl_pct") or 0.0
            b["pnl_sum"]  = round(b.get("pnl_sum", 0.0) + pnl, 4)
            b["ev_sum"]   = round(b.get("ev_sum",  0.0) + (pdf.get("ev_ratio") or 0.0), 4)

            if b["trades"] >= self._CAL_MIN_SAMPLES:
                b["insufficient_data"] = False
                b["win_rate"]    = round(b["wins"] / b["trades"], 4)
                b["avg_pnl"]     = round(b["pnl_sum"] / b["trades"], 4)
                b["avg_ev_ratio"]= round(b["ev_sum"]  / b["trades"], 4)

            cal["last_updated"] = date.today().isoformat()
            with open(self._PDF_CAL_FILE, "w") as f:
                json.dump(cal, f, indent=2)
        except Exception as exc:
            logger.warning(f"[Tracker] pdf_calibration update failed: {exc}")

    @staticmethod
    def _save_json(path: str, data):
        tmp_path = path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        os.rename(tmp_path, path)


# ── Signal alignment helpers ───────────────────────────────────────────────────

def _tech_align(direction: str, correct: str, confidence: float = 0.5) -> float:
    """Confidence-weighted technical alignment."""
    if direction == "neutral":
        return 0.0
    base = 1.0 if direction == correct else -1.0
    return base * confidence


def _sentiment_align(score: float, correct: str) -> float:
    """Confidence-weighted sentiment alignment (uses abs(score) as confidence)."""
    if abs(score) < 0.1:
        return 0.0
    base = 1.0 if (score > 0) == (correct == "bull") else -1.0
    return base * abs(score)


def _llm_align(bias: str, correct: str, confidence: float = 0.5) -> float:
    """Confidence-weighted LLM alignment."""
    if bias == "neutral":
        return 0.0
    base = 1.0 if bias == correct else -1.0
    return base * confidence


def _options_align(strategy: str, correct: str) -> float:
    if strategy == "skip":
        return 0.0
    return 1.0 if (strategy == "buy_call") == (correct == "bull") else -1.0


def _normalize(weights: dict) -> dict:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _avg(values: list) -> float:
    return sum(values) / len(values) if values else 0.0


def _ticker_from_occ(occ_symbol: str) -> str:
    return parse_occ_ticker(occ_symbol)


def _current_streaks(closed_trades: list) -> tuple[int, int]:
    """Return (current_win_streak, current_loss_streak) from most recent trades."""
    win_streak  = 0
    loss_streak = 0
    for t in reversed(closed_trades):
        if t["outcome"] == "win":
            if loss_streak > 0:
                break
            win_streak += 1
        elif t["outcome"] == "loss":
            if win_streak > 0:
                break
            loss_streak += 1
    return win_streak, loss_streak


def _detect_regime(closed_trades: list) -> str:
    """Look at last 20 closed trades to detect market regime."""
    recent = closed_trades[-20:] if len(closed_trades) >= 20 else closed_trades
    if not recent:
        return "neutral"
    wins = sum(1 for t in recent if t["outcome"] == "win")
    win_rate = wins / len(recent)
    if win_rate < 0.35:
        return "bear"
    elif win_rate > 0.65:
        return "bull"
    return "neutral"
