"""
Performance Tracker
===================
Tracks trade outcomes and adaptively adjusts ScoringAgent weights based on
which analytical agents correctly predicted the outcome of each closed trade.

Files written to trading_bot/performance/:
  trades.json   — full trade history (open + closed)
  weights.json  — current adaptive weights + per-trade adjustment log

Weight adjustment logic:
  After each closed trade, each agent is scored +1 (correct) or -1 (wrong)
  based on whether its signal aligned with the profitable direction.
    buy_call + win  → bullish signals were correct
    buy_put  + win  → bearish signals were correct
    buy_call + loss → bullish signals were wrong
    buy_put  + loss → bearish signals were wrong
  Neutral signals (e.g. sentiment ~0, options=sell_spread) score 0 — no adjustment.
  Weights are shifted by LEARNING_RATE per correct/incorrect signal,
  normalized to sum to 1.0, then clamped to [MIN_WEIGHT, MAX_WEIGHT].
"""

import json
import os
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

from utils.logger import get_logger

logger = get_logger(__name__)

ET = ZoneInfo("America/New_York")

_BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE  = os.path.join(_BASE_DIR, "trades.json")
WEIGHTS_FILE = os.path.join(_BASE_DIR, "weights.json")

DEFAULT_WEIGHTS: dict[str, float] = {
    "technical":    0.30,
    "options":      0.20,
    "sentiment":    0.20,
    "llm_analysis": 0.30,
}

LEARNING_RATE = 0.08   # fractional weight shift per closed trade
MIN_WEIGHT    = 0.05   # floor  — agent is never fully ignored
MAX_WEIGHT    = 0.60   # ceiling — no single agent dominates


class PerformanceTracker:

    def __init__(self):
        os.makedirs(_BASE_DIR, exist_ok=True)
        self._trades  = self._load_json(TRADES_FILE, default=[])
        self._wdata   = self._load_json(
            WEIGHTS_FILE,
            default={"weights": DEFAULT_WEIGHTS.copy(), "history": []},
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def record_open(
        self,
        ticker: str,
        action: str,
        option_symbol: str,
        contracts: int,
        premium: float,
        signals: dict,
        bull_bear_score: float,
    ):
        """Save a newly opened trade with its agent signals."""
        trade = {
            "id":            f"{option_symbol}_{datetime.now(ET).strftime('%Y%m%d%H%M%S')}",
            "ticker":        ticker,
            "action":        action,
            "option_symbol": option_symbol,
            "contracts":     contracts,
            "premium":       premium,
            "open_date":     date.today().isoformat(),
            "open_time":     datetime.now(ET).isoformat(),
            "signals":       signals,
            "bull_bear_score": bull_bear_score,
            "closed":        False,
            "pnl_pct":       None,
            "outcome":       None,
            "close_reason":  None,
            "close_date":    None,
        }
        self._trades.append(trade)
        self._save_json(TRADES_FILE, self._trades)
        logger.info(
            f"[Tracker] Opened: {option_symbol} | {action} | {contracts} contracts"
        )

    def record_close(self, option_symbol: str, pnl_pct: float, close_reason: str):
        """
        Mark a trade as closed, record P&L, and trigger weight adjustment.
        Falls back to ticker-based lookup if exact symbol doesn't match.
        """
        trade = self._find_open_trade(option_symbol)
        if trade is None:
            logger.warning(f"[Tracker] No open trade found for {option_symbol} — skipping")
            return

        outcome = "win" if pnl_pct > 0 else "loss"
        trade.update({
            "closed":       True,
            "pnl_pct":      round(pnl_pct, 4),
            "outcome":      outcome,
            "close_reason": close_reason,
            "close_date":   date.today().isoformat(),
        })
        self._save_json(TRADES_FILE, self._trades)
        logger.info(
            f"[Tracker] Closed: {trade['option_symbol']} | {outcome} | "
            f"P&L={pnl_pct:+.1%} | reason={close_reason}"
        )
        self._update_weights(trade)

    def get_weights(self) -> dict[str, float]:
        return self._wdata["weights"].copy()

    def get_daily_stats(self) -> dict:
        today        = date.today().isoformat()
        today_closed = [t for t in self._trades if t.get("close_date") == today and t["closed"]]
        today_opened = [t for t in self._trades if t.get("open_date") == today]
        wins         = [t for t in today_closed if t["outcome"] == "win"]
        losses       = [t for t in today_closed if t["outcome"] == "loss"]

        all_closed   = [t for t in self._trades if t["closed"] and t["pnl_pct"] is not None]
        all_wins     = [t for t in all_closed if t["outcome"] == "win"]

        return {
            "today_opened":     len(today_opened),
            "today_closed":     len(today_closed),
            "today_wins":       len(wins),
            "today_losses":     len(losses),
            "today_avg_win":    _avg([t["pnl_pct"] for t in wins]),
            "today_avg_loss":   _avg([t["pnl_pct"] for t in losses]),
            "all_time_trades":  len(all_closed),
            "all_time_wins":    len(all_wins),
            "all_time_winrate": len(all_wins) / len(all_closed) if all_closed else 0.0,
            "current_weights":  self.get_weights(),
            "today_trades":     today_closed,
            "weight_history":   self._wdata["history"][-5:],  # last 5 adjustments
        }

    # ── Weight adjustment ──────────────────────────────────────────────────────

    def _update_weights(self, trade: dict):
        """
        Shift each agent's weight based on whether its signal aligned with the
        profitable direction of the just-closed trade.

        Alignment scoring:
          +1 → agent signal matched correct direction  (weight * (1 + LR))
          -1 → agent signal opposed correct direction  (weight * (1 - LR))
           0 → agent signal was neutral / unavailable  (no change)

        After adjustment: normalize → clamp → normalize again.
        """
        action  = trade["action"]
        outcome = trade["outcome"]
        signals = trade.get("signals", {})

        # Determine which direction was correct
        if (action == "buy_call" and outcome == "win") or \
           (action == "buy_put"  and outcome == "loss"):
            correct = "bull"
        else:
            correct = "bear"

        alignment = {
            "technical":    _tech_align(signals.get("tech_direction", "neutral"), correct),
            "sentiment":    _sentiment_align(signals.get("sentiment_score", 0.0), correct),
            "llm_analysis": _llm_align(signals.get("llm_bias", "neutral"), correct),
            "options":      _options_align(signals.get("options_strategy", "skip"), correct),
        }

        weights = self._wdata["weights"].copy()
        for agent, score in alignment.items():
            if score != 0:
                weights[agent] *= (1 + LEARNING_RATE * score)

        weights = _normalize(weights)
        weights = {k: max(MIN_WEIGHT, min(MAX_WEIGHT, v)) for k, v in weights.items()}
        weights = _normalize(weights)
        weights = {k: round(v, 4) for k, v in weights.items()}

        self._wdata["history"].append({
            "date":              date.today().isoformat(),
            "trade":             trade["option_symbol"],
            "outcome":           outcome,
            "correct_direction": correct,
            "alignment":         alignment,
            "weights_before":    self._wdata["weights"].copy(),
            "weights_after":     weights,
        })
        self._wdata["weights"] = weights
        self._save_json(WEIGHTS_FILE, self._wdata)

        logger.info(
            f"[Tracker] Weights updated — {trade['ticker']} {outcome} ({correct} was correct) | "
            + " | ".join(f"{k}={v:.3f}" for k, v in weights.items())
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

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
        return None

    @staticmethod
    def _load_json(path: str, default):
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    @staticmethod
    def _save_json(path: str, data):
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)


# ── Signal alignment helpers ───────────────────────────────────────────────────

def _tech_align(direction: str, correct: str) -> int:
    if direction == "neutral":
        return 0
    return 1 if direction == correct else -1


def _sentiment_align(score: float, correct: str) -> int:
    if abs(score) < 0.1:
        return 0
    return 1 if (score > 0) == (correct == "bull") else -1


def _llm_align(bias: str, correct: str) -> int:
    if bias == "neutral":
        return 0
    return 1 if bias == correct else -1


def _options_align(strategy: str, correct: str) -> int:
    if strategy == "skip":
        return 0
    return 1 if (strategy == "buy_call") == (correct == "bull") else -1


def _normalize(weights: dict) -> dict:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _avg(values: list) -> float:
    return sum(values) / len(values) if values else 0.0


def _ticker_from_occ(occ_symbol: str) -> str:
    i = 0
    while i < len(occ_symbol) and occ_symbol[i].isalpha():
        i += 1
    return occ_symbol[:i]
