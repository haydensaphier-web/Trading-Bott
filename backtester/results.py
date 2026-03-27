"""
Backtest Result Dataclasses
============================
Lightweight containers for walk-forward backtest output.
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class TradeResult:
    """Single simulated trade from a backtest window."""
    ticker: str
    date: str                   # entry date YYYY-MM-DD
    direction: str              # "buy_call" | "buy_put"
    entry_price: float          # underlying at entry
    exit_price: float           # underlying at exit (N days later)
    underlying_move_pct: float  # (exit - entry) / entry
    delta_at_entry: float       # estimated delta
    option_pnl_pct: float       # estimated option P&L via delta proxy
    won: bool
    # Signal values at entry
    iv_rv_ratio: float | None = None
    adx: float | None = None
    roc_5d: float | None = None
    volume_ratio: float | None = None
    skip_reason: str = ""       # non-empty if this was a skip (for skip analysis)


@dataclass
class WindowResult:
    """Results for one in-sample or out-of-sample window."""
    window_type: str            # "in_sample" | "out_of_sample"
    start_date: str
    end_date: str
    trades: list[TradeResult] = field(default_factory=list)

    @property
    def n_trades(self) -> int:
        return len([t for t in self.trades if not t.skip_reason])

    @property
    def win_rate(self) -> float:
        active = [t for t in self.trades if not t.skip_reason]
        if not active:
            return 0.0
        return sum(1 for t in active if t.won) / len(active)

    @property
    def avg_pnl(self) -> float:
        active = [t for t in self.trades if not t.skip_reason]
        if not active:
            return 0.0
        return sum(t.option_pnl_pct for t in active) / len(active)

    @property
    def expectancy(self) -> float:
        active = [t for t in self.trades if not t.skip_reason]
        if not active:
            return 0.0
        wins = [t.option_pnl_pct for t in active if t.won]
        losses = [t.option_pnl_pct for t in active if not t.won]
        wr = len(wins) / len(active)
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        return wr * avg_win + (1 - wr) * avg_loss


@dataclass
class WalkForwardResult:
    """Full walk-forward backtest result."""
    ticker: str
    windows: list[WindowResult] = field(default_factory=list)
    thresholds_tested: dict = field(default_factory=dict)  # {param: value}

    @property
    def oos_windows(self) -> list[WindowResult]:
        return [w for w in self.windows if w.window_type == "out_of_sample"]

    @property
    def oos_win_rate(self) -> float:
        all_trades = [t for w in self.oos_windows for t in w.trades if not t.skip_reason]
        if not all_trades:
            return 0.0
        return sum(1 for t in all_trades if t.won) / len(all_trades)

    @property
    def oos_expectancy(self) -> float:
        active = [t for w in self.oos_windows for t in w.trades if not t.skip_reason]
        if not active:
            return 0.0
        wins = [t.option_pnl_pct for t in active if t.won]
        losses = [t.option_pnl_pct for t in active if not t.won]
        wr = len(wins) / len(active)
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        return wr * avg_win + (1 - wr) * avg_loss

    @property
    def oos_n_trades(self) -> int:
        return sum(w.n_trades for w in self.oos_windows)
