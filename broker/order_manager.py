from datetime import date
from typing import Optional
from pydantic import BaseModel
from broker.alpaca_client import AlpacaClient
from agents.risk_manager import RiskManagementAgent
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class TradeDecision(BaseModel):
    action: str  # "buy_call" | "buy_put" | "skip"
    ticker: str
    strike: Optional[float] = None
    expiry: Optional[date] = None
    contracts: int = 1
    option_symbol: Optional[str] = None
    reasoning: str = ""
    bull_bear_score: float = 0.5   # 0.00=max bearish | 0.50=neutral | 1.00=max bullish
    score_summary: str = ""        # 1-2 sentence LLM explanation of the score
    signals: dict = {}             # raw agent signals at decision time (for tracker)
    pdf_result: Optional[dict] = None   # serialised PDFResult dict; avoids circular import


def serialise_pdf_result(pdf_result) -> Optional[dict]:
    """Convert PDFResult dataclass to a plain dict for TradeDecision.pdf_result."""
    if pdf_result is None or not pdf_result.valid:
        return None
    return {
        "valid":          pdf_result.valid,
        "model":          pdf_result.model,
        "pop":            pdf_result.pop,
        "ev_ratio":       pdf_result.ev_ratio,
        "skew_ratio":     pdf_result.skew_ratio,
        "pdf_edge_score": pdf_result.pdf_edge_score,
        "model_warn":     pdf_result.model_warn,
    }


class OrderManager:
    def __init__(self, alpaca: AlpacaClient):
        self._alpaca = alpaca

    def validate_and_execute(self, decision: TradeDecision, dry_run: bool = False) -> bool:
        """
        Validate the trade decision against risk rules, then execute if valid.
        Returns True if order was placed (or would be placed in dry_run).
        """
        if decision.action == "skip":
            logger.info(f"[OrderManager] {decision.ticker}: SKIP — {decision.reasoning}")
            return False

        # Check position count limit
        snap = self._alpaca.get_account_snapshot()
        open_positions = snap.open_position_count
        if open_positions >= config.MAX_OPEN_POSITIONS:
            logger.warning(
                f"[OrderManager] {decision.ticker}: REJECTED — max positions reached "
                f"({open_positions}/{config.MAX_OPEN_POSITIONS})"
            )
            return False

        # Check buying power
        portfolio_value = snap.portfolio_value
        buying_power = snap.buying_power
        max_trade_value = portfolio_value * config.MAX_POSITION_PCT

        if buying_power < max_trade_value * 0.5:
            logger.warning(
                f"[OrderManager] {decision.ticker}: REJECTED — insufficient buying power "
                f"(${buying_power:.2f} available, need ~${max_trade_value:.2f})"
            )
            return False

        # Check for duplicate position
        if self._has_open_position(decision.ticker):
            logger.warning(f"[OrderManager] {decision.ticker}: REJECTED — duplicate position exists")
            return False

        # Determine option symbol
        option_symbol = decision.option_symbol or self._build_option_symbol(
            ticker=decision.ticker,
            expiry=decision.expiry,
            strike=decision.strike,
            option_type="C" if decision.action == "buy_call" else "P",
        )

        logger.info(
            f"[OrderManager] {decision.ticker}: APPROVED — {decision.action} | "
            f"symbol={option_symbol} | contracts={decision.contracts} | "
            f"reason={decision.reasoning}"
        )

        if dry_run:
            logger.info(f"[OrderManager] DRY RUN — order NOT submitted")
            return True

        try:
            self._alpaca.place_option_order(
                symbol=option_symbol,
                qty=decision.contracts,
                side="buy",
            )
            return True
        except Exception as e:
            logger.error(f"[OrderManager] Order execution failed for {decision.ticker}: {e}")
            return False

    def check_sl_tp(self, dry_run: bool = False):
        """
        Intraday stop-loss / take-profit monitor via RiskManagementAgent.
        Thresholds are dynamic (DTE-aware, time-of-day scaled) — see agents/risk_manager.py.
        Actions:
          stop   → close position immediately
          target → close position (profit target reached)
          trail  → profitable but not at target; log trail signal (stop raised to breakeven)
          hold   → within bounds, do nothing
        """
        positions = self._alpaca.get_open_positions()
        if not positions:
            logger.info("[OrderManager] SL/TP check: no open positions")
            return

        risk_agent = RiskManagementAgent()
        signals = risk_agent.evaluate_all(positions)

        for signal in signals:
            if signal.action == "stop":
                logger.info(
                    f"[OrderManager] STOP — {signal.symbol} | {signal.reasoning}"
                )
                if not dry_run:
                    self._alpaca.close_position(signal.symbol)

            elif signal.action == "target":
                logger.info(
                    f"[OrderManager] TARGET — {signal.symbol} | {signal.reasoning}"
                )
                if not dry_run:
                    self._alpaca.close_position(signal.symbol)

            elif signal.action == "trail":
                logger.info(
                    f"[OrderManager] TRAIL — {signal.symbol} | {signal.reasoning}"
                )
                # Trail: hold position but stop is raised to breakeven conceptually.
                # Alpaca paper doesn't support dynamic trailing stops on options,
                # so we log the signal and let the next check_sl_tp cycle enforce it.

            else:  # hold
                logger.info(
                    f"[OrderManager] HOLD — {signal.symbol} | {signal.reasoning}"
                )

    def close_all_positions(self, dry_run: bool = False):
        """EOD: close all remaining open positions regardless of P&L."""
        positions = self._alpaca.get_open_positions()
        if not positions:
            logger.info("[OrderManager] EOD close: no open positions")
            return

        for pos in positions:
            pnl = float(pos.unrealized_plpc)
            logger.info(f"[OrderManager] EOD close — {pos.symbol} | P&L: {pnl:.1%}")
            if not dry_run:
                self._alpaca.close_position(pos.symbol)

    def close_losing_positions(self, loss_threshold_pct: float = -0.50, dry_run: bool = False):
        """Close positions that have lost more than loss_threshold_pct."""
        positions = self._alpaca.get_open_positions()
        for pos in positions:
            unrealized_pnl_pct = float(pos.unrealized_plpc)
            if unrealized_pnl_pct <= loss_threshold_pct:
                logger.info(
                    f"[OrderManager] Closing {pos.symbol} — P&L: {unrealized_pnl_pct:.1%}"
                )
                if not dry_run:
                    self._alpaca.close_position(pos.symbol)

    def _has_open_position(self, ticker: str) -> bool:
        positions = self._alpaca.get_open_positions()
        return any(ticker in pos.symbol for pos in positions)

    def _build_option_symbol(
        self,
        ticker: str,
        expiry: Optional[date],
        strike: Optional[float],
        option_type: str,
    ) -> str:
        """Build OCC option symbol: TICKER + YYMMDD + C/P + strike*1000 (8 digits)."""
        if expiry is None:
            from datetime import timedelta
            expiry = date.today() + timedelta(days=7)
        if strike is None:
            strike = 0.0

        yymmdd = expiry.strftime("%y%m%d")
        strike_str = f"{int(strike * 1000):08d}"
        return f"{ticker}{yymmdd}{option_type}{strike_str}"
