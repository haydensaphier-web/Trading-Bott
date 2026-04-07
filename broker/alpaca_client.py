from typing import NamedTuple
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetPortfolioHistoryRequest
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class AccountSnapshot(NamedTuple):
    portfolio_value: float
    buying_power: float
    open_position_count: int


class AlpacaClient:
    def __init__(self):
        self._client = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
            paper=True,
        )

    def get_account(self):
        return self._client.get_account()

    def get_buying_power(self) -> float:
        account = self.get_account()
        return float(account.buying_power)

    def get_portfolio_value(self) -> float:
        account = self.get_account()
        return float(account.portfolio_value)

    def get_open_positions(self) -> list:
        return self._client.get_all_positions()

    def get_open_position_count(self) -> int:
        return len(self.get_open_positions())

    def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch account and positions in two API calls, return all three values."""
        account = self.get_account()
        positions = self.get_open_positions()
        return AccountSnapshot(
            portfolio_value=float(account.portfolio_value),
            buying_power=float(account.buying_power),
            open_position_count=len(positions),
        )

    def place_option_order(
        self,
        symbol: str,
        qty: int,
        side: str,
        limit_price: float | None = None,
        order_type: str = "market",
        time_in_force: str = "day",
    ):
        from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        side_enum = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        tif_enum = TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC

        if limit_price is not None:
            request = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side_enum,
                limit_price=round(limit_price, 2),
                time_in_force=tif_enum,
            )
            order = self._client.submit_order(request)
            logger.info(f"Order placed: {symbol} {side} {qty} @ limit ${limit_price:.2f} | id={order.id}")
        else:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side_enum,
                time_in_force=tif_enum,
            )
            order = self._client.submit_order(request)
            logger.info(f"Order placed: {symbol} {side} {qty} @ market | id={order.id}")
        return order

    def close_position(self, symbol: str):
        self._client.close_position(symbol)
        logger.info(f"Closed position: {symbol}")

    def cancel_order(self, order_id: str) -> bool:
        try:
            self._client.cancel_order_by_id(order_id)
            return True
        except Exception as e:
            logger.warning(f"[AlpacaClient] cancel_order failed for {order_id}: {e}")
            return False

    def get_pending_orders(self) -> list[dict]:
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            orders = self._client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)
            )
            return [
                {
                    "order_id": str(o.id),
                    "symbol": str(o.symbol),
                    "submitted_at": o.submitted_at,
                }
                for o in orders
            ]
        except Exception as e:
            logger.warning(f"[AlpacaClient] get_pending_orders failed: {e}")
            return []
