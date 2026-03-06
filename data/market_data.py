from datetime import datetime, timedelta
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class MarketDataClient:
    def __init__(self):
        self._client = StockHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )

    def get_ohlcv(self, ticker: str, days: int = 60) -> pd.DataFrame:
        """Fetch daily OHLCV bars for the given ticker."""
        end = datetime.utcnow()
        start = end - timedelta(days=days)

        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=DataFeed.IEX,
        )

        try:
            bars = self._client.get_stock_bars(request)
            df = bars.df

            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(ticker, level="symbol")

            df.index = pd.to_datetime(df.index)
            df.columns = [c.lower() for c in df.columns]
            df = df[["open", "high", "low", "close", "volume"]].copy()
            logger.debug(f"Fetched {len(df)} bars for {ticker}")
            return df
        except Exception as e:
            logger.error(f"Failed to fetch OHLCV for {ticker}: {e}")
            raise

    def get_latest_price(self, ticker: str) -> float:
        """Return the most recent close price."""
        df = self.get_ohlcv(ticker, days=5)
        return float(df["close"].iloc[-1])
