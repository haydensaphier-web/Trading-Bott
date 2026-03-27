from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed
from config import config
from utils.logger import get_logger

_ET = ZoneInfo("America/New_York")

logger = get_logger(__name__)


def yang_zhang_rv(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    ann: int = 252,
) -> pd.Series:
    """
    Yang-Zhang realized volatility estimator (annualized).
    14× more efficient than close-to-close — uses open, high, low, close.
    Returns a Series of annualized volatility values (same index as `close`).
    """
    log_ho = np.log(high / open_)
    log_lo = np.log(low / open_)
    log_co = np.log(close / open_)
    log_oc = np.log(open_ / close.shift(1))
    log_cc = np.log(close / close.shift(1))
    # Rogers-Satchell variance (handles drift)
    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    k = 0.34  # optimal weight minimizing estimation error
    close_var = log_cc.pow(2).rolling(window).sum() / (window - 1)
    open_var  = log_oc.pow(2).rolling(window).sum() / (window - 1)
    rs_var    = rs.rolling(window).sum() / (window - 1)
    yz = open_var + k * close_var + (1 - k) * rs_var
    return (yz * ann).pow(0.5).fillna(0)


def _yahoo_quote(encoded_ticker: str, timeout: int = 8) -> float | None:
    """Fetch latest close for a Yahoo Finance ticker (URL-encoded). Returns None on failure."""
    import urllib.request
    import json as _json
    try:
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_ticker}"
            "?interval=1d&range=1d"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read())
        result = data["chart"]["result"][0]
        close = result["indicators"]["quote"][0].get("close", [])
        close = [c for c in close if c is not None]
        return float(close[-1]) if close else None
    except Exception:
        return None


def fetch_market_pcr() -> tuple[float | None, str]:
    """
    Fetch the CBOE equity Put/Call ratio.
    Tries CBOE's direct CSV first (more reliable), falls back to Yahoo Finance.

    Returns (pcr_value, pcr_signal):
      "extreme_fear"  PCR > 1.23 — contrarian bullish, favor calls
      "fear"          PCR > 1.00 — mild bullish lean
      "extreme_greed" PCR < 0.70 — contrarian bearish, favor puts
      "neutral"       otherwise
    Returns (None, "neutral") on total failure.
    """
    import urllib.request
    import csv
    import io

    # ── Primary: CBOE equity-only P/C ratio CSV (more precise than total market) ──
    try:
        url = "https://www.cboe.com/publish/ScheduledTask/MktData/datahouse/equitypc.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(raw))
        rows = [r for r in reader if len(r) >= 2 and r[0].strip() and r[0].strip()[0].isdigit()]
        if rows:
            last = rows[-1]
            pcr = float(last[1].strip())
            if 0.3 <= pcr <= 3.0:   # sanity check — valid PCR range
                signal = (
                    "extreme_fear"  if pcr > 1.23 else
                    "fear"          if pcr > 1.00 else
                    "extreme_greed" if pcr < 0.70 else
                    "neutral"
                )
                logger.debug(f"[MarketData] PCR={pcr:.2f} signal={signal} (CBOE equity)")
                return pcr, signal
    except Exception as e:
        logger.debug(f"[MarketData] CBOE PCR fetch failed: {e} — falling back to Yahoo")

    # ── Fallback: Yahoo Finance (^PCALL → ^PCRATIO) ─────────────────────────
    for ticker in ["%5EPCALL", "%5EPCRATIO"]:
        pcr = _yahoo_quote(ticker)
        if pcr is not None:
            signal = (
                "extreme_fear"  if pcr > 1.23 else
                "fear"          if pcr > 1.00 else
                "extreme_greed" if pcr < 0.70 else
                "neutral"
            )
            logger.debug(f"[MarketData] PCR={pcr:.2f} signal={signal} (Yahoo {ticker})")
            return pcr, signal

    return None, "neutral"


def fetch_market_breadth() -> dict:
    """
    Fetch NYSE market breadth indicators from Yahoo Finance.

    Returns dict with:
      trin       : float | None  — Arms Index. <0.7=accumulation, >1.5=distribution
      nyad_ratio : float | None  — Advancing / Declining issues ratio
      breadth_weak : bool        — True when both TRIN>1.5 AND A/D ratio<0.5
                                   (confirmed distribution day — avoid new call entries)

    All values default to None / False on failure (non-fatal — bot continues).
    """
    trin       = _yahoo_quote("%5ETRIN")       # ^TRIN — Arms Index
    advn       = _yahoo_quote("%5EADVN")       # ^ADVN — advancing issues count
    decn       = _yahoo_quote("%5EDECN")       # ^DECN — declining issues count

    nyad_ratio: float | None = None
    if advn is not None and decn is not None and decn > 0:
        nyad_ratio = round(advn / decn, 3)

    # Breadth is weak when BOTH signals confirm distribution:
    #   TRIN > 1.5 = selling pressure exceeds buying pressure (volume-weighted)
    #   A/D < 0.5  = more than 2:1 declining vs advancing issues
    trin_weak  = trin is not None and trin > 1.5
    nyad_weak  = nyad_ratio is not None and nyad_ratio < 0.5
    breadth_weak = trin_weak and nyad_weak

    if trin is not None or nyad_ratio is not None:
        logger.debug(
            f"[MarketData] Breadth: TRIN={trin} A/D={nyad_ratio} weak={breadth_weak}"
        )

    return {
        "trin":         round(trin, 3) if trin is not None else None,
        "nyad_ratio":   nyad_ratio,
        "breadth_weak": breadth_weak,
    }


class MarketDataClient:
    def __init__(self):
        self._client = StockHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )

    def get_ohlcv(self, ticker: str, days: int = 260) -> pd.DataFrame:
        """Fetch daily OHLCV bars for the given ticker.
        Default 260 days ensures valid EMA200 (requires ~250 trading days of history).
        """
        end = datetime.now(_ET)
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

    def get_premarket_bars(self, ticker: str) -> pd.DataFrame | None:
        """
        Fetch today's pre-market 5-min bars (4:00–9:15 AM ET) via SIP feed.
        Returns None if unavailable (no SIP subscription or market not yet open).
        """
        now_et = datetime.now(_ET)
        start  = now_et.replace(hour=4, minute=0, second=0, microsecond=0)
        end    = now_et.replace(hour=9, minute=15, second=0, microsecond=0)

        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
            start=start,
            end=end,
            feed=DataFeed.SIP,
        )
        try:
            bars = self._client.get_stock_bars(request)
            df = bars.df
            if df is None or df.empty:
                return None
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(ticker, level="symbol")
            df.index = pd.to_datetime(df.index)
            df.columns = [c.lower() for c in df.columns]
            return df[["open", "high", "low", "close", "volume"]].copy()
        except Exception as e:
            logger.debug(f"[MarketData] Pre-market bars unavailable for {ticker}: {e}")
            return None

    def get_intraday(self, ticker: str, timeframe_min: int = 5) -> pd.DataFrame | None:
        """
        Fetch today's intraday bars (IEX feed, market hours only).
        Returns DataFrame with datetime index (ET-aware), or None on failure.
        Used by QuantSignalAgent for Opening Range Breakout detection.
        """
        now_et = datetime.now(_ET)
        start = now_et.replace(hour=9, minute=30, second=0, microsecond=0)

        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame(timeframe_min, TimeFrameUnit.Minute),
            start=start,
            end=now_et,
            feed=DataFeed.IEX,
        )
        try:
            bars = self._client.get_stock_bars(request)
            df = bars.df
            if df is None or df.empty:
                return None
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(ticker, level="symbol")
            df.index = pd.to_datetime(df.index, utc=True).tz_convert(_ET)
            df.columns = [c.lower() for c in df.columns]
            return df[["open", "high", "low", "close", "volume"]].copy()
        except Exception as e:
            logger.debug(f"[MarketData] Intraday fetch failed for {ticker}: {e}")
            return None

    def get_ohlcv_multi(self, tickers: list[str], days: int = 260) -> dict[str, pd.DataFrame]:
        """
        Batch-fetch daily OHLCV for multiple tickers in one API call.
        Returns dict keyed by ticker symbol. Missing/failed tickers are omitted.
        Used to fetch all sector ETFs in one shot at scan start.
        """
        end = datetime.now(_ET)
        start = end - timedelta(days=days)

        request = StockBarsRequest(
            symbol_or_symbols=tickers,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=DataFeed.IEX,
        )
        result: dict[str, pd.DataFrame] = {}
        try:
            bars = self._client.get_stock_bars(request)
            df_all = bars.df
            if df_all is None or df_all.empty:
                return result
            if isinstance(df_all.index, pd.MultiIndex):
                for ticker in tickers:
                    try:
                        df = df_all.xs(ticker, level="symbol").copy()
                        df.index = pd.to_datetime(df.index)
                        df.columns = [c.lower() for c in df.columns]
                        avail = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
                        result[ticker] = df[avail]
                    except KeyError:
                        pass
            else:
                df_all.index = pd.to_datetime(df_all.index)
                df_all.columns = [c.lower() for c in df_all.columns]
                result[tickers[0]] = df_all
        except Exception as e:
            logger.warning(f"[MarketData] Batch OHLCV fetch failed: {e}")
        return result
