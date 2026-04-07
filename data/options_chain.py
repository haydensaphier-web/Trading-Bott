from datetime import date, timedelta
from typing import Optional
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOptionContractsRequest
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import OptionSnapshotRequest
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_GREEKS_BATCH_SIZE = 50  # Alpaca snapshot API limit per request


class OptionsChainClient:
    def __init__(self):
        self._trading = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
            paper=True,
        )
        self._option_data = OptionHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )

    def get_chain(
        self,
        ticker: str,
        min_dte: int = 5,
        max_dte: int = 14,
    ) -> pd.DataFrame:
        """
        Fetch options contracts with real Greeks (delta, gamma, theta, vega, IV)
        via OptionHistoricalDataClient snapshots.
        Falls back to None for Greek columns if outside market hours or data unavailable.
        """
        today = date.today()
        expiry_start = today + timedelta(days=min_dte)
        expiry_end = today + timedelta(days=max_dte)

        try:
            request = GetOptionContractsRequest(
                underlying_symbols=[ticker],
                expiration_date_gte=expiry_start,
                expiration_date_lte=expiry_end,
            )
            contracts = self._trading.get_option_contracts(request)
            contract_list = contracts.option_contracts

            if not contract_list:
                logger.warning(f"[OptionsChain] {ticker}: no contracts found in {min_dte}-{max_dte} DTE window")
                return pd.DataFrame()

            # Build symbol → contract map
            symbol_map = {c.symbol: c for c in contract_list}
            symbols = list(symbol_map.keys())

            # Fetch snapshots with Greeks in batches
            snapshots = self._fetch_snapshots(symbols)

            rows = []
            for sym, contract in symbol_map.items():
                snap = snapshots.get(sym)
                greeks = getattr(snap, 'greeks', None) if snap else None
                _iv_raw = getattr(snap, 'implied_volatility', None) if snap else None
                iv = float(_iv_raw) if _iv_raw else None
                _quote = getattr(snap, 'latest_quote', None) if snap else None
                bid = float(_quote.bid_price) if _quote and getattr(_quote, 'bid_price', None) else 0.0
                ask = float(_quote.ask_price) if _quote and getattr(_quote, 'ask_price', None) else 0.0

                # Extract day volume (intraday contracts traded today)
                # Powers the unusual-options-flow signal (volume/OI ratio)
                day_vol = 0
                if snap:
                    day_data = getattr(snap, 'day', None)
                    if day_data is not None:
                        try:
                            day_vol = int(day_data.volume) if day_data.volume else 0
                        except (TypeError, AttributeError):
                            day_vol = 0

                rows.append({
                    "symbol": sym,
                    "underlying": contract.underlying_symbol,
                    "expiry": contract.expiration_date,
                    "strike": float(contract.strike_price),
                    "type": contract.type.value if hasattr(contract.type, "value") else str(contract.type),
                    "open_interest": int(contract.open_interest) if contract.open_interest else 0,
                    "day_volume": day_vol,
                    "close_price": float(contract.close_price) if contract.close_price else 0.0,
                    "bid": bid,
                    "ask": ask,
                    "delta": float(greeks.delta) if greeks and greeks.delta is not None else None,
                    "gamma": float(greeks.gamma) if greeks and greeks.gamma is not None else None,
                    "theta": float(greeks.theta) if greeks and greeks.theta is not None else None,
                    "vega": float(greeks.vega) if greeks and greeks.vega is not None else None,
                    "iv": iv,
                })

            df = pd.DataFrame(rows)
            greek_coverage = df["delta"].notna().sum()
            logger.info(
                f"[OptionsChain] {ticker}: {len(df)} contracts fetched | "
                f"Greeks available: {greek_coverage}/{len(df)}"
            )
            return df

        except Exception as e:
            logger.error(f"[OptionsChain] Failed to fetch options chain for {ticker}: {e}")
            return pd.DataFrame()

    def _fetch_snapshots(self, symbols: list) -> dict:
        """Batch-fetch option snapshots (Greeks + quotes) from Alpaca."""
        all_snapshots = {}
        for i in range(0, len(symbols), _GREEKS_BATCH_SIZE):
            batch = symbols[i:i + _GREEKS_BATCH_SIZE]
            try:
                resp = self._option_data.get_option_snapshot(
                    OptionSnapshotRequest(symbol_or_symbols=batch)
                )
                all_snapshots.update(resp)
            except Exception as e:
                logger.warning(f"[OptionsChain] Snapshot batch {i // _GREEKS_BATCH_SIZE + 1} failed: {e}")
        return all_snapshots

    def get_historical_iv(self, ticker: str, days: int = 30) -> Optional[float]:
        """
        Alpaca doesn't expose historical IV directly.
        Returns None — caller falls back to chain ATM IV proxy.
        """
        return None
