"""
Entry Context Store
===================
Persists a snapshot of entry conditions for each open position.
Written by ExecutionAgent when a trade opens; read by SmartPositionMonitor
and StatisticalLearningEngine.

File: performance/entry_context.json
Format: flat dict keyed by OCC option symbol
  {
    "AAPL240115C00175000": { ...context... },
    ...
  }

Extended in v2 to include full quant signal parameters for statistical learning:
  iv_rv_ratio, adx, di_plus, di_minus, roc_5d, roc_10d, volume_ratio,
  price_vs_ema200_pct, atr_pct, bb_pct, rv, iv, spy_trend, regime, scan_time
"""

import json
import os
import threading
from typing import Optional

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_STORE_PATH = os.path.join(_BASE_DIR, "entry_context.json")

_lock = threading.Lock()


class EntryContextStore:
    """
    Thread-safe JSON-backed store for trade entry snapshots.

    Each entry is keyed by the OCC option symbol and contains a snapshot
    of market conditions at the time the trade was placed.

    Context dict schema:
      symbol                  — OCC option symbol (e.g. "AAPL240115C00175000")
      underlying              — ticker (e.g. "AAPL")
      direction               — "call" or "put"
      entry_time              — ISO datetime string in ET
      underlying_entry_price  — stock price at entry (float)
      option_entry_price      — premium per share / midpoint (float)
      entry_delta             — delta at entry, absolute value (float)
      entry_theta             — theta per share per day, negative (float | None)
      entry_vega              — vega (float | None)
      entry_gamma             — gamma (float | None)
      dte_at_entry            — days to expiration when entered (int)
    """

    _path: str = _STORE_PATH

    # ── Public API ────────────────────────────────────────────────────────────

    # ── Quant signal parameter keys (v2) ─────────────────────────────────────
    QUANT_PARAM_KEYS = (
        "iv_rv_ratio", "adx", "di_plus", "di_minus",
        "roc_5d", "roc_10d", "volume_ratio",
        "price_vs_ema200_pct", "atr_pct", "bb_pct",
        "rv", "iv", "spy_trend", "regime", "scan_time",
        "iv_rv_threshold", "adx_threshold", "roc_threshold", "volume_threshold",
    )

    def write_quant(self, symbol: str, context: dict, quant_signal) -> None:
        """
        Save entry context enriched with QuantSignal parameters.
        quant_signal: QuantSignal dataclass instance (or None).
        """
        if quant_signal is not None:
            context["signals"] = {
                "iv_rv_ratio":         quant_signal.iv_rv_ratio,
                "adx":                 quant_signal.adx,
                "di_plus":             quant_signal.di_plus,
                "di_minus":            quant_signal.di_minus,
                "roc_5d":              quant_signal.roc_5d,
                "roc_10d":             quant_signal.roc_10d,
                "volume_ratio":        quant_signal.volume_ratio,
                "price_vs_ema200_pct": quant_signal.price_vs_ema200_pct,
                "atr_pct":             quant_signal.atr_pct,
                "bb_pct":              quant_signal.bb_pct,
                "rv":                  quant_signal.rv,
                "iv":                  quant_signal.iv,
                "spy_trend":           quant_signal.spy_trend,
                "regime":              quant_signal.regime,
                "scan_time":           quant_signal.scan_time,
                "iv_rv_threshold":     quant_signal.iv_rv_threshold,
                "adx_threshold":       quant_signal.adx_threshold,
                "roc_threshold":       quant_signal.roc_threshold,
                "volume_threshold":    quant_signal.volume_threshold,
            }
        self.write(symbol, context)

    def write(self, symbol: str, context: dict) -> None:
        """Save or overwrite the entry context for *symbol*. Atomic write."""
        with _lock:
            data = self._load()
            data[symbol] = context
            self._save(data)

    def read(self, symbol: str) -> Optional[dict]:
        """Return the entry context for *symbol*, or None if not found."""
        with _lock:
            data = self._load()
        return data.get(symbol)

    def remove(self, symbol: str) -> None:
        """Delete the entry for *symbol* when the position closes."""
        with _lock:
            data = self._load()
            if symbol in data:
                del data[symbol]
                self._save(data)

    def read_all(self) -> dict[str, dict]:
        """Return all active entry contexts as a dict keyed by OCC symbol."""
        with _lock:
            return dict(self._load())

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load(self) -> dict:
        """Load the JSON file. Returns an empty dict if the file doesn't exist."""
        if not os.path.exists(self._path):
            return {}
        try:
            with open(self._path, "r") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {}

    def _save(self, data: dict) -> None:
        """Atomically write *data* to the store (write tmp → rename)."""
        tmp_path = self._path + ".tmp"
        with open(tmp_path, "w") as fh:
            json.dump(data, fh, indent=2, default=str)
        os.replace(tmp_path, self._path)
