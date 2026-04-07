"""
Pattern Memory
==============
SQLite-backed signal fingerprint store. Records quant signal setup -> trade outcome
pairs and provides historical edge data for the orchestrator's pattern gate.

Fingerprint dimensions (6):
  sector        -- ticker sector label (lowercased, spaces -> underscores)
  adx_bucket    -- "strong" (ADX >= 30) | "weak" (ADX < 30) | "unknown"
  iv_rv_bucket  -- "low" (ratio < 0.80) | "mid" (0.80-1.20) | "high" (>1.20) | "unknown"
  regime        -- "normal" | "elevated" | "crisis"
  spy_trend     -- "bull" | "bear" | "unknown"
  direction     -- "buy_call" | "buy_put"

Win-rate uses exponential-decay weighting (decay_factor=0.95 per trade) so recent
trades carry more weight. Patterns with >=15 lifetime wins are floored at 0.40x
weighted_total to prevent catastrophic forgetting of successful setups.
"""

import os
import sqlite3
from datetime import datetime

from utils.logger import get_logger

logger = get_logger(__name__)

_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "performance", "pattern_store.db")

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS pattern_outcomes (
    fingerprint     TEXT PRIMARY KEY,
    win_count       INTEGER DEFAULT 0,
    loss_count      INTEGER DEFAULT 0,
    total_pnl       REAL DEFAULT 0.0,
    weighted_wins   REAL DEFAULT 0.0,
    weighted_total  REAL DEFAULT 0.0,
    last_updated    TEXT
)
"""

_MIN_SAMPLES = 5


class PatternMemory:

    def __init__(self, db_path: str | None = None):
        resolved = os.path.abspath(db_path or _DB_PATH)
        os.makedirs(os.path.dirname(resolved), exist_ok=True)
        self._conn: sqlite3.Connection | None = self._open(resolved)

    # -- Public API -------------------------------------------------------------

    @staticmethod
    def build_fingerprint(
        sector: str | None,
        adx: float | None,
        iv_rv_ratio: float | None,
        regime: str,
        spy_trend: str,
        direction: str,
    ) -> str:
        sector_key = (sector or "unknown").replace(" ", "_").lower()

        if adx is None:
            adx_bucket = "unknown"
        elif adx >= 30.0:
            adx_bucket = "strong"
        else:
            adx_bucket = "weak"

        if iv_rv_ratio is None:
            iv_bucket = "unknown"
        elif iv_rv_ratio < 0.80:
            iv_bucket = "low"
        elif iv_rv_ratio <= 1.20:
            iv_bucket = "mid"
        else:
            iv_bucket = "high"

        return f"{sector_key}|{adx_bucket}|{iv_bucket}|{regime}|{spy_trend}|{direction}"

    def query_edge(self, fingerprint: str) -> dict | None:
        """
        Return {win_rate, avg_pnl, sample_count} for this fingerprint, or None
        if fewer than MIN_SAMPLES trades are recorded or on DB error.
        win_rate is decay-weighted; avg_pnl and sample_count use lifetime counts.
        """
        if self._conn is None:
            return None
        try:
            row = self._conn.execute(
                "SELECT win_count, loss_count, total_pnl, weighted_wins, weighted_total "
                "FROM pattern_outcomes WHERE fingerprint=?",
                (fingerprint,),
            ).fetchone()
            if row is None:
                return None
            wc, lc, tp, ww, wt = row
            sample_count = wc + lc
            if sample_count < _MIN_SAMPLES:
                return None
            win_rate = ww / wt if wt > 0 else 0.0
            avg_pnl  = tp / sample_count if sample_count > 0 else 0.0
            return {"win_rate": win_rate, "avg_pnl": avg_pnl, "sample_count": sample_count}
        except sqlite3.Error as e:
            logger.warning("[PatternMemory] query_edge error: %s", e)
            return None

    def record_outcome(self, fingerprint: str, pnl_pct: float, decay_factor: float = 0.95) -> None:
        """
        Record a trade outcome for this fingerprint with exponential decay weighting.
        Patterns with >=15 lifetime wins are floored at 0.40 x weighted_total.
        Never raises.
        """
        if self._conn is None:
            return
        try:
            win = 1 if pnl_pct > 0 else 0  # breakeven (0.0) counts as a loss
            row = self._conn.execute(
                "SELECT win_count, loss_count, total_pnl, weighted_wins, weighted_total "
                "FROM pattern_outcomes WHERE fingerprint=?",
                (fingerprint,),
            ).fetchone()

            if row:
                wc, lc, tp, ww, wt = row
                ww = ww * decay_factor + win
                wt = wt * decay_factor + 1.0
                new_wc = wc + win
                new_lc = lc + (1 - win)
                if new_wc >= 15:
                    ww = max(ww, 0.4 * wt)
                self._conn.execute(
                    "UPDATE pattern_outcomes "
                    "SET win_count=?, loss_count=?, total_pnl=?, weighted_wins=?, weighted_total=?, last_updated=? "
                    "WHERE fingerprint=?",
                    (new_wc, new_lc, tp + pnl_pct, ww, wt, datetime.now().isoformat(), fingerprint),
                )
            else:
                self._conn.execute(
                    "INSERT INTO pattern_outcomes "
                    "(fingerprint, win_count, loss_count, total_pnl, weighted_wins, weighted_total, last_updated) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (fingerprint, win, 1 - win, pnl_pct, float(win), 1.0, datetime.now().isoformat()),
                )
            self._conn.commit()
        except sqlite3.Error as e:
            logger.warning("[PatternMemory] record_outcome error: %s", e)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    # -- Internal ---------------------------------------------------------------

    @staticmethod
    def _open(db_path: str) -> sqlite3.Connection | None:
        """Open (or recreate) the SQLite DB and ensure schema exists."""
        try:
            conn = sqlite3.connect(db_path, check_same_thread=False)
            conn.execute(_CREATE_TABLE)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.commit()
            return conn
        except sqlite3.DatabaseError:
            logger.warning("[PatternMemory] Corrupt DB at %s -- recreating", db_path)
            try:
                os.remove(db_path)
                conn = sqlite3.connect(db_path, check_same_thread=False)
                conn.execute(_CREATE_TABLE)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.commit()
                return conn
            except Exception as e:
                logger.error("[PatternMemory] Could not recreate DB: %s", e)
                return None
        except Exception as e:
            logger.error("[PatternMemory] Could not open DB: %s", e)
            return None
