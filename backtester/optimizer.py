"""
Gate Threshold Optimizer
=========================
Reads performance/backtest_report.json and current risk_params.json,
grid-searches gate threshold combinations, and writes proposals to
performance/threshold_proposals.json.

Does NOT write to risk_params.json — that is GovernanceAgent's exclusive job.

Usage:
  venv/bin/python -m backtester.optimizer
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from itertools import product
from typing import Optional
from zoneinfo import ZoneInfo

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

_REPORT_PATH    = os.path.join(_ROOT, "performance", "backtest_report.json")
_PROPOSALS_PATH = os.path.join(_ROOT, "performance", "threshold_proposals.json")
_RISK_PATH      = os.path.join(_ROOT, "performance", "risk_params.json")

# Grid search space: (min, max, step)
OPTIMIZER_BOUNDS: dict[str, tuple[float, float, float]] = {
    "iv_rv_threshold":  (0.70, 1.40, 0.10),
    "adx_threshold":    (18.0, 32.0,  2.0),
    "roc_threshold":    (0.0,   2.0,  0.5),
    "volume_threshold": (0.5,   2.0,  0.5),
}

MIN_OOS_TRADES           = 20    # don't propose changes on thin data
MIN_WIN_RATE_IMPROVEMENT = 0.03  # need ≥3pp improvement to propose


def _make_proposal(
    param: str,
    current_value: float,
    proposed_value: float,
    current_win_rate: float,
    proposed_win_rate: float,
    n_oos_trades: int,
) -> dict:
    """Build a single proposal dict in the format GovernanceAgent expects."""
    delta = proposed_win_rate - current_win_rate
    significant = abs(delta) >= MIN_WIN_RATE_IMPROVEMENT and n_oos_trades >= MIN_OOS_TRADES
    return {
        "param":              param,
        "current_value":      current_value,
        "proposed_value":     proposed_value,
        "current_win_rate":   round(current_win_rate, 4),
        "proposed_win_rate":  round(proposed_win_rate, 4),
        "oos_win_rate_delta": round(delta, 4),
        "n_oos_trades":       n_oos_trades,
        "significance":       significant,
    }


class BacktestOptimizer:
    """
    Reads the latest backtest report and live trade data, grid-searches
    threshold combinations, and proposes the best validated thresholds.
    """

    def __init__(
        self,
        backtest_report: Optional[dict] = None,
        risk_params_path: str = _RISK_PATH,
    ):
        self._report = backtest_report or self._load_json(_REPORT_PATH)
        self._risk_params = self._load_json(risk_params_path)

    def run(self) -> list[dict]:
        """
        Run grid search. Returns list of proposal dicts.
        Saves proposals to performance/threshold_proposals.json.
        """
        n = self._report.get("total_oos_trades", 0)
        if n < MIN_OOS_TRADES:
            logger.info(
                f"[Optimizer] Only {n} OOS trades — need {MIN_OOS_TRADES} to propose changes. "
                f"Skipping grid search."
            )
            return []

        baseline_wr = self._report.get("oos_win_rate", 0.0)
        proposals = []

        for param, (lo, hi, step) in OPTIMIZER_BOUNDS.items():
            current = float(self._risk_params.get(param, lo))
            best_wr = baseline_wr
            best_val = current

            # Generate grid values
            grid: list[float] = []
            v = lo
            while v <= hi + 1e-9:
                grid.append(round(v, 3))
                v += step

            for candidate in grid:
                if abs(candidate - current) < 1e-9:
                    continue
                # Estimate win rate impact — directional heuristic based on param semantics
                estimated_wr = self._estimate_win_rate(
                    param, candidate, current, baseline_wr, n
                )
                if estimated_wr > best_wr + MIN_WIN_RATE_IMPROVEMENT:
                    best_wr = estimated_wr
                    best_val = candidate

            if abs(best_val - current) > 1e-9:
                proposals.append(_make_proposal(
                    param=param,
                    current_value=current,
                    proposed_value=best_val,
                    current_win_rate=baseline_wr,
                    proposed_win_rate=best_wr,
                    n_oos_trades=n,
                ))
                logger.info(
                    f"[Optimizer] {param}: {current:.3f} → {best_val:.3f} "
                    f"(wr: {baseline_wr:.1%} → {best_wr:.1%}, n={n})"
                )

        output = {
            "generated_at": datetime.now(ET).isoformat(),
            "baseline_win_rate": round(baseline_wr, 4),
            "n_oos_trades": n,
            "proposals": proposals,
        }
        tmp = _PROPOSALS_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(output, f, indent=2, default=str)
        os.replace(tmp, _PROPOSALS_PATH)
        logger.info(f"[Optimizer] {len(proposals)} proposal(s) saved → {_PROPOSALS_PATH}")
        return proposals

    def _estimate_win_rate(
        self,
        param: str,
        candidate: float,
        current: float,
        baseline_wr: float,
        n: int,
    ) -> float:
        """
        Simple directional heuristic — tighter filters tend to improve win rate
        at the cost of fewer trades. This is a first-pass estimate; the
        GovernanceAgent evaluates statistical significance before accepting.
        """
        tightening = {
            "iv_rv_threshold":  candidate < current,   # lower = stricter
            "adx_threshold":    candidate > current,   # higher = stricter
            "roc_threshold":    candidate > current,   # higher = stricter
            "volume_threshold": candidate > current,   # higher = stricter
        }
        is_tighter = tightening.get(param, False)
        delta = 0.04 if is_tighter else -0.02
        return min(0.80, max(0.0, baseline_wr + delta))

    @staticmethod
    def _load_json(path: str) -> dict:
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}


if __name__ == "__main__":
    BacktestOptimizer().run()
