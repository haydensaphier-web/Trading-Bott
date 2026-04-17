"""
JEPA Calibration Script
========================
Matches JEPA shadow predictions against realized outcomes and reports calibration metrics.

Usage:
  venv/bin/python -m agents.jepa.calibrate [--min-samples N]

Reads:
  performance/jepa_log.jsonl   — JEPA predictions (one JSON per line)
  performance/trade_log.json   — trade records with entry/exit prices

Writes:
  performance/jepa_calibration.json — calibration metrics

Key metrics:
  brier_score        — directional accuracy (lower = better; random = 0.25)
  cvar_5_coverage    — fraction of realized returns below predicted CVaR_5 (target ~0.05)
  mean_return_mae    — mean absolute error of median return forecast
  directional_accuracy — fraction where sign(p_win_1d - 0.5) == sign(actual)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

JEPA_LOG   = ROOT / "performance" / "jepa_log.jsonl"
TRADE_LOG  = ROOT / "performance" / "trade_log.json"
CALIB_OUT  = ROOT / "performance" / "jepa_calibration.json"


def _load_jepa_predictions() -> list[dict]:
    if not JEPA_LOG.exists():
        return []
    preds = []
    with open(JEPA_LOG) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    preds.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return preds


def _load_realized_returns() -> dict[str, float]:
    """
    Returns {ticker_date: realized_1d_underlying_return}.
    Key: "AAPL_2026-04-17"
    Source: trade_log.json entries that have both entry price and underlying_price_at_exit.
    """
    if not TRADE_LOG.exists():
        return {}
    try:
        with open(TRADE_LOG) as f:
            trades = json.load(f)
    except Exception:
        return {}

    realized: dict[str, float] = {}
    for trade in trades:
        ticker = trade.get("ticker", "")
        entry_date = str(trade.get("entry_date", ""))[:10]
        entry_price = trade.get("entry_price") or (trade.get("signals") or {}).get("current_price")
        exit_price = trade.get("underlying_price_at_exit")
        if ticker and entry_date and entry_price and exit_price:
            ret = (float(exit_price) - float(entry_price)) / float(entry_price)
            realized[f"{ticker}_{entry_date}"] = ret
    return realized


def compute_calibration(min_samples: int = 20) -> dict:
    preds = _load_jepa_predictions()
    realized = _load_realized_returns()

    # Match predictions to realized outcomes
    paired: list[tuple[dict, float]] = []
    for pred in preds:
        ticker = pred.get("ticker", "")
        ts = str(pred.get("ts", ""))[:10]
        key = f"{ticker}_{ts}"
        if key in realized and pred.get("jepa_valid"):
            paired.append((pred, realized[key]))

    n = len(paired)
    logger.info(f"[calibrate] {n} paired (valid) predictions found from {len(preds)} total logged")

    if n < min_samples:
        result = {
            "n_samples": n,
            "n_logged": len(preds),
            "min_samples_required": min_samples,
            "status": "insufficient_data",
            "computed_at": datetime.now(timezone.utc).isoformat(),
        }
        _write(result)
        return result

    p_wins  = np.array([p.get("jepa_p_win_1d", 0.5)       for p, _ in paired])
    cvar5s  = np.array([p.get("jepa_cvar_5_1d", -0.05)    for p, _ in paired])
    med_rets = np.array([p.get("jepa_mean_return_1d", 0.0) for p, _ in paired])
    actual  = np.array([r for _, r in paired])

    # Brier score: mean squared error of probabilistic directional forecast
    outcome_binary = (actual > 0).astype(float)
    brier_score = float(np.mean((p_wins - outcome_binary) ** 2))

    # CVaR coverage: fraction of realized returns that fell *below* the predicted CVaR_5
    # Should be ~5% if the model is well-calibrated
    cvar_coverage = float(np.mean(actual < cvar5s))

    # MAE of median return forecast
    mae = float(np.mean(np.abs(med_rets - actual)))

    # Directional accuracy: does the model correctly predict up vs down?
    predicted_up = p_wins > 0.5
    actual_up = actual > 0
    dir_acc = float(np.mean(predicted_up == actual_up))

    # Reliability: break p_win into buckets and compare to realized win rate
    buckets = [(0.0, 0.4), (0.4, 0.6), (0.6, 1.0)]
    reliability = []
    for lo, hi in buckets:
        mask = (p_wins >= lo) & (p_wins < hi)
        if mask.sum() > 0:
            reliability.append({
                "bucket": f"{lo:.1f}-{hi:.1f}",
                "n": int(mask.sum()),
                "mean_predicted_p_win": round(float(p_wins[mask].mean()), 4),
                "realized_win_rate": round(float(actual_up[mask].mean()), 4),
            })

    result = {
        "n_samples": n,
        "n_logged": len(preds),
        "brier_score": round(brier_score, 4),
        "brier_score_random_baseline": 0.25,
        "cvar_5_coverage": round(cvar_coverage, 4),
        "cvar_5_target": 0.05,
        "mean_return_mae": round(mae, 4),
        "directional_accuracy": round(dir_acc, 4),
        "reliability_by_bucket": reliability,
        "status": "ok",
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }

    _write(result)
    logger.info(
        f"[calibrate] Brier={brier_score:.4f} (random=0.25) | "
        f"CVaR_cov={cvar_coverage:.4f} (target=0.05) | "
        f"DirAcc={dir_acc:.4f} | MAE={mae:.4f}"
    )
    return result


def _write(result: dict) -> None:
    try:
        with open(CALIB_OUT, "w") as f:
            json.dump(result, f, indent=2)
    except Exception as e:
        logger.warning(f"[calibrate] Could not write {CALIB_OUT}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JEPA calibration metrics")
    parser.add_argument("--min-samples", type=int, default=20,
                        help="Minimum paired samples required to compute metrics")
    args = parser.parse_args()
    result = compute_calibration(args.min_samples)
    print(json.dumps(result, indent=2))
