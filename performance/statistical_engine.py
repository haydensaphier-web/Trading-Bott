"""
Statistical Learning Engine
=============================
Continuously analyzes closed trade data to find which entry parameters
are statistically significant predictors of P&L outcomes.

After every trade closes (and nightly EOD), this engine:
  1. Computes Spearman correlation of each parameter vs pnl_pct
  2. Runs bucket analysis (win rate above vs below median of each param)
  3. Finds the threshold for each significant parameter that maximizes win rate
  4. Updates risk_params.json with new thresholds if improvement is significant

Parameters with p > 0.10 after 40+ trades are flagged as noise.
Parameters with p < 0.05 drive automatic threshold updates.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np

_ET = ZoneInfo("America/New_York")
_lock = threading.Lock()
_BASE = os.path.dirname(os.path.abspath(__file__))
_RISK_PARAMS_PATH = os.path.join(_BASE, "risk_params.json")
_STAT_ANALYSIS_PATH = os.path.join(_BASE, "stat_analysis.json")
_TRADE_LOG_PATH = os.path.join(_BASE, "trades.json")

# Threshold bounds — prevent runaway learning
THRESHOLD_BOUNDS: dict[str, tuple[float, float]] = {
    "iv_rv_threshold":   (0.70, 1.40),
    "adx_threshold":     (15.0, 35.0),
    "roc_threshold":     (0.0,  3.0),
    "volume_threshold":  (0.5,  2.0),
}

MIN_TRADES_FOR_ANALYSIS = 20
MIN_TRADES_FOR_THRESHOLD_UPDATE = 30
SIGNIFICANCE_THRESHOLD = 0.05
MIN_WIN_RATE_IMPROVEMENT = 0.03   # need ≥3pp improvement to update threshold
NOISE_THRESHOLD = 0.10            # p > 0.10 after 40+ trades → noise


@dataclass
class ParamCorrelation:
    param: str
    r: float
    p_value: float
    n: int
    significant: bool          # p < SIGNIFICANCE_THRESHOLD
    direction: str             # "positive" | "negative" | "none"


@dataclass
class BucketAnalysis:
    param: str
    median_split: float
    win_rate_low: float        # win rate when param < median
    win_rate_high: float       # win rate when param >= median
    n_low: int
    n_high: int
    p_value: float
    significant: bool
    better_side: str           # "low" | "high" | "none"


@dataclass
class ThresholdRecommendation:
    param: str
    current_value: float
    recommended_value: float
    current_win_rate: float
    recommended_win_rate: float
    improvement_pp: float      # percentage points improvement
    n_trades: int
    basis: str                 # explanation


@dataclass
class StatAnalysisReport:
    generated_at: str
    total_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    expectancy: float
    profit_factor: float

    correlations: list[ParamCorrelation] = field(default_factory=list)
    bucket_analysis: list[BucketAnalysis] = field(default_factory=list)
    threshold_recommendations: list[ThresholdRecommendation] = field(default_factory=list)

    significant_parameters: list[str] = field(default_factory=list)
    noise_parameters: list[str] = field(default_factory=list)

    # For LLM meta-analyst
    summary_text: str = ""


def _spearman_r(x: list[float], y: list[float]) -> tuple[float, float]:
    """Spearman rank correlation using scipy."""
    from scipy.stats import spearmanr
    if len(x) < 4:
        return 0.0, 1.0
    r, p = spearmanr(x, y)
    return float(r), float(p)


def _chi2_pvalue(a: int, b: int, c: int, d: int) -> float:
    """
    Chi-square test for 2×2 contingency table.
    [[a, b], [c, d]] where rows = condition (low/high), cols = outcome (win/loss).
    """
    from scipy.stats import chi2_contingency
    table = [[a, b], [c, d]]
    total = a + b + c + d
    if total == 0 or (a + b) == 0 or (c + d) == 0:
        return 1.0
    try:
        _, p, _, _ = chi2_contingency(table, correction=False)
        return float(p)
    except Exception:
        return 1.0


class StatisticalLearningEngine:
    """
    Reads closed trades from trades.json, runs statistical analysis,
    and updates risk_params.json with empirically validated thresholds.
    """

    def __init__(
        self,
        risk_params_path: str = _RISK_PARAMS_PATH,
        stat_analysis_path: str = _STAT_ANALYSIS_PATH,
        trade_log_path: str = _TRADE_LOG_PATH,
    ):
        self._risk_path = risk_params_path
        self._stat_path = stat_analysis_path
        self._trade_path = trade_log_path

    # ── Public API ────────────────────────────────────────────────────────────

    def run_analysis(self) -> StatAnalysisReport:
        """
        Full analysis on all closed trades that have quant signal parameters recorded.
        Returns report and saves to stat_analysis.json.
        """
        trades = self._load_closed_trades_with_params()
        report = self._build_report(trades)

        with _lock:
            self._save_report(report)

        return report

    def update_thresholds(self, report: StatAnalysisReport) -> dict:
        """
        Apply threshold recommendations to risk_params.json if they meet criteria.
        Returns updated params dict.
        """
        if report.total_trades < MIN_TRADES_FOR_THRESHOLD_UPDATE:
            return self._load_risk_params()

        with _lock:
            params = self._load_risk_params()
            notes = params.get("stat_engine_notes", [])

            for rec in report.threshold_recommendations:
                if rec.param not in THRESHOLD_BOUNDS:
                    continue
                low, high = THRESHOLD_BOUNDS[rec.param]
                new_val = max(low, min(high, rec.recommended_value))

                if rec.improvement_pp >= MIN_WIN_RATE_IMPROVEMENT * 100:
                    old_val = params.get(rec.param, rec.current_value)
                    params[rec.param] = round(new_val, 3)
                    note = (
                        f"[StatEngine] {rec.param}: {old_val:.3f} → {new_val:.3f} "
                        f"(win rate +{rec.improvement_pp:.1f}pp, n={rec.n_trades})"
                    )
                    notes.append(note)
                    import logging
                    logging.getLogger(__name__).info(note)

            params["stat_engine_notes"] = notes[-30:]  # keep last 30
            params["last_stat_update"] = datetime.now(_ET).isoformat()
            self._save_risk_params(params)

        return params

    def run_and_update(self) -> tuple[StatAnalysisReport, dict]:
        """Convenience: run analysis + update thresholds in one call."""
        report = self.run_analysis()
        updated_params = self.update_thresholds(report)
        return report, updated_params

    # ── Analysis ──────────────────────────────────────────────────────────────

    def _build_report(self, trades: list[dict]) -> StatAnalysisReport:
        n = len(trades)

        if n == 0:
            return StatAnalysisReport(
                generated_at=datetime.now(_ET).isoformat(),
                total_trades=0, win_rate=0.0, avg_win=0.0,
                avg_loss=0.0, expectancy=0.0, profit_factor=0.0,
                summary_text="No closed trades with parameter data yet.",
            )

        pnls = [t["pnl_pct"] for t in trades if t.get("pnl_pct") is not None]
        wins  = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        win_rate   = len(wins) / len(pnls) if pnls else 0.0
        avg_win    = float(np.mean(wins))   if wins   else 0.0
        avg_loss   = float(np.mean(losses)) if losses else 0.0
        expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss
        pf = (sum(wins) / abs(sum(losses))) if losses else float("inf")

        # Parameters to analyze
        numeric_params = [
            "iv_rv_ratio", "adx", "di_plus", "di_minus",
            "roc_5d", "roc_10d", "volume_ratio",
            "price_vs_ema200_pct", "atr_pct", "bb_pct",
            # Gate D composite score and options flow (from "quant" key — active after A3 deploy)
            "signal_score", "hv_pct_rank", "rs_vs_sector",
            "options_vol_oi_ratio", "pc_oi_ratio",
        ]

        correlations = self._compute_correlations(trades, numeric_params, pnls)
        buckets      = self._compute_buckets(trades, numeric_params)
        recs         = self._find_threshold_recommendations(trades, correlations, buckets)

        significant = [c.param for c in correlations if c.significant]
        noise = [
            c.param for c in correlations
            if not c.significant and c.n >= 40 and c.p_value > NOISE_THRESHOLD
        ]

        summary = self._build_summary(n, win_rate, avg_win, avg_loss, expectancy, significant, noise, recs)

        return StatAnalysisReport(
            generated_at=datetime.now(_ET).isoformat(),
            total_trades=n,
            win_rate=round(win_rate, 4),
            avg_win=round(avg_win, 4),
            avg_loss=round(avg_loss, 4),
            expectancy=round(expectancy, 4),
            profit_factor=round(pf, 3),
            correlations=correlations,
            bucket_analysis=buckets,
            threshold_recommendations=recs,
            significant_parameters=significant,
            noise_parameters=noise,
            summary_text=summary,
        )

    def _compute_correlations(
        self, trades: list[dict], params: list[str], pnls: list[float]
    ) -> list[ParamCorrelation]:
        results = []
        for param in params:
            x = []
            y = []
            for t, p in zip(trades, pnls):
                val = (
                    t.get("signals", {}).get(param)
                    or (t.get("quant") or {}).get(param)
                    or t.get(param)
                )
                if val is not None and p is not None:
                    try:
                        x.append(float(val))
                        y.append(float(p))
                    except (TypeError, ValueError):
                        pass

            if len(x) < 4:
                continue

            r, p_val = _spearman_r(x, y)
            sig = p_val < SIGNIFICANCE_THRESHOLD and len(x) >= MIN_TRADES_FOR_ANALYSIS
            direction = "positive" if r > 0.05 else ("negative" if r < -0.05 else "none")

            results.append(ParamCorrelation(
                param=param, r=round(r, 4), p_value=round(p_val, 4),
                n=len(x), significant=sig, direction=direction,
            ))

        results.sort(key=lambda c: c.p_value)
        return results

    def _compute_buckets(self, trades: list[dict], params: list[str]) -> list[BucketAnalysis]:
        results = []
        for param in params:
            vals_wins = []
            for t in trades:
                val = (
                    t.get("signals", {}).get(param)
                    or (t.get("quant") or {}).get(param)
                    or t.get(param)
                )
                pnl = t.get("pnl_pct")
                if val is not None and pnl is not None:
                    try:
                        vals_wins.append((float(val), float(pnl) > 0))
                    except (TypeError, ValueError):
                        pass

            if len(vals_wins) < 8:
                continue

            vals = [v for v, _ in vals_wins]
            med = float(np.median(vals))

            low_wins  = sum(1 for v, w in vals_wins if v <  med and w)
            low_total = sum(1 for v, _ in vals_wins if v <  med)
            hi_wins   = sum(1 for v, w in vals_wins if v >= med and w)
            hi_total  = sum(1 for v, _ in vals_wins if v >= med)

            wr_low  = low_wins / low_total if low_total > 0 else 0.0
            wr_high = hi_wins  / hi_total  if hi_total  > 0 else 0.0

            low_loss  = low_total  - low_wins
            hi_loss   = hi_total   - hi_wins

            p_val = _chi2_pvalue(low_wins, low_loss, hi_wins, hi_loss)
            sig   = p_val < SIGNIFICANCE_THRESHOLD and len(vals_wins) >= MIN_TRADES_FOR_ANALYSIS

            better = "low" if wr_low > wr_high else ("high" if wr_high > wr_low else "none")

            results.append(BucketAnalysis(
                param=param,
                median_split=round(med, 4),
                win_rate_low=round(wr_low, 4),
                win_rate_high=round(wr_high, 4),
                n_low=low_total,
                n_high=hi_total,
                p_value=round(p_val, 4),
                significant=sig,
                better_side=better,
            ))

        return results

    def _find_threshold_recommendations(
        self,
        trades: list[dict],
        correlations: list[ParamCorrelation],
        buckets: list[BucketAnalysis],
    ) -> list[ThresholdRecommendation]:
        """
        For each gate parameter, find the threshold that maximizes win rate
        by walking through the 10th–90th percentile range.
        Only recommends if improvement >= MIN_WIN_RATE_IMPROVEMENT.
        """
        recs = []
        risk_params = self._load_risk_params()

        gate_params = {
            "iv_rv_ratio":  ("iv_rv_threshold",  "lower_is_better"),
            "adx":          ("adx_threshold",     "higher_is_better"),
            "roc_5d":       ("roc_threshold",     "magnitude"),
            "volume_ratio": ("volume_threshold",  "higher_is_better"),
        }

        for signal_param, (risk_key, direction) in gate_params.items():
            current_threshold = float(risk_params.get(risk_key, 999))

            vals_wins = []
            for t in trades:
                val = (
                    t.get("signals", {}).get(signal_param)
                    or (t.get("quant") or {}).get(signal_param)
                    or t.get(signal_param)
                )
                pnl = t.get("pnl_pct")
                if val is not None and pnl is not None:
                    try:
                        vals_wins.append((float(val), float(pnl) > 0))
                    except (TypeError, ValueError):
                        pass

            if len(vals_wins) < MIN_TRADES_FOR_THRESHOLD_UPDATE:
                continue

            vals = np.array([v for v, _ in vals_wins])
            # Walk percentiles 10th–90th
            percentiles = np.percentile(vals, np.arange(10, 91, 10))

            best_thr = None
            best_wr  = -1.0
            best_n   = 0

            for thr in percentiles:
                if direction == "lower_is_better":
                    subset = [(v, w) for v, w in vals_wins if v < thr]
                elif direction == "higher_is_better":
                    subset = [(v, w) for v, w in vals_wins if v >= thr]
                else:  # magnitude: |roc| > thr
                    subset = [(v, w) for v, w in vals_wins if abs(v) >= thr]

                if len(subset) < 10:
                    continue
                wr = sum(w for _, w in subset) / len(subset)
                if wr > best_wr:
                    best_wr, best_thr, best_n = wr, float(thr), len(subset)

            if best_thr is None:
                continue

            # Current win rate at current threshold
            if direction == "lower_is_better":
                cur_subset = [(v, w) for v, w in vals_wins if v < current_threshold]
            elif direction == "higher_is_better":
                cur_subset = [(v, w) for v, w in vals_wins if v >= current_threshold]
            else:
                cur_subset = [(v, w) for v, w in vals_wins if abs(v) >= current_threshold]

            cur_wr = (sum(w for _, w in cur_subset) / len(cur_subset)) if cur_subset else 0.0
            improvement_pp = (best_wr - cur_wr) * 100

            if improvement_pp >= MIN_WIN_RATE_IMPROVEMENT * 100 and best_thr != current_threshold:
                recs.append(ThresholdRecommendation(
                    param=risk_key,
                    current_value=round(current_threshold, 3),
                    recommended_value=round(best_thr, 3),
                    current_win_rate=round(cur_wr, 4),
                    recommended_win_rate=round(best_wr, 4),
                    improvement_pp=round(improvement_pp, 2),
                    n_trades=best_n,
                    basis=f"Percentile walk on {signal_param} (n={len(vals_wins)})",
                ))

        return recs

    def _build_summary(
        self, n, win_rate, avg_win, avg_loss, expectancy,
        significant, noise, recs
    ) -> str:
        lines = [
            f"=== Statistical Analysis Report ===",
            f"Trades: {n} | Win rate: {win_rate:.1%} | "
            f"Avg win: {avg_win:.1%} | Avg loss: {avg_loss:.1%} | "
            f"Expectancy: {expectancy:.1%}",
        ]
        if significant:
            lines.append(f"SIGNIFICANT parameters (p<0.05): {', '.join(significant)}")
        else:
            lines.append("No parameters have reached statistical significance yet.")
        if noise:
            lines.append(f"NOISE parameters (p>0.10, n≥40): {', '.join(noise)} — consider removing")
        if recs:
            for r in recs:
                lines.append(
                    f"  RECOMMEND {r.param}: {r.current_value:.3f}→{r.recommended_value:.3f} "
                    f"(win rate +{r.improvement_pp:.1f}pp)"
                )
        return "\n".join(lines)

    # ── I/O helpers ───────────────────────────────────────────────────────────

    def _load_closed_trades_with_params(self) -> list[dict]:
        """Load trades that have pnl_pct AND at least one signal parameter."""
        if not os.path.exists(self._trade_path):
            return []
        try:
            with open(self._trade_path) as f:
                all_trades = json.load(f)
        except Exception:
            return []

        result = []
        for t in all_trades:
            if t.get("pnl_pct") is None:
                continue
            signals = t.get("signals", {})
            quant = t.get("quant") or {}
            # Accept trade if it has quant params in either signals dict or new quant key
            has_params = any(
                signals.get(p) is not None
                for p in ("iv_rv_ratio", "adx", "roc_5d", "volume_ratio")
            ) or any(
                quant.get(p) is not None
                for p in ("iv_rv_ratio", "adx", "roc_5d", "signal_score")
            )
            if has_params:
                result.append(t)
        return result

    def _load_risk_params(self) -> dict:
        if not os.path.exists(self._risk_path):
            return {}
        try:
            with open(self._risk_path) as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_risk_params(self, params: dict) -> None:
        tmp = self._risk_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(params, f, indent=2, default=str)
        os.replace(tmp, self._risk_path)

    def _save_report(self, report: StatAnalysisReport) -> None:
        def _serialize(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            return str(obj)

        tmp = self._stat_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(asdict(report), f, indent=2, default=_serialize)
        os.replace(tmp, self._stat_path)

    def get_last_report(self) -> Optional[dict]:
        """Load the last saved analysis report as a dict."""
        if not os.path.exists(self._stat_path):
            return None
        try:
            with open(self._stat_path) as f:
                return json.load(f)
        except Exception:
            return None
