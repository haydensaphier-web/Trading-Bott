"""
Strategy Statistical Significance Analyzer
===========================================
Quantitative analysis of whether trading strategies have statistical edge.

Tests performed:
  1. Win rate significance     — Binomial exact test (H0: p = 0.50)
  2. Mean return significance  — One-sample t-test   (H0: μ = 0)
  3. Positive-expectancy gate  — Expectancy CI via bootstrap
  4. Kelly criterion           — Optimal fractional sizing
  5. Agent signal correlation  — Spearman(agent_score, pnl) per agent
  6. Agent directional accuracy— Chi-square(alignment, outcome) per agent
  7. Conviction gate analysis  — Kruskal-Wallis across bull_bear_score buckets
  8. Call vs Put comparison    — Mann-Whitney U on pnl distributions
  9. IV rank effect            — Spearman(iv_rank, pnl); test current threshold
 10. Scan-time performance     — Kruskal-Wallis across entry-hour buckets
 11. RSI regime effectiveness  — Split trades: oversold/neutral/overbought → outcomes
 12. EMA200 filter validation  — Win rate above vs below EMA200

All p-values: two-tailed unless noted. Significance threshold: 0.05.
Bonferroni correction applied across the 4-agent family.

Saved to: performance/strategy_stats.json
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

STATS_FILE = os.path.join(os.path.dirname(__file__), "strategy_stats.json")
MIN_TRADES = 8          # absolute minimum for any test
BOOTSTRAP_N = 10_000    # bootstrap iterations for CI
RNG_SEED    = 42
ALPHA       = 0.05      # significance threshold


# ── helpers ───────────────────────────────────────────────────────────────────

def _safe_field(trade: dict, *keys) -> Any:
    """Drill into nested dict / signal fields."""
    obj = trade
    for k in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(k)
    return obj


def _pnl(trades: list[dict]) -> np.ndarray:
    return np.array([t["pnl_pct"] for t in trades if t.get("pnl_pct") is not None])


def _outcome(trades: list[dict]) -> np.ndarray:
    """1 = win, 0 = loss."""
    return np.array([1 if t.get("outcome") == "win" else 0
                     for t in trades if t.get("outcome") in ("win", "loss")])


def _bootstrap_mean_ci(data: np.ndarray, n: int = BOOTSTRAP_N,
                        ci: float = 0.95, seed: int = RNG_SEED) -> tuple[float, float]:
    rng   = np.random.default_rng(seed)
    means = np.array([rng.choice(data, len(data), replace=True).mean() for _ in range(n)])
    lo    = (1 - ci) / 2
    return float(np.quantile(means, lo)), float(np.quantile(means, 1 - lo))


def _bootstrap_sharpe_ci(pnls: np.ndarray, n: int = BOOTSTRAP_N,
                          seed: int = RNG_SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    def sharpe(x: np.ndarray) -> float:
        return float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(252)) if np.std(x) > 0 else 0.0
    boot = np.array([sharpe(rng.choice(pnls, len(pnls), replace=True)) for _ in range(n)])
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _sig(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "~"
    return "ns"


# ── core analysis ─────────────────────────────────────────────────────────────

class StrategyAnalyzer:
    """
    Run all statistical tests on closed trade history.
    Call .analyze(closed_trades) and get back a dict of results
    that is also persisted to strategy_stats.json.
    """

    def analyze(self, closed_trades: list[dict]) -> dict:
        """
        Entry point. Returns full results dict and saves to disk.
        closed_trades: list of fully closed trade records from trades.json
        """
        finished = [
            t for t in closed_trades
            if t.get("outcome") in ("win", "loss") and t.get("pnl_pct") is not None
        ]

        result: dict = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "n_trades": len(finished),
            "insufficient_data": len(finished) < MIN_TRADES,
            "tests": {},
            "actionable_signals": [],
            "grade": "INSUFFICIENT_DATA",
        }

        if len(finished) < MIN_TRADES:
            logger.warning(
                f"[Analyzer] Only {len(finished)} closed trades — "
                f"need ≥{MIN_TRADES} for significance tests."
            )
            self._save(result)
            return result

        pnls    = _pnl(finished)
        outcomes = _outcome(finished)

        # Run all tests
        result["tests"]["win_rate"]          = self._test_win_rate(outcomes)
        result["tests"]["mean_return"]       = self._test_mean_return(pnls)
        result["tests"]["expectancy"]        = self._test_expectancy(pnls, outcomes)
        result["tests"]["sharpe"]            = self._test_sharpe(pnls)
        result["tests"]["kelly"]             = self._compute_kelly(pnls, outcomes)
        result["tests"]["agents"]            = self._test_agents(finished)
        result["tests"]["conviction_buckets"]= self._test_conviction_buckets(finished)
        result["tests"]["call_vs_put"]       = self._test_call_vs_put(finished)
        result["tests"]["iv_rank"]           = self._test_iv_rank(finished)
        result["tests"]["scan_time"]         = self._test_scan_time(finished)
        result["tests"]["rsi_regime"]        = self._test_rsi_regime(finished)
        result["tests"]["ema200_filter"]     = self._test_ema200_filter(finished)

        # Synthesize actionable signals + overall grade
        result["actionable_signals"] = self._synthesize(result["tests"])
        result["grade"] = self._grade(result["tests"])

        self._save(result)
        logger.info(
            f"[Analyzer] Strategy analysis complete | "
            f"n={len(finished)} | grade={result['grade']} | "
            f"signals={len(result['actionable_signals'])}"
        )
        return result

    # ── Test 1: Win rate ──────────────────────────────────────────────────────

    def _test_win_rate(self, outcomes: np.ndarray) -> dict:
        n   = len(outcomes)
        k   = int(outcomes.sum())
        res = stats.binomtest(k, n, p=0.5, alternative="two-sided")
        ci  = res.proportion_ci(confidence_level=0.95)
        return {
            "n": n,
            "wins": k,
            "win_rate": round(k / n, 4),
            "p_value": round(res.pvalue, 4),
            "significant": res.pvalue < ALPHA,
            "significance_stars": _sig(res.pvalue),
            "ci_95": [round(ci.low, 4), round(ci.high, 4)],
            "interpretation": (
                "Win rate is statistically different from random (50%)."
                if res.pvalue < ALPHA else
                "Win rate is NOT distinguishable from random (50%). No edge proven."
            ),
        }

    # ── Test 2: Mean return ───────────────────────────────────────────────────

    def _test_mean_return(self, pnls: np.ndarray) -> dict:
        if len(pnls) < 2:
            return {"skipped": "insufficient data"}
        t_stat, p_val = stats.ttest_1samp(pnls, popmean=0.0)
        ci_lo, ci_hi  = _bootstrap_mean_ci(pnls)
        return {
            "n": len(pnls),
            "mean_pnl": round(float(pnls.mean()), 4),
            "median_pnl": round(float(np.median(pnls)), 4),
            "std_pnl": round(float(pnls.std(ddof=1)), 4),
            "t_statistic": round(float(t_stat), 4),
            "p_value": round(float(p_val), 4),
            "significant": p_val < ALPHA,
            "significance_stars": _sig(p_val),
            "bootstrap_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "interpretation": (
                f"Mean return ({pnls.mean():.1%}) is significantly different from 0."
                if p_val < ALPHA else
                f"Mean return ({pnls.mean():.1%}) is NOT significantly different from 0."
            ),
        }

    # ── Test 3: Expectancy ────────────────────────────────────────────────────

    def _test_expectancy(self, pnls: np.ndarray, outcomes: np.ndarray) -> dict:
        wins   = pnls[outcomes == 1]
        losses = pnls[outcomes == 0]
        if len(wins) == 0 or len(losses) == 0:
            return {"skipped": "need both wins and losses"}
        wr  = len(wins) / len(pnls)
        lr  = 1 - wr
        exp = wr * wins.mean() + lr * losses.mean()   # losses already negative
        ci_lo, ci_hi = _bootstrap_mean_ci(pnls)
        profit_factor = abs(wins.sum()) / abs(losses.sum()) if losses.sum() != 0 else float("inf")
        payoff_ratio  = abs(wins.mean()) / abs(losses.mean()) if losses.mean() != 0 else float("inf")
        # Break-even win rate: wr_be = |avg_loss| / (avg_win + |avg_loss|)
        breakeven_wr = abs(losses.mean()) / (wins.mean() + abs(losses.mean()))
        return {
            "expectancy_per_trade": round(float(exp), 4),
            "profit_factor": round(float(profit_factor), 4),
            "payoff_ratio": round(float(payoff_ratio), 4),
            "avg_win": round(float(wins.mean()), 4),
            "avg_loss": round(float(losses.mean()), 4),
            "breakeven_win_rate_needed": round(float(breakeven_wr), 4),
            "current_win_rate": round(float(wr), 4),
            "edge_margin": round(float(wr - breakeven_wr), 4),
            "expectancy_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "interpretation": (
                f"Positive expectancy ({exp:.1%}/trade). "
                f"Need {breakeven_wr:.0%} win rate to break even; currently at {wr:.0%} "
                f"({'ABOVE' if wr > breakeven_wr else 'BELOW'} breakeven)."
            ),
        }

    # ── Test 4: Sharpe ratio ──────────────────────────────────────────────────

    def _test_sharpe(self, pnls: np.ndarray) -> dict:
        if len(pnls) < 3:
            return {"skipped": "insufficient data"}
        sharpe = float(pnls.mean() / pnls.std(ddof=1) * np.sqrt(252)) if pnls.std() > 0 else 0.0
        sortino_neg = pnls[pnls < 0]
        sortino = (
            float(pnls.mean() / sortino_neg.std(ddof=1) * np.sqrt(252))
            if len(sortino_neg) > 1 else None
        )
        ci_lo, ci_hi = _bootstrap_sharpe_ci(pnls)
        # Test H0: Sharpe = 0 via t-test on scaled returns
        _, p_val = stats.ttest_1samp(pnls, 0.0)
        return {
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4) if sortino is not None else None,
            "bootstrap_sharpe_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "sharpe_significant": p_val < ALPHA,
            "p_value": round(p_val, 4),
            "interpretation": (
                f"Sharpe {sharpe:.2f} (annualized). 95% CI [{ci_lo:.2f}, {ci_hi:.2f}]. "
                + ("Positive Sharpe is statistically supported." if p_val < ALPHA and sharpe > 0
                   else "Positive Sharpe is NOT yet statistically supported.")
            ),
        }

    # ── Test 5: Kelly criterion ───────────────────────────────────────────────

    def _compute_kelly(self, pnls: np.ndarray, outcomes: np.ndarray) -> dict:
        wins   = pnls[outcomes == 1]
        losses = pnls[outcomes == 0]
        if len(wins) == 0 or len(losses) == 0:
            return {"skipped": "need both wins and losses"}
        wr  = len(wins) / len(pnls)
        lr  = 1 - wr
        b   = abs(wins.mean())   # avg gain as fraction
        a   = abs(losses.mean()) # avg loss as fraction
        # Full Kelly: f* = (b*p - a*q) / (a*b) simplified to: p/a - q/b
        # Standard formula: f* = (p*b - q*a) / (a*b)  but more commonly:
        # f* = (p - q/odds) where odds = b/a
        odds = b / a if a > 0 else 0.0
        full_kelly = (wr - lr / odds) if odds > 0 else 0.0
        half_kelly = full_kelly / 2      # common conservative sizing
        quarter_kelly = full_kelly / 4   # aggressive risk-averse
        return {
            "full_kelly_fraction": round(float(full_kelly), 4),
            "half_kelly_fraction": round(float(half_kelly), 4),
            "quarter_kelly_fraction": round(float(quarter_kelly), 4),
            "win_rate": round(float(wr), 4),
            "avg_win": round(float(b), 4),
            "avg_loss": round(float(a), 4),
            "win_loss_odds": round(float(odds), 4),
            "interpretation": (
                f"Full Kelly = {full_kelly:.1%} per trade. "
                f"Half Kelly (recommended) = {half_kelly:.1%}. "
                + ("Negative Kelly → no edge at current win rate / payoff ratio."
                   if full_kelly <= 0 else
                   f"Current max 5% position limit vs Kelly-optimal {half_kelly:.1%}.")
            ),
        }

    # ── Test 6 & 7: Agent signal correlation + directional accuracy ───────────

    def _test_agents(self, finished: list[dict]) -> dict:
        """
        For each agent, test:
          a) Spearman correlation between agent alignment score and P&L
          b) Chi-square: aligned vs non-aligned trades → win/loss contingency
        Bonferroni correction: α_adj = 0.05 / 4 = 0.0125
        """
        alpha_adj = ALPHA / 4   # Bonferroni for 4 agents
        agents = {
            "technical": self._agent_scores_technical,
            "sentiment": self._agent_scores_sentiment,
            "llm_analysis": self._agent_scores_llm,
            "options": self._agent_scores_options,
        }
        results = {}
        for name, extractor in agents.items():
            scores, pnls, wins = [], [], []
            for t in finished:
                correct = "bull" if t.get("action") == "buy_call" else "bear"
                score   = extractor(t, correct)
                if score is None:
                    continue
                scores.append(score)
                pnls.append(t["pnl_pct"])
                wins.append(1 if t.get("outcome") == "win" else 0)

            if len(scores) < MIN_TRADES:
                results[name] = {"skipped": f"only {len(scores)} data points"}
                continue

            scores_arr = np.array(scores)
            pnls_arr   = np.array(pnls)
            wins_arr   = np.array(wins)

            # a) Spearman correlation: does higher alignment → better P&L?
            spear_r, spear_p = stats.spearmanr(scores_arr, pnls_arr)

            # b) Chi-square: aligned (score>0) vs anti-aligned (score<0) → win/loss
            aligned     = wins_arr[scores_arr > 0]
            anti        = wins_arr[scores_arr < 0]
            chi_result  = None
            if len(aligned) >= 3 and len(anti) >= 3:
                contingency = np.array([
                    [int((aligned == 1).sum()), int((aligned == 0).sum())],
                    [int((anti == 1).sum()),    int((anti == 0).sum())],
                ])
                try:
                    chi2, chi_p, _, _ = stats.chi2_contingency(contingency)
                    chi_result = {
                        "chi2": round(float(chi2), 4),
                        "p_value": round(float(chi_p), 4),
                        "significant": chi_p < alpha_adj,
                        "aligned_win_rate": round(float((aligned == 1).mean()), 4),
                        "anti_win_rate": round(float((anti == 1).mean()), 4),
                    }
                except Exception:
                    pass

            results[name] = {
                "n": len(scores),
                "spearman_r": round(float(spear_r), 4),
                "spearman_p": round(float(spear_p), 4),
                "spearman_significant": spear_p < alpha_adj,
                "spearman_stars": _sig(spear_p),
                "chi_square": chi_result,
                "avg_score_wins":  round(float(scores_arr[wins_arr == 1].mean()), 4) if wins_arr.any() else None,
                "avg_score_losses": round(float(scores_arr[wins_arr == 0].mean()), 4) if (wins_arr == 0).any() else None,
                "interpretation": self._interpret_agent(name, spear_r, spear_p, alpha_adj, chi_result),
            }
        return results

    def _interpret_agent(self, name, r, p, alpha, chi) -> str:
        sig_str = f"(r={r:.3f}, p={p:.3f})"
        if p < alpha and r > 0:
            base = f"{name}: POSITIVE correlation with P&L {sig_str}. Higher signal → better outcome."
        elif p < alpha and r < 0:
            base = f"{name}: NEGATIVE correlation with P&L {sig_str}. Signal is INVERSELY predictive — consider inverting or reducing weight."
        else:
            base = f"{name}: No significant correlation with P&L {sig_str}."
        if chi:
            diff = chi["aligned_win_rate"] - chi["anti_win_rate"]
            star = _sig(chi["p_value"])
            base += (
                f" Chi-square {star}: aligned trades win {chi['aligned_win_rate']:.0%} "
                f"vs anti-aligned {chi['anti_win_rate']:.0%} (Δ={diff:+.0%})."
            )
        return base

    def _agent_scores_technical(self, trade: dict, correct: str):
        d = _safe_field(trade, "signals", "tech_direction")
        c = _safe_field(trade, "signals", "tech_confidence") or 0.5
        if d is None or d == "neutral":
            return None
        return c if d == correct else -c

    def _agent_scores_sentiment(self, trade: dict, correct: str):
        s = _safe_field(trade, "signals", "sentiment_score")
        if s is None or abs(s) < 0.05:
            return None
        aligned = (s > 0) == (correct == "bull")
        return abs(s) if aligned else -abs(s)

    def _agent_scores_llm(self, trade: dict, correct: str):
        b = _safe_field(trade, "signals", "llm_bias")
        c = _safe_field(trade, "signals", "llm_confidence") or 0.5
        if b is None or b == "neutral":
            return None
        return c if b == correct else -c

    def _agent_scores_options(self, trade: dict, correct: str):
        s = _safe_field(trade, "signals", "options_strategy")
        if s is None or s == "skip":
            return None
        aligned = (s == "buy_call") == (correct == "bull")
        return 1.0 if aligned else -1.0

    # ── Test 8: Conviction bucket analysis ───────────────────────────────────

    def _test_conviction_buckets(self, finished: list[dict]) -> dict:
        """
        Does bull_bear_score predict P&L? Bin into 5 buckets.
        Kruskal-Wallis (non-parametric ANOVA) across buckets.
        """
        bucketed: dict[str, list[float]] = {}
        for t in finished:
            score = t.get("bull_bear_score")
            if score is None:
                continue
            # Buckets: very_bear(<0.35), bear(0.35-0.45), neutral(0.45-0.55), bull(0.55-0.65), very_bull(>0.65)
            if score < 0.35:   bucket = "very_bear"
            elif score < 0.45: bucket = "bear"
            elif score < 0.55: bucket = "neutral"
            elif score < 0.65: bucket = "bull"
            else:              bucket = "very_bull"
            bucketed.setdefault(bucket, []).append(t["pnl_pct"])

        bucket_stats = {}
        groups = []
        for bname in ["very_bear", "bear", "neutral", "bull", "very_bull"]:
            vals = bucketed.get(bname, [])
            if vals:
                arr = np.array(vals)
                bucket_stats[bname] = {
                    "n": len(arr),
                    "mean_pnl": round(float(arr.mean()), 4),
                    "win_rate": round(sum(1 for v in vals if v > 0) / len(vals), 4),
                }
                groups.append(arr)

        kw_result = None
        if len(groups) >= 3 and all(len(g) >= 3 for g in groups):
            stat, p = stats.kruskal(*groups)
            kw_result = {
                "statistic": round(float(stat), 4),
                "p_value": round(float(p), 4),
                "significant": p < ALPHA,
                "significance_stars": _sig(p),
            }

        # Spearman correlation: raw score vs pnl
        pairs = [(t["bull_bear_score"], t["pnl_pct"])
                 for t in finished
                 if t.get("bull_bear_score") is not None and t.get("pnl_pct") is not None]
        spear = None
        if len(pairs) >= MIN_TRADES:
            xs, ys = zip(*pairs)
            r, p = stats.spearmanr(xs, ys)
            spear = {"r": round(float(r), 4), "p": round(float(p), 4), "significant": p < ALPHA}

        return {
            "buckets": bucket_stats,
            "kruskal_wallis": kw_result,
            "spearman_score_vs_pnl": spear,
            "interpretation": (
                "Conviction score is significantly predictive of trade outcome."
                if (kw_result and kw_result["significant"]) or (spear and spear["significant"])
                else "Conviction score does NOT significantly predict trade outcome — review scoring calibration."
            ),
        }

    # ── Test 9: Call vs Put performance ───────────────────────────────────────

    def _test_call_vs_put(self, finished: list[dict]) -> dict:
        calls = [t["pnl_pct"] for t in finished if t.get("action") == "buy_call"]
        puts  = [t["pnl_pct"] for t in finished if t.get("action") == "buy_put"]
        result = {
            "calls": {"n": len(calls)},
            "puts":  {"n": len(puts)},
        }
        if calls:
            c = np.array(calls)
            result["calls"].update({
                "mean_pnl": round(float(c.mean()), 4),
                "win_rate": round(sum(1 for x in calls if x > 0) / len(calls), 4),
            })
        if puts:
            p = np.array(puts)
            result["puts"].update({
                "mean_pnl": round(float(p.mean()), 4),
                "win_rate": round(sum(1 for x in puts if x > 0) / len(puts), 4),
            })
        if len(calls) >= 5 and len(puts) >= 5:
            stat, p_val = stats.mannwhitneyu(calls, puts, alternative="two-sided")
            result["mann_whitney"] = {
                "statistic": round(float(stat), 4),
                "p_value": round(float(p_val), 4),
                "significant": p_val < ALPHA,
                "significance_stars": _sig(p_val),
            }
            call_mean = np.mean(calls)
            put_mean  = np.mean(puts)
            result["interpretation"] = (
                f"Calls avg {call_mean:.1%} vs Puts avg {put_mean:.1%}. "
                + ("Distributions are significantly different — directional bias detected."
                   if p_val < ALPHA else
                   "No significant difference between call and put performance.")
            )
        else:
            result["interpretation"] = f"Insufficient sample (calls={len(calls)}, puts={len(puts)})."
        return result

    # ── Test 10: IV rank effect ───────────────────────────────────────────────

    def _test_iv_rank(self, finished: list[dict]) -> dict:
        pairs = []
        for t in finished:
            iv = _safe_field(t, "signals", "options_iv_rank")
            if iv is not None and t.get("pnl_pct") is not None:
                pairs.append((float(iv), t["pnl_pct"]))

        if len(pairs) < MIN_TRADES:
            return {"skipped": f"only {len(pairs)} trades with IV rank data"}

        iv_arr, pnl_arr = zip(*pairs)
        iv_arr  = np.array(iv_arr)
        pnl_arr = np.array(pnl_arr)

        r, p = stats.spearmanr(iv_arr, pnl_arr)

        # Split at current threshold (75 for calls) to validate
        low_iv  = pnl_arr[iv_arr < 50]
        high_iv = pnl_arr[iv_arr >= 50]
        split_test = None
        if len(low_iv) >= 3 and len(high_iv) >= 3:
            stat, p_split = stats.mannwhitneyu(low_iv, high_iv, alternative="two-sided")
            split_test = {
                "low_iv_mean": round(float(low_iv.mean()), 4),
                "high_iv_mean": round(float(high_iv.mean()), 4),
                "p_value": round(float(p_split), 4),
                "significant": p_split < ALPHA,
            }

        return {
            "n": len(pairs),
            "spearman_r": round(float(r), 4),
            "spearman_p": round(float(p), 4),
            "significant": p < ALPHA,
            "significance_stars": _sig(p),
            "low_vs_high_iv_split": split_test,
            "interpretation": (
                f"IV rank has {'significant' if p < ALPHA else 'NO significant'} "
                f"correlation with P&L (r={r:.3f}, p={p:.3f}). "
                + (f"Low IV avg {low_iv.mean():.1%} vs High IV avg {high_iv.mean():.1%}."
                   if split_test else "")
            ),
        }

    # ── Test 11: Scan time performance ───────────────────────────────────────

    def _test_scan_time(self, finished: list[dict]) -> dict:
        hour_buckets: dict[str, list[float]] = {}
        for t in finished:
            ot = t.get("open_time") or t.get("open_date")
            if not ot:
                continue
            try:
                dt = datetime.fromisoformat(str(ot).replace("Z", "+00:00"))
                h  = dt.hour  # UTC; Alpaca timestamps in ET so adjust
                # Convert to ET (UTC-5 standard, UTC-4 daylight)
                # open_time is stored with tz offset already — use hour directly from ISO string
                label = f"{dt.hour:02d}:{dt.minute:02d}"
                # Bin by nearest scheduled scan time
                bucket = self._scan_bucket(dt.hour, dt.minute)
            except Exception:
                continue
            hour_buckets.setdefault(bucket, []).append(t["pnl_pct"])

        bucket_stats = {}
        groups = []
        for b, vals in sorted(hour_buckets.items()):
            arr = np.array(vals)
            bucket_stats[b] = {
                "n": len(arr),
                "mean_pnl": round(float(arr.mean()), 4),
                "win_rate": round(sum(1 for v in vals if v > 0) / len(vals), 4),
            }
            groups.append(arr)

        kw_result = None
        if len(groups) >= 3 and sum(len(g) >= 2 for g in groups) >= 3:
            valid_groups = [g for g in groups if len(g) >= 2]
            stat, p = stats.kruskal(*valid_groups)
            kw_result = {
                "statistic": round(float(stat), 4),
                "p_value": round(float(p), 4),
                "significant": p < ALPHA,
                "significance_stars": _sig(p),
            }

        return {
            "scan_windows": bucket_stats,
            "kruskal_wallis": kw_result,
            "interpretation": (
                "Scan time significantly affects trade performance — some windows are better."
                if (kw_result and kw_result["significant"]) else
                "No significant difference across scan time windows."
            ),
        }

    def _scan_bucket(self, hour: int, minute: int) -> str:
        """Map entry time to nearest scheduled scan label."""
        # open_time uses ISO with tz offset; extract local hour/min
        minutes = hour * 60 + minute
        # Scheduled scans (ET): 9:15, 9:45, 10:15, 11:00, 12:15, 13:15, 14:00
        # If stored with ET offset (−05:00 or −04:00), hour is already ET
        scans = [(9, 15), (9, 45), (10, 15), (11, 0), (12, 15), (13, 15), (14, 0)]
        best  = min(scans, key=lambda s: abs(s[0] * 60 + s[1] - minutes))
        return f"{best[0]:02d}:{best[1]:02d}"

    # ── Test 12: RSI regime ───────────────────────────────────────────────────

    def _test_rsi_regime(self, finished: list[dict]) -> dict:
        regimes: dict[str, list[float]] = {}
        for t in finished:
            rsi = _safe_field(t, "signals", "tech_rsi")
            if rsi is None:
                continue
            if rsi < 30:   regime = "oversold"
            elif rsi > 70: regime = "overbought"
            else:          regime = "neutral"
            regimes.setdefault(regime, []).append(t["pnl_pct"])

        stats_out = {}
        for reg, vals in regimes.items():
            arr = np.array(vals)
            stats_out[reg] = {
                "n": len(arr),
                "mean_pnl": round(float(arr.mean()), 4),
                "win_rate": round(sum(1 for v in vals if v > 0) / len(vals), 4),
            }

        groups = [np.array(v) for v in regimes.values() if len(v) >= 2]
        kw_result = None
        if len(groups) >= 2:
            stat, p = stats.kruskal(*groups)
            kw_result = {
                "statistic": round(float(stat), 4),
                "p_value": round(float(p), 4),
                "significant": p < ALPHA,
                "significance_stars": _sig(p),
            }

        return {
            "regimes": stats_out,
            "kruskal_wallis": kw_result,
            "interpretation": (
                "RSI regime at entry significantly affects outcome."
                if (kw_result and kw_result["significant"]) else
                "RSI regime at entry does NOT significantly affect outcome."
            ),
        }

    # ── Test 13: EMA200 filter ────────────────────────────────────────────────

    def _test_ema200_filter(self, finished: list[dict]) -> dict:
        """Validate EMA200 filter: calls above EMA200 / puts below EMA200 should outperform."""
        aligned_pnls   = []  # trade in correct EMA direction
        violated_pnls  = []  # trade against EMA filter (shouldn't exist but check)
        for t in finished:
            close  = _safe_field(t, "signals", "tech_close")
            ema200 = _safe_field(t, "signals", "tech_ema200")
            action = t.get("action")
            if close is None or ema200 is None or action is None:
                continue
            above_ema = close > ema200
            ema_aligned = (action == "buy_call" and above_ema) or (action == "buy_put" and not above_ema)
            if ema_aligned:
                aligned_pnls.append(t["pnl_pct"])
            else:
                violated_pnls.append(t["pnl_pct"])

        result: dict = {
            "aligned_n": len(aligned_pnls),
            "violated_n": len(violated_pnls),
        }
        if aligned_pnls:
            a = np.array(aligned_pnls)
            result["aligned_mean_pnl"]  = round(float(a.mean()), 4)
            result["aligned_win_rate"]  = round(sum(1 for v in aligned_pnls if v > 0) / len(aligned_pnls), 4)
        if violated_pnls:
            v = np.array(violated_pnls)
            result["violated_mean_pnl"] = round(float(v.mean()), 4)
            result["violated_win_rate"] = round(sum(1 for v in violated_pnls if v > 0) / len(violated_pnls), 4)
        if len(aligned_pnls) >= 3 and len(violated_pnls) >= 3:
            stat, p = stats.mannwhitneyu(aligned_pnls, violated_pnls, alternative="two-sided")
            result["mann_whitney"] = {
                "p_value": round(float(p), 4),
                "significant": p < ALPHA,
            }
        result["interpretation"] = (
            f"EMA200-aligned trades: {len(aligned_pnls)} ({result.get('aligned_mean_pnl', 0):.1%} avg). "
            + (f"EMA200-violated: {len(violated_pnls)} ({result.get('violated_mean_pnl', 0):.1%} avg). "
               if violated_pnls else "No EMA200-violating trades found (filter working).")
        )
        return result

    # ── Signal synthesis ──────────────────────────────────────────────────────

    def _synthesize(self, tests: dict) -> list[str]:
        signals = []

        # Win rate
        wr = tests.get("win_rate", {})
        if wr.get("significant") and wr.get("win_rate", 0.5) < 0.5:
            signals.append("CRITICAL: Win rate is significantly BELOW 50% — strategy is losing money systematically.")
        elif not wr.get("significant"):
            signals.append(f"Win rate ({wr.get('win_rate', 0):.0%}) is not yet statistically distinguishable from random — need more trades.")

        # Expectancy
        exp = tests.get("expectancy", {})
        bwr = exp.get("breakeven_win_rate_needed")
        cwr = exp.get("current_win_rate")
        if bwr and cwr:
            margin = exp.get("edge_margin", 0)
            if margin < 0:
                signals.append(f"CRITICAL: Win rate ({cwr:.0%}) is BELOW breakeven ({bwr:.0%}). Edge margin: {margin:+.1%}.")
            elif margin < 0.05:
                signals.append(f"WARNING: Edge margin is thin ({margin:+.1%}). Win rate barely above breakeven.")

        # Kelly
        kelly = tests.get("kelly", {})
        fk = kelly.get("full_kelly_fraction", 0)
        if isinstance(fk, (int, float)) and fk <= 0:
            signals.append("Kelly criterion: NEGATIVE — current win/loss profile has no mathematical edge.")
        elif isinstance(fk, (int, float)) and fk > 0:
            hk = kelly.get("half_kelly_fraction", fk / 2)
            signals.append(f"Kelly-optimal sizing: half-Kelly = {hk:.1%} per trade (current cap: 5%).")

        # Agents
        agent_tests = tests.get("agents", {})
        for name, atest in agent_tests.items():
            if atest.get("skipped"):
                continue
            r = atest.get("spearman_r", 0)
            p = atest.get("spearman_p", 1)
            if p < ALPHA / 4 and r < -0.2:
                signals.append(f"AGENT WARNING: {name} has NEGATIVE correlation with P&L (r={r:.3f}). Consider reducing its weight cap.")
            if atest.get("chi_square"):
                chi = atest["chi_square"]
                if chi["significant"]:
                    diff = chi["aligned_win_rate"] - chi["anti_win_rate"]
                    signals.append(
                        f"AGENT EDGE: {name} alignment is statistically predictive "
                        f"(aligned win {chi['aligned_win_rate']:.0%} vs anti-aligned {chi['anti_win_rate']:.0%}, Δ={diff:+.0%})."
                    )

        # Conviction
        conv = tests.get("conviction_buckets", {})
        spear = conv.get("spearman_score_vs_pnl", {})
        if spear and not spear.get("significant"):
            signals.append("Conviction score (bull_bear_score) does NOT significantly predict P&L — scoring calibration review recommended.")
        elif spear and spear.get("significant") and spear.get("r", 0) > 0.2:
            signals.append(f"Conviction score is predictive of P&L (r={spear['r']:.3f}). Current gates (0.42/0.58) may be appropriate.")

        # Call vs Put
        cvp = tests.get("call_vs_put", {})
        mw  = cvp.get("mann_whitney", {})
        if mw.get("significant"):
            calls_mean = cvp.get("calls", {}).get("mean_pnl", 0)
            puts_mean  = cvp.get("puts", {}).get("mean_pnl", 0)
            better     = "CALLS" if calls_mean > puts_mean else "PUTS"
            signals.append(f"DIRECTIONAL BIAS: {better} significantly outperform (calls {calls_mean:.1%} vs puts {puts_mean:.1%}).")

        # Scan time
        sc = tests.get("scan_time", {})
        if sc.get("kruskal_wallis", {}).get("significant"):
            windows = sc.get("scan_windows", {})
            best_w  = max(windows.items(), key=lambda x: x[1].get("mean_pnl", -99)) if windows else None
            worst_w = min(windows.items(), key=lambda x: x[1].get("mean_pnl", 99))  if windows else None
            if best_w and worst_w:
                signals.append(
                    f"TIMING EDGE: Scan time significantly affects outcome. "
                    f"Best: {best_w[0]} ({best_w[1]['mean_pnl']:.1%} avg). "
                    f"Worst: {worst_w[0]} ({worst_w[1]['mean_pnl']:.1%} avg)."
                )

        # EMA200
        ema = tests.get("ema200_filter", {})
        if ema.get("violated_n", 0) > 0:
            signals.append(
                f"EMA200 filter: {ema['violated_n']} trades VIOLATED the filter. "
                f"Aligned avg: {ema.get('aligned_mean_pnl', 0):.1%} vs violated: {ema.get('violated_mean_pnl', 0):.1%}."
            )

        return signals

    # ── Overall grade ─────────────────────────────────────────────────────────

    def _grade(self, tests: dict) -> str:
        """
        Assign a letter grade based on statistical evidence.
        A+: Strong edge with multiple significant signals
        A:  Positive Sharpe + win rate near significance + positive Kelly
        B:  Positive expectancy but not significant yet
        C:  Mixed signals, inconclusive
        D:  Negative Kelly or losing strategy indicators
        F:  Statistically losing
        """
        score = 0

        wr = tests.get("win_rate", {})
        if wr.get("significant") and wr.get("win_rate", 0) > 0.5: score += 3
        elif not wr.get("significant") and wr.get("win_rate", 0) > 0.5: score += 1

        exp = tests.get("expectancy", {})
        if exp.get("edge_margin", -1) > 0.10: score += 3
        elif exp.get("edge_margin", -1) > 0:  score += 1
        elif exp.get("edge_margin", -1) < 0:  score -= 3

        kelly = tests.get("kelly", {})
        fk = kelly.get("full_kelly_fraction", -1)
        if isinstance(fk, (int, float)):
            if fk > 0.10: score += 2
            elif fk > 0:  score += 1
            elif fk <= 0: score -= 2

        sharpe = tests.get("sharpe", {})
        sr = sharpe.get("sharpe_ratio", 0)
        if isinstance(sr, (int, float)):
            if sr > 1.0:  score += 2
            elif sr > 0:  score += 1
            elif sr < 0:  score -= 2

        agent_edge = sum(
            1 for a in tests.get("agents", {}).values()
            if a.get("chi_square", {}) and a["chi_square"].get("significant")
        )
        score += agent_edge

        if score >= 9:   return "A+"
        elif score >= 6: return "A"
        elif score >= 3: return "B"
        elif score >= 0: return "C"
        elif score >= -3: return "D"
        else:             return "F"

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self, result: dict):
        tmp = STATS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(result, f, indent=2, default=str)
        os.rename(tmp, STATS_FILE)
        logger.info(f"[Analyzer] Strategy stats saved to {STATS_FILE}")
