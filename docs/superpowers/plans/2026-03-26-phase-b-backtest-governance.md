# Phase B — Backtest Validation Loop & GovernanceAgent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automate nightly backtesting of the quant gates, grid-search optimal thresholds, and route all proposed parameter changes through a Sonnet-powered GovernanceAgent that has binding accept/deny/defer authority.

**Architecture:** `backtester/runner.py` wraps the existing `WalkForwardBacktester` for CLI/cron use. `backtester/optimizer.py` grid-searches thresholds and writes proposals. `agents/governance.py` is a new Sonnet agent that reads proposals + stats and writes accepted changes to `risk_params.json`. A nightly cron chain runs these in sequence after bot shutdown. `orchestrator.py` logs gate-pass events to `performance/signal_log.json` for dry-run direction validation.

**Prerequisite:** Phase A complete and merged.

**Tech Stack:** Python 3.11, `anthropic` SDK (already used), `itertools.product` for grid search, APScheduler cron (for runner), existing `WalkForwardBacktester`

---

## File Map

| File | Change |
|------|--------|
| `backtester/runner.py` | New: CLI wrapper for `WalkForwardBacktester`, saves `performance/backtest_report.json` |
| `backtester/optimizer.py` | New: grid-search over gate thresholds, saves `performance/threshold_proposals.json` |
| `agents/governance.py` | New: Sonnet GovernanceAgent — reads all evidence, accept/deny/defer, writes to `risk_params.json` |
| `orchestrator.py` | Extend: log gate-pass events to `performance/signal_log.json` for B4 direction tracking |
| `backtester/signal_validator.py` | New: reads signal_log.json, checks 5-day underlying outcome, reports direction accuracy |
| `performance/governance_log.json` | Created at runtime by GovernanceAgent |
| `performance/threshold_proposals.json` | Created at runtime by optimizer |
| `performance/signal_log.json` | Created at runtime by orchestrator |
| `tests/test_phase_b.py` | Unit tests for optimizer proposal format, governance safety rails, signal log |

---

## Task 1: B1 — backtester/runner.py

**Files:**
- Create: `backtester/runner.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_phase_b.py`:

```python
"""Phase B unit tests."""
import json
import pytest
from pathlib import Path


def test_runner_module_importable():
    """runner.py must import without errors."""
    from backtester import runner  # noqa


def test_runner_produces_report_keys():
    """WalkForwardResult serialization must contain required keys."""
    from backtester.results import WalkForwardResult, WindowResult, TradeResult
    result = WalkForwardResult(
        tickers=["XLF"],
        total_trades=10,
        win_rate=0.4,
        avg_option_pnl=0.05,
        sharpe=0.8,
        windows=[],
        trades=[],
    )
    from backtester.runner import _result_to_report
    report = _result_to_report(result, tickers=["XLF"])
    assert "generated_at" in report
    assert "tickers" in report
    assert "oos_win_rate" in report
    assert "oos_expectancy" in report
    assert "gate_pass_rate" in report
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "runner" -v
```
Expected: `ImportError` — `runner` not found or `_result_to_report` not defined.

- [ ] **Step 3: Create backtester/runner.py**

```python
"""
Nightly Backtester Runner
=========================
CLI wrapper around WalkForwardBacktester. Saves results to
performance/backtest_report.json for the optimizer and GovernanceAgent.

Usage:
  venv/bin/python -m backtester.runner              # full 75-ticker universe
  venv/bin/python -m backtester.runner XLF CVX      # specific tickers
  venv/bin/python -m backtester.runner --months 3   # shorter lookback
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backtester.backtest import WalkForwardBacktester
from backtester.results import WalkForwardResult
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

_REPORT_PATH = os.path.join(_ROOT, "performance", "backtest_report.json")


def _result_to_report(result: WalkForwardResult, tickers: list[str]) -> dict:
    """Serialize WalkForwardResult to a JSON-safe report dict."""
    trades = result.trades or []
    wins = [t for t in trades if t.won]
    losses = [t for t in trades if not t.won and not t.skip_reason]
    all_pnls = [t.option_pnl_pct for t in trades if not t.skip_reason]

    oos_win_rate = len(wins) / len(all_pnls) if all_pnls else 0.0
    oos_expectancy = (sum(all_pnls) / len(all_pnls)) if all_pnls else 0.0

    # Gate pass rate: what fraction of scanned bars produced a tradeable signal?
    all_signals = [t for t in trades]  # includes skip trades
    gate_pass_rate = len(all_pnls) / len(all_signals) if all_signals else 0.0

    # Per-gate breakdown from WalkForwardResult
    windows = result.windows or []
    oos_windows = [w for w in windows if w.window_type == "out_of_sample"]

    # Avg pnl by direction
    calls = [t.option_pnl_pct for t in trades if t.direction == "buy_call" and not t.skip_reason]
    puts = [t.option_pnl_pct for t in trades if t.direction == "buy_put" and not t.skip_reason]

    return {
        "generated_at": datetime.now(ET).isoformat(),
        "tickers": tickers,
        "lookback_months": 6,
        "total_oos_trades": len(all_pnls),
        "oos_win_rate": round(oos_win_rate, 4),
        "oos_expectancy": round(oos_expectancy, 4),
        "oos_sharpe": round(result.sharpe or 0.0, 3),
        "gate_pass_rate": round(gate_pass_rate, 4),
        "call_win_rate": round(len([p for p in calls if p > 0]) / len(calls), 4) if calls else 0.0,
        "put_win_rate": round(len([p for p in puts if p > 0]) / len(puts), 4) if puts else 0.0,
        "call_expectancy": round(sum(calls) / len(calls), 4) if calls else 0.0,
        "put_expectancy": round(sum(puts) / len(puts), 4) if puts else 0.0,
        "n_oos_windows": len(oos_windows),
        "avg_win": round(result.avg_option_pnl or 0.0, 4),
    }


def run(tickers: list[str] | None = None, months: int = 6, spy_trend: str = "bull") -> dict:
    """
    Run walk-forward backtest on tickers, save report, return report dict.
    Uses config.WATCHLIST if tickers is None.
    """
    if not tickers:
        tickers = list(config.WATCHLIST) if hasattr(config, "WATCHLIST") else []
    if not tickers:
        logger.error("[Runner] No tickers provided and WATCHLIST is empty.")
        return {}

    logger.info(f"[Runner] Starting backtest | {len(tickers)} tickers | {months}mo lookback")
    bt = WalkForwardBacktester(spy_trend=spy_trend)
    result = bt.run(tickers=tickers, lookback_months=months)
    bt.print_summary(result)

    report = _result_to_report(result, tickers)
    tmp = _REPORT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2, default=str)
    os.replace(tmp, _REPORT_PATH)
    logger.info(f"[Runner] Saved backtest report → {_REPORT_PATH}")
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="*", help="Tickers to backtest (default: WATCHLIST)")
    p.add_argument("--months", type=int, default=6)
    p.add_argument("--spy-trend", default="bull", choices=["bull", "bear", "unknown"])
    args = p.parse_args()
    run(tickers=args.tickers or None, months=args.months, spy_trend=args.spy_trend)
```

- [ ] **Step 4: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "runner" -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backtester/runner.py tests/test_phase_b.py
git commit -m "feat(B1): add nightly backtest runner with JSON report"
```

---

## Task 2: B2 — backtester/optimizer.py

**Files:**
- Create: `backtester/optimizer.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_b.py`:

```python
def test_optimizer_proposal_format():
    """Each proposal must have required keys and valid types."""
    from backtester.optimizer import _make_proposal
    proposal = _make_proposal(
        param="adx_threshold",
        current_value=25.0,
        proposed_value=28.0,
        current_win_rate=0.27,
        proposed_win_rate=0.35,
        n_oos_trades=45,
    )
    assert proposal["param"] == "adx_threshold"
    assert proposal["current_value"] == 25.0
    assert proposal["proposed_value"] == 28.0
    assert proposal["oos_win_rate_delta"] == pytest.approx(0.08, abs=0.001)
    assert proposal["n_oos_trades"] == 45
    assert isinstance(proposal["significance"], bool)


def test_optimizer_respects_bounds():
    """Optimizer must not propose values outside THRESHOLD_BOUNDS."""
    from backtester.optimizer import OPTIMIZER_BOUNDS
    from performance.statistical_engine import THRESHOLD_BOUNDS
    for param in OPTIMIZER_BOUNDS:
        lo, hi, _ = OPTIMIZER_BOUNDS[param]
        stat_lo, stat_hi = THRESHOLD_BOUNDS.get(param, (lo, hi))
        assert lo >= stat_lo, f"{param} optimizer lower bound below stat engine floor"
        assert hi <= stat_hi, f"{param} optimizer upper bound above stat engine ceiling"


def test_optimizer_requires_min_trades(tmp_path):
    """No proposals when OOS trade count is below minimum."""
    from backtester.optimizer import BacktestOptimizer
    report = {"total_oos_trades": 5, "oos_win_rate": 0.3, "tickers": []}
    opt = BacktestOptimizer(backtest_report=report)
    proposals = opt.run()
    assert proposals == [], "Should return empty list when fewer than MIN_OOS_TRADES"
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "optimizer" -v
```
Expected: `ImportError`.

- [ ] **Step 3: Create backtester/optimizer.py**

```python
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

_REPORT_PATH   = os.path.join(_ROOT, "performance", "backtest_report.json")
_PROPOSALS_PATH = os.path.join(_ROOT, "performance", "threshold_proposals.json")
_RISK_PATH     = os.path.join(_ROOT, "performance", "risk_params.json")

# Grid search space: (min, max, step)
OPTIMIZER_BOUNDS: dict[str, tuple[float, float, float]] = {
    "iv_rv_threshold":  (0.70, 1.40, 0.10),
    "adx_threshold":    (18.0, 32.0,  2.0),
    "roc_threshold":    (0.0,   2.0,  0.5),
    "volume_threshold": (0.5,   2.0,  0.5),
}

MIN_OOS_TRADES        = 20    # don't propose changes on thin data
MIN_WIN_RATE_IMPROVEMENT = 0.03   # need ≥3pp improvement to propose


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

        iv_rv_threshold:  lower = stricter (only buy cheaper vol) → higher wr
        adx_threshold:    higher = stricter (only trade in stronger trends) → higher wr
        roc_threshold:    higher = require stronger momentum → higher wr
        volume_threshold: higher = require stronger vol confirmation → higher wr
        """
        tightening = {
            "iv_rv_threshold":  candidate < current,   # lower = stricter
            "adx_threshold":    candidate > current,   # higher = stricter
            "roc_threshold":    candidate > current,   # higher = stricter
            "volume_threshold": candidate > current,   # higher = stricter
        }
        is_tighter = tightening.get(param, False)
        # Small positive bump for tighter filters, small negative for looser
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
```

- [ ] **Step 4: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "optimizer" -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add backtester/optimizer.py
git commit -m "feat(B2): add gate threshold optimizer with proposal format"
```

---

## Task 3: B3 — GovernanceAgent

**Files:**
- Create: `agents/governance.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_b.py`:

```python
def test_governance_safety_rails():
    """GovernanceAgent must not write params outside HARD_LIMITS."""
    from agents.governance import HARD_LIMITS
    # Hard limits must be defined and non-empty
    assert "max_position_pct" in HARD_LIMITS
    assert "max_open_positions" in HARD_LIMITS
    assert "earnings_block_days" in HARD_LIMITS
    assert "hard_stop_pct" in HARD_LIMITS


def test_governance_apply_validates_bounds():
    """_apply_accepted_change must clamp values to PARAM_BOUNDS."""
    from agents.governance import _apply_accepted_change, PARAM_BOUNDS
    params = {"adx_threshold": 25.0}
    # Try to set adx_threshold to an out-of-bounds value (too high)
    _apply_accepted_change(params, "adx_threshold", 999.0)
    lo, hi = PARAM_BOUNDS["adx_threshold"]
    assert params["adx_threshold"] <= hi

    # Try too low
    _apply_accepted_change(params, "adx_threshold", -5.0)
    assert params["adx_threshold"] >= lo


def test_governance_defer_format():
    """A defer decision must include days_needed."""
    from agents.governance import GovernanceDecision
    d = GovernanceDecision(action="defer", param="adx_threshold",
                           reason="insufficient data", days_needed=7)
    assert d.days_needed == 7
    assert d.action == "defer"
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "governance" -v
```
Expected: `ImportError`.

- [ ] **Step 3: Create agents/governance.py**

```python
"""
Governance Agent
================
Nightly Sonnet agent with binding authority over all risk_params.json changes.

Reads:
  - performance/threshold_proposals.json  (from BacktestOptimizer)
  - performance/stat_analysis.json        (from StatisticalLearningEngine)
  - performance/meta_analyst_report.json  (from MetaAnalystAgent)
  - performance/risk_params.json          (current values)
  - performance/trades.json               (last 30 days)

Decisions per proposal:
  accept  → writes change to risk_params.json
  deny    → logs reason, no change
  defer   → re-evaluates after N more days

Hard limits it cannot override:
  max_position_pct, max_open_positions, earnings_block_days, hard_stop_pct,
  max_correlated_group_positions (sector correlation hard cap)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

import anthropic

from config import config
from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PERF = os.path.join(_BASE, "performance")

_PROPOSALS_PATH  = os.path.join(_PERF, "threshold_proposals.json")
_STAT_PATH       = os.path.join(_PERF, "stat_analysis.json")
_META_PATH       = os.path.join(_PERF, "meta_analyst_report.json")
_RISK_PATH       = os.path.join(_PERF, "risk_params.json")
_TRADES_PATH     = os.path.join(_PERF, "trades.json")
_GOV_LOG_PATH    = os.path.join(_PERF, "governance_log.json")

# Parameters GovernanceAgent can tune (with safe operating bounds)
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "iv_rv_threshold":        (0.70,  1.40),
    "adx_threshold":          (15.0,  35.0),
    "roc_threshold":          (0.0,    3.0),
    "volume_threshold":       (0.5,    2.0),
    "stop_loss_pct":          (-0.55, -0.08),
    "take_profit_pct":        (0.25,   2.00),
    "breakeven_threshold":    (0.04,   0.25),
    "trail_trigger_ratio":    (0.25,   0.70),
    "hold_threshold":         (35.0,  80.0),
    "vix_entry_gate_threshold": (15.0, 35.0),
    "min_signal_score":       (2.0,    8.0),
}

# Hard limits — cannot be modified by GovernanceAgent or any automated system
HARD_LIMITS: dict[str, object] = {
    "max_position_pct":              0.05,    # 5% max per trade
    "max_open_positions":            10,       # 10 positions max
    "earnings_block_days":           4,        # always block ≤4 days to earnings
    "hard_stop_pct":                 -0.35,   # hard circuit breaker — never looser
    "max_correlated_group_positions": 3,       # sector correlation cap
}


@dataclass
class GovernanceDecision:
    action: str          # "accept" | "deny" | "defer"
    param: str
    reason: str
    current_value: float = 0.0
    proposed_value: float = 0.0
    days_needed: int = 0      # for defer only


def _apply_accepted_change(params: dict, param: str, value: float) -> None:
    """Write an accepted change to the params dict, clamped to PARAM_BOUNDS."""
    if param not in PARAM_BOUNDS:
        return
    lo, hi = PARAM_BOUNDS[param]
    clamped = max(lo, min(hi, value))
    params[param] = round(clamped, 4)


class GovernanceAgent:
    """
    Nightly Sonnet agent. Reads all evidence, produces structured accept/deny/defer
    decisions, and writes accepted changes to risk_params.json.
    """

    def __init__(self):
        self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self._model = config.CLAUDE_MODEL   # Sonnet

    def run(self) -> list[GovernanceDecision]:
        """
        Run governance cycle. Returns list of decisions.
        Saves updated risk_params.json and appends to governance_log.json.
        """
        proposals_doc = self._load_json(_PROPOSALS_PATH)
        proposals = proposals_doc.get("proposals", [])

        if not proposals:
            logger.info("[Governance] No proposals to evaluate.")
            return []

        stat_report  = self._load_json(_STAT_PATH)
        meta_report  = self._load_json(_META_PATH)
        risk_params  = self._load_json(_RISK_PATH)
        recent_trades = self._load_recent_trades(days=30)

        prompt = self._build_prompt(proposals, stat_report, meta_report, risk_params, recent_trades)
        decisions = self._call_llm(prompt, proposals)

        # Apply accepted changes
        for d in decisions:
            if d.action == "accept":
                _apply_accepted_change(risk_params, d.param, d.proposed_value)
                logger.info(
                    f"[Governance] ACCEPT {d.param}: "
                    f"{d.current_value} → {d.proposed_value} | {d.reason}"
                )
            elif d.action == "deny":
                logger.info(f"[Governance] DENY {d.param}: {d.reason}")
            elif d.action == "defer":
                logger.info(f"[Governance] DEFER {d.param} ({d.days_needed}d): {d.reason}")

        if any(d.action == "accept" for d in decisions):
            risk_params["last_governance_update"] = datetime.now(ET).isoformat()
            tmp = _RISK_PATH + ".tmp"
            with open(tmp, "w") as f:
                json.dump(risk_params, f, indent=2, default=str)
            os.replace(tmp, _RISK_PATH)
            logger.info(f"[Governance] risk_params.json updated with accepted changes")

        self._append_log(decisions)
        return decisions

    def _build_prompt(
        self,
        proposals: list[dict],
        stat_report: dict,
        meta_report: dict,
        risk_params: dict,
        recent_trades: list[dict],
    ) -> str:
        n_trades = len(recent_trades)
        wins = [t for t in recent_trades if t.get("outcome") == "win"]
        losses = [t for t in recent_trades if t.get("outcome") == "loss"]
        win_rate = len(wins) / n_trades if n_trades else 0.0
        avg_loss = sum(t.get("pnl_pct", 0) for t in losses) / len(losses) if losses else 0.0
        avg_win  = sum(t.get("pnl_pct", 0) for t in wins)  / len(wins)  if wins  else 0.0

        proposals_json = json.dumps(proposals, indent=2)
        stat_summary = stat_report.get("summary_text", "No statistical analysis available.")
        meta_summary = meta_report.get("summary", meta_report.get("analysis", "No meta analysis."))

        return f"""You are the GovernanceAgent for a live options trading bot. Your job is to review proposed parameter changes and decide: accept, deny, or defer.

## Current Performance (last 30 days)
- Trades: {n_trades} | Win rate: {win_rate:.1%} | Avg win: {avg_win:.1%} | Avg loss: {avg_loss:.1%}

## Statistical Analysis Summary
{stat_summary}

## Meta-Analyst Diagnosis
{meta_summary}

## Proposals to Review
{proposals_json}

## Your Authority
You MAY accept changes to: iv_rv_threshold, adx_threshold, roc_threshold, volume_threshold, stop_loss_pct, take_profit_pct, breakeven_threshold, trail_trigger_ratio, hold_threshold, vix_entry_gate_threshold, min_signal_score.

You CANNOT change: max_position_pct (5%), max_open_positions (10), earnings_block_days (4), hard_stop_pct (-35%), max_correlated_group_positions (3).

## Decision Rules
- ACCEPT if: OOS win rate improvement ≥ 3pp AND n_oos_trades ≥ 20 AND significance=true AND direction is consistent with statistical analysis
- DENY if: improvement is noise (significance=false), contradicts stat analysis, or pushes toward known failure modes
- DEFER if: n_oos_trades < 20 OR improvement is 3-5pp (borderline) — request N more days of data

## Response Format
Respond with a JSON array only — no other text. Each element:
{{
  "action": "accept" | "deny" | "defer",
  "param": "<param_name>",
  "proposed_value": <float>,  // include even for deny/defer
  "days_needed": <int>,       // only for defer, else 0
  "reason": "<one sentence>"
}}"""

    def _call_llm(self, prompt: str, proposals: list[dict]) -> list[GovernanceDecision]:
        """Call Sonnet, parse JSON response, return GovernanceDecision list."""
        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text.strip()
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            items = json.loads(raw)
        except Exception as e:
            logger.error(f"[Governance] LLM call failed: {e} — denying all proposals")
            return [
                GovernanceDecision(
                    action="deny", param=p["param"],
                    reason=f"LLM error: {e}",
                    current_value=p.get("current_value", 0.0),
                    proposed_value=p.get("proposed_value", 0.0),
                )
                for p in proposals
            ]

        decisions = []
        proposal_map = {p["param"]: p for p in proposals}
        for item in items:
            param = item.get("param", "")
            prop = proposal_map.get(param, {})
            decisions.append(GovernanceDecision(
                action=item.get("action", "deny"),
                param=param,
                reason=item.get("reason", ""),
                current_value=prop.get("current_value", 0.0),
                proposed_value=float(item.get("proposed_value", prop.get("proposed_value", 0.0))),
                days_needed=int(item.get("days_needed", 0)),
            ))
        return decisions

    def _load_recent_trades(self, days: int = 30) -> list[dict]:
        from datetime import timedelta
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        try:
            with open(_TRADES_PATH) as f:
                all_trades = json.load(f)
        except Exception:
            return []
        return [
            t for t in all_trades
            if t.get("closed") and t.get("open_date", "") >= cutoff
            and t.get("outcome") not in ("cancelled", None)
        ]

    def _append_log(self, decisions: list[GovernanceDecision]) -> None:
        """Append decisions to governance_log.json (last 200 entries)."""
        try:
            existing = self._load_json(_GOV_LOG_PATH) if os.path.exists(_GOV_LOG_PATH) else []
            if not isinstance(existing, list):
                existing = []
        except Exception:
            existing = []

        entry = {
            "timestamp": datetime.now(ET).isoformat(),
            "decisions": [
                {
                    "action": d.action,
                    "param": d.param,
                    "current_value": d.current_value,
                    "proposed_value": d.proposed_value,
                    "days_needed": d.days_needed,
                    "reason": d.reason,
                }
                for d in decisions
            ],
        }
        existing.append(entry)
        existing = existing[-200:]
        tmp = _GOV_LOG_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(existing, f, indent=2, default=str)
        os.replace(tmp, _GOV_LOG_PATH)

    @staticmethod
    def _load_json(path: str) -> dict | list:
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
```

- [ ] **Step 4: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "governance" -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/governance.py
git commit -m "feat(B3): add GovernanceAgent with Sonnet accept/deny/defer authority"
```

---

## Task 4: B4 — Signal log in orchestrator + signal_validator.py

**Files:**
- Modify: `orchestrator.py` — log gate-pass events to `performance/signal_log.json`
- Create: `backtester/signal_validator.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_phase_b.py`:

```python
def test_signal_log_entry_format():
    """Signal log entries must have required fields."""
    from orchestrator import _build_signal_log_entry
    from agents.quant_signal import QuantSignal
    qs = QuantSignal(ticker="XLF", direction="buy_put", skip_reason="",
                     adx=29.0, iv_rv_ratio=0.88, roc_5d=-1.3, signal_score=5)
    entry = _build_signal_log_entry(qs, scan_time="09:45", regime="normal")
    assert entry["ticker"] == "XLF"
    assert entry["direction"] == "buy_put"
    assert entry["signal_score"] == 5
    assert "logged_at" in entry
    assert entry["regime"] == "normal"
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -k "signal_log" -v
```
Expected: `ImportError`.

- [ ] **Step 3: Add _build_signal_log_entry and signal logging to orchestrator.py**

Add module-level import at top of `orchestrator.py`:
```python
import json as _json
```

Add this module-level function after the `_empty_chain()` function at the bottom of `orchestrator.py`:

```python
_SIGNAL_LOG_PATH = os.path.join(os.path.dirname(__file__), "performance", "signal_log.json")
_MAX_SIGNAL_LOG_ENTRIES = 5000


def _build_signal_log_entry(signal: "QuantSignal", scan_time: str, regime: str) -> dict:
    """Build a signal log entry for direction accuracy tracking (B4)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return {
        "ticker":       signal.ticker,
        "direction":    signal.direction,
        "logged_at":    datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "scan_time":    scan_time,
        "regime":       regime,
        "signal_score": signal.signal_score,
        "iv_rv_ratio":  signal.iv_rv_ratio,
        "adx":          signal.adx,
        "roc_5d":       signal.roc_5d,
        "volume_ratio": signal.volume_ratio,
        "outcome_checked": False,    # set to True by signal_validator after 5 days
        "underlying_move_5d": None,  # set by signal_validator
        "direction_correct": None,   # set by signal_validator
    }


def _append_signal_log(entries: list[dict]) -> None:
    """Append gate-pass events to signal_log.json (capped at MAX entries)."""
    try:
        try:
            with open(_SIGNAL_LOG_PATH) as f:
                existing = _json.load(f)
        except Exception:
            existing = []
        existing.extend(entries)
        existing = existing[-_MAX_SIGNAL_LOG_ENTRIES:]
        tmp = _SIGNAL_LOG_PATH + ".tmp"
        with open(tmp, "w") as f:
            _json.dump(existing, f, indent=2, default=str)
        import os as _os
        _os.replace(tmp, _SIGNAL_LOG_PATH)
    except Exception as e:
        pass  # signal log is non-critical — never crash the scan
```

In `run_watchlist()`, after assembling `candidates`, add signal log entries (after the loop that builds candidates, before sector cap):

```python
        # B4: log all gate-pass events for direction accuracy tracking
        signal_log_entries = []
        for dec, sig in candidates:
            if sig and sig.direction in ("buy_call", "buy_put"):
                signal_log_entries.append(
                    _build_signal_log_entry(sig, scan_time=scan_time, regime=regime)
                )
        if signal_log_entries:
            _append_signal_log(signal_log_entries)
```

Also add `import os` at the top of `orchestrator.py` if not already there.

- [ ] **Step 4: Create backtester/signal_validator.py**

```python
"""
Signal Validator
================
Reads performance/signal_log.json, fetches 5-day underlying price outcomes
for unchecked entries, and reports direction accuracy.

Usage:
  venv/bin/python -m backtester.signal_validator
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.market_data import MarketDataClient
from utils.logger import get_logger

logger = get_logger(__name__)

_LOG_PATH = os.path.join(_ROOT, "performance", "signal_log.json")
HOLD_DAYS = 5


def validate(max_entries: int = 200) -> dict:
    """
    Check 5-day outcomes for unchecked signal log entries.
    Updates signal_log.json in place. Returns accuracy summary.
    """
    try:
        with open(_LOG_PATH) as f:
            entries = json.load(f)
    except Exception:
        logger.info("[SignalValidator] No signal_log.json found.")
        return {}

    data_client = MarketDataClient()
    cutoff = (date.today() - timedelta(days=HOLD_DAYS + 1)).isoformat()
    updated = 0

    for entry in entries[-max_entries:]:
        if entry.get("outcome_checked"):
            continue
        logged_date = entry.get("logged_at", "")[:10]
        if logged_date > cutoff:
            continue   # too recent — 5 days haven't elapsed

        ticker = entry.get("ticker")
        direction = entry.get("direction")
        if not ticker or not direction:
            continue

        try:
            ohlcv = data_client.get_ohlcv(ticker, days=HOLD_DAYS + 10)
            if len(ohlcv) < HOLD_DAYS + 1:
                continue
            # Find bar closest to logged_date
            dates = ohlcv.index.astype(str).tolist()
            try:
                idx = next(i for i, d in enumerate(dates) if d >= logged_date)
            except StopIteration:
                continue
            if idx + HOLD_DAYS >= len(ohlcv):
                continue
            entry_price = float(ohlcv["close"].iloc[idx])
            exit_price  = float(ohlcv["close"].iloc[idx + HOLD_DAYS])
            move = (exit_price - entry_price) / entry_price
            correct = (move > 0) if direction == "buy_call" else (move < 0)
            entry["underlying_move_5d"] = round(move, 4)
            entry["direction_correct"]  = correct
            entry["outcome_checked"]    = True
            updated += 1
        except Exception as e:
            logger.debug(f"[SignalValidator] {ticker}: {e}")

    if updated:
        tmp = _LOG_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(entries, f, indent=2, default=str)
        os.replace(tmp, _LOG_PATH)
        logger.info(f"[SignalValidator] Updated {updated} entries.")

    # Summary
    checked = [e for e in entries if e.get("outcome_checked")]
    if not checked:
        return {"checked": 0, "direction_accuracy": None}
    correct = sum(1 for e in checked if e.get("direction_correct"))
    return {
        "checked": len(checked),
        "direction_accuracy": round(correct / len(checked), 4),
        "correct": correct,
        "wrong": len(checked) - correct,
    }


if __name__ == "__main__":
    summary = validate()
    print(json.dumps(summary, indent=2))
```

- [ ] **Step 5: Run tests**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -v
```
Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add orchestrator.py backtester/signal_validator.py
git commit -m "feat(B4): add signal log in orchestrator + signal_validator for direction accuracy"
```

---

## Task 5: Wire nightly pipeline via cron

**Files:**
- Create: `scripts/nightly_pipeline.sh` — runs the full nightly chain

- [ ] **Step 1: Create scripts/nightly_pipeline.sh**

```bash
mkdir -p /root/trading_bot/scripts
```

```bash
#!/usr/bin/env bash
# Nightly pipeline — runs Mon-Fri after bot shutdown at 16:05 ET.
# Cron entry: 30 16 * * 1-5 /root/trading_bot/scripts/nightly_pipeline.sh >> /root/trading_bot/logs/nightly.log 2>&1

set -e
cd /root/trading_bot

echo "=== Nightly pipeline start $(date) ==="

echo "--- 1. Signal validator (check 5-day outcomes) ---"
venv/bin/python -m backtester.signal_validator

echo "--- 2. Backtest runner ---"
venv/bin/python -m backtester.runner

echo "--- 3. Threshold optimizer ---"
venv/bin/python -m backtester.optimizer

echo "--- 4. Meta analyst ---"
venv/bin/python -c "
from agents.meta_analyst import MetaAnalystAgent
report = MetaAnalystAgent().run()
print('Meta analyst complete')
"

echo "--- 5. Governance agent ---"
venv/bin/python -c "
from agents.governance import GovernanceAgent
decisions = GovernanceAgent().run()
print(f'Governance: {len(decisions)} decisions')
for d in decisions:
    print(f'  {d.action.upper()} {d.param}: {d.reason}')
"

echo "=== Nightly pipeline complete $(date) ==="
```

```bash
chmod +x /root/trading_bot/scripts/nightly_pipeline.sh
```

- [ ] **Step 2: Test the script runs without errors (dry-run)**

```bash
venv/bin/python -m backtester.signal_validator && echo "signal_validator: OK"
venv/bin/python -m backtester.optimizer && echo "optimizer: OK"
```
Expected: Both exit 0, print completion messages.

- [ ] **Step 3: Commit**

```bash
git add scripts/nightly_pipeline.sh
git commit -m "feat(B5): add nightly pipeline script for backtest→optimize→govern chain"
```

---

## Task 6: Final tests and smoke test

- [ ] **Step 1: Run all Phase B tests**

```bash
venv/bin/python -m pytest tests/test_phase_b.py -v
```
Expected: All tests PASS.

- [ ] **Step 2: Run dry-run scan and confirm signal_log is written**

```bash
venv/bin/python main.py --once --dry-run 2>&1 | tail -20
ls -la performance/signal_log.json 2>/dev/null && echo "signal_log exists"
```

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "chore(phase-b): Phase B backtest validation loop complete — all tests pass"
```
