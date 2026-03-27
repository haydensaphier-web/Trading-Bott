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
        proposals = proposals_doc.get("proposals", []) if isinstance(proposals_doc, dict) else []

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
        stat_summary = stat_report.get("summary_text", "No statistical analysis available.") if isinstance(stat_report, dict) else "No statistical analysis available."
        meta_summary = meta_report.get("summary", meta_report.get("analysis", "No meta analysis.")) if isinstance(meta_report, dict) else "No meta analysis."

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
        if not isinstance(all_trades, list):
            return []
        return [
            t for t in all_trades
            if isinstance(t, dict) and t.get("closed") and t.get("open_date", "") >= cutoff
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
