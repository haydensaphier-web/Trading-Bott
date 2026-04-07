"""
EOD LLM Analyst
===============
Uses Claude Sonnet with a quantitative options trading mindset to analyze
daily/recent trade performance and recommend parameter adjustments.

Called after the deterministic EOD learning pass. Takes the deterministic
results as a baseline and either endorses, tightens, or overrides them
based on deeper pattern analysis.

Analytic lens (from quant-options-trader skill):
  - VRP conditions at entry vs outcomes
  - Regime × outcome patterns
  - DTE selection efficiency
  - Conviction score calibration
  - Agent weight accuracy
  - Win/loss asymmetry vs Kelly-optimal sizing
  - Drawdown trajectory vs expected distribution

Outputs a bounded dict of parameter overrides that are merged into
risk_params.json after safety-rail validation.
"""

import json
import os
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

import anthropic

from config import config
from utils.logger import get_logger

logger = get_logger(__name__)
ET = ZoneInfo("America/New_York")

# Path to the quant-options-trader skill (loaded as analyst context)
_SKILL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".claude", "skills", "quant-options-trader.md",
)

# Safety rails — LLM cannot push params outside these bounds
PARAM_BOUNDS = {
    "stop_loss_pct":        (-0.08, -0.35),   # (max/loosest, min/tightest)
    "take_profit_pct":      (0.25,   2.00),
    "breakeven_threshold":  (0.04,   0.25),
    "trail_trigger_ratio":  (0.25,   0.70),
    "hold_threshold":       (35,     80),
    # Conviction gates — narrow band, only small nudges allowed
    "call_conviction_gate": (0.55,   0.65),
    "put_conviction_gate":  (0.35,   0.45),
}

# Minimum trades required before LLM analyst activates
MIN_TRADES_FOR_LLM = 10

_SYSTEM_PROMPT = """\
You are a quantitative options trading analyst with deep expertise in single-leg
options strategies, volatility risk premium (VRP), regime detection, and
disciplined risk management.

You are reviewing the end-of-day performance of a live options trading bot to
produce precise, data-driven parameter recommendations. Your job is NOT to be
conservative for its own sake — it is to identify the optimal parameter values
based on what the trade data actually shows.

Core analytical framework:
- For BUYERS of single-leg calls/puts, low VRP (IV < RV) is favorable — options are cheap
- Win rate alone is insufficient; what matters is win_rate × avg_win vs loss_rate × avg_loss (expectancy)
- Conviction scores should be calibrated: if high-conviction trades underperform low-conviction, thresholds need tightening
- DTE decay is non-linear — positions held too long bleed theta; positions exited too early leave gains
- Regime matters: losses in elevated/crisis regimes should weight less in SL optimization than normal-regime losses
- The Kelly criterion dictates that optimal position size scales with edge magnitude, not just win rate

IMPORTANT: You must respond with ONLY a valid JSON object. No markdown, no explanation outside the JSON.
The JSON must follow this exact schema:
{
  "parameter_overrides": {
    "<param_name>": <float_value>   // only include params you want to change from the deterministic baseline
  },
  "agent_weight_nudges": {
    "<agent_name>": <delta_float>   // small adjustments: +0.02 or -0.02 max per agent per day
  },
  "conviction_gate_adjustment": {
    "call_gate": <float_or_null>,   // new threshold for buy_call (null = keep current)
    "put_gate": <float_or_null>     // new threshold for buy_put (null = keep current)
  },
  "analyst_verdict": "<one_sentence_summary_of_performance_and_key_insight>",
  "top_issues": ["<issue1>", "<issue2>", "<issue3>"],
  "recommended_focus": "<what_to_watch_tomorrow>"
}

Only include parameter_overrides for values you are confident should change based on the data.
If the data is insufficient or ambiguous, return empty dicts and explain in analyst_verdict.
"""


def _load_skill_context() -> str:
    """Load the quant-options-trader skill file as analyst context."""
    try:
        with open(_SKILL_PATH) as f:
            content = f.read()
        # Strip frontmatter
        if content.startswith("---"):
            end = content.find("---", 3)
            if end > 0:
                content = content[end + 3:].strip()
        # Truncate to avoid token bloat — keep first 3000 chars (core framework)
        return content[:3000]
    except Exception:
        return ""


def _build_performance_summary(
    all_closed: list[dict],
    today_closed: list[dict],
    deterministic_params: dict,
    current_weights: dict,
) -> str:
    """Build a structured performance summary for the LLM to analyze."""

    def _avg(vals):
        return sum(vals) / len(vals) if vals else 0.0

    wins   = [t for t in all_closed if t["outcome"] == "win"]
    losses = [t for t in all_closed if t["outcome"] == "loss"]
    today_wins   = [t for t in today_closed if t["outcome"] == "win"]
    today_losses = [t for t in today_closed if t["outcome"] == "loss"]

    # Recent 20 trades for trend analysis
    recent = all_closed[-20:] if len(all_closed) >= 20 else all_closed
    recent_wins   = [t for t in recent if t["outcome"] == "win"]
    recent_losses = [t for t in recent if t["outcome"] == "loss"]

    # Win rate by conviction band
    high_conv  = [t for t in all_closed if abs(t.get("bull_bear_score", 0.5) - 0.5) >= 0.15]
    low_conv   = [t for t in all_closed if abs(t.get("bull_bear_score", 0.5) - 0.5) < 0.10]
    hc_wr = len([t for t in high_conv if t["outcome"] == "win"]) / len(high_conv) if high_conv else None
    lc_wr = len([t for t in low_conv  if t["outcome"] == "win"]) / len(low_conv)  if low_conv  else None

    # Close reason breakdown
    close_reasons = {}
    for t in all_closed:
        r = t.get("close_reason", "unknown")
        close_reasons[r] = close_reasons.get(r, 0) + 1

    # DTE at entry distribution
    dte_wins  = [t.get("signals", {}).get("options_dte") or t.get("dte") for t in wins  if t.get("signals", {}).get("options_dte") or t.get("dte")]
    dte_losses= [t.get("signals", {}).get("options_dte") or t.get("dte") for t in losses if t.get("signals", {}).get("options_dte") or t.get("dte")]

    # IV/VRP at entry
    ivr_wins  = [t.get("signals", {}).get("options_iv_rank") for t in wins   if t.get("signals", {}).get("options_iv_rank") is not None]
    ivr_losses= [t.get("signals", {}).get("options_iv_rank") for t in losses if t.get("signals", {}).get("options_iv_rank") is not None]
    vrp_wins  = [t.get("signals", {}).get("options_vrp_ratio") for t in wins   if t.get("signals", {}).get("options_vrp_ratio")]
    vrp_losses= [t.get("signals", {}).get("options_vrp_ratio") for t in losses if t.get("signals", {}).get("options_vrp_ratio")]

    # Action breakdown
    call_trades = [t for t in all_closed if t.get("action") == "buy_call"]
    put_trades  = [t for t in all_closed if t.get("action") == "buy_put"]
    call_wr = len([t for t in call_trades if t["outcome"] == "win"]) / len(call_trades) if call_trades else None
    put_wr  = len([t for t in put_trades  if t["outcome"] == "win"]) / len(put_trades)  if put_trades  else None

    # Loss streak
    streak = 0
    for t in reversed(all_closed):
        if t["outcome"] == "loss":
            streak += 1
        else:
            break

    # Expectancy
    avg_win  = _avg([t["pnl_pct"] for t in wins])
    avg_loss = _avg([t["pnl_pct"] for t in losses])
    win_rate = len(wins) / len(all_closed) if all_closed else 0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss if all_closed else 0

    summary = f"""=== TRADING BOT EOD PERFORMANCE ANALYSIS ===
Date: {date.today().isoformat()}
Total closed trades: {len(all_closed)} | Wins: {len(wins)} | Losses: {len(losses)}
Overall win rate: {win_rate:.1%} | Expectancy per trade: {expectancy:+.2%}
Avg win: {avg_win:+.1%} | Avg loss: {avg_loss:+.1%} | Win/loss ratio: {abs(avg_win/avg_loss):.2f}x

TODAY: {len(today_closed)} closed | {len(today_wins)} wins / {len(today_losses)} losses
Today win rate: {len(today_wins)/len(today_closed):.1%}" if today_closed else "N/A

RECENT 20 TRADES: {len(recent_wins)} wins / {len(recent_losses)} losses ({len(recent_wins)/len(recent):.1%} WR)
Current loss streak: {streak} consecutive losses

CONVICTION CALIBRATION:
  High conviction (|score-0.5| >= 0.15): {len(high_conv)} trades | WR={hc_wr:.1%}" if hc_wr is not None else "N/A
  Low conviction (|score-0.5| < 0.10):   {len(low_conv)} trades  | WR={lc_wr:.1%}" if lc_wr is not None else "N/A

DIRECTION BREAKDOWN:
  buy_call: {len(call_trades)} trades | WR={call_wr:.1%}" if call_wr is not None else "N/A
  buy_put:  {len(put_trades)} trades  | WR={put_wr:.1%}" if put_wr is not None else "N/A

CLOSE REASON BREAKDOWN: {json.dumps(close_reasons)}

DTE AT ENTRY (when available):
  Wins avg DTE:   {_avg(dte_wins):.1f}" if dte_wins  else "N/A
  Losses avg DTE: {_avg(dte_losses):.1f}" if dte_losses else "N/A

IV RANK AT ENTRY (when available):
  Wins avg IVR:   {_avg(ivr_wins):.1f}" if ivr_wins  else "N/A
  Losses avg IVR: {_avg(ivr_losses):.1f}" if ivr_losses else "N/A

VRP RATIO AT ENTRY (when available):
  Wins avg VRP:   {_avg(vrp_wins):.2f}" if vrp_wins  else "N/A
  Losses avg VRP: {_avg(vrp_losses):.2f}" if vrp_losses else "N/A

CURRENT RISK PARAMS (deterministic baseline):
  stop_loss_pct:        {deterministic_params.get('stop_loss_pct', 'N/A')}
  take_profit_pct:      {deterministic_params.get('take_profit_pct', 'N/A')}
  breakeven_threshold:  {deterministic_params.get('breakeven_threshold', 'N/A')}
  trail_trigger_ratio:  {deterministic_params.get('trail_trigger_ratio', 'N/A')}
  hold_threshold:       {deterministic_params.get('hold_threshold', 'N/A')}

CURRENT AGENT WEIGHTS:
{json.dumps(current_weights, indent=2)}

DETERMINISTIC LEARNING NOTES (from rule-based optimizer):
{chr(10).join(f"  - {n}" for n in deterministic_params.get('learning_notes', [])) or "  (none)"}
"""
    return summary


class EODAnalystAgent:
    """
    LLM-powered EOD analyst. Analyzes trade performance through a quant
    options trading lens and recommends bounded parameter adjustments.
    """

    def __init__(self):
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self._skill_context = _load_skill_context()

    def analyze(
        self,
        all_closed: list[dict],
        today_closed: list[dict],
        deterministic_params: dict,
        current_weights: dict,
    ) -> dict:
        """
        Run LLM analysis on trade performance. Returns a dict with:
          - parameter_overrides: merged into risk_params (after safety rails)
          - agent_weight_nudges: small weight deltas
          - conviction_gate_adjustment: optional new gate thresholds
          - analyst_verdict, top_issues, recommended_focus: narrative
        Returns empty overrides dict on failure (never blocks the EOD flow).
        """
        if len(all_closed) < MIN_TRADES_FOR_LLM:
            logger.info(
                f"[EODAnalyst] Only {len(all_closed)} trades — need {MIN_TRADES_FOR_LLM} "
                f"before LLM analysis activates. Skipping."
            )
            return {"parameter_overrides": {}, "agent_weight_nudges": {},
                    "conviction_gate_adjustment": {"call_gate": None, "put_gate": None},
                    "analyst_verdict": f"Insufficient data ({len(all_closed)} trades).",
                    "top_issues": [], "recommended_focus": "Accumulate more trade history."}

        perf_summary = _build_performance_summary(
            all_closed, today_closed, deterministic_params, current_weights
        )

        user_content = f"""
QUANTITATIVE TRADING FRAMEWORK (your analytical lens):
{self._skill_context}

---

{perf_summary}

---

Analyze the performance data above through the quantitative options trading framework.
Identify what the data reveals about parameter calibration, entry quality, and systematic
weaknesses. Produce precise JSON recommendations for parameter adjustments.

Remember:
- Only recommend changes supported by the data (n >= 5 for any subgroup analysis)
- Agent weight nudges must be small (±0.01 to ±0.03 max) and sum to ~0 across all agents
- Conviction gate changes should be rare and evidence-based
- Your overrides will be safety-rail validated after this call
"""

        try:
            response = self._claude.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=800,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_content}],
            )
            raw = response.content[0].text.strip()

            # Strip any accidental markdown fences
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            result = json.loads(raw)

            # Validate structure
            result.setdefault("parameter_overrides", {})
            result.setdefault("agent_weight_nudges", {})
            result.setdefault("conviction_gate_adjustment", {"call_gate": None, "put_gate": None})
            result.setdefault("analyst_verdict", "")
            result.setdefault("top_issues", [])
            result.setdefault("recommended_focus", "")

            # Apply safety rails to parameter overrides
            safe_overrides = {}
            for param, value in result["parameter_overrides"].items():
                if param not in PARAM_BOUNDS:
                    logger.warning(f"[EODAnalyst] Ignoring unknown param override: {param}")
                    continue
                lo, hi = PARAM_BOUNDS[param]
                # For stop_loss_pct: lo=-0.08 (loosest), hi=-0.55 (tightest)
                # Enforce direction: SL is negative, TP/BE are positive
                clamped = max(min(float(value), lo), hi) if lo > hi else max(min(float(value), hi), lo)
                if abs(clamped - float(value)) > 0.001:
                    logger.warning(
                        f"[EODAnalyst] Clamped {param}: {value} → {clamped} (safety rail)"
                    )
                safe_overrides[param] = clamped
            result["parameter_overrides"] = safe_overrides

            # Safety rails on weight nudges
            safe_nudges = {}
            MAX_NUDGE = 0.03
            known_agents = {"technical", "options", "sentiment", "llm_analysis"}
            for agent, delta in result["agent_weight_nudges"].items():
                if agent not in known_agents:
                    continue
                safe_nudges[agent] = max(min(float(delta), MAX_NUDGE), -MAX_NUDGE)
            result["agent_weight_nudges"] = safe_nudges

            # Safety rails on conviction gates
            cg = result.get("conviction_gate_adjustment", {})
            call_gate = cg.get("call_gate")
            put_gate  = cg.get("put_gate")
            if call_gate is not None:
                lo, hi = PARAM_BOUNDS["call_conviction_gate"]
                call_gate = max(min(float(call_gate), hi), lo)
            if put_gate is not None:
                lo, hi = PARAM_BOUNDS["put_conviction_gate"]
                put_gate = max(min(float(put_gate), hi), lo)
            result["conviction_gate_adjustment"] = {"call_gate": call_gate, "put_gate": put_gate}

            logger.info(f"[EODAnalyst] Verdict: {result.get('analyst_verdict', '')}")
            for issue in result.get("top_issues", []):
                logger.info(f"[EODAnalyst] Issue: {issue}")
            logger.info(f"[EODAnalyst] Tomorrow focus: {result.get('recommended_focus', '')}")
            if safe_overrides:
                logger.info(f"[EODAnalyst] Param overrides: {safe_overrides}")
            if safe_nudges:
                logger.info(f"[EODAnalyst] Weight nudges: {safe_nudges}")

            return result

        except json.JSONDecodeError as e:
            logger.error(f"[EODAnalyst] JSON parse failed: {e} — raw: {raw[:200]}")
        except Exception as e:
            logger.error(f"[EODAnalyst] Analysis failed: {e}")

        return {
            "parameter_overrides": {},
            "agent_weight_nudges": {},
            "conviction_gate_adjustment": {"call_gate": None, "put_gate": None},
            "analyst_verdict": "Analysis failed — deterministic params unchanged.",
            "top_issues": [],
            "recommended_focus": "",
        }
