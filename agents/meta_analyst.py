"""
Nightly LLM Meta-Analyst
========================
Runs after EOD learning — reads the statistical analysis report, trade history,
and risk params, then returns:
  1. Plain-language explanation of what's working and what isn't
  2. Upcoming catalyst screen (earnings, FDA, FOMC this week)
  3. Hypothesis for next improvement (e.g. "try tightening ADX gate to 28")
  4. Regime note for tomorrow

This is the only place LLM touches the quant pipeline — it reads, interprets,
and suggests, but never directly overrides gates. All threshold changes go
through StatisticalLearningEngine with significance gates.

Uses Haiku (low cost, runs nightly).
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PERFORMANCE_DIR = os.path.join(_BASE, "performance")
_STAT_ANALYSIS_PATH = os.path.join(_PERFORMANCE_DIR, "stat_analysis.json")
_RISK_PARAMS_PATH = os.path.join(_PERFORMANCE_DIR, "risk_params.json")
_TRADES_PATH = os.path.join(_PERFORMANCE_DIR, "trades.json")
_META_REPORT_PATH = os.path.join(_PERFORMANCE_DIR, "meta_analyst_report.json")


class MetaAnalystAgent:
    """
    Nightly LLM meta-analyst. Reads statistical report and recent trade history,
    returns structured analysis for human review and future strategy development.

    Does NOT modify any trading parameters — read-only advisory role.
    """

    def __init__(self):
        from config import config
        self._model = config.CLAUDE_FAST_MODEL   # Haiku — nightly, low cost
        self._api_key = config.ANTHROPIC_API_KEY

    def run(self) -> dict:
        """
        Run nightly analysis. Returns structured report dict.
        Saves to performance/meta_analyst_report.json.
        """
        stat_report = self._load_json(_STAT_ANALYSIS_PATH)
        risk_params  = self._load_json(_RISK_PARAMS_PATH)
        trades       = self._load_json(_TRADES_PATH, default=[])

        closed = [t for t in trades if t.get("closed") and t.get("pnl_pct") is not None
                  and t.get("outcome") != "cancelled"]

        if len(closed) < 5:
            logger.info("[MetaAnalyst] Not enough closed trades for analysis (need ≥5)")
            return {}

        # Recent performance (last 20 trades)
        recent = closed[-20:]
        recent_wins = [t for t in recent if t["outcome"] == "win"]
        recent_win_rate = len(recent_wins) / len(recent) if recent else 0

        # Build context for LLM
        prompt = self._build_prompt(
            stat_report=stat_report,
            risk_params=risk_params,
            recent_trades=recent,
            recent_win_rate=recent_win_rate,
            total_closed=len(closed),
        )

        if not self._api_key:
            logger.warning("[MetaAnalyst] No Anthropic API key — skipping LLM analysis")
            return {}

        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self._api_key)
            message = client.messages.create(
                model=self._model,
                max_tokens=800,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            report = self._parse_response(raw, recent_win_rate, len(closed))
        except Exception as e:
            logger.error(f"[MetaAnalyst] LLM call failed: {e}")
            return {}

        # Save report
        report["generated_at"] = date.today().isoformat()
        self._save_json(_META_REPORT_PATH, report)
        logger.info(
            f"[MetaAnalyst] Report generated | "
            f"win_rate={recent_win_rate:.0%} | "
            f"grade={report.get('grade', '?')} | "
            f"hypothesis: {report.get('hypothesis', '')[:80]}"
        )
        return report

    # ── Private ───────────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        stat_report: dict,
        risk_params: dict,
        recent_trades: list,
        recent_win_rate: float,
        total_closed: int,
    ) -> str:
        today = date.today()
        week_ahead = today + timedelta(days=7)

        # Summarize significant parameters from stat report
        sig_params = stat_report.get("significant_parameters", [])
        noise_params = stat_report.get("noise_parameters", [])
        correlations = stat_report.get("correlations", [])

        corr_lines = []
        for c in correlations[:8]:
            corr_lines.append(
                f"  {c.get('param','?')}: r={c.get('r',0):.3f} p={c.get('p_value',1):.3f} "
                f"({'SIGNIFICANT' if c.get('significant') else 'noise'})"
            )

        threshold_recs = stat_report.get("threshold_recommendations", [])
        rec_lines = []
        for r in threshold_recs[:4]:
            rec_lines.append(
                f"  {r.get('param','?')}: current={r.get('current_value','?')} → "
                f"recommended={r.get('recommended_value','?')} "
                f"(+{r.get('improvement_pp',0):.1f}pp win rate)"
            )

        # Recent trade summary
        recent_tickers = ", ".join(set(t.get("ticker","") for t in recent_trades[-10:]))
        recent_by_action = {"buy_call": {"wins": 0, "losses": 0}, "buy_put": {"wins": 0, "losses": 0}}
        for t in recent_trades:
            a = t.get("action", "buy_call")
            o = t.get("outcome", "loss")
            if a in recent_by_action:
                recent_by_action[a][o + "s"] = recent_by_action[a].get(o + "s", 0) + 1

        # Current gate thresholds
        current_thresholds = {
            "iv_rv_threshold":  risk_params.get("iv_rv_threshold", 1.20),
            "adx_threshold":    risk_params.get("adx_threshold", 25.0),
            "roc_threshold":    risk_params.get("roc_threshold", 0.0),
            "volume_threshold": risk_params.get("volume_threshold", 0.8),
        }

        prompt = f"""You are a quantitative trading analyst reviewing a short-term options bot's nightly performance.
The bot trades single-leg long calls/puts using 3 quant gates: IV/RV ratio, ADX trend, and ROC momentum.

Today: {today.isoformat()}
Total closed trades: {total_closed}
Recent win rate (last 20): {recent_win_rate:.0%}
Recent tickers: {recent_tickers}
Call performance (recent): {recent_by_action['buy_call']['wins']}W / {recent_by_action['buy_call'].get('losses',0)}L
Put performance (recent): {recent_by_action['buy_put']['wins']}W / {recent_by_action['buy_put'].get('losses',0)}L

Current gate thresholds:
{json.dumps(current_thresholds, indent=2)}

Statistical correlations (Spearman r vs P&L):
{chr(10).join(corr_lines) if corr_lines else "  Not enough data yet"}

Significant parameters: {sig_params if sig_params else "none confirmed yet"}
Noise parameters (p>0.10): {noise_params if noise_params else "none flagged yet"}

Threshold recommendations from stat engine:
{chr(10).join(rec_lines) if rec_lines else "  No recommendations yet (need ≥30 trades)"}

Provide a JSON response with exactly these fields:
{{
  "grade": "A/B/C/D/F",
  "verdict": "2-3 sentence plain-English summary of what's working",
  "top_issues": ["issue 1", "issue 2"],
  "hypothesis": "one specific testable improvement to try tomorrow",
  "regime_note": "one sentence about market conditions to watch",
  "catalyst_warning": "any earnings/FDA/FOMC events this week that could hurt open positions (or 'none identified')"
}}

Be direct and specific. If win rate < 40%, say so clearly. Focus on actionable insights."""

        return prompt

    def _parse_response(self, raw: str, recent_win_rate: float, total_trades: int) -> dict:
        """Parse LLM JSON response, with fallback for malformed output."""
        # Try to extract JSON from response
        try:
            # Find JSON block
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(raw[start:end])
        except (json.JSONDecodeError, ValueError):
            pass

        # Fallback: return structured summary from raw text
        return {
            "grade": "C" if recent_win_rate < 0.40 else "B",
            "verdict": raw[:200] if raw else "Analysis unavailable",
            "top_issues": [],
            "hypothesis": "",
            "regime_note": "",
            "catalyst_warning": "none identified",
            "parse_error": True,
        }

    @staticmethod
    def _load_json(path: str, default=None) -> dict | list:
        if default is None:
            default = {}
        if not os.path.exists(path):
            return default
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return default

    @staticmethod
    def _save_json(path: str, data: dict) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, default=str)
        os.replace(tmp, path)
