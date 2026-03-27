"""
Research Graph
==============
LangGraph-based deep validation pipeline for high-conviction trade candidates.

Runs AFTER the orchestrator identifies buy_call/buy_put candidates but BEFORE
execution. Adds a devil's advocate counter-thesis check and entry timing
assessment, with a final Sonnet synthesis.

Every LLM call is a named graph node — full visibility in LangSmith:
  https://smith.langchain.com  (set LANGSMITH_API_KEY in .env to enable)

Graph flow:
  START
    → extract_context   (deterministic — formats signals for LLM nodes)
    → devils_advocate   (Haiku — argues the counter-thesis, checks for hard blocks)
    → entry_quality     (Haiku — is this a good entry or are we chasing?)
    → [router]
        hard_block=True or entry==skip  →  force_block (verdict=block) → END
        otherwise                       →  final_synthesis (Sonnet)
    → final_synthesis   (Sonnet — weighs thesis vs counter, delivers verdict)
    → END

Output: verdict ("confirm" | "weaken" | "block"), adjusted conviction score,
        and a research_summary logged to the alerts feed.

Cost: ~2–3 LLM calls per candidate (~$0.012–0.018/ticker at current rates).
"""

import json
from utils.json_repair import repair_json
import os
from typing import Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

# ── LangSmith tracing — set LANGSMITH_API_KEY in .env to enable ──────────────
# When enabled every node, LLM call, input and output appears in the LangSmith
# dashboard. No code changes needed — the env var activates it automatically.
_tracing_on = bool(os.getenv("LANGSMITH_API_KEY"))
if _tracing_on:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT", "trading-bot"))
    logger.info("[ResearchGraph] LangSmith tracing ENABLED")
else:
    logger.debug("[ResearchGraph] LangSmith tracing disabled (no LANGSMITH_API_KEY)")

# ── Models ────────────────────────────────────────────────────────────────────
_haiku = ChatAnthropic(
    model=config.CLAUDE_FAST_MODEL,
    api_key=config.ANTHROPIC_API_KEY,
    max_tokens=400,
)
_sonnet = ChatAnthropic(
    model=config.CLAUDE_MODEL,
    api_key=config.ANTHROPIC_API_KEY,
    max_tokens=350,
)


# ── State ─────────────────────────────────────────────────────────────────────
class ResearchState(TypedDict):
    # Inputs from orchestrator
    ticker: str
    action: str               # "buy_call" | "buy_put"
    bull_bear_score: float
    current_price: float
    signals: dict             # raw signals dict from TradeDecision
    regime: str

    # extract_context outputs
    thesis_direction: str     # "bullish" | "bearish"
    context_summary: str      # formatted signal block for LLM nodes

    # devils_advocate outputs
    counter_thesis: str
    risk_factors: list        # list[str]
    hard_block: bool
    conviction_modifier: float  # -0.10 to 0.00

    # entry_quality outputs
    entry_quality: str        # "optimal" | "acceptable" | "extended" | "skip"
    entry_note: str

    # final_synthesis outputs
    verdict: str              # "confirm" | "weaken" | "block"
    final_conviction: float
    research_summary: str


# ── Node 1: extract_context (deterministic) ───────────────────────────────────
def extract_context(state: ResearchState) -> dict:
    """Format orchestrator signals into a clean text block for downstream LLM nodes."""
    sigs = state.get("signals", {})
    direction = "bullish" if state["action"] == "buy_call" else "bearish"

    # Detect signal format: QuantSignal (new) vs multi-agent (legacy)
    is_quant = "iv_rv_ratio" in sigs or "adx" in sigs

    if is_quant:
        adx = sigs.get("adx")
        iv_rv = sigs.get("iv_rv_ratio")
        roc5 = sigs.get("roc_5d")
        vol_ratio = sigs.get("volume_ratio")
        iv = sigs.get("iv")
        rv = sigs.get("rv")
        ema200_pct = sigs.get("price_vs_ema200_pct")
        spy_trend = sigs.get("spy_trend", "unknown")
        lines = [
            f"Ticker: {state['ticker']} | Price: ${state['current_price']:.2f} | Regime: {state['regime']} | SPY trend: {spy_trend}",
            f"Trade: {state['action']} | Conviction score: {state['bull_bear_score']:.4f}",
            f"Trend: ADX={adx:.1f} DI+={sigs.get('di_plus', '?')} DI-={sigs.get('di_minus', '?')}"
            + (f" | EMA200 offset={ema200_pct:+.1f}%" if isinstance(ema200_pct, (int, float)) else ""),
            f"Momentum: ROC5={roc5:+.2f}%" if isinstance(roc5, (int, float)) else "Momentum: ROC5=?",
            f"Volume: {vol_ratio:.2f}x avg" if isinstance(vol_ratio, (int, float)) else "Volume: ?",
            f"Vol edge: IV/RV={iv_rv:.3f}" if isinstance(iv_rv, (int, float)) else "Vol edge: IV/RV=unavailable",
            f"IV={iv:.3f} RV={rv:.3f}" if isinstance(iv, (int, float)) and isinstance(rv, (int, float)) else "",
        ]
    else:
        rsi = sigs.get("tech_rsi")
        iv  = sigs.get("options_iv_rank")
        lines = [
            f"Ticker: {state['ticker']} | Price: ${state['current_price']:.2f} | Regime: {state['regime']}",
            f"Trade: {state['action']} | Conviction score: {state['bull_bear_score']:.4f}",
            f"Technical: {sigs.get('tech_direction','?')} ({sigs.get('tech_confidence', 0):.0%})"
            + (f" | RSI={rsi:.1f}" if isinstance(rsi, (int, float)) else ""),
            f"Options: {sigs.get('options_strategy','?')}"
            + (f" | IV rank={iv:.0f}" if isinstance(iv, (int, float)) else "")
            + (f" | P/C ratio={sigs.get('options_pc_ratio','?')}"),
            f"Sentiment: score={sigs.get('sentiment_score', 0):.2f} | {sigs.get('sentiment_summary', '')}",
            f"LLM: {sigs.get('llm_bias','?')} ({sigs.get('llm_confidence', 0):.0%}) | "
            f"pattern={sigs.get('llm_pattern','none')} | {sigs.get('llm_analysis', '')}",
            f"Order flow: {sigs.get('flow_direction','?')} ({sigs.get('flow_confidence', 0):.0%})",
        ]

    return {
        "thesis_direction": direction,
        "context_summary": "\n".join(l for l in lines if l),
    }


# ── Node 2: devils_advocate (Haiku) ───────────────────────────────────────────
_DEVILS_ADVOCATE_SYSTEM = """\
You are a risk-skeptical trading analyst. Your job is to challenge trade proposals by \
finding specific reasons they could fail. Be precise — do not be generically cautious, \
but do surface real risks the thesis may be ignoring.

Respond with valid JSON only:
{
  "counter_thesis": "<2 sentences: strongest argument AGAINST this trade>",
  "risk_factors": ["<specific risk 1>", "<specific risk 2>"],
  "hard_block": false,
  "conviction_modifier": <float from -0.10 to 0.00>
}

hard_block=true ONLY for: confirmed earnings within 2 days, FDA binary event imminent, \
IV rank >85 on a call trade, or price action that directly contradicts the thesis \
(e.g. price just broke DOWN through EMA200 on a proposed call).
conviction_modifier: 0.00 = counter-thesis is weak, -0.10 = strong concern found."""


def devils_advocate(state: ResearchState) -> dict:
    prompt = (
        f"Proposed trade: {state['action']} on {state['ticker']} — {state['thesis_direction']} thesis.\n\n"
        f"{state['context_summary']}\n\n"
        f"Challenge this trade. What is the strongest argument against entering this "
        f"{state['thesis_direction']} position right now?"
    )
    try:
        resp = _haiku.invoke([
            SystemMessage(content=_DEVILS_ADVOCATE_SYSTEM),
            HumanMessage(content=prompt),
        ])
        data = _parse_json(resp.content)
        return {
            "counter_thesis":       data.get("counter_thesis", ""),
            "risk_factors":         data.get("risk_factors", []),
            "hard_block":           bool(data.get("hard_block", False)),
            "conviction_modifier":  float(max(-0.10, min(0.0, data.get("conviction_modifier", 0.0)))),
        }
    except Exception as exc:
        logger.warning(f"[ResearchGraph] {state['ticker']} devils_advocate failed: {exc}")
        return {
            "counter_thesis": "", "risk_factors": [],
            "hard_block": False, "conviction_modifier": 0.0,
        }


# ── Node 3: entry_quality (Haiku) ─────────────────────────────────────────────
_ENTRY_QUALITY_SYSTEM = """\
You are an expert options entry timing analyst. Assess whether this is a good entry \
point for the proposed directional options trade based on price action and momentum.

Respond with valid JSON only:
{
  "entry_quality": "optimal" | "acceptable" | "extended" | "skip",
  "entry_note": "<1 sentence explanation>"
}

optimal:    fresh breakout/breakdown from consolidation, price at or near a key level
acceptable: trend is clear but price has moved some — still tradeable
extended:   price has run far from key levels, high risk of mean reversion
skip:       conflicting signals, ranging, or no clear directional momentum"""


def entry_quality(state: ResearchState) -> dict:
    if state.get("hard_block"):
        return {"entry_quality": "skip", "entry_note": "Hard block — skipping entry assessment"}

    prompt = (
        f"Proposed {state['action']} on {state['ticker']} at ${state['current_price']:.2f}.\n\n"
        f"{state['context_summary']}\n\n"
        f"Is this a good entry point for a {state['thesis_direction']} options position? "
        f"Has price already run too far, or is this a clean setup at a key level?"
    )
    try:
        resp = _haiku.invoke([
            SystemMessage(content=_ENTRY_QUALITY_SYSTEM),
            HumanMessage(content=prompt),
        ])
        data = _parse_json(resp.content)
        return {
            "entry_quality": data.get("entry_quality", "acceptable"),
            "entry_note":    data.get("entry_note", ""),
        }
    except Exception as exc:
        logger.warning(f"[ResearchGraph] {state['ticker']} entry_quality failed: {exc}")
        return {"entry_quality": "acceptable", "entry_note": "Assessment failed — defaulting acceptable"}


# ── Conditional router ─────────────────────────────────────────────────────────
def _route_after_entry(state: ResearchState) -> Literal["final_synthesis", "force_block"]:
    if state.get("hard_block") or state.get("entry_quality") == "skip":
        return "force_block"
    return "final_synthesis"


def _force_block(state: ResearchState) -> dict:
    """Terminal node for hard_block / skip-entry paths — ensures verdict=block is set."""
    reason = (
        f"Hard block: {', '.join(state.get('risk_factors') or ['hard block condition met'])}"
        if state.get("hard_block")
        else f"Entry quality skip: {state.get('entry_note', 'no clear directional momentum')}"
    )
    logger.info(f"[ResearchGraph] {state['ticker']} FORCE BLOCKED | {reason}")
    return {
        "verdict": "block",
        "final_conviction": state["bull_bear_score"],
        "research_summary": reason,
    }


# ── Node 4: final_synthesis (Sonnet) ──────────────────────────────────────────
_SYNTHESIS_SYSTEM = """\
You are a senior options portfolio manager making the final go/no-go call on a trade \
that has already passed a multi-agent screening process. You have the original bullish/bearish \
thesis AND a devil's advocate counter-argument. Weigh both and deliver a final verdict.

Respond with valid JSON only:
{
  "verdict": "confirm" | "weaken" | "block",
  "conviction_adjustment": <float from -0.08 to +0.05>,
  "summary": "<2 sentences: final reasoning>"
}

confirm:  proceed — signals are solid, counter-thesis was unconvincing
weaken:   proceed but reduce conviction (score down) — valid concern but not a blocker
block:    do not trade — risks outweigh the setup
conviction_adjustment: positive if counter-thesis was weak (+0.01 to +0.05), \
negative if it raised valid concerns (-0.01 to -0.08)."""


def final_synthesis(state: ResearchState) -> dict:
    prompt = (
        f"Original thesis: {state['action']} on {state['ticker']}\n"
        f"Bull/bear score: {state['bull_bear_score']:.4f}\n\n"
        f"=== SUPPORTING SIGNALS ===\n{state['context_summary']}\n\n"
        f"=== DEVIL'S ADVOCATE ===\n"
        f"Counter-thesis: {state.get('counter_thesis') or 'none'}\n"
        f"Risk factors: {', '.join(state.get('risk_factors') or []) or 'none'}\n"
        f"Entry quality: {state.get('entry_quality','?')} — {state.get('entry_note','')}\n\n"
        f"Weigh both sides and deliver your final verdict."
    )
    try:
        resp = _sonnet.invoke([
            SystemMessage(content=_SYNTHESIS_SYSTEM),
            HumanMessage(content=prompt),
        ])
        data = _parse_json(resp.content)

        adj      = float(max(-0.08, min(0.05, data.get("conviction_adjustment", 0.0))))
        modifier = state.get("conviction_modifier", 0.0)
        final    = round(max(0.0, min(1.0, state["bull_bear_score"] + modifier + adj)), 4)
        verdict  = data.get("verdict", "confirm")
        summary  = data.get("summary", "")

        logger.info(
            f"[ResearchGraph] {state['ticker']} | verdict={verdict} | "
            f"score {state['bull_bear_score']:.4f} → {final:.4f} | {summary}"
        )
        return {"verdict": verdict, "final_conviction": final, "research_summary": summary}

    except Exception as exc:
        logger.warning(f"[ResearchGraph] {state['ticker']} final_synthesis failed: {exc}")
        return {
            "verdict": "confirm",
            "final_conviction": state["bull_bear_score"],
            "research_summary": f"Synthesis failed ({exc}) — proceeding with original score",
        }


# ── Build & compile graph ─────────────────────────────────────────────────────
def _build() -> StateGraph:
    g = StateGraph(ResearchState)
    g.add_node("extract_context",  extract_context)
    g.add_node("devils_advocate",  devils_advocate)
    g.add_node("entry_quality",    entry_quality)
    g.add_node("force_block",      _force_block)
    g.add_node("final_synthesis",  final_synthesis)

    g.add_edge(START,               "extract_context")
    g.add_edge("extract_context",   "devils_advocate")
    g.add_edge("devils_advocate",   "entry_quality")
    g.add_conditional_edges("entry_quality", _route_after_entry)
    g.add_edge("force_block",       END)
    g.add_edge("final_synthesis",   END)
    return g.compile()


_graph = _build()


# ── Public API ────────────────────────────────────────────────────────────────
def research_candidate(
    ticker: str,
    action: str,
    bull_bear_score: float,
    current_price: float,
    signals: dict,
    regime: str = "normal",
) -> tuple[str, float, str]:
    """
    Run the research graph on a high-conviction trade candidate.

    Returns:
        verdict          "confirm" | "weaken" | "block"
        final_conviction adjusted bull_bear_score
        research_summary human-readable notes for the alerts feed
    """
    state: ResearchState = {
        "ticker":            ticker,
        "action":            action,
        "bull_bear_score":   bull_bear_score,
        "current_price":     current_price,
        "signals":           signals,
        "regime":            regime,
        # filled by nodes:
        "thesis_direction":  "",
        "context_summary":   "",
        "counter_thesis":    "",
        "risk_factors":      [],
        "hard_block":        False,
        "conviction_modifier": 0.0,
        "entry_quality":     "",
        "entry_note":        "",
        "verdict":           "confirm",
        "final_conviction":  bull_bear_score,
        "research_summary":  "",
    }
    try:
        result = _graph.invoke(state)
        return (
            result.get("verdict", "confirm"),
            result.get("final_conviction", bull_bear_score),
            result.get("research_summary", ""),
        )
    except Exception as exc:
        logger.error(f"[ResearchGraph] Graph failed for {ticker}: {exc}")
        return "confirm", bull_bear_score, f"Research graph error: {exc}"


# ── Helper ────────────────────────────────────────────────────────────────────
def _parse_json(raw: str) -> dict:
    return repair_json(raw)
