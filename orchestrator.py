import asyncio
import json
import time
from datetime import date
from typing import Optional
import anthropic
from agents.technical import TechnicalAgent, TechnicalSignal
from agents.options_signals import OptionsSignalsAgent, OptionsSignal
from agents.orderflow import OrderFlowAgent, OrderFlowSignal
from agents.sentiment import SentimentAgent, SentimentSignal
from agents.llm_analysis import LLMAnalysisAgent, LLMSignal
from agents.scoring import ScoringAgent
from broker.order_manager import TradeDecision
from data.market_data import MarketDataClient
from data.options_chain import OptionsChainClient
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_cache: dict = {}  # ticker -> (timestamp, TradeDecision)

ORCHESTRATOR_SYSTEM = """\
You are an expert options trading orchestrator. Your job is to synthesize signals from 4 specialized \
sub-agents and make a final single-leg options trade decision.

Rules:
- ONLY trade single-leg options: buy_call or buy_put. No spreads, no straddles, no condors.
- Trade options with 5-30 days to expiry (DTE) — find the best-priced contract in that window
- Maximum 5% of portfolio per trade
- Prefer the best-priced contract (highest delta per dollar) across the 5-30 DTE range
- IV rank is RELATIVE to the stock's own historical volatility (IV/HV ratio), not absolute
- For CALLS: skip if IV rank > 75 — buying calls in high IV = overpaying, IV crush kills you
- For PUTS: skip only if IV rank > 90 — high IV often coincides with fear/selloffs, puts benefit from the move
- Use the IV/HV ratio to gauge if options are cheap (<1.0), fair (1.0-1.3), or expensive (>1.3)
- Require at least 2 of 4 sub-agents to be directionally aligned, with at least 1 having strong conviction (>65% confidence or clear signal)
- Volume confirmation strengthens conviction — a breakout without volume should lower confidence, but don't skip solely on low volume if other signals are strong
- EMA200 is the primary trend filter: do NOT buy calls below EMA200 or puts above EMA200
- Pattern PENDING (price below neckline) is weak — do not trade on pending patterns alone
- Always provide clear reasoning for your decision

Respond with valid JSON only — no markdown, no explanation outside JSON:
{
  "action": "buy_call" | "buy_put" | "skip",
  "ticker": "<ticker>",
  "strike": <float or null>,
  "expiry": "<YYYY-MM-DD or null>",
  "contracts": <int, default 1>,
  "option_symbol": "<OCC symbol or null>",
  "reasoning": "<clear explanation of decision>"
}
"""

ORCHESTRATOR_USER_TEMPLATE = """\
Ticker: {ticker}
Current Price: ${current_price:.2f}
Analysis Date: {today}
Market Regime: {market_regime}

=== SUB-AGENT SIGNALS ===

[1] Technical Analysis:
  Direction: {tech_direction} | Confidence: {tech_confidence:.0%}
  RSI={rsi:.1f} | MACD hist={macd:.4f} | EMA20={ema20:.2f} | EMA50={ema50:.2f}
  Price vs EMA50: {price_vs_ema50} | Price vs VWAP: {price_vs_vwap} (VWAP=${vwap:.2f})
  Relative Volume: {rv:.2f}x avg | ATR: {atr_pct:.2f}% of price
  Chart Pattern: {bottom_pattern}{bottom_detail}
  Divergence: RSI={rsi_divergence} | MACD={macd_divergence} | Head/Shoulders={hs_pattern}
  Volatility Regime: {vol_regime}
  Weekly  S/R: support=${weekly_support} | resistance=${weekly_resistance}
  Monthly S/R: support=${monthly_support} | resistance=${monthly_resistance}
  Confluences ({confluence_count}): {confluences}

[2] Options Signals:
  Strategy: {options_strategy}
  IV Rank: {iv_rank:.1f} (relative to stock's own historical vol)
  Current IV: {current_iv} | Historical Vol: {historical_vol} | IV/HV Ratio: {iv_hv_ratio}
  Put/Call Ratio: {pc_ratio}
  Max Pain: ${max_pain}
  Suggested Strike: ${suggested_strike}
  Expiry: {expiry}
  Greeks: Δ={delta} Γ={gamma} Θ={theta} ν={vega}
  Reasoning: {options_reasoning}

[3] Sentiment:
  Score: {sentiment_score:.2f} (-1=very bearish, 0=neutral, 1=very bullish)
  Summary: {sentiment_summary}
  Headlines analyzed: {headline_count}

[4] LLM Price Action Analysis:
  Bias: {llm_bias} | Confidence: {llm_confidence:.0%}
  Pattern: {llm_pattern}
  Analysis: {llm_analysis}
  Key Levels: {key_levels}
  Options Suitability: {options_suitable} — {options_note}

[5] Order Flow Analysis:
  Direction: {flow_direction} | Confidence: {flow_confidence:.0%}
  GEX: {flow_gex_total} ({flow_gex_regime}) | Flip level: ${flow_gex_flip}
  Net Delta OI (DEX): {flow_net_delta_oi} ({flow_dex_dir}) — delta-weighted OI skew
  Premium Flow: calls ${flow_call_k}k vs puts ${flow_put_k}k | Imbalance: {flow_imbalance}
  Bar Aggression: {flow_bar_aggression:.2f} (>0.7=buying, <0.3=selling, 0.5=neutral)
  Regime threshold met: {flow_regime_ok}
  Note: {flow_reasoning}
  Context: Negative GEX = moves amplified (good for option buyers). Flow imbalance = today's real money direction.

=== DECISION ===
Based on the above signals, make a final single-leg trade decision (buy_call | buy_put | skip).
Trade when 2+ agents align directionally with conviction. Volume strengthens the signal but don't skip solely on low volume.
No trades on pending patterns alone. Bias toward TRADING when signals align — skipping everything is not profitable.
Order flow confirms or contradicts — use it as a tiebreaker when agents 2-3 are split.
In elevated/crisis regimes, require flow to confirm direction before taking borderline trades.
"""


def _compute_quant_prescore(tech_signal, options_signal, flow_signal=None) -> float:
    """
    Fast quantitative pre-score using only deterministic agent signals.
    No LLM calls. Used to decide whether to escalate to LLM agents.

    Returns 0.0–1.0 where:
      < 0.43 = clear bearish signal → worth analyzing with LLM
      > 0.57 = clear bullish signal → worth analyzing with LLM
      0.43–0.57 = neutral zone → skip, LLM won't change outcome
    """
    # Technical component (weighted 55%)
    tech_s = 0.5
    if tech_signal.direction == "bull":
        tech_s = 0.5 + tech_signal.confidence * 0.5
    elif tech_signal.direction == "bear":
        tech_s = 0.5 - tech_signal.confidence * 0.5

    # RSI extremes
    rsi = tech_signal.indicators.get("rsi", 50)
    if rsi < 25:
        tech_s = min(tech_s + 0.06, 1.0)
    elif rsi > 75:
        tech_s = max(tech_s - 0.06, 0.0)

    # EMA200 structural bias
    ema200 = tech_signal.indicators.get("ema200")
    close  = tech_signal.indicators.get("close")
    ema200_bias = 0.0
    if ema200 and close:
        if close > ema200:
            ema200_bias = 0.12
        elif close < ema200:
            ema200_bias = -0.12
        # else: price at EMA200 → no bias

    # Options component (weighted 45%)
    opts_s = 0.5
    if options_signal.strategy == "buy_call":
        opts_s = 0.70
    elif options_signal.strategy == "buy_put":
        opts_s = 0.30

    score = 0.55 * tech_s + 0.45 * opts_s + ema200_bias

    # Order flow nudge: small boost/cut when flow confirms or contradicts
    if flow_signal and flow_signal.direction != "neutral" and flow_signal.regime_threshold_met:
        flow_push = flow_signal.confidence * 0.08  # max ±0.08
        if flow_signal.direction == "bull":
            score += flow_push
        else:
            score -= flow_push

    return round(max(0.0, min(1.0, score)), 3)


class Orchestrator:
    def __init__(self, weights: dict | None = None):
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self._market_data = MarketDataClient()
        self._options_chain = OptionsChainClient()
        self._technical = TechnicalAgent()
        self._options_signals = OptionsSignalsAgent()
        self._orderflow = OrderFlowAgent()
        self._sentiment = SentimentAgent()
        self._llm_analysis = LLMAnalysisAgent()
        self._scoring = ScoringAgent(weights=weights)

    async def analyze_ticker(self, ticker: str, regime: str = "normal") -> TradeDecision:
        """
        Analyze ticker with a tiered LLM cost-gate:

        Tier 1 (free): tech + options — deterministic quant agents
        Tier 2 (cheap): sentiment risk filter — only keyword scan, no LLM unless red flag
        Tier 3 (Haiku): LLM price action — only if quant score clears pre-filter
        Tier 4 (Sonnet): orchestrator decision — only for strong quant candidates

        This reduces LLM cost by ~70% vs. running the full pipeline on every ticker.
        """
        # Check cache — skip re-analysis if ticker was analyzed within 5 minutes
        if ticker in _cache:
            cached_time, cached_decision = _cache[ticker]
            if time.time() - cached_time < 60:
                logger.info(f"[Orchestrator] {ticker}: returning cached result (age={time.time() - cached_time:.0f}s)")
                return cached_decision

        logger.info(f"[Orchestrator] Analyzing {ticker}...")

        # ── Tier 1: Deterministic quant agents (no LLM) ───────────────────────
        ohlcv = await asyncio.to_thread(self._market_data.get_ohlcv, ticker)
        current_price = float(ohlcv["close"].iloc[-1])
        chain = await asyncio.to_thread(self._options_chain.get_chain, ticker)

        tech_signal, options_signal, flow_signal = await asyncio.gather(
            asyncio.to_thread(self._technical.run, ticker, ohlcv),
            asyncio.to_thread(self._options_signals.run, ticker, chain, current_price, ohlcv),
            asyncio.to_thread(self._orderflow.run, ticker, chain, current_price, ohlcv, regime),
        )

        # Early exit: extremely high IV blocks LLM calls
        iv_extremely_high = (
            options_signal.iv_rank is not None
            and options_signal.iv_rank > config.MAX_IV_RANK
            and options_signal.strategy != "buy_put"
        )
        if iv_extremely_high:
            iv_detail = ""
            if options_signal.current_iv and options_signal.historical_vol:
                iv_detail = (
                    f" (IV={options_signal.current_iv:.0%} vs HV={options_signal.historical_vol:.0%}, "
                    f"IV/HV={options_signal.iv_hv_ratio:.2f})"
                )
            logger.info(
                f"[Orchestrator] {ticker}: IV rank {options_signal.iv_rank} > "
                f"{config.MAX_IV_RANK}{iv_detail} — skipping LLM agents"
            )
            return TradeDecision(
                action="skip",
                ticker=ticker,
                reasoning=(
                    f"IV rank {options_signal.iv_rank:.0f} exceeds {config.MAX_IV_RANK:.0f} "
                    f"threshold{iv_detail} — premium too expensive to buy calls"
                ),
            )

        # Early exit: EMA200 hard gate — apply before spending any LLM tokens
        ema200 = tech_signal.indicators.get("ema200")
        if ema200:
            both_neutral = (
                tech_signal.direction == "neutral"
                and options_signal.strategy in ("skip", None)
            )
            if both_neutral:
                logger.info(
                    f"[Orchestrator] {ticker}: both tech+options neutral — skipping LLM agents"
                )
                return TradeDecision(
                    action="skip",
                    ticker=ticker,
                    reasoning="Tech and options both neutral — no directional edge for LLM to act on",
                )

        # Quantitative pre-filter: compute preliminary score from quant signals only
        # Only escalate to LLM if quant signals suggest a possible trade
        quant_score = _compute_quant_prescore(tech_signal, options_signal, flow_signal)
        if 0.43 <= quant_score <= 0.57:
            logger.info(
                f"[Orchestrator] {ticker}: quant_score={quant_score:.3f} in neutral zone "
                f"[0.43, 0.57] — skipping LLM agents (no edge)"
            )
            return TradeDecision(
                action="skip",
                ticker=ticker,
                reasoning=(
                    f"Quant pre-filter: score={quant_score:.3f} in neutral zone. "
                    f"Tech={tech_signal.direction}({tech_signal.confidence:.0%}), "
                    f"options={options_signal.strategy}"
                ),
            )

        # ── Tier 2: Sentiment risk filter (keyword-first, cheap) ──────────────
        sentiment_signal = await asyncio.to_thread(self._sentiment.run, ticker)

        # Hard block: binary event risk (earnings, FDA, M&A)
        if sentiment_signal.blocks_trade:
            logger.info(
                f"[Orchestrator] {ticker}: BLOCKED by sentiment risk filter — "
                f"{sentiment_signal.summary}"
            )
            return TradeDecision(
                action="skip",
                ticker=ticker,
                reasoning=f"Event risk block: {sentiment_signal.summary}",
            )

        # ── Tier 3: LLM price action analysis (Haiku) ────────────────────────
        llm_signal = await asyncio.to_thread(self._llm_analysis.run, ticker, ohlcv)

        # ── Tier 4: Scoring (deterministic) + Sonnet orchestrator ─────────────
        decision, score_result = await asyncio.gather(
            asyncio.to_thread(
                self._call_orchestrator,
                ticker, current_price,
                tech_signal, options_signal, sentiment_signal, llm_signal, flow_signal,
            ),
            asyncio.to_thread(
                self._scoring.score,
                ticker, current_price,
                tech_signal, options_signal, sentiment_signal, llm_signal, flow_signal,
            ),
        )

        decision.bull_bear_score = score_result.score
        decision.score_summary   = score_result.summary

        # ── Agent agreement hard gate ─────────────────────────────────────────
        # If 3+ of 4 agents disagree with the trade direction, block it.
        # This prevents the orchestrator LLM from overriding strong consensus.
        if decision.action in ("buy_call", "buy_put"):
            trade_direction = "bull" if decision.action == "buy_call" else "bear"
            agents_agree = 0
            agents_total = 0

            # Technical
            if tech_signal.direction != "neutral":
                agents_total += 1
                if tech_signal.direction == trade_direction:
                    agents_agree += 1

            # Sentiment
            if abs(sentiment_signal.score) >= 0.1:
                agents_total += 1
                sent_dir = "bull" if sentiment_signal.score > 0 else "bear"
                if sent_dir == trade_direction:
                    agents_agree += 1

            # LLM analysis
            if llm_signal.bias != "neutral":
                agents_total += 1
                if llm_signal.bias == trade_direction:
                    agents_agree += 1

            # Options
            if options_signal.strategy not in ("skip", "sell_spread", None):
                agents_total += 1
                opts_dir = "bull" if options_signal.strategy == "buy_call" else "bear"
                if opts_dir == trade_direction:
                    agents_agree += 1

            agents_disagree = agents_total - agents_agree
            if agents_total >= 3 and agents_disagree >= 3:
                logger.info(
                    f"[Orchestrator] {ticker}: BLOCKED — {agents_disagree}/{agents_total} "
                    f"agents disagree with {decision.action}. Original: {decision.reasoning[:80]}"
                )
                decision.action = "skip"
                decision.reasoning = (
                    f"Agent agreement gate: {agents_disagree} of {agents_total} agents "
                    f"disagree with {trade_direction} direction — blocking trade. "
                    f"Original: {decision.reasoning[:120]}"
                )

        # ── EMA200 trend alignment filter ──────────────────────────────────────
        # Only trade with the primary trend. Counter-trend options trades are a
        # leading cause of losses — this is a hard rule, not a suggestion.
        ema200 = tech_signal.indicators.get("ema200")
        if ema200 and decision.action in ("buy_call", "buy_put"):
            if decision.action == "buy_call" and current_price < ema200:
                logger.info(
                    f"[Orchestrator] {ticker}: EMA200 filter — overriding to skip "
                    f"(buy_call in downtrend: ${current_price:.2f} < EMA200 ${ema200:.2f})"
                )
                decision.action   = "skip"
                decision.reasoning = (
                    f"EMA200 trend filter: price ${current_price:.2f} is below EMA200 "
                    f"${ema200:.2f} — buying calls in a downtrend is counter-trend. "
                    f"Original signal: {decision.reasoning[:120]}"
                )
            elif decision.action == "buy_put" and current_price > ema200:
                logger.info(
                    f"[Orchestrator] {ticker}: EMA200 filter — overriding to skip "
                    f"(buy_put in uptrend: ${current_price:.2f} > EMA200 ${ema200:.2f})"
                )
                decision.action   = "skip"
                decision.reasoning = (
                    f"EMA200 trend filter: price ${current_price:.2f} is above EMA200 "
                    f"${ema200:.2f} — buying puts in an uptrend is counter-trend. "
                    f"Original signal: {decision.reasoning[:120]}"
                )

        decision.signals = {
            # ── Technical ──
            "tech_direction":    tech_signal.direction,
            "tech_confidence":   tech_signal.confidence,
            "tech_close":        tech_signal.indicators.get("close"),
            "tech_rsi":          tech_signal.indicators.get("rsi"),
            "tech_macd":         tech_signal.indicators.get("macd_histogram"),
            "tech_ema20":        tech_signal.indicators.get("ema20"),
            "tech_ema50":        tech_signal.indicators.get("ema50"),
            "tech_ema200":       tech_signal.indicators.get("ema200"),
            "tech_vwap":         tech_signal.indicators.get("vwap"),
            "tech_above_vwap":   tech_signal.indicators.get("above_vwap", False),
            "tech_rv":           tech_signal.indicators.get("rv"),
            "tech_atr_pct":      tech_signal.indicators.get("atr_pct"),
            "tech_pattern":      tech_signal.indicators.get("bottom_pattern", "none"),
            "tech_pattern_conf": tech_signal.indicators.get("pattern_confirmed", False),
            "tech_confluences":  tech_signal.indicators.get("confluences", []),
            "tech_vol_regime":      tech_signal.indicators.get("vol_regime", "normal"),
            "tech_rsi_divergence":  tech_signal.indicators.get("rsi_divergence", "none"),
            "tech_macd_divergence": tech_signal.indicators.get("macd_divergence", "none"),
            "tech_hs_pattern":      tech_signal.indicators.get("hs_pattern", "none"),
            # ── Sentiment ──
            "sentiment_score":   sentiment_signal.score,
            "sentiment_summary": sentiment_signal.summary,
            "sentiment_themes":  sentiment_signal.key_themes,
            # ── LLM Analysis ──
            "llm_bias":              llm_signal.bias,
            "llm_confidence":        llm_signal.confidence,
            "llm_pattern":           llm_signal.pattern,
            "llm_analysis":          llm_signal.analysis,
            "llm_key_levels":        llm_signal.key_levels,
            "llm_options_suitable":  llm_signal.options_suitable,
            "llm_options_note":      llm_signal.options_note,
            # ── Options ──
            "options_strategy":  options_signal.strategy,
            "options_iv_rank":   options_signal.iv_rank,
            "options_current_iv":    options_signal.current_iv,
            "options_historical_vol": options_signal.historical_vol,
            "options_iv_hv_ratio":   options_signal.iv_hv_ratio,
            "options_pc_ratio":  options_signal.put_call_ratio,
            "options_max_pain":  options_signal.max_pain,
            "options_iv_skew":   options_signal.iv_skew,
            "options_reasoning": options_signal.reasoning,
            # ── Order Flow ──
            "flow_direction":       flow_signal.direction,
            "flow_confidence":      flow_signal.confidence,
            "flow_gex_total":       flow_signal.gex_total,
            "flow_gex_flip":        flow_signal.gex_flip_price,
            "flow_gex_regime":      flow_signal.gex_regime,
            "flow_net_delta_oi":    flow_signal.net_delta_oi,
            "flow_dex_dir":         flow_signal.dex_directional,
            "flow_call_premium_k":  flow_signal.call_premium_flow,
            "flow_put_premium_k":   flow_signal.put_premium_flow,
            "flow_imbalance":       flow_signal.flow_imbalance,
            "flow_available":       flow_signal.flow_available,
            "flow_bar_aggression":  flow_signal.bar_aggression,
            "flow_regime":          flow_signal.regime,
            "flow_regime_ok":       flow_signal.regime_threshold_met,
            "flow_reasoning":       flow_signal.reasoning,
        }
        _cache[ticker] = (time.time(), decision)
        return decision

    def _call_orchestrator(
        self,
        ticker: str,
        current_price: float,
        tech: TechnicalSignal,
        opts: OptionsSignal,
        sent: SentimentSignal,
        llm: LLMSignal,
        flow: Optional[OrderFlowSignal] = None,
    ) -> TradeDecision:
        tech_close = tech.indicators.get("close", current_price)
        tech_ema50 = tech.indicators.get("ema50", current_price)
        vwap = tech.indicators.get("vwap", current_price)
        price_vs_ema50 = "above" if tech_close > tech_ema50 else "below"
        price_vs_vwap = "above" if tech.indicators.get("above_vwap", False) else "below"
        bottom_pattern = tech.indicators.get("bottom_pattern", "none")
        bottom_level = tech.indicators.get("bottom_level")
        bottom_neckline = tech.indicators.get("bottom_neckline")
        bottom_detail = (
            f" — support=${bottom_level}, neckline=${bottom_neckline}"
            if bottom_pattern != "none" else ""
        )
        confluences = tech.indicators.get("confluences", [])

        # ── Order flow fields (safe defaults when signal is None) ─────────────
        _flow = flow or OrderFlowSignal(ticker=ticker)
        _fi   = _flow.flow_imbalance
        user_prompt = ORCHESTRATOR_USER_TEMPLATE.format(
            ticker=ticker,
            current_price=current_price,
            today=date.today().isoformat(),
            market_regime=_flow.regime.upper(),
            tech_direction=tech.direction,
            tech_confidence=tech.confidence,
            rsi=tech.indicators.get("rsi", 50),
            macd=tech.indicators.get("macd_histogram", 0),
            ema20=tech.indicators.get("ema20", current_price),
            ema50=tech_ema50,
            price_vs_ema50=price_vs_ema50,
            vwap=vwap,
            price_vs_vwap=price_vs_vwap,
            rv=tech.indicators.get("rv", 1.0),
            atr_pct=tech.indicators.get("atr_pct", 0.0),
            bottom_pattern=bottom_pattern,
            bottom_detail=bottom_detail,
            confluence_count=len(confluences),
            confluences=", ".join(confluences) if confluences else "none",
            weekly_support=tech.indicators.get("weekly_support", "N/A"),
            weekly_resistance=tech.indicators.get("weekly_resistance", "N/A"),
            monthly_support=tech.indicators.get("monthly_support", "N/A"),
            monthly_resistance=tech.indicators.get("monthly_resistance", "N/A"),
            options_strategy=opts.strategy,
            iv_rank=opts.iv_rank,
            current_iv=f"{opts.current_iv:.0%}" if opts.current_iv else "N/A",
            historical_vol=f"{opts.historical_vol:.0%}" if opts.historical_vol else "N/A",
            iv_hv_ratio=f"{opts.iv_hv_ratio:.2f}" if opts.iv_hv_ratio else "N/A",
            pc_ratio=opts.put_call_ratio or "N/A",
            max_pain=opts.max_pain or "N/A",
            suggested_strike=opts.suggested_strike or "N/A",
            expiry=opts.expiry or "N/A",
            delta=f"{opts.delta:+.3f}" if opts.delta is not None else "N/A",
            gamma=f"{opts.gamma:.5f}" if opts.gamma is not None else "N/A",
            theta=f"{opts.theta:+.3f}" if opts.theta is not None else "N/A",
            vega=f"{opts.vega:.3f}" if opts.vega is not None else "N/A",
            options_reasoning=opts.reasoning,
            rsi_divergence=tech.indicators.get("rsi_divergence", "none"),
            macd_divergence=tech.indicators.get("macd_divergence", "none"),
            hs_pattern=tech.indicators.get("hs_pattern", "none"),
            vol_regime=tech.indicators.get("vol_regime", "normal"),
            sentiment_score=sent.score,
            sentiment_summary=sent.summary,
            headline_count=sent.headline_count,
            llm_bias=llm.bias,
            llm_confidence=llm.confidence,
            llm_pattern=llm.pattern,
            llm_analysis=llm.analysis,
            key_levels=llm.key_levels,
            options_suitable=llm.options_suitable,
            options_note=llm.options_note or "N/A",
            flow_direction=_flow.direction,
            flow_confidence=_flow.confidence,
            flow_gex_total=f"{_flow.gex_total:.0f}" if _flow.gex_total is not None else "N/A",
            flow_gex_regime=_flow.gex_regime,
            flow_gex_flip=f"{_flow.gex_flip_price:.2f}" if _flow.gex_flip_price is not None else "N/A",
            flow_net_delta_oi=f"{_flow.net_delta_oi:.0f}" if _flow.net_delta_oi is not None else "N/A",
            flow_dex_dir=_flow.dex_directional,
            flow_call_k=f"{_flow.call_premium_flow:.0f}" if _flow.call_premium_flow is not None else "N/A",
            flow_put_k=f"{_flow.put_premium_flow:.0f}" if _flow.put_premium_flow is not None else "N/A",
            flow_imbalance=f"{_fi:+.3f}" if _fi is not None else "N/A",
            flow_bar_aggression=_flow.bar_aggression,
            flow_regime_ok=_flow.regime_threshold_met,
            flow_reasoning=_flow.reasoning[:120],
        )

        try:
            message = self._claude.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=450,
                system=ORCHESTRATOR_SYSTEM,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = message.content[0].text.strip()
            from utils.json_repair import repair_json
            data = repair_json(raw)

            expiry_str = data.get("expiry")
            expiry = date.fromisoformat(expiry_str) if expiry_str else None

            decision = TradeDecision(
                action=data.get("action", "skip"),
                ticker=ticker,
                strike=data.get("strike"),
                expiry=expiry,
                contracts=int(data.get("contracts", 1)),
                option_symbol=data.get("option_symbol"),
                reasoning=data.get("reasoning", ""),
            )
            logger.info(
                f"[Orchestrator] {ticker}: {decision.action} | {decision.reasoning[:80]}..."
            )
            return decision

        except Exception as e:
            logger.error(f"[Orchestrator] Failed to get decision for {ticker}: {e}")
            return TradeDecision(
                action="skip",
                ticker=ticker,
                reasoning=f"Orchestrator error: {e}",
            )

    async def run_watchlist(self, watchlist: list[str], regime: str = "normal") -> list[TradeDecision]:
        """Analyze all tickers and return trade decisions."""

        async def _analyze_with_timeout(ticker: str) -> TradeDecision:
            try:
                return await asyncio.wait_for(self.analyze_ticker(ticker, regime=regime), timeout=90)
            except asyncio.TimeoutError:
                logger.warning(f"[Orchestrator] {ticker}: timed out after 90s — skipping")
                return TradeDecision(action="skip", ticker=ticker, reasoning="Analysis timed out after 90s")

        tasks = [_analyze_with_timeout(ticker) for ticker in watchlist]
        decisions = await asyncio.gather(*tasks, return_exceptions=True)

        valid = []
        for ticker, result in zip(watchlist, decisions):
            if isinstance(result, Exception):
                logger.error(f"[Orchestrator] {ticker} analysis failed: {result}")
                valid.append(TradeDecision(action="skip", ticker=ticker, reasoning=str(result)))
            else:
                valid.append(result)

        return valid
