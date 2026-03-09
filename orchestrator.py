import asyncio
import json
import time
from datetime import date
from typing import Optional
import anthropic
from agents.technical import TechnicalAgent, TechnicalSignal
from agents.options_signals import OptionsSignalsAgent, OptionsSignal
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

=== DECISION ===
Based on the above signals, make a final single-leg trade decision (buy_call | buy_put | skip).
Trade when 2+ agents align directionally with conviction. Volume strengthens the signal but don't skip solely on low volume.
No trades on pending patterns alone. Bias toward TRADING when signals align — skipping everything is not profitable.
"""


class Orchestrator:
    def __init__(self, weights: dict | None = None):
        self._claude = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self._market_data = MarketDataClient()
        self._options_chain = OptionsChainClient()
        self._technical = TechnicalAgent()
        self._options_signals = OptionsSignalsAgent()
        self._sentiment = SentimentAgent()
        self._llm_analysis = LLMAnalysisAgent()
        self._scoring = ScoringAgent(weights=weights)

    async def analyze_ticker(self, ticker: str) -> TradeDecision:
        """Run all 4 sub-agents concurrently, then call Claude orchestrator."""
        # Check cache — skip re-analysis if ticker was analyzed within 5 minutes
        if ticker in _cache:
            cached_time, cached_decision = _cache[ticker]
            if time.time() - cached_time < 60:
                logger.info(f"[Orchestrator] {ticker}: returning cached result (age={time.time() - cached_time:.0f}s)")
                return cached_decision

        logger.info(f"[Orchestrator] Analyzing {ticker}...")

        # Fetch data + run free (no-token) agents first
        ohlcv = await asyncio.to_thread(self._market_data.get_ohlcv, ticker)
        current_price = float(ohlcv["close"].iloc[-1])
        chain = await asyncio.to_thread(self._options_chain.get_chain, ticker)

        tech_signal, options_signal = await asyncio.gather(
            asyncio.to_thread(self._technical.run, ticker, ohlcv),
            asyncio.to_thread(self._options_signals.run, ticker, chain, current_price, ohlcv),
        )

        # Early exit: if IV rank is extremely high AND the options agent already skipped,
        # skip LLM calls. But if options agent found a put signal, let it through —
        # high IV is less of an issue for puts (fear = puts move with the selloff).
        iv_extremely_high = (
            options_signal.iv_rank is not None
            and options_signal.iv_rank > config.MAX_IV_RANK
            and options_signal.strategy != "buy_put"  # let puts through in high IV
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

        # IV is acceptable — run LLM agents, orchestrator, and scoring concurrently
        sentiment_signal, llm_signal = await asyncio.gather(
            asyncio.to_thread(self._sentiment.run, ticker),
            asyncio.to_thread(self._llm_analysis.run, ticker, ohlcv),
        )

        decision, score_result = await asyncio.gather(
            asyncio.to_thread(
                self._call_orchestrator,
                ticker, current_price,
                tech_signal, options_signal, sentiment_signal, llm_signal,
            ),
            asyncio.to_thread(
                self._scoring.score,
                ticker, current_price,
                tech_signal, options_signal, sentiment_signal, llm_signal,
            ),
        )

        decision.bull_bear_score = score_result.score
        decision.score_summary   = score_result.summary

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

        user_prompt = ORCHESTRATOR_USER_TEMPLATE.format(
            ticker=ticker,
            current_price=current_price,
            today=date.today().isoformat(),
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

    async def run_watchlist(self, watchlist: list[str]) -> list[TradeDecision]:
        """Analyze all tickers and return trade decisions."""

        async def _analyze_with_timeout(ticker: str) -> TradeDecision:
            try:
                return await asyncio.wait_for(self.analyze_ticker(ticker), timeout=90)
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
