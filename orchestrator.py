"""
Orchestrator — Pure Quant Pipeline
====================================
Replaces the LLM-based multi-agent voting system with deterministic quant gates.

New flow per ticker:
  1. Fetch OHLCV (260 days) + options chain
  2. QuantSignalAgent: Gate A (IV/RV) + Gate B (ADX/trend) + Gate C (momentum)
  3. All three gates must pass → TradeDecision(buy_call | buy_put)
  4. Any gate fails → TradeDecision(skip)
  5. Sector concentration check (max 2 per sector)
  6. Rank survivors by IV/RV ratio (cheapest vol = strongest edge)
  7. ExecutionAgent places orders for top N

LLM is no longer in the trade path. MetaAnalystAgent runs nightly separately.
"""

import asyncio
import json as _json
import os
from datetime import date
from typing import Optional

from agents.quant_signal import QuantSignalAgent, QuantSignal, SECTOR_ETF_MAP, TICKER_SECTOR_MAP
from agents.execution import ExecutionAgent, ExecutionResult
from agents.alerts import AlertsAgent
from agents.pattern_memory import PatternMemory as _PatternMemory
from broker.order_manager import TradeDecision
from data.market_data import MarketDataClient
from data.options_chain import OptionsChainClient
from config import config, ET
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Instance-level cache (not module-level — prevents stale decisions across scans) ──
_CACHE_TTL_SECONDS = 55   # just under 1 minute — one scan's worth

_SCORE_SATURATION = 20  # signal_score values above this all yield max conviction (~top-3-factor setup)


def _compute_bull_bear_score(signal_score: int, direction: str) -> float:
    """Map quant signal_score to conviction score.

    Calls:  [0.50, 0.95] — score=min_signal_score(4) → ~0.59, score=20 → 0.95
    Puts:   [0.05, 0.50] — score=min_signal_score(4) → ~0.41, score=20 → 0.05
    """
    pct = min(1.0, signal_score / _SCORE_SATURATION)
    return 0.50 + pct * 0.45 if direction == "buy_call" else 0.50 - pct * 0.45


class ScanResult:
    """Result object returned by run_watchlist — backward compatible with main.py."""

    def __init__(self):
        self.decisions: list[TradeDecision] = []
        self.execution_results: list[ExecutionResult] = []
        self.signals: dict[str, QuantSignal] = {}    # ticker → QuantSignal
        self.quant_signals: dict[str, QuantSignal] = {}  # A3: full QuantSignal for trade record enrichment
        self.tabpfn_predictions: dict[str, dict] = {}    # ticker → TabPFN prediction dict (shadow)
        self.jepa_predictions: dict[str, dict] = {}      # ticker → JEPA prediction dict (shadow)
        self.skipped: list[dict] = []                # [{ticker, reason}]
        self.placed: int = 0
        self.scan_time: str = ""

    def to_alert_lines(self) -> list[str]:
        lines = []
        for r in self.execution_results:
            if r.success:
                lines.append(
                    f"✅ {r.ticker} {r.action.upper()} | "
                    f"strike=${r.strike} exp={r.expiry} DTE={r.dte} "
                    f"Δ={r.delta} prem=${r.premium_per_contract/100:.2f} "
                    f"contracts={r.contracts} cost=${r.total_cost:.0f}"
                )
        for s in self.skipped[:5]:   # show top 5 skips
            lines.append(f"— {s['ticker']}: {s['reason']}")
        return lines


class Orchestrator:
    """
    Pure quant orchestrator. No LLM in trade path.

    Constructor signature kept backward-compatible with main.py callers:
      Orchestrator(weights, premarket_context, spy_ema200_trend, sector_label)
    Unused params (weights, premarket_context) are accepted but ignored.
    """

    def __init__(
        self,
        weights: dict | None = None,
        premarket_context=None,
        spy_ema200_trend: str = "unknown",
        sector_label: str | None = None,
        breadth_weak: bool = False,
        regime_obj=None,
        pattern_memory=None,
    ):
        self._market_data = MarketDataClient()
        self._options_chain = OptionsChainClient()
        self._quant = QuantSignalAgent()
        self._execution = ExecutionAgent()
        self._alerts = AlertsAgent()
        self._spy_ema200_trend = spy_ema200_trend
        self._sector_label = sector_label
        self._breadth_weak = breadth_weak
        self._regime_obj = regime_obj
        self._cache: dict = {}             # instance-level — clears each scan
        self._etf_cache: dict = {}         # sector ETF OHLCV, refreshed each scan
        self._earnings_cache: dict = {}    # ticker → days_to_earnings, refreshed daily
        self._earnings_cache_date: str = ""
        self._full_signal_cache: dict[str, QuantSignal] = {}  # A3: full QuantSignal per ticker
        self._ohlcv_cache: dict = {}       # TabPFN: reuse bars fetched in analyze_ticker
        from agents.pdf_pricer import PDFPricerAgent
        self._pdf_pricer = PDFPricerAgent()
        self._pdf_result_cache: dict = {}  # ticker → PDFResult
        self._pattern_memory = pattern_memory  # PatternMemory | None
        from agents.jepa_agent import JEPAPredictiveAgent as _JEPAAgent
        from agents.jepa.features import extract_features as _jepa_extract
        self._jepa_agent = _JEPAAgent()
        self._jepa_extract = _jepa_extract

    # ── Public API ────────────────────────────────────────────────────────────

    async def analyze_ticker(self, ticker: str, regime: str = "normal") -> TradeDecision:
        """
        Analyze a single ticker through quant gates.
        Returns a TradeDecision (buy_call | buy_put | skip).
        """
        import time
        now = time.time()

        # Instance-level cache (55s TTL — prevents double-analysis within same scan)
        if ticker in self._cache:
            ts, cached = self._cache[ticker]
            if now - ts < _CACHE_TTL_SECONDS:
                logger.debug(f"[Orchestrator] {ticker}: cache hit")
                return cached

        # Fetch OHLCV (400 calendar days → ~280 trading bars, required for valid EMA200)
        try:
            ohlcv = await asyncio.to_thread(self._market_data.get_ohlcv, ticker, 400)
            self._ohlcv_cache[ticker] = ohlcv  # TabPFN reuse
        except Exception as e:
            logger.warning(f"[Orchestrator] {ticker}: OHLCV fetch failed — {e}")
            decision = TradeDecision(action="skip", ticker=ticker,
                                     reasoning=f"OHLCV fetch error: {e}")
            self._cache[ticker] = (now, decision)
            return decision

        # Fetch options chain
        try:
            chain = await asyncio.to_thread(
                self._options_chain.get_chain, ticker,
                min_dte=config.MIN_DTE, max_dte=config.MAX_DTE
            )
        except Exception as e:
            logger.warning(f"[Orchestrator] {ticker}: options chain fetch failed — {e}")
            chain = None

        # Load current risk params for dynamic thresholds
        risk_params = self._load_risk_params()

        # Fetch intraday bars for ORB (non-fatal if unavailable)
        intraday = None
        try:
            intraday = await asyncio.to_thread(self._market_data.get_intraday, ticker)
        except Exception as exc:
            logger.debug("[Orchestrator] %s: intraday fetch unavailable — %s", ticker, exc)

        # Resolve sector ETF data and earnings from caches
        sector_etf_ohlcv = self._get_sector_etf_ohlcv(ticker)
        days_to_earn = self._earnings_cache.get(ticker)

        # Run quant signal
        signal = self._quant.run(
            ticker=ticker,
            ohlcv=ohlcv,
            options_chain=chain if chain is not None else _empty_chain(),
            spy_trend=self._spy_ema200_trend,
            regime=regime,
            sector=self._sector_label,
            scan_time=self.scan_time,
            risk_params=risk_params,
            sector_etf_ohlcv=sector_etf_ohlcv,
            intraday_bars=intraday,
            days_to_earnings=days_to_earn,
            breadth_weak=self._breadth_weak,
            regime_obj=self._regime_obj,
        )

        # Store full QuantSignal for A3 — trade record enrichment
        if signal.direction in ("buy_call", "buy_put"):
            self._full_signal_cache[ticker] = signal

        # ── PDF Pricer: runs when gates A-C pass (direction determined or rescuable) ──
        from agents.pdf_pricer import PDFResult as _PDFResult
        pdf_result = _PDFResult(valid=False, model="fallback")

        gates_abc = signal.trend_gate and signal.volatility_gate and signal.momentum_gate
        if gates_abc:
            atm_info = self._get_atm_contract_info(
                chain if chain is not None else _empty_chain(),
                current,
            )
            if atm_info is not None:
                atm_strike, atm_premium, atm_dte = atm_info
                _direction = (
                    signal.direction if signal.direction in ("buy_call", "buy_put")
                    else ("buy_call" if (signal.di_plus or 0) >= (signal.di_minus or 0) else "buy_put")
                )
                pdf_result = self._pdf_pricer.price(
                    chain if chain is not None else _empty_chain(),
                    current,
                    _direction,
                    atm_dte,
                    atm_strike,
                    atm_premium,
                )

            # If Gate D failed but PDF edge would rescue it, re-run QuantSignal
            if (
                not signal.signal_score_gate
                and pdf_result.valid
                and pdf_result.pdf_edge_score > 0
            ):
                signal = self._quant.run(
                    ticker=ticker,
                    ohlcv=ohlcv,
                    options_chain=chain if chain is not None else _empty_chain(),
                    spy_trend=self._spy_ema200_trend,
                    regime=regime,
                    sector=self._sector_label,
                    scan_time=self.scan_time,
                    risk_params=risk_params,
                    sector_etf_ohlcv=sector_etf_ohlcv,
                    intraday_bars=intraday,
                    days_to_earnings=days_to_earn,
                    breadth_weak=self._breadth_weak,
                    regime_obj=self._regime_obj,
                    pdf_edge_score=pdf_result.pdf_edge_score,
                )

        # Attach PDF fields to signal
        signal.pop            = pdf_result.pop
        signal.ev_ratio       = pdf_result.ev_ratio
        signal.skew_ratio     = pdf_result.skew_ratio
        signal.pdf_edge_score = pdf_result.pdf_edge_score
        signal.pdf_valid      = pdf_result.valid
        self._pdf_result_cache[ticker] = pdf_result

        # Build TradeDecision
        if signal.direction in ("buy_call", "buy_put"):
            iv_str = f"{signal.iv_rv_ratio:.2f}" if signal.iv_rv_ratio is not None else "n/a"
            factors = [
                f for f, v in [
                    ("52W", signal.breakout_52w), ("SQZ", signal.bb_squeeze_fired),
                    ("DIV", signal.rsi_divergence), ("MACD", signal.macd_accelerating),
                    ("UOF", signal.unusual_options_flow), ("ORB", signal.orb_confirmed),
                    ("ETF", signal.sector_etf_aligned), ("RS↑", signal.rs_divergence),
                    ("EARN", signal.earnings_window),
                ] if v
            ]
            rs_str = f"{signal.rs_vs_sector:+.3f}" if signal.rs_vs_sector is not None else "n/a"
            reasoning = (
                f"score={signal.signal_score}/{signal.min_signal_score} "
                f"[{','.join(factors) or 'base'}] | "
                f"ADX={signal.adx:.1f} DI+={signal.di_plus:.1f} DI-={signal.di_minus:.1f} | "
                f"IV/RV={iv_str} | ROC5={signal.roc_5d:+.2f}% | Vol={signal.volume_ratio:.2f}x | "
                f"RS={rs_str}"
            )
            decision = TradeDecision(
                action=signal.direction,
                ticker=ticker,
                reasoning=reasoning,
                bull_bear_score=round(_compute_bull_bear_score(signal.signal_score, signal.direction), 4),
                signals={
                    "iv_rv_ratio":    signal.iv_rv_ratio,
                    "adx":            signal.adx,
                    "di_plus":        signal.di_plus,
                    "di_minus":       signal.di_minus,
                    "roc_5d":         signal.roc_5d,
                    "roc_10d":        signal.roc_10d,
                    "volume_ratio":   signal.volume_ratio,
                    "price_vs_ema200_pct": signal.price_vs_ema200_pct,
                    "rv":             signal.rv,
                    "iv":             signal.iv,
                    "regime":         regime,
                    "spy_trend":      self._spy_ema200_trend,
                    "current_price":  signal.price,
                },
            )
        else:
            decision = TradeDecision(
                action="skip",
                ticker=ticker,
                reasoning=signal.skip_reason,
            )

        from broker.order_manager import serialise_pdf_result
        decision.pdf_result = serialise_pdf_result(pdf_result)

        self._cache[ticker] = (now, decision)
        return decision

    async def run_watchlist(
        self,
        tickers: list[str],
        dry_run: bool = False,
        regime: str = "normal",
        size_multiplier: float = 1.0,
        opening_scan: bool = False,
        scan_time: str = "",
        regime_obj=None,
    ) -> ScanResult:
        """
        Run full quant scan over a list of tickers.
        Identical return structure to old Orchestrator for main.py compatibility.
        """
        result = ScanResult()
        result.scan_time = scan_time
        if regime_obj is not None:
            self._regime_obj = regime_obj

        logger.info(
            f"[Orchestrator] Scan start | {len(tickers)} tickers | "
            f"regime={regime} spy_trend={self._spy_ema200_trend} dry_run={dry_run}"
        )

        # Pre-fetch sector ETF data (one batch call for all ETFs needed)
        await asyncio.to_thread(self._prefetch_etf_data, tickers)

        # Pre-fetch earnings calendar (once daily, cached)
        await asyncio.to_thread(self._prefetch_earnings, tickers)

        # Analyze all tickers concurrently
        self.scan_time = scan_time  # make available to analyze_ticker for volume time-normalization
        tasks = [self.analyze_ticker(t, regime=regime) for t in tickers]
        decisions = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect tradeable decisions + attach QuantSignal for context
        candidates: list[tuple[TradeDecision, QuantSignal]] = []
        risk_params = self._load_risk_params()

        for ticker, dec in zip(tickers, decisions):
            if isinstance(dec, Exception):
                logger.warning(f"[Orchestrator] {ticker}: analysis raised {dec}")
                result.skipped.append({"ticker": ticker, "reason": str(dec)})
                continue

            if dec.action == "skip":
                result.skipped.append({"ticker": ticker, "reason": dec.reasoning})
                continue

            # ── Pattern memory gate ───────────────────────────────────────────
            if self._pattern_memory is not None:
                full_sig = self._full_signal_cache.get(ticker)
                if full_sig is not None:
                    fp = _PatternMemory.build_fingerprint(
                        sector=full_sig.sector,
                        adx=full_sig.adx,
                        iv_rv_ratio=full_sig.iv_rv_ratio,
                        regime=regime,
                        spy_trend=self._spy_ema200_trend,
                        direction=dec.action,
                    )
                    edge = self._pattern_memory.query_edge(fp)
                    if edge is not None and edge["win_rate"] < 0.35 and edge["sample_count"] >= 10:
                        reason = (
                            f"Pattern gate: {edge['win_rate']:.0%} win rate "
                            f"on {edge['sample_count']} similar setups"
                        )
                        logger.warning("[Orchestrator] %s: blocked by pattern gate -- %s", ticker, reason)
                        result.skipped.append({"ticker": ticker, "reason": reason})
                        continue
            # ── End pattern gate ──────────────────────────────────────────────

            # Reconstruct QuantSignal for ranking (from cached signals dict)
            cached_signal = self._get_cached_signal(ticker)
            candidates.append((dec, cached_signal))
            result.decisions.append(dec)
            # A3: store full signal for the caller to pass to tracker
            full_sig = self._full_signal_cache.get(ticker)
            if full_sig:
                result.quant_signals[ticker] = full_sig

        # B4: log all gate-pass events for direction accuracy tracking
        signal_log_entries = []
        for dec, sig in candidates:
            if sig and hasattr(sig, "direction") and sig.direction in ("buy_call", "buy_put"):
                signal_log_entries.append(
                    _build_signal_log_entry(sig, scan_time=scan_time, regime=regime)
                )
        if signal_log_entries:
            _append_signal_log(signal_log_entries)

        if not candidates:
            logger.info("[Orchestrator] No tradeable signals this scan.")
            return result

        # ── TabPFN shadow predictions (non-blocking, 10s timeout) ──────────────
        await self._run_tabpfn_predictions(candidates, result, scan_time)

        # ── JEPA shadow predictions (non-blocking, 6s timeout) ─────────────────
        await self._run_jepa_predictions(candidates, result, scan_time)

        # Sector concentration guard (max MAX_SECTOR_POSITIONS per sector)
        candidates = self._apply_sector_cap(candidates)

        # Rank by IV/RV ratio (cheapest vol = strongest edge first)
        candidates.sort(key=lambda x: (x[1].iv_rv_ratio or 99.0))

        logger.info(
            f"[Orchestrator] {len(candidates)} candidate(s) after sector cap | "
            f"top: {[d.ticker for d, _ in candidates[:5]]}"
        )

        # Execute (subject to position cap from ExecutionAgent)
        for decision, signal in candidates:
            exec_result = await asyncio.to_thread(
                self._execution.execute,
                decision,
                dry_run,
                size_multiplier,
                regime,
                self._spy_ema200_trend,
            )
            result.execution_results.append(exec_result)
            if exec_result.success:
                result.placed += 1
                if signal:
                    result.signals[decision.ticker] = signal
                logger.info(
                    f"[Orchestrator] ✅ {decision.ticker}: {decision.action} | "
                    f"symbol={exec_result.option_symbol} cost=${exec_result.total_cost:.0f}"
                )

        # Fire alerts (non-blocking)
        try:
            await asyncio.to_thread(
                self._alerts.send_scan_summary,
                result.execution_results,
                result.skipped,
                dry_run=dry_run,
            )
        except Exception as e:
            logger.warning(f"[Orchestrator] Alert send failed: {e}")

        logger.info(
            f"[Orchestrator] Scan complete | "
            f"candidates={len(candidates)} placed={result.placed} "
            f"skipped={len(result.skipped)}"
        )
        return result

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _prefetch_etf_data(self, tickers: list[str]) -> None:
        """
        Batch-fetch OHLCV for all sector ETFs needed by the current watchlist.
        Stores results in self._etf_cache keyed by ETF symbol.
        Called once at the start of run_watchlist.
        """
        needed_etfs: set[str] = set()
        for t in tickers:
            sector = TICKER_SECTOR_MAP.get(t)
            if sector:
                etf = SECTOR_ETF_MAP.get(sector)
                if etf:
                    needed_etfs.add(etf)

        if not needed_etfs:
            return

        try:
            etf_data = self._market_data.get_ohlcv_multi(list(needed_etfs), days=30)
            self._etf_cache = etf_data
            logger.debug(f"[Orchestrator] ETF cache loaded: {list(etf_data.keys())}")
        except Exception as e:
            logger.warning(f"[Orchestrator] ETF prefetch failed (non-fatal): {e}")

    def _prefetch_earnings(self, tickers: list[str]) -> None:
        """
        Fetch days-to-earnings for each ticker via yfinance (once daily, cached).
        Stores results in self._earnings_cache keyed by ticker.
        """
        from datetime import date
        today = date.today().isoformat()
        if self._earnings_cache_date == today and self._earnings_cache:
            return  # already fetched today

        try:
            import yfinance as yf
        except ImportError:
            return

        cache: dict[str, Optional[int]] = {}
        for ticker in tickers:
            try:
                cal = yf.Ticker(ticker).calendar
                if cal is None:
                    cache[ticker] = None
                    continue
                # calendar may be a dict or DataFrame depending on yfinance version
                if isinstance(cal, dict):
                    earn_dates = cal.get("Earnings Date", [])
                    earn_date = earn_dates[0] if earn_dates else None
                else:
                    # DataFrame format
                    earn_date = cal.iloc[0].get("Earnings Date") if not cal.empty else None
                if earn_date is None:
                    cache[ticker] = None
                    continue
                from datetime import datetime as _dt
                if hasattr(earn_date, "date"):
                    earn_date = earn_date.date()
                elif isinstance(earn_date, str):
                    earn_date = _dt.strptime(earn_date[:10], "%Y-%m-%d").date()
                days = (earn_date - date.today()).days
                cache[ticker] = days if days >= 0 else None
            except Exception:
                cache[ticker] = None

        self._earnings_cache = cache
        self._earnings_cache_date = today
        logger.debug(
            f"[Orchestrator] Earnings cache: "
            f"{sum(1 for v in cache.values() if v is not None)} with upcoming dates"
        )

    @staticmethod
    def _get_atm_contract_info(
        chain: "pd.DataFrame",
        current_price: float,
    ) -> "Optional[tuple[float, float, int]]":
        """
        Return (strike, premium_dollars, dte) for the closest-to-ATM contract
        with a valid mid price and DTE, or None if chain is unusable.
        premium_dollars = mid × 100 (per contract).
        """
        if chain is None or chain.empty:
            return None
        required = {"strike", "iv", "bid", "ask"}
        if not required.issubset(chain.columns):
            return None
        valid = chain[
            chain["iv"].notna() &
            chain["bid"].notna() &
            chain["ask"].notna()
        ].copy()
        if valid.empty:
            return None
        valid["_dist"] = (valid["strike"] - current_price).abs()
        row = valid.loc[valid["_dist"].idxmin()]
        mid     = (float(row["bid"]) + float(row["ask"])) / 2.0
        premium = mid * 100.0
        if premium <= 0:
            return None
        dte = 14
        if "expiration" in row.index and row["expiration"] is not None:
            try:
                from datetime import date as _date
                exp = row["expiration"]
                if hasattr(exp, "toordinal"):
                    dte = max((exp - _date.today()).days, 1)
            except Exception:
                pass
        elif "dte" in row.index and row["dte"] is not None:
            dte = max(int(row["dte"]), 1)
        return float(row["strike"]), premium, dte

    def _get_sector_etf_ohlcv(self, ticker: str) -> Optional[object]:
        """Return the pre-fetched ETF OHLCV DataFrame for ticker's sector, or None."""
        sector = TICKER_SECTOR_MAP.get(ticker)
        if not sector:
            return None
        etf = SECTOR_ETF_MAP.get(sector)
        if not etf:
            return None
        return self._etf_cache.get(etf)

    def _get_cached_signal(self, ticker: str) -> Optional[QuantSignal]:
        """Retrieve QuantSignal from the cache entry if available."""
        # Prefer full signal (has all fields including sector)
        if ticker in self._full_signal_cache:
            return self._full_signal_cache[ticker]
        entry = self._cache.get(ticker)
        if not entry:
            return None
        _, decision = entry
        # Reconstruct a minimal QuantSignal from signals dict for ranking
        sigs = decision.signals or {}
        qs = QuantSignal(
            ticker=ticker,
            direction=decision.action,
            skip_reason="",
            volatility_gate=True,
            trend_gate=True,
            momentum_gate=True,
            iv_rv_ratio=sigs.get("iv_rv_ratio"),
            adx=sigs.get("adx"),
            di_plus=sigs.get("di_plus"),
            di_minus=sigs.get("di_minus"),
            roc_5d=sigs.get("roc_5d"),
            roc_10d=sigs.get("roc_10d"),
            volume_ratio=sigs.get("volume_ratio"),
            price_vs_ema200_pct=sigs.get("price_vs_ema200_pct"),
            rv=sigs.get("rv"),
            iv=sigs.get("iv"),
            spy_trend=sigs.get("spy_trend", "unknown"),
            regime=sigs.get("regime", "normal"),
            sector=TICKER_SECTOR_MAP.get(ticker),
        )
        return qs

    async def _run_tabpfn_predictions(
        self,
        candidates: list,
        result: "ScanResult",
        scan_time: str,
    ) -> None:
        """
        Run TabPFNPredictorAgent concurrently for all gate-pass candidates.
        Results are stored in result.tabpfn_predictions[ticker].
        Any failure → skipped dict, scan continues unchanged.
        """
        try:
            from agents.tabpfn_predictor import TabPFNPredictorAgent, TABPFN_TIMEOUT
        except ImportError:
            return

        agent = TabPFNPredictorAgent()

        # Parse scan hour from scan_time string (e.g. "09:45") or default to 10
        scan_hour = 10
        if scan_time and ":" in scan_time:
            try:
                scan_hour = int(scan_time.split(":")[0])
            except ValueError as exc:
                logger.debug("[Orchestrator] Could not parse scan_hour from %r — %s", scan_time, exc)

        async def _predict_one(ticker: str) -> tuple[str, dict]:
            ohlcv = self._ohlcv_cache.get(ticker)
            try:
                pred = await asyncio.wait_for(
                    agent.predict(ticker, ohlcv, scan_hour=scan_hour),
                    timeout=TABPFN_TIMEOUT,
                )
            except asyncio.TimeoutError:
                pred = {
                    "tabpfn_skipped": True,
                    "tabpfn_skip_reason": "timeout",
                    "tabpfn_1d_dir_prob": None,
                    "tabpfn_1d_return_est": None,
                    "tabpfn_5d_dir_prob": None,
                    "tabpfn_5d_return_est": None,
                    "tabpfn_n_train": 0,
                }
            except Exception as e:
                pred = {
                    "tabpfn_skipped": True,
                    "tabpfn_skip_reason": str(e),
                    "tabpfn_1d_dir_prob": None,
                    "tabpfn_1d_return_est": None,
                    "tabpfn_5d_dir_prob": None,
                    "tabpfn_5d_return_est": None,
                    "tabpfn_n_train": 0,
                }
            return ticker, pred

        tickers = [dec.ticker for dec, _ in candidates]
        tasks = [_predict_one(t) for t in tickers]
        preds = await asyncio.gather(*tasks, return_exceptions=True)

        for item in preds:
            if isinstance(item, Exception):
                continue
            ticker, pred = item
            result.tabpfn_predictions[ticker] = pred
            if not pred.get("tabpfn_skipped"):
                logger.debug(
                    f"[TabPFN] {ticker}: "
                    f"1d={pred.get('tabpfn_1d_dir_prob', 'n/a'):.3f} "
                    f"5d={pred.get('tabpfn_5d_dir_prob', 'n/a')}"
                )

    async def _run_jepa_predictions(
        self,
        candidates: list,
        result: "ScanResult",
        scan_time: str,
    ) -> None:
        """
        Shadow JEPA world model predictions — zero influence on trade decisions.
        Results stored in result.jepa_predictions[ticker] and appended to
        performance/jepa_log.jsonl for calibration tracking.
        """
        async def _predict_one(ticker: str, signal) -> tuple[str, dict]:
            ohlcv = self._ohlcv_cache.get(ticker)
            if ohlcv is None:
                return ticker, {"jepa_valid": False, "jepa_skip_reason": "no_ohlcv_cache"}
            try:
                fv = await asyncio.to_thread(
                    self._jepa_extract,
                    ohlcv,
                    signal.iv_rank if signal else None,
                    signal.iv_rv_ratio if signal else None,
                    signal.iv if signal else None,
                    signal.pc_oi_ratio if signal else None,
                    signal.adx if signal else None,
                    signal.di_plus if signal else None,
                    signal.di_minus if signal else None,
                )
                di_spread = (
                    ((signal.di_plus or 25.0) - (signal.di_minus or 25.0)) / 100.0
                    if signal else 0.0
                )
                jepa_result = await asyncio.to_thread(
                    self._jepa_agent.predict,
                    fv,
                    signal.iv_rank or 50.0 if signal else 50.0,
                    signal.iv_rv_ratio or 1.0 if signal else 1.0,
                    signal.adx or 25.0 if signal else 25.0,
                    di_spread,
                )
            except Exception as e:
                return ticker, {"jepa_valid": False, "jepa_skip_reason": str(e)}
            return ticker, jepa_result.to_dict()

        tasks = [
            asyncio.wait_for(_predict_one(dec.ticker, sig), timeout=6.0)
            for dec, sig in candidates
        ]
        items = await asyncio.gather(*tasks, return_exceptions=True)

        log_entries = []
        for item in items:
            if isinstance(item, Exception):
                continue
            ticker, jepa_dict = item
            result.jepa_predictions[ticker] = jepa_dict
            if jepa_dict.get("jepa_valid"):
                logger.debug(
                    "[JEPA] %s: cvar_1d=%.4f p_win_1d=%.3f",
                    ticker,
                    jepa_dict.get("jepa_cvar_5_1d", 0.0),
                    jepa_dict.get("jepa_p_win_1d", 0.5),
                )
            log_entries.append({"ts": scan_time, "ticker": ticker, **jepa_dict})

        if log_entries:
            _append_jepa_log(log_entries)

    def _apply_sector_cap(
        self, candidates: list[tuple[TradeDecision, QuantSignal]]
    ) -> list[tuple[TradeDecision, QuantSignal]]:
        """Keep at most MAX_SECTOR_POSITIONS per sector."""
        sector_counts: dict[str, int] = {}
        kept = []
        max_per_sector = getattr(config, "MAX_SECTOR_POSITIONS", 2)
        for dec, sig in candidates:
            sector = (sig.sector if sig else None) or "Unknown"
            cnt = sector_counts.get(sector, 0)
            if cnt < max_per_sector:
                sector_counts[sector] = cnt + 1
                kept.append((dec, sig))
            else:
                logger.debug(
                    f"[Orchestrator] {dec.ticker}: dropped — sector '{sector}' "
                    f"cap ({max_per_sector}) reached"
                )
        return kept

    @staticmethod
    def _load_risk_params() -> dict:
        """Load current risk_params.json. Returns {} on failure."""
        import json, os
        path = os.path.join(os.path.dirname(__file__), "performance", "risk_params.json")
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as exc:
            logger.debug("[Orchestrator] Could not load risk_params.json — %s", exc)
            return {}


def _empty_chain():
    """Return an empty DataFrame compatible with QuantSignalAgent.run()."""
    import pandas as pd
    return pd.DataFrame()


# ── B4: Signal log (direction accuracy tracking) ──────────────────────────────

_SIGNAL_LOG_PATH = os.path.join(os.path.dirname(__file__), "performance", "signal_log.json")
_MAX_SIGNAL_LOG_ENTRIES = 5000


def _build_signal_log_entry(signal, scan_time: str, regime: str) -> dict:
    """Build a signal log entry for direction accuracy tracking (B4)."""
    from datetime import datetime
    return {
        "ticker":       signal.ticker,
        "direction":    signal.direction,
        "logged_at":    datetime.now(ET).isoformat(),
        "scan_time":    scan_time,
        "regime":       regime,
        # Gate A/B/C metrics
        "signal_score": signal.signal_score,
        "iv_rv_ratio":  signal.iv_rv_ratio,
        "adx":          signal.adx,
        "roc_5d":       signal.roc_5d,
        "volume_ratio": getattr(signal, "volume_ratio", None),
        # Soft gate penalties (for win-rate-by-gate analysis)
        "adx_penalty":          getattr(signal, "adx_penalty", False),
        "iv_rv_penalty":        getattr(signal, "iv_rv_penalty", False),
        "ema200_penalty":       getattr(signal, "ema200_penalty", False),
        # Gate D factor booleans (logged for post-hoc correlation analysis)
        "adx_rising":           signal.adx_rising,
        "ema_stack_aligned":    signal.ema_stack_aligned,
        "macd_accelerating":    signal.macd_accelerating,
        "rsi_divergence":       signal.rsi_divergence,
        "breakout_52w":         signal.breakout_52w,
        "bb_squeeze_fired":     signal.bb_squeeze_fired,
        "unusual_options_flow": signal.unusual_options_flow,
        "pc_oi_squeeze":        signal.pc_oi_squeeze,
        "sector_etf_aligned":   signal.sector_etf_aligned,
        "rs_divergence":        signal.rs_divergence,
        "hv_low_rank":          signal.hv_low_rank,
        # PDF pricer fields (for calibration tracking)
        "predicted_pop":      getattr(signal, "pop", None),
        "predicted_ev_ratio": getattr(signal, "ev_ratio", None),
        "pdf_valid":          getattr(signal, "pdf_valid", False),
        # Outcome (filled in retroactively by tracker after 5 days)
        "outcome_checked":      False,
        "underlying_move_5d":   None,
        "direction_correct":    None,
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
    except Exception:
        pass  # signal log is non-critical — never crash the scan


_JEPA_LOG_PATH = os.path.join(os.path.dirname(__file__), "performance", "jepa_log.jsonl")


def _append_jepa_log(entries: list[dict]) -> None:
    """Append JEPA shadow predictions to performance/jepa_log.jsonl."""
    try:
        with open(_JEPA_LOG_PATH, "a") as f:
            for e in entries:
                f.write(_json.dumps(e, default=str) + "\n")
    except Exception:
        pass  # non-critical
