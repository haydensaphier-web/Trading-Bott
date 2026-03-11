"""
Overnight Hold Agent
====================
At 3:30 PM ET, evaluates each open option position and computes a Hold Score
(0–100). Positions scoring above the threshold are held overnight; below are
closed at 3:45 PM EOD.

Hold Score factors (each 0–25 pts):
  F1: Theta burn vs. momentum edge  — is the move worth overnight theta cost?
  F2: Key level positioning         — BB, VWAP, EMA200 room to run vs. resistance
  F3: Overnight Greek risk          — delta gap exposure, gamma danger, P&L preservation
  F4: Catalyst risk                 — earnings, red flags, late-day sentiment

Cost profile:
  - All factor scoring is deterministic (zero LLM calls)
  - Sentiment check uses existing keyword-first agent (LLM only on red flags)
  - API: 1 OHLCV + 1 options chain + 1 news fetch per open position at 3:30 PM
"""

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel

from agents.technical import TechnicalAgent
from agents.sentiment import SentimentAgent
from data.market_data import MarketDataClient
from data.options_chain import OptionsChainClient
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_HOLD_THRESHOLD = 55  # configurable via risk_params.json "hold_threshold"


class OvernightHoldDecision(BaseModel):
    symbol: str                        # OCC option symbol
    ticker: str                        # Underlying ticker
    action: Literal["hold", "close"]   # hold = keep overnight
    hold_score: int                    # 0–100
    score_theta: int                   # 0–25
    score_levels: int                  # 0–25
    score_greeks: int                  # 0–25
    score_catalyst: int                # 0–25
    hard_override: bool = False        # True if a hard rule bypassed scoring
    reason: str


class OvernightHoldAgent:
    def __init__(self, hold_threshold: int = DEFAULT_HOLD_THRESHOLD):
        self._threshold = hold_threshold
        self._technical = TechnicalAgent()
        self._sentiment = SentimentAgent()
        self._market_data = MarketDataClient()
        self._options_chain = OptionsChainClient()

    def evaluate_all(self, positions: list) -> list[OvernightHoldDecision]:
        """Evaluate all open positions. Returns one decision per position."""
        if not positions:
            return []
        decisions = []
        for pos in positions:
            try:
                decisions.append(self.evaluate_position(pos))
            except Exception as e:
                logger.error(f"[OvernightHold] Error evaluating {pos.symbol}: {e}")
                decisions.append(_close_override(pos.symbol, pos.symbol[:6], f"Eval error: {e}"))
        return decisions

    def evaluate_position(self, position) -> OvernightHoldDecision:
        """Score a single open position for overnight hold suitability."""
        symbol   = position.symbol
        pnl_pct  = float(position.unrealized_plpc)

        ticker, direction, dte, strike = _parse_occ(symbol)
        if ticker is None:
            return _close_override(symbol, "?", "Could not parse OCC symbol")

        # ── Hard overrides — bypass all scoring ───────────────────────────────
        if dte is not None and dte <= 2:
            return _close_override(symbol, ticker, f"DTE={dte} ≤ 2 — gamma risk")
        if pnl_pct >= 0.80:
            return _close_override(symbol, ticker, f"P&L={pnl_pct:+.0%} — take the win (≥80%)")
        if pnl_pct <= -0.55:
            return _close_override(symbol, ticker, f"P&L={pnl_pct:+.0%} — cut loss (≤-55%)")

        # ── Fetch fresh EOD data ───────────────────────────────────────────────
        try:
            ohlcv = self._market_data.get_ohlcv(ticker, days=30)
        except Exception as e:
            return _close_override(symbol, ticker, f"OHLCV fetch failed: {e}")

        try:
            tech = self._technical.run(ticker, ohlcv)
        except Exception as e:
            return _close_override(symbol, ticker, f"TechnicalAgent failed: {e}")

        greeks = self._fetch_greeks(ticker, symbol, direction, strike)

        # ── Score each factor ─────────────────────────────────────────────────
        s1 = self._score_theta_vs_edge(pnl_pct, greeks, tech, direction)
        s2 = self._score_key_levels(tech, direction)
        s3 = self._score_greek_risk(greeks, pnl_pct, dte)
        s4 = self._score_catalyst(ticker)

        total  = s1 + s2 + s3 + s4
        action = "hold" if total >= self._threshold else "close"

        if action == "hold":
            reason = f"Hold score {total}/100 ≥ {self._threshold} | θ={s1} levels={s2} greeks={s3} catalyst={s4}"
        else:
            weakest = min([(s1, "theta"), (s2, "key_levels"), (s3, "greeks"), (s4, "catalyst")], key=lambda x: x[0])
            reason = f"Close score {total}/100 < {self._threshold} | weakest: {weakest[1]}={weakest[0]}"

        logger.info(
            f"[OvernightHold] {ticker}: {action.upper()} | score={total} "
            f"| θ={s1} levels={s2} greeks={s3} catalyst={s4} "
            f"| P&L={pnl_pct:+.0%} DTE={dte}"
        )
        return OvernightHoldDecision(
            symbol=symbol,
            ticker=ticker,
            action=action,
            hold_score=total,
            score_theta=s1,
            score_levels=s2,
            score_greeks=s3,
            score_catalyst=s4,
            reason=reason,
        )

    # ── Factor 1: Theta burn vs. momentum edge ────────────────────────────────

    def _score_theta_vs_edge(
        self, pnl_pct: float, greeks: dict, tech, direction: str
    ) -> int:
        """Is the directional momentum large enough to justify overnight theta cost?"""
        theta    = greeks.get("theta", 0.0)   # negative for long options
        mid      = max(greeks.get("mid", 0.10), 0.01)
        theta_pct = abs(theta) / mid           # theta as fraction of option value/day

        rsi  = tech.indicators.get("rsi", 50)
        macd = tech.indicators.get("macd_histogram", 0)
        vol_regime = tech.indicators.get("vol_regime", "normal")

        score = 0

        # Theta cost relative to option value
        if theta_pct <= 0.05:
            score += 12   # theta < 5% of premium per day — cheap to hold
        elif theta_pct <= 0.10:
            score += 8
        elif theta_pct <= 0.20:
            score += 4
        # else: theta > 20% of premium — don't hold

        # RSI room to continue in our direction
        if direction == "call":
            rsi_room = max(0.0, (70 - rsi) / 40)
            macd_ok  = macd > 0
        else:
            rsi_room = max(0.0, (rsi - 30) / 40)
            macd_ok  = macd < 0

        if rsi_room > 0.6 and macd_ok:
            score += 8    # Strong momentum + room to run
        elif rsi_room > 0.3 or macd_ok:
            score += 4

        # High-vol regime = overnight gaps unpredictable
        if vol_regime in ("high_vol", "extreme"):
            score = max(0, score - 5)

        return min(25, max(0, score))

    # ── Factor 2: Key level positioning ───────────────────────────────────────

    def _score_key_levels(self, tech, direction: str) -> int:
        """Is price at a level that favors continuation vs. mean reversion?"""
        ind = tech.indicators
        close    = ind.get("close", 0)
        bb_upper = ind.get("bb_upper")
        bb_lower = ind.get("bb_lower")
        vwap     = ind.get("vwap")
        ema200   = ind.get("ema200")

        score = 10  # neutral start

        # VWAP alignment — institutional order flow
        if vwap and close:
            above_vwap = close > vwap
            if (direction == "call" and above_vwap) or (direction == "put" and not above_vwap):
                score += 5
            else:
                score -= 3

        # EMA200 structural trend
        if ema200 and close:
            above_ema200 = close > ema200
            if (direction == "call" and above_ema200) or (direction == "put" and not above_ema200):
                score += 5
            else:
                score -= 5   # counter-trend hold = high risk

        # Bollinger Band position — at extremes = mean-reversion risk
        if bb_upper and bb_lower and close:
            bb_range = bb_upper - bb_lower
            if bb_range > 0:
                bb_pos = (close - bb_lower) / bb_range
                if direction == "call":
                    if bb_pos > 0.90:
                        score -= 8   # at upper BB = overbought
                    elif bb_pos < 0.70:
                        score += 5   # room to run
                else:
                    if bb_pos < 0.10:
                        score -= 8   # at lower BB = oversold, bounce risk
                    elif bb_pos > 0.30:
                        score += 5

        return min(25, max(0, score))

    # ── Factor 3: Overnight Greek risk ────────────────────────────────────────

    def _score_greek_risk(
        self, greeks: dict, pnl_pct: float, dte: Optional[int]
    ) -> int:
        """How much damage could an overnight gap or accelerated decay cause?"""
        delta = abs(greeks.get("delta", 0.35))
        gamma = abs(greeks.get("gamma", 0.0))

        score = 15  # neutral start

        # Delta — gap exposure (higher delta = larger overnight gap impact)
        if delta > 0.55:
            score -= 8
        elif delta > 0.45:
            score -= 4
        elif delta < 0.25:
            score += 3    # far OTM — gap damage limited

        # Gamma near expiry — wildly unpredictable
        if dte is not None:
            if dte <= 5 and gamma > 0.03:
                score -= 10
            elif dte <= 10 and gamma > 0.02:
                score -= 5

        # P&L preservation — risk/reward of holding diminishes at large gains
        if pnl_pct >= 0.60:
            score -= 8    # risking a large gain for marginal upside
        elif pnl_pct >= 0.40:
            score -= 3
        elif pnl_pct <= -0.35:
            score -= 5    # deep underwater + theta compounding

        return min(25, max(0, score))

    # ── Factor 4: Catalyst risk ───────────────────────────────────────────────

    def _score_catalyst(self, ticker: str) -> int:
        """Are there known events that could gap the stock overnight?"""
        score = 20  # start safe

        try:
            sentiment = self._sentiment.run(ticker)
            if sentiment.blocks_trade:
                return 0   # binary event (earnings, FDA, M&A) — never hold
            if sentiment.red_flag:
                score -= 10
            if sentiment.score < -0.3:
                score -= 5
        except Exception as e:
            logger.warning(f"[OvernightHold] Sentiment check failed for {ticker}: {e}")
            score -= 5     # penalize on data failure — be conservative

        return min(25, max(0, score))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _fetch_greeks(
        self, ticker: str, occ_symbol: str, direction: Optional[str], strike: Optional[float]
    ) -> dict:
        """Re-fetch live Greeks for the specific contract from options chain."""
        try:
            chain = self._options_chain.get_chain(ticker)
            if chain.empty:
                return {}

            # Try exact symbol match first
            match = chain[chain["symbol"] == occ_symbol]

            # Fallback: match by type + nearest strike
            if match.empty and direction and strike:
                opt_type = "call" if direction == "call" else "put"
                pool = chain[chain["type"] == opt_type].copy()
                if not pool.empty:
                    pool["_dist"] = (pool["strike"] - strike).abs()
                    match = pool.loc[[pool["_dist"].idxmin()]]

            if not match.empty:
                row = match.iloc[0]
                bid, ask = row.get("bid", 0), row.get("ask", 0)
                mid = (bid + ask) / 2 if bid > 0 and ask > 0 else row.get("close_price", 0.10)
                return {
                    "delta": row.get("delta"),
                    "gamma": row.get("gamma"),
                    "theta": row.get("theta"),
                    "vega":  row.get("vega"),
                    "mid":   float(mid) if mid else 0.10,
                }
        except Exception as e:
            logger.warning(f"[OvernightHold] Greeks fetch failed for {occ_symbol}: {e}")
        return {}


# ── Module-level helpers ──────────────────────────────────────────────────────

def _parse_occ(occ_symbol: str):
    """
    Parse OCC symbol: TICKER + YYMMDD + C/P + strike×1000.
    Returns (ticker, direction, dte, strike) or (None, None, None, None).
    """
    try:
        i = 0
        while i < len(occ_symbol) and occ_symbol[i].isalpha():
            i += 1
        ticker   = occ_symbol[:i]
        expiry   = datetime.strptime(occ_symbol[i:i + 6], "%y%m%d").date()
        dte      = max((expiry - date.today()).days, 0)
        direction = "call" if occ_symbol[i + 6] == "C" else "put"
        strike   = float(occ_symbol[i + 7:]) / 1000
        return ticker, direction, dte, strike
    except Exception:
        return None, None, None, None


def _close_override(symbol: str, ticker: str, reason: str) -> OvernightHoldDecision:
    return OvernightHoldDecision(
        symbol=symbol,
        ticker=ticker,
        action="close",
        hold_score=0,
        score_theta=0,
        score_levels=0,
        score_greeks=0,
        score_catalyst=0,
        hard_override=True,
        reason=f"HARD OVERRIDE: {reason}",
    )
