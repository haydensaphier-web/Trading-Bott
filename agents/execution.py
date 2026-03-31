"""
Execution Agent
===============
Deterministic (no LLM) agent responsible for all trade execution logic.

Responsibilities:
  1. Pre-trade validation  — position limits, buying power, duplicate check
  2. Contract selection    — fetches live chain, picks contract by target delta
  3. Liquidity filter      — rejects wide bid/ask spreads (slippage control)
  4. Position sizing       — sizes contracts from actual option premium + portfolio %
  5. Order placement       — submits via AlpacaClient
  6. Structured result     — returns ExecutionResult with full trade details

Single-leg options only: buy_call and buy_put. No spreads.
No LLM calls. Every decision is rule-based and auditable.
"""

from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, Field

from broker.alpaca_client import AlpacaClient
from broker.order_manager import TradeDecision
from data.market_data import MarketDataClient
from data.options_chain import OptionsChainClient
from performance.entry_context import EntryContextStore
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

ET = ZoneInfo("America/New_York")

# ── Execution parameters ───────────────────────────────────────────────────────
TARGET_DELTA          = 0.35   # Ideal delta for strike selection (slightly OTM)
DELTA_TOLERANCE       = 0.15   # Accept deltas in [TARGET - tol, TARGET + tol]


def regime_adjusted_delta(base_delta: float = TARGET_DELTA, regime: str = "normal", spy_trend: str = "unknown") -> float:
    """
    Adjust target delta based on market regime and SPY trend.
    Higher regime risk → go further OTM (smaller delta) for safety.
    """
    if regime == "crisis":
        multiplier = 0.50   # much further OTM — extreme caution
    elif regime == "elevated" and spy_trend == "bear":
        multiplier = 0.50   # bear + high vol → smallest delta
    elif regime == "elevated":
        multiplier = 0.65   # high vol → further OTM
    elif spy_trend == "bear":
        multiplier = 0.85   # bear trend but normal vol → slightly conservative
    else:
        multiplier = 1.0    # normal bull — standard target
    adjusted = max(base_delta * multiplier, 0.25)  # floor at 0.25 — below this liquidity vanishes
    return round(adjusted, 3)
MIN_PREMIUM           = 0.50   # Skip contracts priced below $0.50/share ($50/contract)
MAX_CONTRACTS         = 10     # Hard cap regardless of portfolio size
MIN_DTE               = 5      # Reverted from 10 — allow weeklies for data collection
MAX_DTE               = 30
MAX_BID_ASK_SPREAD_PCT = 0.10  # Reverted from 0.08 — original spread limit
MIN_OPEN_INTEREST     = 200    # Reverted from 500 — original liquidity floor
MIN_DAILY_VOLUME      = 50     # Reverted from 100 — original volume floor


class ExecutionResult(BaseModel):
    ticker: str
    action: str                          # buy_call | buy_put | skip | rejected | passed
    success: bool
    option_symbol: Optional[str] = None
    strike: Optional[float] = None
    expiry: Optional[date] = None
    contracts: int = 0
    premium_per_contract: Optional[float] = None   # bid/ask midpoint × 100
    total_cost: Optional[float] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    dte: Optional[int] = None
    spread_pct: Optional[float] = None             # bid/ask spread as % of midpoint
    score: float = 0.0                   # trade quality score (0-100)
    limit_price: Optional[float] = None
    order_id: Optional[str] = None
    rejection_reason: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(ET))


class ExecutionAgent:
    """Deterministic trade execution agent for single-leg options."""

    def __init__(self):
        self._alpaca = AlpacaClient()
        self._chain_client = OptionsChainClient()

    # ── Best-trade selection ──────────────────────────────────────────────────

    @staticmethod
    def score_result(result: ExecutionResult) -> float:
        """
        Score a tradeable ExecutionResult (0-100) based on contract quality.
        Used to pick the best trade(s) per scan period.

        Components:
          Delta   (0-30 pts) — closer to 0.35 target = better risk/reward
          Value   (0-25 pts) — delta per dollar: more directional bang for the buck
          DTE     (0-20 pts) — 7-21 DTE sweet spot (enough time, manageable decay)
          Premium (0-15 pts) — $0.50-$5.00 range ideal for monthly-window options
          Spread  (0-10 pts) — tighter bid/ask = less slippage
        """
        if not result.success:
            return 0.0

        score = 0.0

        # Delta score — closer to 0.35 target = better risk/reward
        if result.delta is not None:
            dist = abs(abs(result.delta) - TARGET_DELTA)
            score += max(0.0, 30.0 * (1 - dist / TARGET_DELTA))

        # Value score — reward delta per dollar (leverage efficiency).
        # Higher delta/premium = better expected return per dollar at risk.
        # A 0.35-delta option at $0.80 (dpm=0.44) beats a 0.40-delta at $5.00 (dpm=0.08).
        if result.delta is not None and result.premium_per_contract:
            mid = result.premium_per_contract / 100  # convert cents to dollars
            if mid > 0:
                dpm = abs(result.delta) / mid  # delta per dollar
                if dpm >= 0.50:
                    score += 25   # excellent leverage
                elif dpm >= 0.35:
                    score += 18
                elif dpm >= 0.20:
                    score += 10
                elif dpm >= 0.10:
                    score += 4
                # dpm < 0.10: very expensive relative to delta, 0 pts

        # DTE score — 7-21 DTE sweet spot (enough time without overpaying for theta)
        # Gentle falloff: 5-6 DTE = ok, 22-30 DTE = ok but less ideal
        if result.dte is not None:
            if 7 <= result.dte <= 21:
                score += 20.0
            elif 5 <= result.dte < 7:
                score += 12.0   # short but tradeable
            elif 21 < result.dte <= 25:
                score += 15.0   # slightly long, still good
            elif 25 < result.dte <= 30:
                score += 10.0   # paying more for time, less leverage

        # Premium score — wider range for monthly options
        if result.premium_per_contract is not None:
            mid = result.premium_per_contract / 100
            if 0.50 <= mid <= 5.00:
                score += 15.0   # ideal range for monthly-window contracts
            elif 0.30 <= mid < 0.50:
                score += 8.0
            elif 5.00 < mid <= 8.00:
                score += 10.0   # pricier but still reasonable for longer DTE
            elif mid > 8.00:
                score += 5.0    # expensive — ties up capital
            else:
                score += 1.0    # very cheap — likely illiquid

        # Spread score — tight spreads = cheap to enter and exit
        if result.spread_pct is not None:
            if result.spread_pct <= 0.08:
                score += 10.0
            elif result.spread_pct <= 0.15:
                score += 7.0
            elif result.spread_pct <= 0.25:
                score += 4.0
            else:
                score += 1.0

            if result.spread_pct > 0.15:
                score -= 5

        return max(0, round(score, 2))

    def place_winner(self, result: ExecutionResult) -> ExecutionResult:
        """
        Place an order for a pre-analyzed result (winner of best-trade ranking).
        Skips re-fetching the chain — uses the contract already selected.
        """
        if not result.option_symbol or result.contracts == 0:
            result.success = False
            result.rejection_reason = "Cannot place — missing symbol or contract count"
            return result
        placed = self._place_order(result.option_symbol, result.contracts, limit_price=result.limit_price)
        result.success = placed
        if not placed:
            result.action = "rejected"
            result.rejection_reason = "Order submission failed — see logs"
        else:
            self._write_entry_context(result)
        return result

    # ── Public entry point ────────────────────────────────────────────────────

    def execute(
        self,
        decision: TradeDecision,
        dry_run: bool = False,
        size_multiplier: float = 1.0,
        regime: str = "normal",
        spy_ema200_trend: str = "unknown",
    ) -> ExecutionResult:
        """
        Main execution pipeline:
          validate → select contract → liquidity filter → size → place order → return result
        """
        ticker = decision.ticker

        if decision.action == "skip":
            logger.info(f"[ExecutionAgent] {ticker}: SKIP — {decision.reasoning}")
            return ExecutionResult(ticker=ticker, action="skip", success=False,
                                   rejection_reason=decision.reasoning)

        # Conviction gate removed — quant gates in QuantSignalAgent replace it.
        # Direction validation is done upstream; if we reach here the signal passed.

        # 1. Pre-trade validation
        ok, reason = self._validate(ticker)
        if not ok:
            logger.warning(f"[ExecutionAgent] {ticker}: REJECTED — {reason}")
            return ExecutionResult(ticker=ticker, action="rejected", success=False,
                                   rejection_reason=reason)

        # 2. Contract selection from live options chain
        direction = "call" if decision.action == "buy_call" else "put"
        adj_delta = regime_adjusted_delta(TARGET_DELTA, regime, spy_ema200_trend)
        if adj_delta != TARGET_DELTA:
            logger.info(
                f"[ExecutionAgent] {ticker}: regime-adjusted delta {TARGET_DELTA}→{adj_delta} "
                f"(regime={regime}, spy_trend={spy_ema200_trend})"
            )
        contract = self._select_contract(ticker, direction, decision, target_delta=adj_delta)

        if contract is None:
            reason = (
                f"No suitable liquid {direction} contract found in "
                f"{MIN_DTE}-{MAX_DTE} DTE window with spread ≤{MAX_BID_ASK_SPREAD_PCT:.0%}, "
                f"OI≥{MIN_OPEN_INTEREST}, vol≥{MIN_DAILY_VOLUME}"
            )
            logger.warning(f"[ExecutionAgent] {ticker}: REJECTED — {reason}")
            return ExecutionResult(ticker=ticker, action="rejected", success=False,
                                   rejection_reason=reason)

        # 3. Position sizing (with optional regime-based size multiplier)
        portfolio_value = self._alpaca.get_portfolio_value()
        contracts = self._size_contracts(contract["midpoint"], portfolio_value, size_multiplier)

        if contracts == 0:
            effective_pct = config.MAX_POSITION_PCT * size_multiplier
            reason = (
                f"Premium ${contract['midpoint']:.2f} too high to fit within "
                f"{effective_pct:.0%} portfolio limit "
                f"(${portfolio_value * effective_pct:.0f} max"
                + (f", regime size_mult={size_multiplier:.1f}" if size_multiplier < 1.0 else "")
                + ")"
            )
            logger.warning(f"[ExecutionAgent] {ticker}: REJECTED — {reason}")
            return ExecutionResult(ticker=ticker, action="rejected", success=False,
                                   rejection_reason=reason)

        total_cost = contract["midpoint"] * 100 * contracts

        delta_str = f"{contract['delta']:+.3f}" if contract['delta'] is not None else "N/A"
        logger.info(
            f"[ExecutionAgent] {ticker}: APPROVED — {decision.action} | "
            f"symbol={contract['symbol']} | strike={contract['strike']} | "
            f"expiry={contract['expiry']} | DTE={contract['dte']} | "
            f"Δ={delta_str} | premium=${contract['midpoint']:.2f} | "
            f"spread={contract['spread_pct']:.1%} | "
            f"contracts={contracts} | total=${total_cost:.2f}"
        )

        result = ExecutionResult(
            ticker=ticker,
            action=decision.action,
            success=True,
            option_symbol=contract["symbol"],
            strike=contract["strike"],
            expiry=contract["expiry"],
            contracts=contracts,
            premium_per_contract=round(contract["midpoint"] * 100, 2),
            total_cost=round(total_cost, 2),
            delta=contract["delta"],
            gamma=contract.get("gamma"),
            theta=contract.get("theta"),
            vega=contract.get("vega"),
            dte=contract["dte"],
            spread_pct=contract.get("spread_pct"),
        )

        result.score = self.score_result(result)
        # Use midpoint as limit price — no markup. Midpoint is fair value.
        result.limit_price = round(contract["midpoint"], 2)
        logger.info(f"[ExecutionAgent] {ticker}: limit_price=${result.limit_price:.2f} (midpoint)")

        if dry_run:
            logger.info(f"[ExecutionAgent] DRY RUN — order NOT submitted (score={result.score:.1f})")
            return result

        # 4. Place order — use limit at midpoint
        order_id = self._place_order(contract["symbol"], contracts, limit_price=result.limit_price)
        result.success = order_id is not None
        result.order_id = order_id
        if order_id is None:
            result.action = "rejected"
            result.rejection_reason = "Order submission failed — see logs"
        else:
            self._write_entry_context(result)
        return result

    # ── Entry context helpers ─────────────────────────────────────────────────

    @staticmethod
    def _parse_ticker(occ_symbol: str) -> str:
        """Extract the underlying ticker from an OCC option symbol (leading alpha chars)."""
        i = 0
        while i < len(occ_symbol) and occ_symbol[i].isalpha():
            i += 1
        return occ_symbol[:i]

    def _write_entry_context(self, result: ExecutionResult) -> None:
        """
        Persist an entry snapshot to EntryContextStore.
        Wrapped in try/except — a failure here must never abort a trade.
        """
        try:
            if not result.option_symbol:
                return
            underlying = self._parse_ticker(result.option_symbol)
            try:
                underlying_price = MarketDataClient().get_latest_price(underlying)
            except Exception:
                underlying_price = None

            direction = "call" if result.action == "buy_call" else "put"
            option_entry_price = (
                round(result.premium_per_contract / 100, 4)
                if result.premium_per_contract is not None
                else None
            )
            context = {
                "symbol": result.option_symbol,
                "underlying": underlying,
                "direction": direction,
                "entry_time": result.timestamp.isoformat(),
                "underlying_entry_price": underlying_price,
                "option_entry_price": option_entry_price,
                "entry_delta": abs(result.delta) if result.delta is not None else None,
                "entry_theta": result.theta,
                "entry_vega": result.vega,
                "entry_gamma": result.gamma,
                "dte_at_entry": result.dte,
            }
            EntryContextStore().write(result.option_symbol, context)
            logger.info(
                f"[ExecutionAgent] Entry context saved for {result.option_symbol} "
                f"(underlying={underlying}, price={underlying_price})"
            )
        except Exception as exc:
            logger.warning(f"[ExecutionAgent] Failed to write entry context: {exc}")

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate(self, ticker: str) -> tuple[bool, str]:
        """Run all pre-trade checks. Returns (ok, rejection_reason)."""

        positions = self._alpaca.get_open_positions()

        # Hard cap: max open positions (from config.MAX_OPEN_POSITIONS, default 10).
        MAX_CONCURRENT = config.MAX_OPEN_POSITIONS
        if len(positions) >= MAX_CONCURRENT:
            return False, f"Max concurrent positions reached ({len(positions)}/{MAX_CONCURRENT})"

        if any(ticker in pos.symbol for pos in positions):
            return False, f"Duplicate position already open for {ticker}"

        buying_power = self._alpaca.get_buying_power()
        if buying_power < MIN_PREMIUM * 100:
            return False, f"Insufficient buying power (${buying_power:.2f})"

        return True, ""

    # ── Contract selection ────────────────────────────────────────────────────

    def _select_contract(
        self,
        ticker: str,
        direction: str,
        decision: TradeDecision,
        target_delta: float = TARGET_DELTA,
    ) -> Optional[dict]:
        """
        Fetch live chain and select best liquid contract by target delta.

        Pipeline:
          1. Filter by direction (call/put)
          2. Filter by minimum premium (MIN_PREMIUM)
          3. Filter by DTE window (MIN_DTE to MAX_DTE)
          4. Compute midpoint; filter by MIN_PREMIUM again
          5. Compute bid/ask spread ratio; reject wide spreads (illiquid)
          6. Select by delta if Greeks available; else by ATM proximity
          7. On delta tolerance failure, widen within the DTE pool (not full chain)
        """
        chain = self._chain_client.get_chain(ticker, min_dte=MIN_DTE, max_dte=MAX_DTE)

        if chain.empty:
            return None

        pool = chain[chain["type"] == direction].copy()
        if pool.empty:
            return None

        # Filter out zero/thin premium contracts
        pool = pool[(pool["bid"] > MIN_PREMIUM) | (pool["close_price"] > MIN_PREMIUM)]
        if pool.empty:
            return None

        # Filter by open interest / volume — reject thin/illiquid contracts
        # Require either sufficient OI or active daily volume (OR logic: either one is acceptable)
        if "open_interest" in pool.columns:
            oi_ok  = pool["open_interest"] >= MIN_OPEN_INTEREST
            vol_ok = pool.get("volume", 0) >= MIN_DAILY_VOLUME
            pool   = pool[oi_ok | vol_ok]
            if pool.empty:
                return None

        today = date.today()
        pool["dte"] = pool["expiry"].apply(
            lambda e: (e - today).days if isinstance(e, date) else 0
        )
        pool = pool[(pool["dte"] >= MIN_DTE) & (pool["dte"] <= MAX_DTE)]
        if pool.empty:
            return None

        # Compute midpoint (bid/ask); fall back to close_price
        pool["midpoint"] = pool.apply(
            lambda r: (r["bid"] + r["ask"]) / 2 if r["bid"] > 0 and r["ask"] > 0
            else r["close_price"],
            axis=1,
        )
        pool = pool[pool["midpoint"] >= MIN_PREMIUM]
        if pool.empty:
            return None

        # ── Liquidity filter: reject wide bid/ask spreads ──────────────────
        # Wide spread = high slippage on entry AND exit. Both matter for weeklies.
        pool["spread_pct"] = pool.apply(
            lambda r: (r["ask"] - r["bid"]) / r["midpoint"]
            if (r["midpoint"] > 0 and r["bid"] > 0 and r["ask"] > 0) else 1.0,
            axis=1,
        )
        pool = pool[pool["spread_pct"] <= MAX_BID_ASK_SPREAD_PCT]
        # No fallback — if no contracts meet spread requirement, reject the ticker.
        # Illiquid contracts have 15%+ round-trip friction which destroys P&L.
        if pool.empty:
            return None

        # Save DTE-filtered pool for delta-tolerance fallback (do NOT fall back to full chain)
        dte_filtered_pool = pool.copy()

        # Select by delta if available
        has_greeks = pool["delta"].notna().any()
        if has_greeks:
            pool = pool.dropna(subset=["delta"])
            if direction == "put":
                pool["_dist"] = (pool["delta"].abs() - target_delta).abs()
            else:
                pool["_dist"] = (pool["delta"] - target_delta).abs()

            # Only accept deltas within tolerance band
            tight_pool = pool[pool["_dist"] <= DELTA_TOLERANCE]
            if tight_pool.empty:
                # Widen within the DTE-filtered pool (NOT the full chain)
                pool = dte_filtered_pool.dropna(subset=["delta"])
                if direction == "put":
                    pool["_dist"] = (pool["delta"].abs() - target_delta).abs()
                else:
                    pool["_dist"] = (pool["delta"] - target_delta).abs()
            else:
                pool = tight_pool

            if pool.empty:
                return None

            best = pool.loc[pool["_dist"].idxmin()]
        else:
            # No Greeks — pick the strike closest to the orchestrator's suggestion
            ref_strike = decision.strike or dte_filtered_pool["strike"].median()
            dte_filtered_pool["_dist"] = (dte_filtered_pool["strike"] - ref_strike).abs()
            best = dte_filtered_pool.loc[dte_filtered_pool["_dist"].idxmin()]

        def _safe(val):
            return round(float(val), 5) if pd.notna(val) else None

        return {
            "symbol":     best["symbol"],
            "strike":     float(best["strike"]),
            "expiry":     best["expiry"] if isinstance(best["expiry"], date) else None,
            "dte":        int(best["dte"]),
            "midpoint":   round(float(best["midpoint"]), 2),
            "delta":      _safe(best.get("delta")),
            "gamma":      _safe(best.get("gamma")),
            "theta":      _safe(best.get("theta")),
            "vega":       _safe(best.get("vega")),
            "spread_pct": round(float(best.get("spread_pct", 1.0)), 3),
        }

    # ── Position sizing ───────────────────────────────────────────────────────

    def _size_contracts(
        self, midpoint: float, portfolio_value: float, size_multiplier: float = 1.0
    ) -> int:
        """
        Calculate contract count such that total cost ≤ MAX_POSITION_PCT × size_multiplier.
        size_multiplier < 1.0 in elevated volatility regime (reduces position size).
        Each contract = midpoint × 100 shares.
        Returns 0 if even 1 contract exceeds the limit.
        """
        effective_pct = config.MAX_POSITION_PCT * max(0.0, min(1.0, size_multiplier))
        max_spend = portfolio_value * effective_pct
        cost_per_contract = midpoint * 100
        if cost_per_contract == 0:
            return 0
        contracts = int(max_spend // cost_per_contract)
        return max(0, min(contracts, MAX_CONTRACTS))

    # ── Order placement ───────────────────────────────────────────────────────

    def _place_order(self, symbol: str, contracts: int, limit_price: float | None = None) -> str | None:
        try:
            order = self._alpaca.place_option_order(symbol=symbol, qty=contracts, side="buy",
                                                    limit_price=limit_price)
            return str(order.id)
        except Exception as e:
            logger.error(f"[ExecutionAgent] Order failed for {symbol}: {e}")
            return None
