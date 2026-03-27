"""
Options Signals Agent
=====================
Analyzes the live options chain and outputs a directional signal for single-leg
options trading (buy_call | buy_put | skip). No spreads — single leg only.

Signals computed:
  - IV rank: current implied vol vs stock's own historical volatility (relative, not absolute)
  - Put/call OI ratio: >1.3 = heavy put buying (bearish hedging → contrarian bull)
  - Max pain: price gravitates toward max pain at expiry
  - Delta-targeted strike: pick closest to 0.35 delta for risk/reward balance
  - IV skew: asymmetry between call IV and put IV indicates market lean

IV gate logic (direction-aware):
  - Calls: high IV = overpaying for premium, IV crush on any stall → strict gate
  - Puts: high IV often coincides with fear/selloffs, the move may justify the premium → lenient gate
"""

from datetime import date, timedelta
from typing import Literal, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from data.market_data import yang_zhang_rv
from utils.logger import get_logger

logger = get_logger(__name__)

# Target delta for single-leg directional options (0.35 = slightly OTM)
TARGET_DELTA = 0.35

# IV rank bands — direction-aware thresholds
IV_RANK_HIGH_CALL = 75.0  # calls: strict — buying calls in high IV = overpaying, IV crush risk
IV_RANK_HIGH_PUT  = 90.0  # puts: lenient — high IV = fear = puts move with you
IV_RANK_MEDIUM    = 50.0  # 50+: elevated IV — require stronger directional signal


class OptionsSignal(BaseModel):
    ticker: str
    strategy: Literal["buy_call", "buy_put", "skip"]
    iv_rank: float = Field(ge=0.0, le=100.0)
    current_iv: Optional[float] = None    # current ATM implied volatility (annualized decimal)
    historical_vol: Optional[float] = None # realized volatility from price history (annualized decimal)
    iv_hv_ratio: Optional[float] = None   # current_iv / historical_vol — >1.0 = IV premium (expensive)
    max_pain: Optional[float] = None
    suggested_strike: Optional[float] = None
    expiry: Optional[date] = None
    put_call_ratio: Optional[float] = None
    # Real Greeks from Alpaca snapshots (None if outside market hours)
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    iv_skew: Optional[float] = None   # put ATM IV - call ATM IV (positive = put skew = bearish)
    iv_cheap: bool = False  # VRP ratio < 1.0 — options cheap vs realized vol (favorable for buying)
    iv_rich: bool = False   # VRP ratio > 1.50 — options very expensive vs realized vol (headwind for buyers)
    vrp_ratio: Optional[float] = None   # IV / Yang-Zhang RV (Volatility Risk Premium ratio)
    vrp_signal: str = "neutral"         # "cheap" (<1.0) | "neutral" (1.0–1.3) | "expensive" (1.3–1.5) | "very_expensive" (>1.5)
    reasoning: str = ""


class OptionsSignalsAgent:
    def run(
        self,
        ticker: str,
        chain: pd.DataFrame,
        current_price: float,
        ohlcv: Optional[pd.DataFrame] = None,
    ) -> OptionsSignal:
        if chain.empty:
            logger.warning(f"[OptionsSignalsAgent] {ticker}: empty options chain, skipping")
            return OptionsSignal(
                ticker=ticker,
                strategy="skip",
                iv_rank=0.0,
                reasoning="No options chain data available",
            )

        calls = chain[chain["type"] == "call"]
        puts  = chain[chain["type"] == "put"]

        has_greeks = chain["delta"].notna().any()

        # Compute historical volatility from price data
        hv = self._compute_historical_vol(ohlcv) if ohlcv is not None else None

        # Current ATM implied volatility
        current_iv = self._get_atm_iv(chain, calls, current_price)

        # IV rank: compare current IV to the stock's own historical vol
        iv_rank = self._compute_iv_rank(current_iv, hv)

        # IV/HV ratio: how much premium the market is charging over realized vol
        iv_hv_ratio = round(current_iv / hv, 2) if (current_iv and hv and hv > 0) else None

        # VRP ratio: IV / Yang-Zhang RV — same denominator since hv is now YZ-based
        vrp_ratio = iv_hv_ratio  # already IV/RV with YZ estimator
        if vrp_ratio is not None:
            if vrp_ratio >= 1.5:
                vrp_signal = "very_expensive"
            elif vrp_ratio >= 1.3:
                vrp_signal = "expensive"
            elif vrp_ratio >= 1.0:
                vrp_signal = "neutral"
            else:
                vrp_signal = "cheap"
        else:
            vrp_signal = "neutral"

        iv_skew  = self._compute_iv_skew(calls, puts, current_price)
        pc_ratio = self._compute_pc_ratio(calls, puts)
        max_pain = self._compute_max_pain(chain, current_price)
        expiry   = self._pick_expiry(chain)

        strategy, reasoning = self._select_strategy(
            iv_rank=iv_rank,
            iv_hv_ratio=iv_hv_ratio,
            iv_skew=iv_skew,
            pc_ratio=pc_ratio,
            max_pain=max_pain,
            current_price=current_price,
        )

        suggested_strike, best_delta, best_gamma, best_theta, best_vega = (
            self._pick_strike(calls, puts, current_price, strategy, has_greeks)
        )

        if has_greeks and best_delta is not None:
            reasoning += (
                f" | Greeks: Δ={best_delta:+.3f} Γ={best_gamma:.4f} "
                f"Θ={best_theta:+.3f} ν={best_vega:.3f}"
            )

        if iv_skew is not None:
            skew_label = f"+{iv_skew:.1%} (put-heavy)" if iv_skew > 0.02 else (
                f"{iv_skew:.1%} (call-heavy)" if iv_skew < -0.02 else "neutral"
            )
            reasoning += f" | IV skew: {skew_label}"

        # IV cheapness/richness flags — buyer perspective (IV vs Yang-Zhang RV)
        iv_cheap = (iv_hv_ratio < 1.00) if iv_hv_ratio is not None else False
        iv_rich  = (iv_hv_ratio > 1.50) if iv_hv_ratio is not None else False

        signal = OptionsSignal(
            ticker=ticker,
            strategy=strategy,
            iv_rank=round(iv_rank, 1),
            current_iv=round(current_iv, 4) if current_iv else None,
            historical_vol=round(hv, 4) if hv else None,
            iv_hv_ratio=iv_hv_ratio,
            max_pain=max_pain,
            suggested_strike=suggested_strike,
            expiry=expiry,
            put_call_ratio=pc_ratio,
            delta=best_delta,
            gamma=best_gamma,
            theta=best_theta,
            vega=best_vega,
            iv_skew=iv_skew,
            iv_cheap=iv_cheap,
            iv_rich=iv_rich,
            vrp_ratio=vrp_ratio,
            vrp_signal=vrp_signal,
            reasoning=reasoning,
        )
        iv_label = f"IV={current_iv:.0%}" if current_iv else "IV=N/A"
        hv_label = f"RV={hv:.0%}" if hv else "RV=N/A"
        ratio_label = f"IV/RV={iv_hv_ratio:.2f}(vrp={vrp_signal})" if iv_hv_ratio else "IV/RV=N/A"
        logger.info(
            f"[OptionsSignalsAgent] {ticker}: {strategy} | IV rank={iv_rank:.1f} | "
            f"{iv_label} | {hv_label} | {ratio_label} | "
            f"PC={pc_ratio:.2f}" + (f" | Δ={best_delta:+.3f}" if best_delta is not None else " | no Greeks")
            + (f" | skew={iv_skew:+.2%}" if iv_skew is not None else "")
        )
        return signal

    # ── Private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _compute_historical_vol(ohlcv: pd.DataFrame, window: int = 20) -> Optional[float]:
        """
        Compute annualized realized volatility using Yang-Zhang estimator (preferred).
        Yang-Zhang is 14× more efficient than close-to-close — uses O/H/L/C.
        Falls back to close-to-close if open/high/low columns are unavailable.
        """
        if ohlcv is None or len(ohlcv) < window + 2:
            return None
        # Yang-Zhang path (preferred — uses full OHLC)
        required = {"open", "high", "low", "close"}
        if required.issubset(ohlcv.columns):
            yz_series = yang_zhang_rv(
                ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"],
                window=window,
            )
            latest = float(yz_series.iloc[-1])
            return latest if latest > 0 else None
        # Fallback: close-to-close
        closes = ohlcv["close"].dropna()
        if len(closes) < window + 1:
            return None
        log_returns = np.log(closes / closes.shift(1)).dropna()
        if len(log_returns) < window:
            return None
        hv = float(log_returns.tail(window).std() * np.sqrt(252))
        return hv if hv > 0 else None

    @staticmethod
    def _get_atm_iv(chain: pd.DataFrame, calls: pd.DataFrame, current_price: float) -> Optional[float]:
        """Extract current ATM implied volatility from the options chain."""
        # ATM selection: nearest 2 strikes by distance to current price
        strike_dist = (calls["strike"] - current_price).abs()
        atm_calls = calls[strike_dist <= strike_dist.nsmallest(2).max()]
        if atm_calls.empty:
            # Ultimate fallback: single nearest strike
            atm_calls = calls.iloc[[strike_dist.idxmin()]]
        atm_iv = atm_calls["iv"].dropna()
        if not atm_iv.empty:
            return float(atm_iv.mean())
        # Fallback: chain-wide median IV
        chain_iv = chain["iv"].dropna()
        if not chain_iv.empty:
            return float(chain_iv.median())
        return None

    @staticmethod
    def _compute_iv_rank(current_iv: Optional[float], hv: Optional[float]) -> float:
        """
        IV rank relative to the stock's own historical volatility.

        Method: IV/HV ratio mapped to a 0-100 rank.
          - IV/HV = 0.8 → rank ~25 (IV below realized vol — options are cheap)
          - IV/HV = 1.0 → rank ~40 (IV = realized vol — fairly priced)
          - IV/HV = 1.3 → rank ~60 (moderate IV premium)
          - IV/HV = 1.6 → rank ~75 (elevated IV premium)
          - IV/HV = 2.0 → rank ~90 (very expensive — likely pre-earnings or panic)

        This is stock-relative: a 60% IV on NVDA (which normally trades at 50% HV)
        gets a very different rank than 60% IV on JNJ (which normally trades at 15% HV).

        Fallback: if no HV available, use absolute IV with a wide range.
        """
        if current_iv is not None and hv is not None and hv > 0:
            ratio = current_iv / hv
            # Clamp ratio to [0.6, 2.5] BEFORE applying the formula so that
            # ratios outside the range still land on 0 or 100 respectively,
            # while ratios inside the range retain full granularity.
            ratio_clamped = min(2.5, max(0.6, ratio))
            rank = (ratio_clamped - 0.6) / 1.9 * 100
            # rank is now naturally in [0, 100], no clamping needed
            return round(rank, 1)

        # Fallback: absolute IV proxy (wide range for diverse stock types)
        if current_iv is not None:
            return min(100.0, max(0.0, (current_iv - 0.15) / 0.70 * 100))

        return 50.0  # unknown — assume neutral

    def _compute_iv_skew(
        self,
        calls: pd.DataFrame,
        puts: pd.DataFrame,
        current_price: float,
    ) -> Optional[float]:
        """
        ATM IV skew = ATM put IV - ATM call IV.
        Positive (put IV > call IV) = bearish market lean (fear-driven).
        Negative (call IV > put IV) = bullish/greedy lean (call demand).
        """
        # ATM selection: nearest 2 strikes by distance to current price
        call_dist = (calls["strike"] - current_price).abs()
        if not calls.empty:
            atm_calls_df = calls[call_dist <= call_dist.nsmallest(2).max()]
            if atm_calls_df.empty:
                atm_calls_df = calls.iloc[[call_dist.idxmin()]]
        else:
            atm_calls_df = calls
        atm_calls = atm_calls_df["iv"].dropna()

        put_dist = (puts["strike"] - current_price).abs()
        if not puts.empty:
            atm_puts_df = puts[put_dist <= put_dist.nsmallest(2).max()]
            if atm_puts_df.empty:
                atm_puts_df = puts.iloc[[put_dist.idxmin()]]
        else:
            atm_puts_df = puts
        atm_puts = atm_puts_df["iv"].dropna()

        if atm_calls.empty or atm_puts.empty:
            return None
        return round(float(atm_puts.mean() - atm_calls.mean()), 4)

    def _compute_pc_ratio(self, calls: pd.DataFrame, puts: pd.DataFrame) -> float:
        call_oi = calls["open_interest"].sum()
        put_oi  = puts["open_interest"].sum()
        return round(put_oi / call_oi, 2) if call_oi > 0 else 1.0

    def _pick_strike(
        self,
        calls: pd.DataFrame,
        puts: pd.DataFrame,
        current_price: float,
        strategy: str,
        has_greeks: bool,
    ) -> tuple:
        """
        Select best strike for the strategy direction.
        With Greeks: pick contract whose |delta| is closest to TARGET_DELTA (0.35).
        Without Greeks: fall back to nearest OTM strike.
        Returns (strike, delta, gamma, theta, vega).
        """
        if strategy == "buy_call":
            pool = calls[calls["strike"] >= current_price]
        elif strategy == "buy_put":
            pool = puts[puts["strike"] <= current_price]
        else:
            pool = calls  # skip — ATM reference only

        if pool.empty:
            fallback = round(current_price / 5) * 5
            return fallback, None, None, None, None

        if has_greeks and pool["delta"].notna().any():
            pool = pool.dropna(subset=["delta"]).copy()
            if strategy == "buy_put":
                pool["_delta_dist"] = (pool["delta"].abs() - TARGET_DELTA).abs()
            else:
                pool["_delta_dist"] = (pool["delta"] - TARGET_DELTA).abs()

            best = pool.loc[pool["_delta_dist"].idxmin()]
            return (
                float(best["strike"]),
                round(float(best["delta"]), 4),
                round(float(best["gamma"]), 5) if pd.notna(best.get("gamma")) else None,
                round(float(best["theta"]), 4) if pd.notna(best.get("theta")) else None,
                round(float(best["vega"]),  4) if pd.notna(best.get("vega"))  else None,
            )

        # No Greeks — use nearest OTM strike
        best = pool.iloc[(pool["strike"] - current_price).abs().argsort()[:1]]
        return float(best["strike"].values[0]), None, None, None, None

    def _compute_max_pain(self, chain: pd.DataFrame, current_price: float) -> Optional[float]:
        strikes = sorted(chain["strike"].unique())
        if not strikes:
            return None

        min_pain = float("inf")
        max_pain_strike = current_price

        for test_strike in strikes:
            calls = chain[chain["type"] == "call"]
            puts  = chain[chain["type"] == "put"]
            call_pain = ((test_strike - calls["strike"]).clip(lower=0) * calls["open_interest"]).sum()
            put_pain  = ((puts["strike"] - test_strike).clip(lower=0) * puts["open_interest"]).sum()
            total = call_pain + put_pain
            if total < min_pain:
                min_pain = total
                max_pain_strike = test_strike

        return float(max_pain_strike)

    def _pick_expiry(self, chain: pd.DataFrame) -> Optional[date]:
        """Pick expiry with highest open interest (most liquid) in the chain."""
        if "expiry" not in chain.columns or chain.empty:
            return date.today() + timedelta(days=14)
        # Prefer expiry with most open interest — better liquidity
        oi_by_expiry = chain.groupby("expiry")["open_interest"].sum()
        if not oi_by_expiry.empty:
            return oi_by_expiry.idxmax()
        expiries = sorted(chain["expiry"].unique())
        return expiries[0] if expiries else None

    def _select_strategy(
        self,
        iv_rank: float,
        iv_hv_ratio: Optional[float],
        iv_skew: Optional[float],
        pc_ratio: float,
        max_pain: Optional[float],
        current_price: float,
    ) -> tuple[str, str]:
        """
        Determine directional strategy for single-leg options.
        Returns (strategy, reasoning) where strategy is buy_call | buy_put | skip.

        IV gate is direction-aware:
          - Calls: strict IV gate — high IV = overpaying for premium, IV crush on stall
          - Puts: lenient IV gate — high IV often coincides with fear/selloffs,
            the move typically justifies the premium (IV and direction align)

        Signal hierarchy:
          1. IV gate (direction-aware) — applied AFTER direction is determined
          2. P/C ratio extremes → contrarian signal
          3. Max pain gravity → price gravitates toward max pain
          4. IV skew → asymmetric demand shows institutional lean
          5. No clear signal → skip
        """
        # ── Determine raw directional signal first, then apply IV gate ────────

        # ── Signal 1: Put/call ratio extremes (contrarian) ────────────────────
        if pc_ratio > 1.5:
            direction = "buy_call"
            reason = (
                f"P/C ratio {pc_ratio:.2f} — extreme put-heavy positioning "
                f"signals potential capitulation / short squeeze"
            )
        elif pc_ratio < 0.60:
            direction = "buy_put"
            reason = (
                f"P/C ratio {pc_ratio:.2f} — dangerously bullish positioning, "
                f"complacency risk — contrarian put signal"
            )
        # ── Signal 2: Max pain gravity ────────────────────────────────────────
        elif max_pain and current_price < max_pain * 0.97:
            direction = "buy_call"
            reason = (
                f"Price ${current_price:.2f} is {(max_pain/current_price-1):.1%} below "
                f"max pain ${max_pain:.2f} — gravitational pull toward max pain (bullish)"
            )
        elif max_pain and current_price > max_pain * 1.03:
            direction = "buy_put"
            reason = (
                f"Price ${current_price:.2f} is {(current_price/max_pain-1):.1%} above "
                f"max pain ${max_pain:.2f} — gravitational pull toward max pain (bearish)"
            )
        # ── Signal 3: Moderate P/C with IV skew confirmation ──────────────────
        elif iv_skew is not None and pc_ratio > 1.20 and iv_skew > 0.03:
            direction = "buy_call"
            reason = (
                f"Elevated P/C {pc_ratio:.2f} + positive IV skew {iv_skew:+.2%} "
                f"(puts priced up) — fear-driven hedging, contrarian bull"
            )
        elif iv_skew is not None and pc_ratio < 0.75 and iv_skew < -0.03:
            direction = "buy_put"
            reason = (
                f"Low P/C {pc_ratio:.2f} + negative IV skew {iv_skew:+.2%} "
                f"(calls priced up) — greed-driven call buying, contrarian bear"
            )
        else:
            return "skip", "No strong single-leg options signal from chain structure"

        # ── Apply direction-aware IV gate ─────────────────────────────────────
        # Calls: strict — high IV means you're overpaying, IV crush kills you on stall
        # Puts: lenient — high IV = fear = puts move with the selloff, premium is justified
        if direction == "buy_call":
            iv_gate = IV_RANK_HIGH_CALL
            if iv_rank > iv_gate:
                return "skip", (
                    f"IV rank {iv_rank:.0f} > {iv_gate:.0f} (call gate) — "
                    f"premium too expensive for calls"
                    + (f" (IV/HV={iv_hv_ratio:.2f})" if iv_hv_ratio else "")
                    + f". Raw signal: {reason}"
                )
        else:  # buy_put
            iv_gate = IV_RANK_HIGH_PUT
            if iv_rank > iv_gate:
                return "skip", (
                    f"IV rank {iv_rank:.0f} > {iv_gate:.0f} (put gate) — "
                    f"even for puts, IV is extremely elevated"
                    + (f" (IV/HV={iv_hv_ratio:.2f})" if iv_hv_ratio else "")
                    + f". Raw signal: {reason}"
                )

        # IV/HV ratio enrichment for reasoning
        if iv_hv_ratio is not None:
            if iv_hv_ratio < 1.0:
                reason += f" | IV/HV={iv_hv_ratio:.2f} (options cheap vs realized vol)"
            elif iv_hv_ratio < 1.3:
                reason += f" | IV/HV={iv_hv_ratio:.2f} (fairly priced)"
            else:
                reason += f" | IV/HV={iv_hv_ratio:.2f} (IV premium elevated)"

        return direction, reason
