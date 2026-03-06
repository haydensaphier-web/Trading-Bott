"""
Options Signals Agent
=====================
Analyzes the live options chain and outputs a directional signal for single-leg
options trading (buy_call | buy_put | skip). No spreads — single leg only.

Signals computed:
  - IV rank proxy: estimated from ATM implied volatility
  - Put/call OI ratio: >1.3 = heavy put buying (bearish hedging → contrarian bull)
  - Max pain: price gravitates toward max pain at expiry
  - Delta-targeted strike: pick closest to 0.35 delta for risk/reward balance
  - IV skew: asymmetry between call IV and put IV indicates market lean
"""

from datetime import date, timedelta
from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field
from utils.logger import get_logger

logger = get_logger(__name__)

# Target delta for single-leg directional options (0.35 = slightly OTM)
TARGET_DELTA = 0.35

# IV rank bands
IV_RANK_HIGH   = 80.0  # above this: premium too expensive to buy (orchestrator gates this)
IV_RANK_MEDIUM = 50.0  # 50-80: elevated IV — require stronger directional signal to trade


class OptionsSignal(BaseModel):
    ticker: str
    strategy: Literal["buy_call", "buy_put", "skip"]
    iv_rank: float = Field(ge=0.0, le=100.0)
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
    reasoning: str = ""


class OptionsSignalsAgent:
    def run(
        self,
        ticker: str,
        chain: pd.DataFrame,
        current_price: float,
        historical_iv: Optional[float] = None,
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

        iv_rank  = self._compute_iv_rank(chain, calls, current_price, historical_iv)
        iv_skew  = self._compute_iv_skew(calls, puts, current_price)
        pc_ratio = self._compute_pc_ratio(calls, puts)
        max_pain = self._compute_max_pain(chain, current_price)
        expiry   = self._pick_expiry(chain)

        strategy, reasoning = self._select_strategy(
            iv_rank=iv_rank,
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

        signal = OptionsSignal(
            ticker=ticker,
            strategy=strategy,
            iv_rank=round(iv_rank, 1),
            max_pain=max_pain,
            suggested_strike=suggested_strike,
            expiry=expiry,
            put_call_ratio=pc_ratio,
            delta=best_delta,
            gamma=best_gamma,
            theta=best_theta,
            vega=best_vega,
            iv_skew=iv_skew,
            reasoning=reasoning,
        )
        logger.info(
            f"[OptionsSignalsAgent] {ticker}: {strategy} | IV rank={iv_rank:.1f} | "
            f"PC={pc_ratio:.2f}" + (f" | Δ={best_delta:+.3f}" if best_delta is not None else " | no Greeks")
            + (f" | skew={iv_skew:+.2%}" if iv_skew is not None else "")
        )
        return signal

    # ── Private helpers ──────────────────────────────────────────────────────

    def _compute_iv_rank(
        self,
        chain: pd.DataFrame,
        calls: pd.DataFrame,
        current_price: float,
        historical_iv: Optional[float],
    ) -> float:
        """
        Estimate IV rank from ATM implied volatility.
        True IV rank = (current IV - 52w low) / (52w high - 52w low) * 100.
        Without historical data, we use ATM IV scaled to a percentile proxy:
          - 20% ATM IV ≈ rank 30 (low IV environment)
          - 35% ATM IV ≈ rank 55 (average)
          - 50%+ ATM IV ≈ rank 80+ (high IV, expensive premium)
        """
        if historical_iv is not None:
            return min(100.0, max(0.0, historical_iv))

        # Real IV from Alpaca option snapshots — ATM calls within 3%
        atm_calls = calls[abs(calls["strike"] - current_price) < current_price * 0.03]
        atm_iv = atm_calls["iv"].dropna()
        if not atm_iv.empty:
            iv_decimal = atm_iv.mean()   # e.g. 0.30 = 30% annual IV
            # Scale: typical equity IV range 15%–60%; map to 0–100 rank
            return min(100.0, max(0.0, (iv_decimal - 0.15) / 0.45 * 100))

        # Fallback: chain-wide median IV
        chain_iv = chain["iv"].dropna()
        if not chain_iv.empty:
            iv_decimal = chain_iv.median()
            return min(100.0, max(0.0, (iv_decimal - 0.15) / 0.45 * 100))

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
        atm_band = current_price * 0.03
        atm_calls = calls[abs(calls["strike"] - current_price) < atm_band]["iv"].dropna()
        atm_puts  = puts[abs(puts["strike"] - current_price) < atm_band]["iv"].dropna()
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
        if "expiry" not in chain.columns or chain.empty:
            return date.today() + timedelta(days=7)
        expiries = sorted(chain["expiry"].unique())
        return expiries[0] if expiries else None

    def _select_strategy(
        self,
        iv_rank: float,
        iv_skew: Optional[float],
        pc_ratio: float,
        max_pain: Optional[float],
        current_price: float,
    ) -> tuple[str, str]:
        """
        Determine directional strategy for single-leg options.
        Returns (strategy, reasoning) where strategy is buy_call | buy_put | skip.

        Signal hierarchy:
          1. IV too high → skip (buying into expensive premium is negative EV)
          2. P/C ratio extremes → contrarian signal (heavy put buying = capitulation → buy call)
          3. Max pain gravity → price tends to gravitate toward max pain at expiry
          4. IV skew → asymmetric demand shows institutional lean
          5. No clear signal → skip
        """
        # ── Gate 1: IV too expensive ──────────────────────────────────────────
        if iv_rank > IV_RANK_HIGH:
            return "skip", f"IV rank {iv_rank:.0f} > {IV_RANK_HIGH:.0f} — premium too expensive to buy"

        # ── Gate 2: Put/call ratio extremes (contrarian) ──────────────────────
        # High put OI means investors have been buying protection → capitulation risk
        # Low put OI means complacency → potential reversal risk
        if pc_ratio > 1.5:
            return "buy_call", (
                f"P/C ratio {pc_ratio:.2f} — extreme put-heavy positioning "
                f"signals potential capitulation / short squeeze"
            )
        if pc_ratio < 0.60:
            return "buy_put", (
                f"P/C ratio {pc_ratio:.2f} — dangerously bullish positioning, "
                f"complacency risk — contrarian put signal"
            )

        # ── Gate 3: Max pain gravity ──────────────────────────────────────────
        # Strong max pain pull: only signal if price is >2% from max pain
        if max_pain:
            if current_price < max_pain * 0.97:
                return "buy_call", (
                    f"Price ${current_price:.2f} is {(max_pain/current_price-1):.1%} below "
                    f"max pain ${max_pain:.2f} — gravitational pull toward max pain (bullish)"
                )
            if current_price > max_pain * 1.03:
                return "buy_put", (
                    f"Price ${current_price:.2f} is {(current_price/max_pain-1):.1%} above "
                    f"max pain ${max_pain:.2f} — gravitational pull toward max pain (bearish)"
                )

        # ── Gate 4: Moderate P/C with IV skew confirmation ───────────────────
        if iv_skew is not None:
            if pc_ratio > 1.20 and iv_skew > 0.03:
                return "buy_call", (
                    f"Elevated P/C {pc_ratio:.2f} + positive IV skew {iv_skew:+.2%} "
                    f"(puts priced up) — fear-driven hedging, contrarian bull"
                )
            if pc_ratio < 0.75 and iv_skew < -0.03:
                return "buy_put", (
                    f"Low P/C {pc_ratio:.2f} + negative IV skew {iv_skew:+.2%} "
                    f"(calls priced up) — greed-driven call buying, contrarian bear"
                )

        return "skip", "No strong single-leg options signal from chain structure"
