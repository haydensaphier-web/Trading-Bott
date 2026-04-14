# agents/pdf_pricer.py
"""
Hybrid log-normal + smile-adjusted option price PDF pricer.

Computes expected value, probability of profit, and a Gate D edge score
for a specific option contract without making any external API calls.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_GRID_POINTS = 200
_SIGMA_RANGE  = 4.0   # grid spans ±4σ in log-space around current price


@dataclass
class PDFResult:
    valid: bool
    model: str                       # "hybrid" | "lognormal" | "fallback"
    pop: Optional[float] = None      # P(in-profit at expiry)
    ev_ratio: Optional[float] = None # E[payoff] / premium_paid — >1.0 = positive expectancy
    skew_ratio: Optional[float] = None  # left-tail / right-tail mass ratio; >1 = put-skew
    pdf_edge_score: int = 0          # 0–4 pts for Gate D
    model_warn: bool = False         # True if smile fit degraded or ev clamped


class PDFPricerAgent:
    """
    Stateless option PDF pricer.

    Usage:
        agent = PDFPricerAgent()
        result = agent.price(chain, current_price, "buy_call", dte=14,
                             strike=150.0, premium_paid=250.0)
        # premium_paid is dollars per contract (midpoint × 100)
    """

    def price(
        self,
        chain: pd.DataFrame,
        current_price: float,
        direction: str,
        dte: int,
        strike: float,
        premium_paid: float,
    ) -> PDFResult:
        """
        Price an option position using a hybrid PDF.

        Args:
            chain:         options chain DataFrame (columns: strike, iv, bid, ask)
            current_price: current underlying price
            direction:     "buy_call" or "buy_put"
            dte:           days to expiration of the target contract
            strike:        option strike price
            premium_paid:  option cost in dollars per contract (midpoint × 100)

        Returns:
            PDFResult — always returns, never raises.
        """
        try:
            return self._price_impl(
                chain, current_price, direction, dte, strike, premium_paid
            )
        except Exception as exc:
            logger.warning(
                f"[PDFPricer] {direction} K={strike}: unhandled error — {exc}"
            )
            return PDFResult(valid=False, model="fallback")

    # ── Internal implementation ───────────────────────────────────────────────

    def _price_impl(
        self,
        chain: pd.DataFrame,
        current_price: float,
        direction: str,
        dte: int,
        strike: float,
        premium_paid: float,
    ) -> PDFResult:
        atm_iv = self._get_atm_iv(chain, current_price)
        if atm_iv is None or atm_iv <= 0:
            logger.debug("[PDFPricer] ATM IV unavailable — skipping PDF")
            return PDFResult(valid=False, model="fallback")

        T       = max(dte, 1) / 252.0
        sigma_T = atm_iv * np.sqrt(T)

        # ── Grid: 200 log-spaced price points spanning ±4σ ───────────────────
        log_lo  = -_SIGMA_RANGE * sigma_T
        log_hi  =  _SIGMA_RANGE * sigma_T
        K_grid  = current_price * np.exp(np.linspace(log_lo, log_hi, _GRID_POINTS))

        # ── Step 1: log-normal spine ─────────────────────────────────────────
        pdf = _lognormal_pdf(K_grid, current_price, sigma_T)

        # ── Step 2: smile adjustment ─────────────────────────────────────────
        model      = "lognormal"
        model_warn = False
        coeffs     = self._fit_smile(chain)
        if coeffs is not None:
            try:
                iv_at_grid   = np.polyval(coeffs, K_grid)
                smile_delta  = iv_at_grid - atm_iv
                adjustment   = np.exp(smile_delta * np.sqrt(T))
                pdf_adjusted = pdf * adjustment
                total        = np.trapezoid(pdf_adjusted, K_grid)
                if total > 1e-12:
                    pdf   = pdf_adjusted / total
                    model = "hybrid"
                else:
                    model_warn = True
            except Exception:
                model_warn = True

        # ── Step 3: metrics ──────────────────────────────────────────────────
        pop = _compute_pop(pdf, K_grid, strike, direction)

        ev_ratio = None
        if premium_paid > 0:
            payoff     = _compute_payoff(K_grid, strike, direction)
            exp_payoff = float(np.trapezoid(payoff * pdf, K_grid))
            premium_ps = premium_paid / 100.0   # per-share (100 shares per contract)
            ev_ratio   = max(exp_payoff / premium_ps, 0.0)

        skew_ratio = _compute_skew_ratio(pdf, K_grid, current_price, sigma_T)

        # ── Gate D score ─────────────────────────────────────────────────────
        edge_score = 0
        if pop is not None and pop > 0.40:
            edge_score += 1
        if ev_ratio is not None and ev_ratio > 1.10:
            edge_score += 2
        if ev_ratio is not None and ev_ratio > 1.30:
            edge_score += 1   # stacks with the +2 above

        return PDFResult(
            valid          = True,
            model          = model,
            pop            = round(pop, 4)        if pop        is not None else None,
            ev_ratio       = round(ev_ratio, 4)   if ev_ratio   is not None else None,
            skew_ratio     = round(skew_ratio, 4) if skew_ratio is not None else None,
            pdf_edge_score = edge_score,
            model_warn     = model_warn,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _get_atm_iv(chain: pd.DataFrame, current_price: float) -> Optional[float]:
        if chain is None or chain.empty or "iv" not in chain.columns:
            return None
        valid = chain[chain["iv"].notna()].copy()
        if valid.empty:
            return None
        valid["_dist"] = (valid["strike"] - current_price).abs()
        row = valid.loc[valid["_dist"].idxmin()]
        iv  = float(row["iv"])
        return iv if iv > 0 else None

    @staticmethod
    def _fit_smile(chain: pd.DataFrame) -> Optional[np.ndarray]:
        """Fit quadratic IV(K) = aK² + bK + c. Returns coefficients or None."""
        if chain is None or chain.empty:
            return None
        valid = chain[chain["iv"].notna() & chain["strike"].notna()]
        if len(valid) < 10:
            return None
        strikes = valid["strike"].values.astype(float)
        ivs     = valid["iv"].values.astype(float)
        if np.std(ivs) < 1e-6:   # degenerate: all strikes same IV — no smile
            return None
        try:
            return np.polyfit(strikes, ivs, 2)
        except Exception:
            return None


# ── Module-level math helpers (pure functions, easy to unit-test) ─────────────

def _lognormal_pdf(K_grid: np.ndarray, S0: float, sigma_T: float) -> np.ndarray:
    """Risk-neutral log-normal PDF (r=0). Normalised over the provided grid."""
    mu   = np.log(S0) - 0.5 * sigma_T ** 2
    logK = np.log(K_grid)
    raw  = np.exp(-((logK - mu) ** 2) / (2 * sigma_T ** 2)) / (
        K_grid * sigma_T * np.sqrt(2 * np.pi)
    )
    total = np.trapezoid(raw, K_grid)
    return raw / total if total > 1e-12 else raw


def _compute_pop(
    pdf: np.ndarray,
    K_grid: np.ndarray,
    strike: float,
    direction: str,
) -> float:
    mask = K_grid > strike if direction == "buy_call" else K_grid < strike
    if not mask.any():
        return 0.0
    return float(np.clip(np.trapezoid(pdf[mask], K_grid[mask]), 0.0, 1.0))


def _compute_payoff(
    K_grid: np.ndarray,
    strike: float,
    direction: str,
) -> np.ndarray:
    if direction == "buy_call":
        return np.maximum(K_grid - strike, 0.0)
    return np.maximum(strike - K_grid, 0.0)


def _compute_skew_ratio(
    pdf: np.ndarray,
    K_grid: np.ndarray,
    S0: float,
    sigma_T: float,
) -> float:
    """Left-tail / right-tail mass outside ±1σ. >1 = put-skew market."""
    left_bound  = S0 * np.exp(-sigma_T)
    right_bound = S0 * np.exp( sigma_T)
    left_mask   = K_grid < left_bound
    right_mask  = K_grid > right_bound
    left_mass   = float(np.trapezoid(pdf[left_mask], K_grid[left_mask])) if left_mask.any()  else 0.0
    right_mass  = float(np.trapezoid(pdf[right_mask], K_grid[right_mask])) if right_mask.any() else 0.0
    return left_mass / right_mass if right_mass > 1e-10 else 1.0
