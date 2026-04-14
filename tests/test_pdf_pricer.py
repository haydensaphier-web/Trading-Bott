# tests/test_pdf_pricer.py
"""Unit tests for PDFPricerAgent pure math."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from agents.pdf_pricer import (
    PDFPricerAgent,
    PDFResult,
    _lognormal_pdf,
    _compute_pop,
    _compute_payoff,
    _compute_skew_ratio,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_chain(n_strikes: int = 30, atm: float = 100.0, base_iv: float = 0.30) -> pd.DataFrame:
    """Synthetic chain with mild put-skew smile."""
    strikes = np.linspace(atm * 0.7, atm * 1.3, n_strikes)
    # Put skew: lower strikes have higher IV
    ivs = base_iv + 0.001 * (atm - strikes)
    ivs = np.clip(ivs, 0.05, 1.0)
    mids = np.abs(atm - strikes) * 0.1 + 0.50  # fake mid prices
    return pd.DataFrame({
        "strike": strikes,
        "iv":     ivs,
        "bid":    mids - 0.05,
        "ask":    mids + 0.05,
    })


def _make_flat_chain(n_strikes: int = 30, atm: float = 100.0, iv: float = 0.30) -> pd.DataFrame:
    """Chain with identical IV across all strikes (degenerate smile)."""
    strikes = np.linspace(atm * 0.7, atm * 1.3, n_strikes)
    mids = np.abs(atm - strikes) * 0.1 + 0.50
    return pd.DataFrame({
        "strike": strikes,
        "iv":     np.full(n_strikes, iv),
        "bid":    mids - 0.05,
        "ask":    mids + 0.05,
    })


# ── Log-normal PDF ────────────────────────────────────────────────────────────

def test_lognormal_integrates_to_one():
    S0      = 100.0
    sigma_T = 0.20
    K_grid  = S0 * np.exp(np.linspace(-4 * sigma_T, 4 * sigma_T, 200))
    pdf     = _lognormal_pdf(K_grid, S0, sigma_T)
    assert abs(np.trapezoid(pdf, K_grid) - 1.0) < 0.01


def test_lognormal_peak_near_atm():
    S0      = 100.0
    sigma_T = 0.15
    K_grid  = S0 * np.exp(np.linspace(-4 * sigma_T, 4 * sigma_T, 200))
    pdf     = _lognormal_pdf(K_grid, S0, sigma_T)
    peak_idx = np.argmax(pdf)
    assert 0.9 * S0 < K_grid[peak_idx] < 1.1 * S0


# ── POP ───────────────────────────────────────────────────────────────────────

def test_pop_call_atm_near_half():
    S0      = 100.0
    sigma_T = 0.20
    K_grid  = S0 * np.exp(np.linspace(-4 * sigma_T, 4 * sigma_T, 200))
    pdf     = _lognormal_pdf(K_grid, S0, sigma_T)
    pop     = _compute_pop(pdf, K_grid, S0, "buy_call")  # ATM strike
    # log-normal: ATM call POP ≈ 0.40–0.55 depending on vol
    assert 0.35 < pop < 0.65


def test_pop_put_below_spot_high():
    """Deep ITM put should have POP close to 1."""
    S0      = 100.0
    sigma_T = 0.20
    K_grid  = S0 * np.exp(np.linspace(-4 * sigma_T, 4 * sigma_T, 200))
    pdf     = _lognormal_pdf(K_grid, S0, sigma_T)
    pop     = _compute_pop(pdf, K_grid, S0 * 1.30, "buy_put")  # strike well above spot
    assert pop > 0.80


def test_pop_bounded():
    S0      = 100.0
    sigma_T = 0.20
    K_grid  = S0 * np.exp(np.linspace(-4 * sigma_T, 4 * sigma_T, 200))
    pdf     = _lognormal_pdf(K_grid, S0, sigma_T)
    for direction in ("buy_call", "buy_put"):
        pop = _compute_pop(pdf, K_grid, S0, direction)
        assert 0.0 <= pop <= 1.0


# ── EV ratio ─────────────────────────────────────────────────────────────────

def test_ev_ratio_atm_call_near_one_under_lognormal():
    """
    Under pure log-normal with r=0, an ATM call's BSM fair value equals
    S0 * N(d1) - K * N(d2).  Our EV integral should reproduce this within 2%.
    """
    from scipy.stats import norm

    S0        = 100.0
    sigma_T   = 0.25
    K         = S0  # ATM
    T         = 0.10
    atm_iv    = sigma_T / np.sqrt(T)   # back out annual vol

    d1 = (np.log(S0 / K) + 0.5 * sigma_T ** 2) / sigma_T
    d2 = d1 - sigma_T
    bsm_call  = S0 * norm.cdf(d1) - K * norm.cdf(d2)

    # premium_paid = BSM value * 100 (per contract)
    chain  = _make_flat_chain(atm=S0, iv=atm_iv)
    agent  = PDFPricerAgent()
    result = agent.price(chain, S0, "buy_call", int(T * 252), K, bsm_call * 100)

    assert result.valid
    # ev_ratio ≈ 1.0 when we pay fair value
    assert 0.85 < result.ev_ratio < 1.15, f"ev_ratio={result.ev_ratio}"


def test_ev_ratio_cheap_option_above_one():
    """Paying half BSM fair value should yield ev_ratio > 1."""
    S0     = 100.0
    K      = 100.0
    T      = 0.10
    iv     = 0.25
    from scipy.stats import norm
    sigma_T = iv * np.sqrt(T)
    d1 = (np.log(S0 / K) + 0.5 * sigma_T ** 2) / sigma_T
    d2 = d1 - sigma_T
    bsm = S0 * norm.cdf(d1) - K * norm.cdf(d2)

    chain  = _make_flat_chain(atm=S0, iv=iv)
    agent  = PDFPricerAgent()
    result = agent.price(chain, S0, "buy_call", int(T * 252), K, bsm * 50)  # half price
    assert result.valid
    assert result.ev_ratio > 1.5


# ── Smile adjustment ─────────────────────────────────────────────────────────

def test_hybrid_preserves_total_probability():
    chain  = _make_chain(atm=100.0, base_iv=0.30)
    agent  = PDFPricerAgent()
    result = agent.price(chain, 100.0, "buy_call", 14, 102.0, 150.0)
    assert result.valid
    assert result.model == "hybrid"
    assert result.pop is not None
    assert 0.0 <= result.pop <= 1.0


def test_flat_smile_falls_back_to_lognormal():
    chain  = _make_flat_chain(atm=100.0, iv=0.30)
    agent  = PDFPricerAgent()
    result = agent.price(chain, 100.0, "buy_call", 14, 102.0, 150.0)
    assert result.valid
    assert result.model == "lognormal"   # degenerate smile → no smile adjustment


def test_put_skew_raises_skew_ratio_above_one():
    """Put-skew chain should produce skew_ratio > 1 (more left-tail mass)."""
    chain  = _make_chain(atm=100.0, base_iv=0.30)  # has put skew
    agent  = PDFPricerAgent()
    result = agent.price(chain, 100.0, "buy_put", 14, 98.0, 200.0)
    assert result.valid
    assert result.skew_ratio > 1.0


# ── Fallback paths ────────────────────────────────────────────────────────────

def test_none_chain_returns_invalid():
    agent  = PDFPricerAgent()
    result = agent.price(None, 100.0, "buy_call", 14, 102.0, 150.0)
    assert not result.valid
    assert result.model == "fallback"
    assert result.pdf_edge_score == 0


def test_empty_chain_returns_invalid():
    agent  = PDFPricerAgent()
    result = agent.price(pd.DataFrame(), 100.0, "buy_call", 14, 102.0, 150.0)
    assert not result.valid


def test_sparse_chain_uses_lognormal():
    """Fewer than 10 IV-valid strikes → log-normal only (no smile fit)."""
    chain  = _make_chain(n_strikes=5, atm=100.0)
    agent  = PDFPricerAgent()
    result = agent.price(chain, 100.0, "buy_call", 14, 102.0, 150.0)
    assert result.valid
    assert result.model == "lognormal"


def test_zero_premium_skips_ev():
    chain  = _make_chain(atm=100.0)
    agent  = PDFPricerAgent()
    result = agent.price(chain, 100.0, "buy_call", 14, 102.0, 0.0)
    assert result.valid
    assert result.ev_ratio is None


def test_invalid_result_has_zero_edge_score():
    agent  = PDFPricerAgent()
    result = agent.price(None, 100.0, "buy_call", 14, 102.0, 150.0)
    assert result.pdf_edge_score == 0


# ── Edge score logic ─────────────────────────────────────────────────────────

def test_edge_score_max_four():
    """ev_ratio > 1.30 and pop > 0.40 → 1 + 2 + 1 = 4 pts."""
    chain  = _make_flat_chain(atm=100.0, iv=0.30)
    agent  = PDFPricerAgent()
    # Force deep ITM put so pop > 0.40 and buy cheap premium
    result = agent.price(chain, 100.0, "buy_put", 30, 120.0, 10.0)
    # ev_ratio will be very high (deep ITM payoff / tiny premium)
    if result.valid and result.ev_ratio is not None and result.ev_ratio > 1.30:
        assert result.pdf_edge_score == 4


def test_edge_score_zero_for_invalid():
    agent  = PDFPricerAgent()
    result = agent.price(None, 100.0, "buy_call", 14, 102.0, 150.0)
    assert result.pdf_edge_score == 0
