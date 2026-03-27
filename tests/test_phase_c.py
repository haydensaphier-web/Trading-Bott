"""Phase C unit tests."""
import pytest


# ──────────────────────────────────────────────────────────────────────────────
# C1 — VIX term structure score
# ──────────────────────────────────────────────────────────────────────────────

def test_vix_term_score_backwardation_penalizes_calls():
    from agents.quant_signal import _vix_term_structure_score_delta
    # Backwardation + buying call = penalty
    delta = _vix_term_structure_score_delta(
        direction="buy_call", term_structure="backwardation", vix9d_ratio=1.12
    )
    assert delta == -2


def test_vix_term_score_backwardation_penalizes_puts_less():
    from agents.quant_signal import _vix_term_structure_score_delta
    # Backwardation + buying put = 0 (fear spike helps puts directionally)
    delta = _vix_term_structure_score_delta(
        direction="buy_put", term_structure="backwardation", vix9d_ratio=1.12
    )
    assert delta == 0


def test_vix_term_score_contango_neutral():
    from agents.quant_signal import _vix_term_structure_score_delta
    delta = _vix_term_structure_score_delta(
        direction="buy_call", term_structure="contango", vix9d_ratio=0.92
    )
    assert delta == 0


def test_vix_term_score_unknown_neutral():
    from agents.quant_signal import _vix_term_structure_score_delta
    delta = _vix_term_structure_score_delta(
        direction="buy_call", term_structure="unknown", vix9d_ratio=0.0
    )
    assert delta == 0
