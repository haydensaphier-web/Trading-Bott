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


# ──────────────────────────────────────────────────────────────────────────────
# C2 — Intraday momentum confirmation
# ──────────────────────────────────────────────────────────────────────────────

def test_intraday_momentum_agrees_call():
    from main import _intraday_momentum_agrees
    # Last 4 bars trending up → agrees with buy_call
    import pandas as pd
    bars = pd.DataFrame({
        "close": [100.0, 101.0, 102.0, 103.0],
        "open":  [99.5,  100.5, 101.0, 102.0],
    })
    assert _intraday_momentum_agrees("buy_call", bars) is True


def test_intraday_momentum_agrees_put():
    from main import _intraday_momentum_agrees
    import pandas as pd
    bars = pd.DataFrame({
        "close": [103.0, 102.0, 101.0, 100.0],
        "open":  [104.0, 103.5, 102.5, 101.0],
    })
    assert _intraday_momentum_agrees("buy_put", bars) is True


def test_intraday_momentum_disagrees():
    from main import _intraday_momentum_agrees
    import pandas as pd
    # Price falling → disagrees with buy_call
    bars = pd.DataFrame({
        "close": [103.0, 102.0, 101.0, 100.0],
        "open":  [104.0, 103.5, 102.5, 101.0],
    })
    assert _intraday_momentum_agrees("buy_call", bars) is False


def test_intraday_momentum_none_returns_true():
    from main import _intraday_momentum_agrees
    # None bars → don't block (intraday data unavailable is non-fatal)
    assert _intraday_momentum_agrees("buy_call", None) is True
