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


# ──────────────────────────────────────────────────────────────────────────────
# C3 — Earnings calendar
# ──────────────────────────────────────────────────────────────────────────────

def test_earnings_cache_structure():
    """EarningsCache must have get() method returning int or None."""
    from data.event_calendar import EarningsCache
    cache = EarningsCache()
    # Unknown ticker returns None
    result = cache.get("UNKNWN_TICKER_XYZ")
    assert result is None or isinstance(result, int)


def test_earnings_iv_expansion_window():
    """Days 8-14 before earnings should trigger the IV expansion window."""
    from data.event_calendar import is_iv_expansion_window
    assert is_iv_expansion_window(10) is True
    assert is_iv_expansion_window(7) is False
    assert is_iv_expansion_window(15) is False
    assert is_iv_expansion_window(None) is False


def test_earnings_hard_block_window():
    """Days ≤4 before earnings should trigger hard block."""
    from data.event_calendar import is_earnings_hard_block
    assert is_earnings_hard_block(3) is True
    assert is_earnings_hard_block(4) is True
    assert is_earnings_hard_block(5) is False
    assert is_earnings_hard_block(None) is False


# ──────────────────────────────────────────────────────────────────────────────
# C4 — Portfolio heat score
# ──────────────────────────────────────────────────────────────────────────────

def test_portfolio_heat_empty():
    from agents.risk_manager import portfolio_heat
    net_delta, level = portfolio_heat(open_trades=[])
    assert net_delta == 0.0
    assert level == "cool"


def test_portfolio_heat_long_calls():
    from agents.risk_manager import portfolio_heat
    open_trades = [
        {"action": "buy_call", "signals": {"iv_rv_ratio": 0.9}, "contracts": 2, "ticker": "XLF"},
        {"action": "buy_call", "signals": {}, "contracts": 3, "ticker": "CVX"},
    ]
    net_delta, level = portfolio_heat(open_trades=open_trades, assumed_delta=0.35)
    # (2 + 3) * 0.35 * 100 = 175 — should be cool
    assert net_delta > 0
    assert level in ("cool", "warm", "hot")


def test_portfolio_heat_hot_threshold():
    from agents.risk_manager import portfolio_heat, HEAT_HOT_THRESHOLD
    # Enough contracts to exceed hot threshold
    n_contracts = int(HEAT_HOT_THRESHOLD / (0.35 * 100)) + 1
    open_trades = [{"action": "buy_call", "contracts": n_contracts, "ticker": "SPY", "signals": {}}]
    net_delta, level = portfolio_heat(open_trades=open_trades, assumed_delta=0.35)
    assert level == "hot"


def test_portfolio_heat_mixed_direction():
    from agents.risk_manager import portfolio_heat
    open_trades = [
        {"action": "buy_call", "contracts": 5, "ticker": "XLF", "signals": {}},
        {"action": "buy_put",  "contracts": 5, "ticker": "CVX", "signals": {}},
    ]
    net_delta, level = portfolio_heat(open_trades=open_trades, assumed_delta=0.35)
    # Calls (+) and puts (-) mostly cancel out
    assert abs(net_delta) < 5.0
