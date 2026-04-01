"""Tests for --recommend mode."""
from io import StringIO
from unittest.mock import MagicMock, patch


def _make_decision(ticker="NVDA", action="buy_call", score=0.73, reasoning="Strong momentum."):
    d = MagicMock()
    d.ticker = ticker
    d.action = action
    d.bull_bear_score = score
    d.reasoning = reasoning
    return d


def _make_result(
    ticker="NVDA",
    option_symbol="NVDA260417C00150000",
    strike=150.0,
    dte=16,
    premium_per_contract=245.0,
    delta=0.36,
    score=84.2,
):
    r = MagicMock()
    r.ticker = ticker
    r.option_symbol = option_symbol
    r.strike = strike
    r.dte = dte
    r.premium_per_contract = premium_per_contract
    r.delta = delta
    r.score = score
    return r


def test_print_recommendations_shows_top_pick():
    """Output must include ticker, action, conviction, score, and contract details."""
    from main import _print_recommendations
    candidates = [(_make_decision(), _make_result())]

    captured = StringIO()
    with patch("sys.stdout", captured):
        _print_recommendations(candidates, min_dte=14)

    out = captured.getvalue()
    assert "NVDA" in out
    assert "BUY CALL" in out
    assert "0.46" in out      # conviction = abs(0.73 - 0.50) * 2 = 0.46
    assert "84.2" in out
    assert "150" in out       # strike
    assert "16 DTE" in out
    assert "$2.45" in out     # premium per share = 245/100
    assert "0.36" in out      # delta
    assert "Strong momentum" in out


def test_print_recommendations_no_candidates():
    """When no candidates, output must say no candidates passed."""
    from main import _print_recommendations

    captured = StringIO()
    with patch("sys.stdout", captured):
        _print_recommendations([], min_dte=14)

    out = captured.getvalue()
    assert "No candidates" in out


def test_print_recommendations_truncates_long_reasoning():
    """Reasoning longer than 120 chars must be truncated with ellipsis."""
    from main import _print_recommendations
    long_reasoning = "X" * 200
    candidates = [(_make_decision(reasoning=long_reasoning), _make_result())]

    captured = StringIO()
    with patch("sys.stdout", captured):
        _print_recommendations(candidates, min_dte=14)

    out = captured.getvalue()
    assert "..." in out
    assert "X" * 121 not in out


def test_recommend_arg_parsed():
    """--recommend flag must be parsed to args.recommend=True."""
    import sys
    from unittest.mock import patch
    with patch("sys.argv", ["main.py", "--recommend"]):
        from main import parse_args
        args = parse_args()
    assert args.recommend is True
    assert args.min_dte == 14  # default


def test_min_dte_arg_parsed():
    """--min-dte 21 must parse to args.min_dte=21."""
    import sys
    from unittest.mock import patch
    with patch("sys.argv", ["main.py", "--recommend", "--min-dte", "21"]):
        from main import parse_args
        args = parse_args()
    assert args.min_dte == 21
