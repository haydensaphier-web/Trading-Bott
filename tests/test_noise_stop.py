"""Tests for multi-confirmation noise stop filter."""
from agents.position_monitor import NOISE_STOP_UNDERLYING_THRESHOLD, NOISE_STOP_CONFIRM_CHECKS


def test_constants_exist_and_are_sensible():
    """Module-level gate constants must exist with expected defaults."""
    assert NOISE_STOP_UNDERLYING_THRESHOLD == 10
    assert NOISE_STOP_CONFIRM_CHECKS == 2


def test_below_floor_count_attr_exists():
    """SmartPositionMonitor must have _below_floor_count class-level dict."""
    from agents.position_monitor import SmartPositionMonitor
    assert hasattr(SmartPositionMonitor, "_below_floor_count")
    assert isinstance(SmartPositionMonitor._below_floor_count, dict)


from unittest.mock import patch, MagicMock


def _fresh_monitor():
    """Return a SmartPositionMonitor with all class-level state cleared."""
    from agents.position_monitor import SmartPositionMonitor
    mon = SmartPositionMonitor()
    mon._price_history.clear()
    mon._underlying_history.clear()
    mon._peak_pnl.clear()
    mon._peak_underlying.clear()
    mon._below_floor_count.clear()
    return mon


def _make_pos(symbol="AAPL260417C00200000", pnl_pct=-0.22, current_price=0.78, entry_price=1.00):
    pos = MagicMock()
    pos.symbol = symbol
    pos.unrealized_plpc = pnl_pct
    pos.current_price = current_price
    pos.avg_entry_price = entry_price
    return pos


def _make_ctx(direction="call", underlying_now=95.0, underlying_entry=100.0):
    return {
        "direction": direction,
        "underlying_entry_price": underlying_entry,
        "entry_delta": 0.35,
        "entry_theta": -0.01,
        "entry_option_price": 1.00,
        "entry_time": None,
    }


def test_counter_increments_when_below_floor():
    """_below_floor_count must be 1 after one check below the stop floor."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        mon.evaluate_position(pos, ctx)

    assert mon._below_floor_count[sym] == 1


def test_counter_resets_on_recovery():
    """When position recovers above the floor, _below_floor_count must reset to 0."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    pos_down = _make_pos(symbol=sym, pnl_pct=-0.22)
    pos_up   = _make_pos(symbol=sym, pnl_pct=-0.05)  # above -0.20 floor

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        mon.evaluate_position(pos_down, ctx)
        assert mon._below_floor_count[sym] == 1
        mon.evaluate_position(pos_up, ctx)
        assert mon._below_floor_count[sym] == 0


def test_counter_cleaned_up_in_evaluate_all():
    """evaluate_all must remove _below_floor_count entry for closed positions."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    mon._below_floor_count[sym] = 1  # simulate an in-progress count

    entry_store = MagicMock()
    entry_store.read.return_value = None
    mon.evaluate_all([], entry_store)

    assert sym not in mon._below_floor_count


def test_single_check_below_floor_holds():
    """First check below stop floor must NOT stop — Gate 3 needs 2 consecutive."""
    mon = _fresh_monitor()
    pos = _make_pos(pnl_pct=-0.22)
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)  # underlying down 5% vs call

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        sig = mon.evaluate_position(pos, ctx)

    assert sig.action == "hold", f"Expected hold on first check, got {sig.action}: {sig.reasoning}"


def test_two_consecutive_checks_with_broken_underlying_stops():
    """Two consecutive checks below floor with underlying broken must fire stop."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        sig1 = mon.evaluate_position(pos, ctx)
        sig2 = mon.evaluate_position(pos, ctx)

    assert sig1.action == "hold", f"First check should hold: {sig1.reasoning}"
    assert sig2.action == "stop",  f"Second check should stop: {sig2.reasoning}"
    assert sig2.exit_reason == "stop_loss"


def test_gate2_suppresses_stop_when_underlying_strong():
    """Gate 2: stop must not fire when underlying is still moving in thesis direction."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)
    # underlying UP 3% — call thesis intact; option drop is IV/spread noise
    ctx = _make_ctx(underlying_now=103.0, underlying_entry=100.0)

    with patch.object(mon, "_get_underlying_price", return_value=103.0):
        sig1 = mon.evaluate_position(pos, ctx)
        sig2 = mon.evaluate_position(pos, ctx)

    assert sig1.action == "hold", f"First check should hold: {sig1.reasoning}"
    assert sig2.action == "hold", f"Gate 2 should suppress stop (underlying strong): {sig2.reasoning}"


def test_legacy_position_gate2_does_not_fire():
    """Legacy position (no entry_context) — underlying is None in thesis_components, Gate 2 not met."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    pos = _make_pos(symbol=sym, pnl_pct=-0.22)

    sig1 = mon.evaluate_position(pos, None)  # no entry context
    sig2 = mon.evaluate_position(pos, None)

    # With no context, thesis_components["underlying"] = None → Gate 2 not met → no stop
    assert sig1.action == "hold"
    assert sig2.action == "hold", f"Legacy position Gate 2 should not fire (underlying=None): {sig2.reasoning}"


def test_positive_acceleration_suppresses_stop():
    """Gate 3: stop must not fire when floor_count >= 2 but acceleration is positive (recovering)."""
    mon = _fresh_monitor()
    sym = "AAPL260417C00200000"
    ctx = _make_ctx(underlying_now=95.0, underlying_entry=100.0)

    # Three checks: P&L goes -0.22, -0.26, -0.22 — floor_count hits 2 on check 2,
    # but acceleration is POSITIVE on check 3 (recovering from -0.26 back to -0.22)
    pos1 = _make_pos(symbol=sym, pnl_pct=-0.22, current_price=0.78)
    pos2 = _make_pos(symbol=sym, pnl_pct=-0.26, current_price=0.74)
    pos3 = _make_pos(symbol=sym, pnl_pct=-0.22, current_price=0.78)

    with patch.object(mon, "_get_underlying_price", return_value=95.0):
        sig1 = mon.evaluate_position(pos1, ctx)
        sig2 = mon.evaluate_position(pos2, ctx)
        sig3 = mon.evaluate_position(pos3, ctx)

    # sig3: floor_count=3, Gate 2 broken, but acceleration > 0 (going -0.22→-0.26→-0.22 = recovering)
    assert sig3.action == "hold", f"Positive acceleration should suppress stop: {sig3.reasoning}"
