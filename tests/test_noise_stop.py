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
