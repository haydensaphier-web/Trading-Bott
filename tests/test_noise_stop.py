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
