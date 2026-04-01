from zoneinfo import ZoneInfo


def test_et_is_new_york():
    from config import ET
    assert ET == ZoneInfo("America/New_York")
