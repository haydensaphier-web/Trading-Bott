from zoneinfo import ZoneInfo


def test_et_is_new_york():
    from config import ET
    assert ET == ZoneInfo("America/New_York")


def test_parse_occ_ticker_basic():
    from utils.options import parse_occ_ticker
    assert parse_occ_ticker("AAPL240119C00185000") == "AAPL"

def test_parse_occ_ticker_long_ticker():
    from utils.options import parse_occ_ticker
    assert parse_occ_ticker("GOOGL240119P00140000") == "GOOGL"

def test_parse_occ_ticker_single_letter():
    from utils.options import parse_occ_ticker
    assert parse_occ_ticker("F240119C00012000") == "F"

def test_parse_occ_ticker_empty():
    from utils.options import parse_occ_ticker
    assert parse_occ_ticker("") == ""

def test_parse_occ_ticker_no_alpha_prefix():
    from utils.options import parse_occ_ticker
    assert parse_occ_ticker("123456") == ""
