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


def test_price_history_is_bounded():
    import collections
    from agents.risk_manager import RiskManagementAgent
    # Access the class-level defaultdict
    history = RiskManagementAgent._price_history
    assert isinstance(history, collections.defaultdict)
    # Trigger key creation
    history["TESTBOUND"].append({"price": 1.0})
    val = history["TESTBOUND"]
    assert isinstance(val, collections.deque), f"Expected deque, got {type(val)}"
    assert val.maxlen == 48
    # Cleanup
    del history["TESTBOUND"]


def test_account_snapshot_fields():
    from broker.alpaca_client import AccountSnapshot
    snap = AccountSnapshot(portfolio_value=10000.0, buying_power=5000.0, open_position_count=3)
    assert snap.portfolio_value == 10000.0
    assert snap.buying_power == 5000.0
    assert snap.open_position_count == 3
