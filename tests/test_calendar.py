from datetime import date

import pandas as pd

from twrv.data.calendar import front_expiry, last_trading_day, parse_expiry


def test_parse_codes():
    assert parse_expiry("202612") == (2026, 12, "M", 3)
    assert parse_expiry("202612W1") == (2026, 12, "W", 1)
    assert parse_expiry("202612F2") == (2026, 12, "F", 2)


def test_monthly_is_third_wednesday():
    assert last_trading_day("202611") == date(2026, 11, 18)
    assert last_trading_day("202612") == date(2026, 12, 16)


def test_weekly_wednesday_and_friday_contracts():
    assert last_trading_day("202612W1") == date(2026, 12, 2)
    assert last_trading_day("202612F2") == date(2026, 12, 11)


def test_holiday_rolls_to_next_business_day():
    # the 4th Friday of December 2026 is Christmas Day (TAIFEX holiday) -> the next business day
    assert last_trading_day("202612F4") == date(2026, 12, 28)


def test_front_expiry_skips_contracts_expiring_on_the_trade_date():
    codes = ["202612W1", "202612F1", "202612W2"]
    assert front_expiry(codes, pd.Timestamp("2026-12-02")) == "202612F1"
