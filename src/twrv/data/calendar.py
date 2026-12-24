"""TXO contract calendar and time-to-expiry.

Expiry codes in the TAIFEX files:

* ``YYYYMM``    monthly contract, last trading day = 3rd Wednesday of the month
* ``YYYYMMWn``  Wednesday weekly, last trading day = n-th Wednesday (n != 3)
* ``YYYYMMFn``  Friday weekly,    last trading day = n-th Friday

Contracts stop trading at 13:30 on the last trading day and settle on the average
TAIEX of the last 30 minutes, so 13:30 is used as the expiry time. A last trading
day that falls on a market holiday is moved to the next business day (assumption,
checked against the data in ``tests/test_calendar.py`` for every contract that
expired inside the sample).
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

EXPIRY_TIME = pd.Timedelta(hours=13, minutes=30)
SECONDS_PER_YEAR = 365.0 * 24 * 3600

# Exchange holidays that can collide with an expiry near the sample period.
TW_MARKET_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2026, 12, 25),  # Constitution Day (restored as a holiday from 2025)
        date(2027, 1, 1),  # New Year's Day
    }
)

_CODE = re.compile(r"^(\d{4})(\d{2})(?:([WF])(\d))?$")


def parse_expiry(code: str) -> tuple[int, int, str, int]:
    m = _CODE.match(code)
    if not m:
        raise ValueError(f"unrecognised expiry code: {code!r}")
    y, mo, kind, n = int(m.group(1)), int(m.group(2)), m.group(3) or "M", int(m.group(4) or 3)
    return y, mo, kind, n


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def last_trading_day(code: str, holidays: frozenset[date] = TW_MARKET_HOLIDAYS) -> date:
    y, mo, kind, n = parse_expiry(code)
    d = nth_weekday(y, mo, 4 if kind == "F" else 2, n)
    while d.weekday() >= 5 or d in holidays:
        d += timedelta(days=1)
    return d


def expiry_timestamp(code: str) -> pd.Timestamp:
    return pd.Timestamp(last_trading_day(code)) + EXPIRY_TIME


def year_fraction(ts: pd.Series | pd.DatetimeIndex, expiry: pd.Series) -> np.ndarray:
    """ACT/365 time to expiry in years, measured from the middle of each one-minute bar."""
    mid = pd.to_datetime(ts) + pd.Timedelta(seconds=30)
    exp_ts = pd.to_datetime(expiry)
    return (exp_ts.to_numpy() - mid.to_numpy()) / np.timedelta64(1, "s") / SECONDS_PER_YEAR


def front_expiry(codes: list[str], trade_date: pd.Timestamp) -> str | None:
    """Nearest contract whose last trading day is strictly after ``trade_date``.

    Contracts expiring on the trade date itself (0DTE) are excluded: their implied
    volatility explodes in the last hours and the smile is dominated by noise.
    """
    td = pd.Timestamp(trade_date).date()
    live = [(last_trading_day(c), c) for c in set(codes) if last_trading_day(c) > td]
    return min(live)[1] if live else None
