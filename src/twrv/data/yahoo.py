"""Yahoo Finance loaders for the TSMC cross-listing study.

* ``TSM``     - TSMC ADR on the NYSE (1 ADR = 5 ordinary shares), USD
* ``2330.TW`` - TSMC ordinary shares on the TWSE, TWD
* ``TWD=X``   - USD/TWD exchange rate (TWD per USD)

Yahoo only serves one-minute bars for roughly the last 30 days, at most 8 days per
request, so intraday history is fetched in 7-day chunks and cached to parquet.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TICKERS = {"adr": "TSM", "local": "2330.TW", "fx": "TWD=X"}
ADR_RATIO = 5  # ordinary shares per ADR


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def download_daily(ticker: str, start: str = "2010-01-01") -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, interval="1d", auto_adjust=False, progress=False)
    df = _flatten(df)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].dropna(how="all")


def download_intraday(ticker: str, days: int = 29, interval: str = "1m") -> pd.DataFrame:
    """Most recent ``days`` of intraday bars, timestamps in UTC."""
    import yfinance as yf

    end = pd.Timestamp.now(tz="UTC").ceil("min")
    start = end - pd.Timedelta(days=days)
    frames = []
    lo = start
    while lo < end:
        hi = min(lo + pd.Timedelta(days=7), end)
        df = yf.download(ticker, start=lo, end=hi, interval=interval, auto_adjust=False, progress=False, prepost=False)
        if len(df):
            frames.append(_flatten(df))
        lo = hi
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    out.index = pd.to_datetime(out.index, utc=True)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "ts_utc"
    return out[["Open", "High", "Low", "Close", "Volume"]]


def save(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return path
