"""TAIFEX public tick data: download, parse and aggregate to one-minute bars.

TAIFEX publishes every trade of the previous 30 trading days as one zipped CSV per
trading date (Big5/cp950 encoded):

* options: ``OptionsDaily_YYYY_MM_DD.zip``  -> 成交日期, 商品代號, 履約價格, 到期月份(週別),
  買賣權別, 成交時間, 成交價格, 成交數量(B or S), 開盤集合競價
* futures: ``Daily_YYYY_MM_DD.zip``         -> 成交日期, 商品代號, 到期月份(週別), 成交時間,
  成交價格, 成交數量(B+S), 近月價格, 遠月價格, 開盤集合競價

A file for trading date D contains the after-hours session that started at 15:00 on
the previous business day (it belongs to trading date D) plus the regular session of D.
"""

from __future__ import annotations

import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://www.taifex.com.tw/file/taifex/Dailydownload"
URL_TEMPLATES = {
    "options": BASE + "/OptionsDailydownloadCSV/OptionsDaily_{d}.zip",
    "futures": BASE + "/DailydownloadCSV/Daily_{d}.zip",
}
LIST_PAGES = {
    "options": "https://www.taifex.com.tw/cht/3/dlOptPrevious30DaysSalesData",
    "futures": "https://www.taifex.com.tw/cht/3/dlFutPrevious30DaysSalesData",
}
_DATE_PATTERNS = {
    "options": r"OptionsDailydownloadCSV/OptionsDaily_(\d{4}_\d{2}_\d{2})\.zip",
    "futures": r"DailydownloadCSV/Daily_(\d{4}_\d{2}_\d{2})\.zip",
}
_HEADERS = {"User-Agent": "Mozilla/5.0 (academic research; twrv)"}

OPTION_COLUMNS = ["date", "product", "strike", "expiry", "cp", "time", "price", "qty", "auction"]
FUTURE_COLUMNS = ["date", "product", "expiry", "time", "price", "qty", "near_price", "far_price", "auction"]

# Regular (day) session 08:45-13:45, after-hours (night) session 15:00-05:00.
DAY_OPEN, DAY_CLOSE = 845, 1345


# --------------------------------------------------------------------------- download
def available_dates(kind: str) -> list[str]:
    """Trading dates (``YYYY_MM_DD``) currently offered on the TAIFEX 30-day page."""
    html = requests.get(LIST_PAGES[kind], headers=_HEADERS, timeout=60).text
    return sorted(set(re.findall(_DATE_PATTERNS[kind], html)))


def download(kind: str, d: str, dest_dir: Path, overwrite: bool = False, retries: int = 3) -> Path:
    """Download one daily zip (``d`` formatted ``YYYY_MM_DD``) into ``dest_dir``."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATES[kind].format(d=d)
    out = dest_dir / url.rsplit("/", 1)[-1]
    if out.exists() and not overwrite and zipfile.is_zipfile(out):
        return out
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=_HEADERS, timeout=300)
            r.raise_for_status()
            tmp = out.with_suffix(".part")
            tmp.write_bytes(r.content)
            if not zipfile.is_zipfile(tmp):
                raise OSError(f"not a zip file: {url}")
            tmp.replace(out)
            return out
        except Exception:  # pragma: no cover - network failures
            if attempt == retries:
                raise
            time.sleep(2 * attempt)
    return out  # pragma: no cover


# --------------------------------------------------------------------------- parsing
def _read_zip_csv(path: Path, names: list[str], skip_separator: bool) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            df = pd.read_csv(
                fh,
                encoding="cp950",
                header=0,
                names=names,
                skiprows=[1] if skip_separator else None,
                dtype=str,
                skipinitialspace=True,
                on_bad_lines="skip",
            )
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def trading_date_from_path(path: Path) -> pd.Timestamp:
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})", Path(path).name)
    if not m:
        raise ValueError(f"cannot infer trading date from {path}")
    return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")


def _timestamps(date: pd.Series, hhmmss: pd.Series) -> pd.Series:
    return pd.to_datetime(date + hhmmss.str.zfill(6), format="%Y%m%d%H%M%S")


def _session(hhmm: np.ndarray) -> np.ndarray:
    return np.where((hhmm >= DAY_OPEN) & (hhmm <= DAY_CLOSE), "day", "night")


def read_option_ticks(path: Path, product: str = "TXO") -> pd.DataFrame:
    """Parse an ``OptionsDaily`` zip into a tidy tick table for one product."""
    raw = _read_zip_csv(path, OPTION_COLUMNS, skip_separator=True)
    raw = raw[raw["product"] == product]
    raw = raw[raw["expiry"].str.fullmatch(r"\d{6}(?:[WF]\d)?", na=False)]
    out = pd.DataFrame(
        {
            "ts": _timestamps(raw["date"], raw["time"]),
            "expiry": raw["expiry"].astype(str),
            "cp": raw["cp"].astype(str),
            "strike": pd.to_numeric(raw["strike"], errors="coerce"),
            "price": pd.to_numeric(raw["price"], errors="coerce"),
            "qty": pd.to_numeric(raw["qty"], errors="coerce"),
            "auction": raw["auction"].fillna("").eq("*"),
        }
    ).dropna(subset=["strike", "price", "qty"])
    out = out[(out["price"] > 0) & (out["qty"] > 0) & out["cp"].isin(["C", "P"])]
    out["trade_date"] = trading_date_from_path(path)
    hhmm = (out["ts"].dt.hour * 100 + out["ts"].dt.minute).to_numpy()
    out["session"] = _session(hhmm)
    return out.sort_values("ts", kind="stable").reset_index(drop=True)


def read_future_ticks(path: Path, products: tuple[str, ...] = ("TX", "MTX", "TMF", "CDF", "QFF")) -> pd.DataFrame:
    """Parse a futures ``Daily`` zip; calendar-spread prints are dropped.

    ``成交數量(B+S)`` counts both sides of each trade, so it is halved to get contracts.
    """
    raw = _read_zip_csv(path, FUTURE_COLUMNS, skip_separator=False)
    raw = raw[raw["product"].isin(products) & ~raw["expiry"].str.contains("/", na=True)]
    out = pd.DataFrame(
        {
            "ts": _timestamps(raw["date"], raw["time"]),
            "product": raw["product"].astype(str),
            "expiry": raw["expiry"].astype(str),
            "price": pd.to_numeric(raw["price"], errors="coerce"),
            "qty": pd.to_numeric(raw["qty"], errors="coerce") / 2.0,
            "auction": raw["auction"].fillna("").eq("*"),
        }
    ).dropna(subset=["price", "qty"])
    out = out[out["price"] > 0]
    out["trade_date"] = trading_date_from_path(path)
    hhmm = (out["ts"].dt.hour * 100 + out["ts"].dt.minute).to_numpy()
    out["session"] = _session(hhmm)
    return out.sort_values("ts", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- bars
def _bars(ticks: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    t = ticks.assign(minute=ticks["ts"].dt.floor("min"), pq=ticks["price"] * ticks["qty"])
    g = t.groupby(["minute", *keys], sort=True, observed=True)
    bars = g.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("qty", "sum"),
        n_trades=("price", "size"),
        pq=("pq", "sum"),
        trade_date=("trade_date", "first"),
        session=("session", "first"),
    ).reset_index()
    bars["vwap"] = bars["pq"] / bars["volume"]
    return bars.drop(columns="pq")


def option_minute_bars(ticks: pd.DataFrame) -> pd.DataFrame:
    """One-minute OHLC/VWAP bars per (minute, expiry, call/put, strike)."""
    return _bars(ticks, ["expiry", "cp", "strike"])


def future_minute_bars(ticks: pd.DataFrame) -> pd.DataFrame:
    """One-minute OHLC/VWAP bars per (minute, product, expiry)."""
    return _bars(ticks, ["product", "expiry"])


def front_future(bars: pd.DataFrame, product: str) -> pd.DataFrame:
    """Per-minute series of the most actively traded contract of ``product``.

    The front contract is chosen once per trading date (largest daily volume), so the
    series never jumps between contract months intraday.
    """
    b = bars[bars["product"] == product]
    if b.empty:
        return b
    vol = b.groupby(["trade_date", "expiry"])["volume"].sum().reset_index()
    front = vol.sort_values("volume").groupby("trade_date").tail(1)[["trade_date", "expiry"]]
    return b.merge(front, on=["trade_date", "expiry"]).sort_values("minute").reset_index(drop=True)
