"""Download all raw market data used by the project.

    python scripts/download_data.py            # TAIFEX (30 days) + Yahoo (daily + 1-minute)
    python scripts/download_data.py --taifex   # only TAIFEX
    python scripts/download_data.py --yahoo    # only Yahoo Finance

Raw files go to ``data/raw`` (git-ignored). TAIFEX keeps only the last 30 trading
days online and Yahoo only ~30 days of one-minute bars, so run this regularly if you
want a longer history: already-downloaded files are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twrv.data import taifex, yahoo  # noqa: E402

RAW = ROOT / "data" / "raw"


def get_taifex() -> None:
    for kind in ("options", "futures"):
        dates = taifex.available_dates(kind)
        print(f"[taifex] {kind}: {len(dates)} dates available ({dates[0]} .. {dates[-1]})", flush=True)
        for d in dates:
            p = taifex.download(kind, d, RAW / "taifex" / kind)
            print(f"  {p.name} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)


def get_yahoo() -> None:
    out = RAW / "yahoo"
    for key, tk in yahoo.TICKERS.items():
        df = yahoo.download_daily(tk)
        yahoo.save(df, out / f"{key}_daily.parquet")
        print(f"[yahoo] {tk} daily: {len(df)} rows {df.index.min().date()} .. {df.index.max().date()}", flush=True)
    for key in ("adr", "fx", "local"):
        tk = yahoo.TICKERS[key]
        new = yahoo.download_intraday(tk)
        path = out / f"{key}_1m.parquet"
        if path.exists():  # append to the cache so history accumulates across runs
            import pandas as pd

            old = pd.read_parquet(path)
            new = pd.concat([old, new])
            new = new[~new.index.duplicated(keep="last")].sort_index()
        yahoo.save(new, path)
        print(f"[yahoo] {tk} 1m: {len(new)} rows {new.index.min()} .. {new.index.max()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taifex", action="store_true")
    ap.add_argument("--yahoo", action="store_true")
    a = ap.parse_args()
    both = not (a.taifex or a.yahoo)
    if a.yahoo or both:
        get_yahoo()
    if a.taifex or both:
        get_taifex()


if __name__ == "__main__":
    main()
