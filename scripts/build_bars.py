"""Aggregate raw TAIFEX tick files into one-minute bars (parquet, one file per day).

    python scripts/build_bars.py

Inputs : data/raw/taifex/{options,futures}/*.zip
Outputs: data/processed/txo_bars/YYYY-MM-DD.parquet   (TXO, per expiry/call-put/strike)
         data/processed/fut_bars/YYYY-MM-DD.parquet   (TX, MTX, TMF, CDF, QFF)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twrv.data import taifex  # noqa: E402

RAW = ROOT / "data" / "raw" / "taifex"
OUT = ROOT / "data" / "processed"


def main(overwrite: bool = False) -> None:
    for kind, reader, builder, sub in (
        ("options", taifex.read_option_ticks, taifex.option_minute_bars, "txo_bars"),
        ("futures", taifex.read_future_ticks, taifex.future_minute_bars, "fut_bars"),
    ):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for z in sorted((RAW / kind).glob("*.zip")):
            d = taifex.trading_date_from_path(z).date()
            out = OUT / sub / f"{d}.parquet"
            if out.exists() and not overwrite:
                continue
            t0 = time.time()
            ticks = reader(z)
            bars = builder(ticks)
            bars.to_parquet(out, index=False)
            print(f"{kind} {d}: {len(ticks):>9,} ticks -> {len(bars):>7,} bars ({time.time() - t0:4.1f}s)", flush=True)


if __name__ == "__main__":
    main(overwrite="--overwrite" in sys.argv)
