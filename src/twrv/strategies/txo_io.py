"""Load the processed TXO inputs (panels, smile signals, hedge prices) into memory."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from twrv.data.taifex import front_future


def load_panels(proc: Path) -> dict:
    out = {}
    for f in sorted((Path(proc) / "txo_panel").glob("*.parquet")):
        p = pd.read_parquet(f)
        if len(p):
            out[pd.Timestamp(p["trade_date"].iat[0])] = p
    return out


def load_signals(proc: Path, model: str, window: int) -> tuple[dict, dict]:
    d = Path(proc) / "txo_signals" / f"{model}_w{window}"
    sig, fits = {}, {}
    for f in sorted(d.glob("[0-9]*.parquet")):
        key = pd.Timestamp(f.stem)
        sig[key] = pd.read_parquet(f)
        fits[key] = pd.read_parquet(d / f"fits_{f.name}")
    return sig, fits


def load_hedge(proc: Path, product: str = "TMF") -> dict:
    out = {}
    for f in sorted((Path(proc) / "fut_bars").glob("*.parquet")):
        fb = front_future(pd.read_parquet(f), product)
        out[pd.Timestamp(f.stem)] = fb[["minute", "open", "close", "vwap"]]
    return out
