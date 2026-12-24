"""Build the TXO option panels and rolling smile calibrations for every trade date.

    python scripts/build_txo_signals.py                  # panels from raw ticks + calibrations
    python scripts/build_txo_signals.py --from-panels    # re-run only the calibrations

Implied volatilities are computed trade by trade against a forward synchronised to the
second (see twrv.smile.panel), so building the panels reads the raw tick files again.

Outputs (git-ignored):
    data/processed/txo_panel/YYYY-MM-DD.parquet
    data/processed/txo_signals/<model>_w<window>/YYYY-MM-DD.parquet       residual z-scores
    data/processed/txo_signals/<model>_w<window>/fits_YYYY-MM-DD.parquet  per-minute smile parameters
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twrv.data import taifex  # noqa: E402
from twrv.smile.calibrate import calibrate_day  # noqa: E402
from twrv.smile.panel import PanelConfig, build_day_panel  # noqa: E402

PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "taifex"
MODELS = ("quadratic", "piecewise")
WINDOWS = (3, 5, 10)


def build_panel(bars_path: Path) -> Path:
    zd = bars_path.stem.replace("-", "_")
    opt_ticks = taifex.read_option_ticks(RAW / "options" / f"OptionsDaily_{zd}.zip")
    fut_ticks = taifex.read_future_ticks(RAW / "futures" / f"Daily_{zd}.zip", products=("TX",))
    fut_bars = pd.read_parquet(PROC / "fut_bars" / bars_path.name)
    panel = build_day_panel(opt_ticks, pd.read_parquet(bars_path), fut_ticks, fut_bars, PanelConfig())
    out = PROC / "txo_panel" / bars_path.name
    panel.to_parquet(out, index=False)
    return out


def calibrate(panel_path: Path) -> str:
    t0 = time.time()
    panel = pd.read_parquet(panel_path)
    n_sig = []
    for kind, window in itertools.product(MODELS, WINDOWS):
        out = PROC / "txo_signals" / f"{kind}_w{window}"
        out.mkdir(parents=True, exist_ok=True)
        sig, fits = calibrate_day(panel, kind=kind, window=window)
        sig.to_parquet(out / panel_path.name, index=False)
        fits.to_parquet(out / f"fits_{panel_path.name}", index=False)
        n_sig.append(len(sig))
    return f"{panel_path.stem}: panel {len(panel):,}  signals {n_sig}  ({time.time() - t0:.1f}s)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-panels", action="store_true", help="skip the panel build, re-calibrate the saved panels")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    (PROC / "txo_panel").mkdir(parents=True, exist_ok=True)
    if args.from_panels:
        panels = sorted((PROC / "txo_panel").glob("*.parquet"))
    else:
        panels = []
        for f in sorted((PROC / "txo_bars").glob("*.parquet")):
            t0 = time.time()
            panels.append(build_panel(f))
            print(f"{f.stem}: panel built ({time.time() - t0:.1f}s)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        for line in ex.map(calibrate, panels):
            print(line, flush=True)


if __name__ == "__main__":
    main()
