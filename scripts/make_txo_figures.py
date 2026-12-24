"""Diagnostic figures for the TXO study (in-sample dates only, so nothing here peeks at
the out-of-sample period):

* a smile snapshot - one minute's OTM implied vols, both smile fits, flagged strikes;
* the residual reversion profile by z-score bucket;
* empirical one-minute option deltas vs Black-76 and minimum-variance deltas.

    python scripts/make_txo_figures.py     # after build_txo_signals.py (and run_txo_backtest.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twrv.backtest.splits import chronological_split  # noqa: E402
from twrv.pricing.mv_delta import MVDelta, one_minute_changes  # noqa: E402
from twrv.reporting import plots  # noqa: E402
from twrv.smile.calibrate import predict_from_fits  # noqa: E402
from twrv.smile.diagnostics import reversion_profile  # noqa: E402
from twrv.strategies.txo_io import load_panels, load_signals  # noqa: E402

PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"


def _curve(fit_row: pd.Series, kind: str) -> SimpleNamespace:
    def predict(xs):
        rows = pd.DataFrame([fit_row] * len(xs)).reset_index(drop=True)
        return predict_from_fits(rows, np.asarray(xs), kind)

    return SimpleNamespace(predict=predict)


def smile_snapshot(panels: dict, is_dates: list, model: str, window: int, z_entry: float) -> None:
    sig, fits = load_signals(PROC, model, window)
    best = None
    for d in is_dates:
        s = sig[d]
        s = s[(s["session"] == "day") & (s["minute"].dt.hour.between(9, 12))]
        g = s.groupby("minute").agg(n=("z", "size"), flagged=("z", lambda z: int((z.abs() >= z_entry).sum())))
        g = g[g["flagged"].between(1, 2)]
        if len(g) and (best is None or g["n"].max() > best[2]):
            best = (d, g["n"].idxmax(), int(g["n"].max()))
    d, m, _ = best
    p = panels[d]
    win = p[p["otm"] & (p["x"].abs() <= 0.06) & (p["minute"] > m - pd.Timedelta(minutes=window)) & (p["minute"] < m) & (p["session"] == "day")]
    cur = sig[d][sig[d]["minute"] == m]
    curves = {}
    for kind in ("quadratic", "piecewise"):
        _, f = load_signals(PROC, kind, window)
        row = f[d][f[d]["minute"] == m]
        if len(row):
            curves[kind] = _curve(row.iloc[0], kind)
    fig = plots.smile_snapshot(win, cur, curves, z_entry, f"TXO smile at {m:%Y-%m-%d %H:%M} (front expiry, {window}-minute window)")
    plots.save(fig, FIG / "txo_smile_snapshot.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    panels = load_panels(PROC)
    is_dates, _ = chronological_split(panels.keys())
    sel = RES / "txo_selected.json"
    if sel.exists():
        cfg = json.loads(sel.read_text())["config"]
        model, window, z_entry = cfg["model"], int(cfg["window"]), float(cfg["z_entry"])
    else:
        model, window, z_entry = "quadratic", 5, 3.0
    print(f"signal set {model}_w{window}, in-sample {is_dates[0].date()}..{is_dates[-1].date()}")

    smile_snapshot(panels, is_dates, model, window, min(z_entry, 3.0))

    sig, _ = load_signals(PROC, model, window)
    s_is = pd.concat([sig[d] for d in is_dates])
    prof = reversion_profile(s_is)
    prof.to_csv(RES / "txo_reversion_profile_is.csv", float_format="%.4f")
    plots.save(plots.reversion_profile(prof), FIG / "txo_reversion_profile.png")

    ch = one_minute_changes(pd.concat([panels[d] for d in is_dates]))
    mv = MVDelta.fit(ch)
    ch["mv"] = mv.delta(ch["delta"], ch["vega"], ch["F"], ch["T"], ch["is_call"].to_numpy())
    rows = []
    for is_call, edges in ((True, np.arange(0.05, 1.0, 0.1)), (False, -np.arange(0.95, 0.0, -0.1))):
        c = ch[ch["is_call"] == is_call]
        c = c.assign(b=pd.cut(c["delta"], edges))
        for _, g in c.groupby("b", observed=True):
            if len(g) < 200:
                continue
            rows.append(
                {
                    "type": "call" if is_call else "put",
                    "n": len(g),
                    "bs_delta": g["delta"].mean(),
                    "mv_delta": g["mv"].mean(),
                    "empirical": float((g["dC"] * g["dF"]).sum() / (g["dF"] ** 2).sum()),
                }
            )
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "txo_delta_buckets_is.csv", index=False, float_format="%.4f")
    plots.save(plots.delta_bias(tab), FIG / "txo_delta_bias.png")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
