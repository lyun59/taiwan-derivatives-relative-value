"""TSMC cross-listing studies (TAIFEX CDF, TWSE 2330, NYSE TSM ADR).

    python scripts/run_cross_listing.py         # after download_data.py and build_bars.py

1. Intraday: CDF front month vs the ADR during the NYSE/TAIFEX-night overlap, WMA
   z-score of the log spread, traded as mean reversion or momentum. Chronological
   split of the overlapping sessions (first 2/3 in-sample), grid search in-sample,
   one out-of-sample evaluation.
2. Daily (2010-): ADR premium, and the overnight lead-lag from the ADR to the next
   Taipei session; a day-trading rule on 2330 selected in-sample (first 2/3 of the
   history) and evaluated out-of-sample.

Outputs: reports/results/xm_*.json|csv and reports/figures/xm_*.png
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twrv.backtest.metrics import summarize  # noqa: E402
from twrv.backtest.splits import chronological_split  # noqa: E402
from twrv.data.taifex import front_future  # noqa: E402
from twrv.reporting import plots  # noqa: E402
from twrv.strategies import cross_listing as xl  # noqa: E402

PROC = ROOT / "data" / "processed"
YAHOO = ROOT / "data" / "raw" / "yahoo"
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"

INTRADAY_GRID = {
    "mode": ["mean_reversion", "momentum"],
    "window": [30, 60, 120],
    "z_entry": [1.5, 2.0, 2.5, 3.0],
    "z_exit": [0.0, 0.5],
    "max_hold_min": [15, 60],
}
DAILY_GRID = {"direction": [1, -1], "threshold": [0.0, 0.005, 0.01, 0.015, 0.02]}
# Taiwan day trade, round trip: securities transaction tax 0.15% (day-trade rate) on the
# sell + brokerage 0.1425% per side at a 30% discount (assumption). Auction prices -> no spread.
DAILY_COST_RT = 0.0015 + 2 * 0.001425 * 0.3


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if np.isnan(f) else (str(f) if np.isinf(f) else f)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def _pick(
    s: dict,
    keys=(
        "n_trades",
        "win_rate",
        "total_pnl",
        "sharpe",
        "sharpe_ci95",
        "psr_vs_0",
        "max_drawdown",
        "max_drawdown_pct",
        "profit_factor",
        "deflated_sharpe",
        "n_trials",
    ),
) -> dict:
    return {k: s[k] for k in keys if k in s}


def intraday(capital: float) -> dict:
    cdf = pd.concat([front_future(pd.read_parquet(f), "CDF") for f in sorted((PROC / "fut_bars").glob("*.parquet"))])
    cdf = cdf[cdf["session"] == "night"]
    adr = pd.read_parquet(YAHOO / "adr_1m.parquet")
    fx = pd.read_parquet(YAHOO / "fx_1m.parquet")
    panel = xl.build_intraday_panel(cdf, adr, fx)
    sessions = sorted(panel["us_date"].unique())
    is_s, oos_s = chronological_split(sessions)
    print(
        f"intraday: {len(sessions)} overlapping sessions, IS {is_s[0].date()}..{is_s[-1].date()} ({len(is_s)}), OOS {oos_s[0].date()}..{oos_s[-1].date()} ({len(oos_s)})"
    )

    rows = []
    for vals in itertools.product(*INTRADAY_GRID.values()):
        cfg = xl.SpreadConfig(**dict(zip(INTRADAY_GRID, vals)))
        out = {**dict(zip(INTRADAY_GRID, vals))}
        for tag, ss in (("", is_s), ("oos_", oos_s)):
            r = xl.backtest_spread(panel, cfg, ss)
            s = summarize(r["daily"], capital, r["trades"])
            t = r["trades"]
            out.update(
                {
                    tag + "n_trades": s.get("n_trades", 0),
                    tag + "sharpe": s["sharpe"],
                    tag + "total_pnl": s["total_pnl"],
                    tag + "gross_pnl": float(t["gross_pnl"].sum()) if len(t) else 0.0,
                    tag + "gross_per_trade": float(t["gross_pnl"].mean()) if len(t) else np.nan,
                    tag + "cost_per_trade": float((t["gross_pnl"] - t["pnl"]).mean()) if len(t) else np.nan,
                }
            )
        rows.append(out)
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "xm_intraday_grid.csv", index=False, float_format="%.6g")

    elig = grid[grid["n_trades"] >= 10]
    best = elig.sort_values("sharpe", ascending=False).iloc[0]
    cfg = xl.SpreadConfig(**{k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in INTRADAY_GRID})
    trial = grid["sharpe"].to_numpy(float)
    r_is = xl.backtest_spread(panel, cfg, is_s)
    r_oos = xl.backtest_spread(panel, cfg, oos_s)
    s_is = summarize(r_is["daily"], capital, r_is["trades"], trial)
    s_oos = summarize(r_oos["daily"], capital, r_oos["trades"])

    by_mode = grid.groupby("mode").agg(
        is_gross_per_trade=("gross_per_trade", "median"),
        oos_gross_per_trade=("oos_gross_per_trade", "median"),
        cost_per_trade=("cost_per_trade", "median"),
        share_configs_net_positive_is=("total_pnl", lambda v: float((v > 0).mean())),
        share_configs_net_positive_oos=("oos_total_pnl", lambda v: float((v > 0).mean())),
    )
    print(by_mode.to_string())

    # figure: the out-of-sample session with the most trades of the selected rule
    tr_all = r_oos["trades"]
    day = tr_all["us_date"].value_counts().idxmax() if len(tr_all) else oos_s[0]
    d = panel[panel["us_date"] == day]
    z = r_oos["z"].reindex(d.index)
    tr = tr_all[tr_all["us_date"] == day] if len(tr_all) else tr_all
    title = f"CDF vs TSM ADR, NYSE session {day.date()} (out-of-sample, selected rule; green/red = winning/losing trades)"
    plots.save(plots.spread_session(d, z, tr, title, cfg.z_entry), FIG / "xm_intraday_session.png")

    spread_stats = panel.groupby("us_date")["spread"].agg(["mean", lambda s: s.diff().std()]).rename(columns={"<lambda_0>": "sd_1m"})
    return {
        "sessions": {
            "in_sample": [str(is_s[0].date()), str(is_s[-1].date()), len(is_s)],
            "out_of_sample": [str(oos_s[0].date()), str(oos_s[-1].date()), len(oos_s)],
        },
        "n_minutes": int(len(panel)),
        "share_minutes_with_cdf_trade": float(panel["cdf_close"].notna().mean()),
        "spread_mean_bp": float(spread_stats["mean"].mean() * 1e4),
        "spread_1m_change_sd_bp": float(spread_stats["sd_1m"].median() * 1e4),
        "capital_twd": capital,
        "n_configurations": int(len(grid)),
        "selected_config": asdict(cfg),
        "in_sample": _pick(s_is),
        "out_of_sample": _pick(s_oos),
        "selected_gross_pnl": {
            "is": float(r_is["trades"]["gross_pnl"].sum()) if len(r_is["trades"]) else 0.0,
            "oos": float(r_oos["trades"]["gross_pnl"].sum()) if len(r_oos["trades"]) else 0.0,
        },
        "by_mode_across_grid": by_mode.reset_index().to_dict(orient="records"),
    }


def daily(capital: float) -> dict:
    adr = pd.read_parquet(YAHOO / "adr_daily.parquet")
    loc = pd.read_parquet(YAHOO / "local_daily.parquet")
    fx = pd.read_parquet(YAHOO / "fx_daily.parquet")
    prem = xl.same_day_premium(adr, loc, fx)
    panel = xl.daily_panel(adr, loc, fx)
    is_d, oos_d = chronological_split(panel.index)
    p_is, p_oos = panel.loc[is_d], panel.loc[oos_d]
    print(f"daily: {len(panel)} Taipei sessions, IS {is_d[0].date()}..{is_d[-1].date()}, OOS {oos_d[0].date()}..{oos_d[-1].date()}")

    regs = {}
    for tag, p in (("is", p_is), ("oos", p_oos)):
        regs[tag] = {"gap_on_m": xl.ols(p["gap"], p["m"]), "oc_on_u": xl.ols(p["oc"], p["u"]), "oc_on_m": xl.ols(p["oc"], p["m"])}

    rows = []
    for direction, th in itertools.product(*DAILY_GRID.values()):
        row = {"direction": direction, "threshold": th}
        for tag, p in (("", p_is), ("oos_", p_oos)):
            bt = xl.backtest_daily(p, direction, th, DAILY_COST_RT)
            trades = pd.DataFrame({"pnl": bt.loc[bt["pos"] != 0, "ret"] * capital})
            s = summarize(bt["ret"] * capital, capital, trades)
            row.update(
                {
                    tag + "n_trades": s.get("n_trades", 0),
                    tag + "sharpe": s["sharpe"],
                    tag + "total_return": s["total_return"],
                    tag + "gross_sharpe": summarize(bt["gross"] * capital, capital)["sharpe"],
                }
            )
        rows.append(row)
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "xm_daily_grid.csv", index=False, float_format="%.6g")
    elig = grid[grid["n_trades"] >= 100]
    best = elig.sort_values("sharpe", ascending=False).iloc[0]
    direction, th = int(best["direction"]), float(best["threshold"])
    trial = grid["sharpe"].to_numpy(float)
    out = {}
    for tag, p in (("in_sample", p_is), ("out_of_sample", p_oos)):
        bt = xl.backtest_daily(p, direction, th, DAILY_COST_RT)
        trades = pd.DataFrame({"pnl": bt.loc[bt["pos"] != 0, "ret"] * capital})
        s = summarize(bt["ret"] * capital, capital, trades, trial if tag == "in_sample" else None)
        out[tag] = {
            **_pick(s),
            "total_return": s["total_return"],
            "ann_return": s["ann_return"],
            "gross_sharpe": summarize(bt["gross"] * capital, capital)["sharpe"],
        }

    plots.save(plots.premium_history(prem, "TSMC ADR premium over Taipei shares: ln(TSM x USDTWD / 5) - ln(2330)"), FIG / "xm_adr_premium.png")
    plots.save(
        plots.binned_scatter(
            [
                (
                    panel["m"],
                    panel["gap"],
                    "ADR move since the last Taipei close, m (%)",
                    "Taipei opening gap (%)",
                    "The opening auction absorbs part of the ADR move",
                ),
                (
                    panel["u"],
                    panel["oc"],
                    "ADR move not yet in the open, u = m - gap (%)",
                    "Taipei open-to-close return (%)",
                    "...and the rest drifts in during the day",
                ),
            ],
            identity=(True, False),
        ),
        FIG / "xm_overnight_leadlag.png",
    )
    return {
        "sample": {
            "in_sample": [str(is_d[0].date()), str(is_d[-1].date()), len(is_d)],
            "out_of_sample": [str(oos_d[0].date()), str(oos_d[-1].date()), len(oos_d)],
        },
        "adr_premium": {
            "mean": float(prem.mean()),
            "sd": float(prem.std()),
            "min": float(prem.min()),
            "max": float(prem.max()),
            "last_60d_mean": float(prem.tail(60).mean()),
            "ar1": xl.ar1_half_life(prem),
        },
        "regressions": regs,
        "cost_round_trip": DAILY_COST_RT,
        "n_configurations": int(len(grid)),
        "selected": {"direction": "momentum (follow the ADR)" if direction > 0 else "reversal (fade the ADR)", "threshold_u": th},
        **out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital-intraday", type=float, default=5_000_000.0, help="TWD; about the notional of one CDF contract")
    ap.add_argument("--capital-daily", type=float, default=1_000_000.0)
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    res = {"intraday_cdf_vs_adr": intraday(args.capital_intraday), "daily_adr_leadlag": daily(args.capital_daily)}
    (RES / "xm_results.json").write_text(json.dumps(_clean(res), indent=2))
    print(json.dumps(_clean(res), indent=2))


if __name__ == "__main__":
    main()
