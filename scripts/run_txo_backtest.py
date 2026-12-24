"""In-sample parameter search, one out-of-sample evaluation, and ablations for the
delta-hedged TXO volatility mean-reversion strategy.

    python scripts/run_txo_backtest.py            # after build_bars.py and build_txo_signals.py

Protocol (chronological, no peeking):

1. The 30 available trade dates are split into the first 20 (in-sample, IS) and the
   last 10 (out-of-sample, OOS).
2. The Hull-White minimum-variance delta is estimated on IS one-minute changes only.
3. Every configuration of the grid (smile model x window x entry/exit thresholds x
   holding limit x direction x minimum edge) is run on the IS dates. The configuration
   with the highest IS Sharpe ratio among those with at least ``--min-trades`` trades
   is selected. Its IS Sharpe is deflated for the number of configurations tried
   (Deflated Sharpe Ratio).
4. The selected configuration is the reported out-of-sample result. (All configurations
   are also run on the OOS dates, but only to measure how well IS performance predicts
   OOS performance across the grid - that information is never used for selection.)
5. Ablations (hedge / costs / execution) are reported for the selected configuration;
   they are diagnostics, not part of the selection.

Outputs: reports/results/txo_*.{csv,json} and reports/figures/txo_*.png

Runtime: about 10-15 minutes with 3 worker processes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twrv.backtest.costs import FutureCosts, OptionCosts  # noqa: E402
from twrv.backtest.metrics import TRADING_DAYS, max_drawdown, summarize  # noqa: E402
from twrv.backtest.splits import chronological_split  # noqa: E402
from twrv.pricing.mv_delta import MVDelta, hedge_error_reduction, one_minute_changes  # noqa: E402
from twrv.reporting import plots  # noqa: E402
from twrv.strategies.txo_io import load_hedge, load_panels, load_signals  # noqa: E402
from twrv.strategies.vol_mean_reversion import TXOConfig, backtest  # noqa: E402

PROC = ROOT / "data" / "processed"
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"

SIGNAL_SETS = [("quadratic", 3), ("quadratic", 5), ("quadratic", 10), ("piecewise", 3), ("piecewise", 5), ("piecewise", 10)]
GRID = {
    "z_entry": [2.5, 3.0, 4.0, 5.0],
    "z_exit": [0.0, 0.5],
    "max_hold_min": [5, 10, 20],
    "direction": ["both", "long", "short"],
    "min_edge_ntd": [0.0, 500.0],
}


def _clean(o):
    """JSON-safe conversion (NaN -> null, numpy scalars -> Python, timestamps -> ISO)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else (str(f) if math.isinf(f) else f)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return o


def intraday_max_drawdown(res: dict, capital: float) -> dict:
    """Drawdown on the minute-by-minute marked-to-market equity (not only daily closes)."""
    eq, daily = res["equity"], res["daily"]
    if eq.empty:
        return {"mdd": 0.0, "mdd_pct": 0.0}
    prior = daily.cumsum().shift(fill_value=0.0)
    pieces = [pd.Series([capital])]
    for d, g in eq.groupby("trade_date", sort=True):
        base = capital + float(prior.get(d, 0.0))
        pieces.append(base + g["intraday_pnl"].reset_index(drop=True))
        pieces.append(pd.Series([base + float(daily.get(d, 0.0))]))
    m = max_drawdown(pd.concat(pieces, ignore_index=True))
    return {"mdd": m["mdd"], "mdd_pct": m["mdd_pct"]}


def evaluate(res: dict, capital: float, trial_sharpes=None) -> dict:
    s = summarize(res["daily"], capital, res["trades"], trial_sharpes)
    imdd = intraday_max_drawdown(res, capital)
    s["max_drawdown_intraday"] = imdd["mdd"]
    s["max_drawdown_intraday_pct"] = imdd["mdd_pct"]
    t = res["trades"]
    if len(t):
        s["option_pnl"] = float(t["option_pnl"].sum())
        s["hedge_pnl"] = float(t["hedge_pnl"].sum())
        s["costs"] = float(t["costs"].sum())
        s["trades_per_day"] = float(len(t) / max(len(res["daily"]), 1))
        s["exit_reasons"] = t["exit_reason"].value_counts().to_dict()
    return s


_W: dict = {}


def _init_worker() -> None:
    _W["panels"] = load_panels(PROC)
    _W["tmf"] = load_hedge(PROC, "TMF")


def _metrics(res: dict, capital: float, prefix: str = "") -> dict:
    s = summarize(res["daily"], capital, res["trades"])
    return {prefix + k: s.get(k) for k in ("n_trades", "win_rate", "total_pnl", "sharpe", "max_drawdown", "profit_factor", "expectancy")}


def _run_signal_set(model: str, window: int, is_dates, oos_dates, mv, capital: float) -> list[dict]:
    panels, tmf = _W["panels"], _W["tmf"]
    sig, fits = load_signals(PROC, model, window)
    cache: dict = {}
    rows = []
    for vals in itertools.product(*GRID.values()):
        params = dict(zip(GRID, vals))
        cfg = TXOConfig(model=model, window=window, mv=mv, **params)
        r_is = backtest(panels, sig, fits, tmf, cfg, dates=is_dates, cache=cache)
        r_oos = backtest(panels, sig, fits, tmf, cfg, dates=oos_dates, cache=cache)
        rows.append({"model": model, "window": window, **params, **_metrics(r_is, capital), **_metrics(r_oos, capital, "oos_")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=1_000_000.0, help="notional capital in TWD (for returns and drawdown %%)")
    ap.add_argument("--min-trades", type=int, default=40, help="minimum IS trades for a configuration to be selectable")
    ap.add_argument("--is-fraction", type=float, default=2 / 3)
    ap.add_argument("--workers", type=int, default=3, help="processes for the grid (one signal set each)")
    ap.add_argument("--reuse-grid", action="store_true", help="load reports/results/txo_grid.csv instead of re-running the grid")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    panels = load_panels(PROC)
    tmf = load_hedge(PROC, "TMF")
    is_dates, oos_dates = chronological_split(panels.keys(), args.is_fraction)
    print(f"IS  {is_dates[0].date()} .. {is_dates[-1].date()}  ({len(is_dates)} trade dates)")
    print(f"OOS {oos_dates[0].date()} .. {oos_dates[-1].date()}  ({len(oos_dates)} trade dates)")

    # --- minimum-variance delta, estimated in-sample only --------------------------------
    ch_is = one_minute_changes(pd.concat([panels[d] for d in is_dates]))
    ch_oos = one_minute_changes(pd.concat([panels[d] for d in oos_dates]))
    mv = MVDelta.fit(ch_is)
    mv_report = {
        "coefficients": {"call": vars(mv.call), "put": vars(mv.put)},
        "n_changes_is": int(len(ch_is)),
        "hedge_error_variance_reduction": {
            "is": {
                "all": hedge_error_reduction(ch_is, mv),
                "calls": hedge_error_reduction(ch_is[ch_is["is_call"]], mv),
                "puts": hedge_error_reduction(ch_is[~ch_is["is_call"]], mv),
            },
            "oos": {
                "all": hedge_error_reduction(ch_oos, mv),
                "calls": hedge_error_reduction(ch_oos[ch_oos["is_call"]], mv),
                "puts": hedge_error_reduction(ch_oos[~ch_oos["is_call"]], mv),
            },
        },
    }
    print("MV delta:", json.dumps(_clean(mv_report["hedge_error_variance_reduction"])))

    # --- grid search ----------------------------------------------------------------------
    # Every configuration is run on both samples, but only the in-sample columns are used
    # for selection; the out-of-sample columns feed the "does IS rank predict OOS?" check.
    keys = list(GRID)
    if args.reuse_grid and (RES / "txo_grid.csv").exists():
        grid = pd.read_csv(RES / "txo_grid.csv")
        print(f"  grid: reusing {len(grid)} configurations from {RES / 'txo_grid.csv'}")
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker) as ex:
            futs = [ex.submit(_run_signal_set, m, w, is_dates, oos_dates, mv, args.capital) for m, w in SIGNAL_SETS]
            rows = []
            for f in as_completed(futs):
                part = f.result()
                rows += part
                print(f"  grid {part[0]['model']}_w{part[0]['window']}: {len(part)} configurations  ({time.time() - t0:.0f}s)", flush=True)
        grid = pd.DataFrame(rows).sort_values(["model", "window", *keys]).reset_index(drop=True)
    for c in ("n_trades", "oos_n_trades"):
        grid[c] = grid[c].fillna(0).astype(int)
    grid.to_csv(RES / "txo_grid.csv", index=False, float_format="%.6g")

    eligible = grid[(grid["n_trades"] >= args.min_trades) & grid["sharpe"].notna()]
    best = eligible.sort_values(["sharpe", "total_pnl"], ascending=False).iloc[0]
    print("\nselected (in-sample):\n" + best.to_string())
    cfg = TXOConfig(
        model=best["model"],
        window=int(best["window"]),
        mv=mv,
        **{k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in keys},
    )
    sig, fits = load_signals(PROC, cfg.model, cfg.window)
    cache: dict = {}
    trial_sharpes = grid["sharpe"].to_numpy(float)
    ok = grid[grid["n_trades"] >= args.min_trades]
    rank_corr = float(ok["sharpe"].rank().corr(ok["oos_sharpe"].rank()))
    top = ok.sort_values("sharpe", ascending=False).head(max(1, len(ok) // 10))
    is_oos_check = {
        "configs_with_min_trades": int(len(ok)),
        "spearman_is_vs_oos_sharpe": rank_corr,
        "top_decile_is": {
            "n": int(len(top)),
            "share_profitable_oos": float((top["oos_total_pnl"] > 0).mean()),
            "median_oos_sharpe": float(top["oos_sharpe"].median()),
        },
        "all": {"share_profitable_oos": float((ok["oos_total_pnl"] > 0).mean()), "median_oos_sharpe": float(ok["oos_sharpe"].median())},
    }
    print("IS vs OOS across configurations:", json.dumps(_clean(is_oos_check)))

    res_is = backtest(panels, sig, fits, tmf, cfg, dates=is_dates, cache=cache)
    res_oos = backtest(panels, sig, fits, tmf, cfg, dates=oos_dates, cache=cache)
    s_is = evaluate(res_is, args.capital, trial_sharpes)
    s_oos = evaluate(res_oos, args.capital)
    full = {
        "trades": pd.concat([res_is["trades"], res_oos["trades"]]),
        "daily": pd.concat([res_is["daily"], res_oos["daily"]]),
        "equity": pd.concat([res_is["equity"], res_oos["equity"]]),
    }
    s_full = evaluate(full, args.capital)

    n_trials = int(np.isfinite(trial_sharpes).sum())
    selected = {
        "protocol": {
            "in_sample": [str(is_dates[0].date()), str(is_dates[-1].date()), len(is_dates)],
            "out_of_sample": [str(oos_dates[0].date()), str(oos_dates[-1].date()), len(oos_dates)],
            "selection": f"max in-sample daily Sharpe among configurations with >= {args.min_trades} trades",
            "grid": {"signal_sets": [f"{m}_w{w}" for m, w in SIGNAL_SETS], **GRID},
            "n_configurations": n_trials,
            "capital_twd": args.capital,
            "sharpe_annualisation": f"daily P&L, sqrt({TRADING_DAYS})",
        },
        "config": cfg.as_dict(),
        "mv_delta": mv_report,
        "is_vs_oos_across_configurations": is_oos_check,
        "in_sample": s_is,
        "out_of_sample": s_oos,
        "full_period": s_full,
    }
    (RES / "txo_selected.json").write_text(json.dumps(_clean(selected), indent=2))

    trades = pd.concat([res_is["trades"].assign(sample="IS"), res_oos["trades"].assign(sample="OOS")], ignore_index=True)
    trades.to_csv(RES / "txo_trades_selected.csv", index=False, float_format="%.6g")
    daily = pd.concat([res_is["daily"].rename("pnl").to_frame().assign(sample="IS"), res_oos["daily"].rename("pnl").to_frame().assign(sample="OOS")])
    ctx_rows = {}
    for d, p in panels.items():
        day = p[p["session"] == "day"]
        atm = day[day["x"].abs() <= 0.01]
        f = p.groupby("minute")["F"].first()
        ctx_rows[d] = {"atm_iv_day_median": float(atm["iv"].median()), "forward_range_pct": float(f.max() / f.min() - 1)}
    daily = daily.join(pd.DataFrame.from_dict(ctx_rows, orient="index"))
    daily["n_trades"] = trades.groupby("trade_date").size().reindex(daily.index).fillna(0).astype(int)
    daily.to_csv(RES / "txo_daily_selected.csv", float_format="%.4f")

    # --- ablations on the selected configuration -----------------------------------------
    zero_opt = OptionCosts(fee_per_contract=0.0, tax_rate=0.0, half_spread_ticks=0.0, slippage_ticks=0.0)
    zero_fut = FutureCosts(fee_per_contract=0.0, tax_rate=0.0, slippage_ticks=0.0)
    variants = {
        "selected (MV delta hedge)": cfg,
        "Black-76 delta hedge": replace(cfg, hedge_delta="bs"),
        "no hedge": replace(cfg, hedge=False),
        "no costs (gross)": replace(cfg, option_costs=zero_opt, hedge_costs=zero_fut),
        "slippage 0 ticks": replace(cfg, option_costs=replace(cfg.option_costs, slippage_ticks=0.0)),
        "slippage 1 tick": replace(cfg, option_costs=replace(cfg.option_costs, slippage_ticks=1.0)),
        "slippage 2 ticks": replace(cfg, option_costs=replace(cfg.option_costs, slippage_ticks=2.0)),
        "passive limit entries": replace(cfg, execution="passive"),
    }
    ab_rows = []
    for name, c in variants.items():
        for sample, dates in (("IS", is_dates), ("OOS", oos_dates)):
            r = backtest(panels, sig, fits, tmf, c, dates=dates, cache=cache)
            s = evaluate(r, args.capital)
            ab_rows.append(
                {
                    "variant": name,
                    "sample": sample,
                    **{
                        k: s.get(k)
                        for k in ("n_trades", "win_rate", "total_pnl", "sharpe", "max_drawdown", "max_drawdown_intraday", "option_pnl", "hedge_pnl", "costs")
                    },
                    "daily_pnl_sd": float(r["daily"].std(ddof=1)),
                    "trade_pnl_sd": float(r["trades"]["pnl"].std(ddof=1)) if len(r["trades"]) > 1 else float("nan"),
                }
            )
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(RES / "txo_ablations.csv", index=False, float_format="%.6g")

    # --- figures ------------------------------------------------------------------------------
    plots.save(
        plots.equity_with_split(res_is["daily"], res_oos["daily"], args.capital, "Selected configuration: daily P&L, in-sample then out-of-sample"),
        FIG / "txo_equity_is_oos.png",
    )
    plots.save(plots.grid_distribution(trial_sharpes, s_is["sharpe"], s_oos["sharpe"]), FIG / "txo_grid_sharpes.png")
    plots.save(plots.is_vs_oos(ok["sharpe"], ok["oos_sharpe"], s_is["sharpe"], s_oos["sharpe"], rank_corr), FIG / "txo_is_vs_oos.png")
    order = ["no hedge", "Black-76 delta hedge", "selected (MV delta hedge)"]
    hed = ab[ab["variant"].isin(order)]
    labels = ["no hedge", "Black-76 delta", "min-variance delta"]
    fig, axs = plots.plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, ttl, yl, fmt, scale in (
        (axs[0], "trade_pnl_sd", "Risk: std of P&L per trade", "NT$", "{:,.0f}", 1.0),
        (axs[1], "sharpe", "Sharpe ratio (daily P&L)", "annualised Sharpe", "{:.2f}", 1.0),
    ):
        piv = hed.pivot(index="variant", columns="sample", values=col).reindex(order) * scale
        plots.grouped_bars(labels, {"in-sample": list(piv["IS"]), "out-of-sample": list(piv["OOS"])}, ttl, yl, ax=ax, fmt=fmt)
    fig.suptitle("Same signals and exits, three hedging choices", fontweight="bold", color=plots.INK)
    fig.tight_layout()
    plots.save(fig, FIG / "txo_hedge_ablation.png")
    cost_names = ["no costs (gross)", "slippage 0 ticks", "selected (MV delta hedge)", "slippage 1 tick", "slippage 2 ticks"]
    cst = ab[(ab["variant"].isin(cost_names)) & (ab["sample"] == "OOS")].set_index("variant").reindex(cost_names)
    fig = plots.bars(
        ["gross", "spread only", "spread +\n0.5 tick", "spread +\n1 tick", "spread +\n2 ticks"],
        list(cst["total_pnl"]),
        "Out-of-sample net P&L vs execution cost assumption",
        "NT$",
    )
    plots.save(fig, FIG / "txo_cost_sensitivity.png")

    print("\n=== selected configuration ===")
    for k in ("model", "window", *keys):
        print(f"  {k:>14}: {getattr(cfg, k)}")
    for name, s in (("IS", s_is), ("OOS", s_oos), ("ALL", s_full)):
        print(
            f"  {name:>3}: trades {s.get('n_trades', 0):4d}  win {s.get('win_rate', float('nan')):.1%}  P&L {s['total_pnl']:>10,.0f}  "
            f"Sharpe {s['sharpe']:.2f} [{s['sharpe_ci95'][0]:.2f}, {s['sharpe_ci95'][1]:.2f}]  PSR {s['psr_vs_0']:.2f}  "
            f"MDD {s['max_drawdown']:,.0f} ({s['max_drawdown_pct']:.2%}) intraday {s['max_drawdown_intraday_pct']:.2%}"
        )
    print(f"  deflated Sharpe (IS, {n_trials} trials): {s_is['deflated_sharpe']:.3f}")
    print("\n=== ablations ===")
    print(ab.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
