"""Matplotlib figures for the README / reports (one consistent, quiet style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK = "#1f2933"
MUTED = "#7b8794"
GRID = "#e4e7eb"
BLUE = "#2f6fb0"
ORANGE = "#d9822b"
GREEN = "#2e8b57"
RED = "#c0392b"
GRAY = "#9aa5b1"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.family": "DejaVu Sans",
    }
)


def save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def smile_snapshot(window_obs: pd.DataFrame, current: pd.DataFrame, curves: dict, z_entry: float, title: str):
    """IV smile at one minute: window observations, current minute, fitted curves, flagged points."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.scatter(window_obs["x"] * 100, window_obs["iv"] * 100, s=10, color=GRAY, alpha=0.5, label="OTM trades, previous minutes")
    for cp, mk in (("C", "o"), ("P", "s")):
        c = current[current["cp"] == cp]
        ax.scatter(c["x"] * 100, c["iv"] * 100, s=26, marker=mk, color=INK, label=f"current minute ({'calls' if cp == 'C' else 'puts'})")
    xs = np.linspace(window_obs["x"].min(), window_obs["x"].max(), 200)
    for (name, f), col in zip(curves.items(), (BLUE, ORANGE)):
        ax.plot(xs * 100, f.predict(xs) * 100, color=col, lw=2, label=f"{name} fit")
    flag = current[current["z"].abs() >= z_entry]
    if len(flag):
        ax.scatter(flag["x"] * 100, flag["iv"] * 100, s=140, facecolors="none", edgecolors=RED, lw=1.6, label=f"|z| >= {z_entry:g}")
    ax.set_xlabel("log-moneyness ln(K/F)  (%)")
    ax.set_ylabel("implied volatility (%)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def reversion_profile(profile: pd.DataFrame, horizons=(1, 2, 5, 10, 20)):
    """Average change of the residual after h minutes, by z-score bucket."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), sharey=False)
    buckets = [b for b in profile.index if abs(b.mid) > 1.5 or np.isinf(b.left) or np.isinf(b.right)]
    cmap = plt.get_cmap("coolwarm")
    for i, b in enumerate(buckets):
        row = profile.loc[b]
        col = cmap(i / max(len(buckets) - 1, 1))
        ys = [row[f"rev_{h}m_vp"] for h in horizons]
        axs[0].plot(horizons, ys, marker="o", color=col, label=f"z in {b}")
        yt = [0.0] + [row[f"tradable_{h}m_vp"] for h in horizons[1:]]
        axs[1].plot(horizons, yt, marker="o", color=col)
    axs[0].axhline(0, color=MUTED, lw=0.8)
    axs[1].axhline(0, color=MUTED, lw=0.8)
    axs[0].set_title("Residual reversion from the signal minute")
    axs[1].set_title("...what is left after a 1-minute delay")
    for ax in axs:
        ax.set_xlabel("minutes after signal")
        ax.set_ylabel("mean change of residual (vol pts)")
    axs[0].legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    return fig


def delta_bias(table: pd.DataFrame):
    """Empirical dC/dF vs Black-76 delta by delta bucket (calls and puts)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for cp, col in (("call", BLUE), ("put", ORANGE)):
        t = table[table["type"] == cp]
        ax.scatter(t["bs_delta"], t["empirical"], s=40, color=col, label=f"{cp}s: empirical", zorder=3)
        if "mv_delta" in t:
            ax.scatter(t["bs_delta"], t["mv_delta"], s=60, marker="_", color=INK, lw=1.8, zorder=4, label="minimum-variance delta" if cp == "put" else None)
    lim = [-1, 1]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", label="empirical = Black-76")
    ax.set_xlabel("Black-76 delta (bucket mean)")
    ax.set_ylabel("empirical one-minute dC/dF")
    ax.set_title("Black-76 over-hedges calls; the MV delta corrects it")
    ax.legend(loc="upper left")
    return fig


def equity_with_split(daily_is: pd.Series, daily_oos: pd.Series, capital: float, title: str):
    d = pd.concat([daily_is, daily_oos]).sort_index()
    eq = capital + d.cumsum()
    peak = eq.cummax()
    dd = (eq - peak) / peak
    fig, axs = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    x = np.arange(len(d))
    labels = [pd.Timestamp(i).strftime("%m-%d") for i in d.index]
    n_is = len(daily_is)
    for ax in axs:
        ax.axvspan(n_is - 0.5, len(d) - 0.5, color="#fdf2e9", zorder=0)
    axs[0].plot(x, (eq - capital) / 1000, color=INK, lw=2, marker="o", ms=3)
    axs[0].axhline(0, color=MUTED, lw=0.8)
    axs[0].set_ylabel("cumulative P&L (NT$k)")
    axs[0].set_title(title)
    top = axs[0].get_ylim()[1]
    axs[0].text(0, top * 0.95, "in-sample", ha="left", va="top", color=MUTED)
    axs[0].text(n_is, top * 0.95, "out-of-sample", ha="left", va="top", color=ORANGE)
    axs[1].bar(x, d.values / 1000, color=[GREEN if v > 0 else RED for v in d.values], width=0.7)
    axs[1].axhline(0, color=MUTED, lw=0.8)
    axs[1].set_ylabel("daily P&L (NT$k)")
    axs[2].fill_between(x, dd.values * 100, 0, color=RED, alpha=0.35, step=None)
    axs[2].set_ylabel("drawdown (%)")
    axs[2].set_xticks(x[::2])
    axs[2].set_xticklabels(labels[::2], rotation=0)
    fig.tight_layout()
    return fig


def bars(labels, values, title, ylabel, colors=None, annotate_fmt="{:,.0f}"):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    cols = colors or [GREEN if v > 0 else RED for v in values]
    b = ax.bar(labels, values, color=cols, width=0.6)
    ax.axhline(0, color=MUTED, lw=0.8)
    for rect, v in zip(b, values):
        ax.annotate(
            annotate_fmt.format(v),
            (rect.get_x() + rect.get_width() / 2, v),
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=8,
            color=INK,
            xytext=(0, 2 if v >= 0 else -2),
            textcoords="offset points",
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    return fig


def grouped_bars(categories, series: dict, title: str, ylabel: str, ax=None, fmt="{:.2f}"):
    """Bars grouped by category, one colour per series (e.g. in-sample / out-of-sample)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(categories))
    for k, ((name, vals), col) in enumerate(zip(series.items(), (BLUE, ORANGE, GREEN, GRAY))):
        b = ax.bar(x + (k - (n - 1) / 2) * width, vals, width=width * 0.92, color=col, label=name)
        for rect, v in zip(b, vals):
            ax.annotate(
                fmt.format(v),
                (rect.get_x() + rect.get_width() / 2, v),
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.5,
                color=INK,
                xytext=(0, 2 if v >= 0 else -2),
                textcoords="offset points",
            )
    ax.axhline(0, color=MUTED, lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.22 * (hi - lo))  # headroom for the legend
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2)
    return ax.figure if own else ax


def grid_distribution(is_sharpes: np.ndarray, chosen_is: float, chosen_oos: float):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    s = np.asarray(is_sharpes, float)
    s = s[np.isfinite(s)]
    ax.hist(s, bins=40, color=GRAY, edgecolor="white")
    ax.axvline(chosen_is, color=BLUE, lw=2, label=f"selected, in-sample SR = {chosen_is:.2f}")
    ax.axvline(chosen_oos, color=ORANGE, lw=2, ls="--", label=f"selected, out-of-sample SR = {chosen_oos:.2f}")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("annualised Sharpe ratio (in-sample)")
    ax.set_ylabel("number of configurations")
    ax.set_title(f"Parameter search: {len(s)} configurations evaluated in-sample")
    ax.legend()
    return fig


def is_vs_oos(is_sharpe, oos_sharpe, chosen_is: float, chosen_oos: float, rank_corr: float):
    """Each grid configuration: in-sample vs out-of-sample Sharpe ratio."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(is_sharpe, oos_sharpe, s=9, color=GRAY, alpha=0.6, label="grid configurations")
    ax.scatter([chosen_is], [chosen_oos], s=90, color=ORANGE, edgecolor=INK, zorder=3, label="selected (best in-sample)")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("in-sample Sharpe (20 days)")
    ax.set_ylabel("out-of-sample Sharpe (10 days)")
    ax.set_title(f"Does in-sample rank carry over?  Spearman rho = {rank_corr:.2f}")
    ax.legend(loc="lower right")
    return fig


def premium_history(premium: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(premium.index, premium * 100, color=GRAY, lw=0.6, label="daily (closes ~15 h apart)")
    ax.plot(premium.index, premium.rolling(60).mean() * 100, color=BLUE, lw=1.8, label="60-day mean")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("ADR premium (%)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig


def binned_scatter(panels: list[tuple[pd.Series, pd.Series, str, str, str]], n_bins: int = 20, identity: tuple[bool, ...] = ()):
    """Side-by-side binned scatter plots: (x, y, xlabel, ylabel, title) per panel."""
    fig, axs = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.0))
    axs = np.atleast_1d(axs)
    for k, (ax, (x, y, xl, yl, tt)) in enumerate(zip(axs, panels)):
        d = pd.DataFrame({"x": x, "y": y}).dropna()
        d["b"] = pd.qcut(d["x"], n_bins, duplicates="drop")
        g = d.groupby("b", observed=True).agg(x=("x", "mean"), y=("y", "mean"), se=("y", "sem"))
        ax.errorbar(g["x"] * 100, g["y"] * 100, yerr=1.96 * g["se"] * 100, fmt="o", color=BLUE, ms=4, capsize=2, lw=1)
        if k < len(identity) and identity[k]:
            lim = np.array([g["x"].min(), g["x"].max()]) * 100
            ax.plot(lim, lim, color=MUTED, ls="--", lw=1, label="full pass-through")
            ax.legend(loc="upper left")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(tt)
    fig.tight_layout()
    return fig


def spread_session(df: pd.DataFrame, z: pd.Series, trades: pd.DataFrame, title: str, z_entry: float | None = None):
    """One NYSE session: CDF-vs-ADR spread (bp) with its WMA z-score and the trades taken."""
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    t = df["ts_utc"].dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    axs[0].plot(t, df["spread"] * 1e4, color=INK, lw=1)
    axs[0].set_ylabel("ln(CDF) - ln(ADR x FX / 5)  (bp)")
    axs[0].set_title(title)
    axs[1].plot(t, z, color=BLUE, lw=0.9)
    axs[1].axhline(0, color=MUTED, lw=0.8)
    if z_entry is not None:
        for lv in (z_entry, -z_entry):
            axs[1].axhline(lv, color=RED, lw=0.8, ls="--")
    axs[1].set_ylabel("WMA z-score")
    for _, tr in trades.iterrows():
        t0 = tr["entry_time"].tz_convert("Asia/Taipei").tz_localize(None)
        t1 = tr["exit_time"].tz_convert("Asia/Taipei").tz_localize(None)
        col = GREEN if tr["pnl"] > 0 else RED
        for ax in axs:
            ax.axvspan(t0, t1, color=col, alpha=0.15, lw=0)
    axs[1].set_xlabel("Taipei time")
    fig.tight_layout()
    return fig
