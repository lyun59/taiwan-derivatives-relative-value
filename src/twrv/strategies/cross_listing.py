"""TSMC across three venues: TAIFEX stock futures (CDF), TWSE shares (2330) and the NYSE ADR (TSM).

One ADR represents five ordinary shares, so its price in TWD per ordinary share is
``P_adr * FX / 5`` (``FX`` in TWD per USD). One CDF contract is 2,000 shares.

**Study 1 - intraday spread (TAIFEX night session x NYSE regular hours).**
While both trade (22:30-05:00 Taipei time in the northern winter) the log spread

    s_t = ln(CDF_t) - ln(P_adr,t * FX_t / 5)

is standardised with the linearly weighted mean and standard deviation of the previous
``window`` minutes of the same session:
``z_t = (s_t - WMA_{t-1}) / WSD_{t-1}``. It is traded two ways:

* mean reversion - ``z >= +k``: sell CDF / buy ADR (spread expected to fall), and vice versa;
* momentum - ``z >= +k``: buy CDF / sell ADR (follow the move), and vice versa;

with exits at ``|z| <= z_exit`` (in the entry direction), a time stop, and a flat
position before the overlap ends. Decisions use minute-``t`` closes; both legs execute
at the next minute's open plus half-spread and slippage.

**Study 2 - daily lead-lag (2010-).**
The NYSE session that ends at 04:00-05:00 Taipei time carries news the TWSE has not
seen yet. With the pre-open premium ``p_t = ln(P_adr,u(t) * FX / 5) - ln(Close_{t-1})``
(``u(t)``: last NYSE session before Taipei day ``t``):

    m_t   = p_t - mean(p_{t-20..t-1})       ADR move since the last Taipei close
    gap_t = ln(Open_t / Close_{t-1})        Taipei opening gap (dividend-adjusted)
    u_t   = m_t - gap_t                     part of the ADR move not yet in the open
    oc_t  = ln(Close_t / Open_t)            Taipei open-to-close return

``gap ~ m`` measures how much of the ADR move the opening auction absorbs; ``oc ~ u``
whether the remainder is still tradable after the open (momentum) or reverses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from twrv.backtest.costs import CDF_SHARES, CDF_TICK

ADR_RATIO = 5
TPE = "Asia/Taipei"
NY = "America/New_York"


# ----------------------------------------------------------------------------- intraday


def build_intraday_panel(cdf: pd.DataFrame, adr: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """Align front-month CDF bars (naive Taipei time) with ADR and FX bars (UTC) on NYSE minutes.

    Returns one row per NYSE regular-hours minute that falls inside a TAIFEX night
    session in ``cdf``: ADR open/close, FX (last quote at or before the minute), CDF
    open/close when it traded in that minute, the last CDF price and its age.
    """
    a = adr[["Open", "Close"]].rename(columns={"Open": "adr_open", "Close": "adr_close"})
    a = a.rename_axis("ts_utc").reset_index().sort_values("ts_utc")
    f = fx[["Close"]].rename(columns={"Close": "fx"}).rename_axis("ts_utc").reset_index().sort_values("ts_utc")
    df = pd.merge_asof(a, f, on="ts_utc", direction="backward", tolerance=pd.Timedelta("30min"))

    c = cdf[["minute", "trade_date", "expiry", "open", "close", "volume"]].copy()
    c["ts_utc"] = c["minute"].dt.tz_localize(TPE).dt.tz_convert("UTC").astype(df["ts_utc"].dtype)
    c = c.rename(columns={"open": "cdf_open", "close": "cdf_close", "volume": "cdf_volume"}).drop(columns="minute")
    df = df.merge(c, on="ts_utc", how="left")
    df["us_date"] = df["ts_utc"].dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    g = df.groupby("us_date")
    df["trade_date"] = g["trade_date"].transform(lambda s: s.ffill().bfill())
    df["expiry"] = g["expiry"].transform(lambda s: s.ffill().bfill())
    df = df[df["trade_date"].notna()].reset_index(drop=True)

    g = df.groupby("us_date")
    df["cdf_last"] = g["cdf_close"].ffill()
    last_ts = df["ts_utc"].where(df["cdf_close"].notna())
    df["cdf_age_min"] = (df["ts_utc"] - last_ts.groupby(df["us_date"]).ffill()).dt.total_seconds() / 60.0
    df["implied"] = df["adr_close"] * df["fx"] / ADR_RATIO
    df["spread"] = np.log(df["cdf_last"]) - np.log(df["implied"])
    df["min_to_end"] = (g["ts_utc"].transform("max") - df["ts_utc"]).dt.total_seconds() / 60.0
    return df


def wma_zscore(s: pd.Series, groups: pd.Series, window: int) -> pd.Series:
    """``(s_t - m_{t-1}) / sd_{t-1}`` with m, sd the linearly weighted mean and standard
    deviation of the previous ``window`` values of the same group (newest weight highest)."""
    w = np.arange(1, window + 1, dtype=float)
    w /= w.sum()
    vals = s.to_numpy(float)
    out = np.full(len(vals), np.nan)
    for ix in groups.groupby(groups, sort=False).indices.values():
        x = vals[ix]
        if len(x) <= window:
            continue
        win = np.lib.stride_tricks.sliding_window_view(x, window)[:-1]
        m = win @ w
        sd = np.sqrt(((win - m[:, None]) ** 2) @ w)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(sd > 1e-9, (x[window:] - m) / sd, np.nan)
        out[ix[window:]] = z
    return pd.Series(out, index=s.index)


@dataclass(frozen=True)
class SpreadConfig:
    mode: str = "mean_reversion"  # or "momentum"
    window: int = 60
    z_entry: float = 2.0
    z_exit: float = 0.5
    max_hold_min: int = 60
    flat_before_close_min: int = 5
    max_stale_min: float = 1.0  # the CDF must have traded within this many minutes to signal
    cdf_half_spread_ticks: float = 0.5
    cdf_slippage_ticks: float = 0.0
    cdf_fee: float = 7.0  # TWD per contract per side (TAIFEX schedule: 3 + 2 + 2)
    cdf_tax: float = 0.00002  # of notional, per side
    adr_half_spread_bp: float = 1.0
    adr_commission_usd: float = 0.0035  # per ADR per side (assumption)


def backtest_spread(panel: pd.DataFrame, cfg: SpreadConfig, sessions=None) -> dict:
    """Event-driven backtest of the CDF/ADR spread: 1 CDF contract against equal-notional ADRs."""
    df = panel if sessions is None else panel[panel["us_date"].isin(sessions)]
    z_all = wma_zscore(df["spread"], df["us_date"], cfg.window).to_numpy()
    trades = []
    cdf_cost = (cfg.cdf_half_spread_ticks + cfg.cdf_slippage_ticks) * CDF_TICK
    for day, ix in df.groupby("us_date", sort=True).indices.items():
        d = df.iloc[ix]
        z = z_all[ix]
        cdf_open, cdf_last = d["cdf_open"].to_numpy(float), d["cdf_last"].to_numpy(float)
        adr_open, adr_close = d["adr_open"].to_numpy(float), d["adr_close"].to_numpy(float)
        fx, age, to_end = d["fx"].to_numpy(float), d["cdf_age_min"].to_numpy(float), d["min_to_end"].to_numpy(float)
        # Exits are valued at the session's last FX quote: a gap in the FX feed must not make
        # a trade's P&L NaN. FX only converts the ADR leg's USD P&L, so staleness is immaterial.
        fx_mark = d["fx"].ffill().to_numpy(float)
        ts = d["ts_utc"].to_numpy()
        n = len(d)
        pos = None
        i = 0
        while i < n:
            if pos is None:
                ok = (
                    math.isfinite(z[i])
                    and abs(z[i]) >= cfg.z_entry
                    and age[i] <= cfg.max_stale_min
                    and to_end[i] > cfg.flat_before_close_min + 1
                    and i + 1 < n
                    and math.isfinite(cdf_open[i + 1])
                    and math.isfinite(fx[i + 1])
                )
                if ok:
                    zsgn = 1.0 if z[i] > 0 else -1.0
                    q = -zsgn if cfg.mode == "mean_reversion" else zsgn  # +1: long CDF / short ADR
                    j = i + 1
                    cdf_px = cdf_open[j] + q * cdf_cost
                    adr_px = adr_open[j] * (1 - q * cfg.adr_half_spread_bp / 1e4)
                    n_adr = round(CDF_SHARES * cdf_open[j] / (adr_open[j] * fx[j]))
                    pos = dict(q=q, zsgn=zsgn, i0=j, cdf_px=cdf_px, adr_px=adr_px, n_adr=n_adr, entry_z=z[i], cdf_ref=cdf_open[j], adr_ref=adr_open[j])
                    i = j
                    continue
                i += 1
                continue
            # position open: exit decision at the close of minute i, execution at the next CDF print
            held = (ts[i] - ts[pos["i0"]]) / np.timedelta64(1, "m")
            reason = None
            if to_end[i] <= cfg.flat_before_close_min or i == n - 1:
                reason = "session_end"
            elif math.isfinite(z[i]) and pos["zsgn"] * z[i] <= cfg.z_exit:
                reason = "z_exit"
            elif held >= cfg.max_hold_min:
                reason = "time_stop"
            if reason is None:
                i += 1
                continue
            j = i + 1
            while j < n and not math.isfinite(cdf_open[j]):
                j += 1
            if j < n:
                cdf_ref, adr_ref, fx_x = cdf_open[j], adr_open[j], fx_mark[j]
            else:  # no further CDF print this session: last price, last ADR close
                j = n - 1
                cdf_ref, adr_ref, fx_x = cdf_last[j], adr_close[j], fx_mark[j]
            q = pos["q"]
            cdf_x = cdf_ref - q * cdf_cost
            adr_x = adr_ref * (1 + q * cfg.adr_half_spread_bp / 1e4)
            cdf_pnl = q * CDF_SHARES * (cdf_x - pos["cdf_px"])
            adr_pnl = -q * pos["n_adr"] * (adr_x - pos["adr_px"]) * fx_x
            gross = q * CDF_SHARES * (cdf_ref - pos["cdf_ref"]) - q * pos["n_adr"] * (adr_ref - pos["adr_ref"]) * fx_x
            fees = 2 * cfg.cdf_fee + cfg.cdf_tax * CDF_SHARES * (pos["cdf_px"] + cdf_x) + 2 * pos["n_adr"] * cfg.adr_commission_usd * fx_x
            trades.append(
                {
                    "us_date": day,
                    "trade_date": d["trade_date"].iat[0],
                    "entry_time": pd.Timestamp(ts[pos["i0"]]),
                    "exit_time": pd.Timestamp(ts[j]),
                    "side": "long_cdf" if q > 0 else "short_cdf",
                    "entry_z": pos["entry_z"],
                    "n_adr": pos["n_adr"],
                    "gross_pnl": gross,
                    "cdf_pnl": cdf_pnl,
                    "adr_pnl": adr_pnl,
                    "fees": fees,
                    "pnl": cdf_pnl + adr_pnl - fees,
                    "hold_min": (ts[j] - ts[pos["i0"]]) / np.timedelta64(1, "m"),
                    "exit_reason": reason,
                }
            )
            pos = None
            i = j + 1
    t = pd.DataFrame(trades)
    days = sorted(df["us_date"].unique())
    daily = t.groupby("us_date")["pnl"].sum().reindex(days, fill_value=0.0) if len(t) else pd.Series(0.0, index=days)
    daily.index.name = "us_date"
    return {"trades": t, "daily": daily, "z": pd.Series(z_all, index=df.index)}


# ----------------------------------------------------------------------------- daily


def clean_fx(fx: pd.Series, jump: float = 0.02) -> pd.Series:
    """Drop isolated bad prints in Yahoo's daily USD/TWD series: a move of more than
    ``jump`` that is fully reversed the next day (real moves, e.g. May 2025, persist)."""
    s = fx.dropna()
    s = s[s > 0]
    for _ in range(3):
        r = np.log(s).diff()
        spike = (r.abs() > jump) & (r.shift(-1).abs() > jump) & (np.sign(r) != np.sign(r.shift(-1)))
        if not spike.any():
            break
        s = s[~spike]
    return s


def daily_panel(adr: pd.DataFrame, local: pd.DataFrame, fx: pd.DataFrame, baseline: int = 20) -> pd.DataFrame:
    """One row per TWSE trading day with the lead-lag variables defined in the module docstring."""
    loc = local.dropna(subset=["Open", "Close", "Adj Close"])
    loc = loc[(loc["Open"] > 0) & (loc["Volume"] > 0)].sort_index()
    adr = adr.dropna(subset=["Close"]).sort_index()
    fxs = clean_fx(fx["Close"])
    fx_on_adr = fxs.reindex(fxs.index.union(adr.index)).ffill().reindex(adr.index)
    adr_twd = (adr["Close"] * fx_on_adr / ADR_RATIO).dropna()

    tw = loc.index
    us = adr_twd.index
    k = np.searchsorted(us.values, tw.values, side="left") - 1  # last NYSE date strictly before t
    out = pd.DataFrame(index=tw)
    out["us_date"] = pd.DatetimeIndex(np.where(k >= 0, us.values[np.clip(k, 0, None)], np.datetime64("NaT")))
    out["prev_date"] = pd.Series(tw, index=tw).shift(1)
    out["adr_twd"] = np.where(k >= 0, adr_twd.to_numpy()[np.clip(k, 0, None)], np.nan)
    adj = loc["Adj Close"] / loc["Close"]
    close_adj = loc["Close"] * adj
    out["close_prev"] = loc["Close"].shift(1)
    out["premium"] = np.log(out["adr_twd"]) - np.log(out["close_prev"])
    # the NYSE session must have happened after the previous Taipei close
    out.loc[~(out["us_date"] >= out["prev_date"]), "premium"] = np.nan
    out["m"] = out["premium"] - out["premium"].rolling(baseline, min_periods=baseline // 2).mean().shift(1)
    out["gap"] = np.log(loc["Open"] * adj) - np.log(close_adj.shift(1))
    out["oc"] = np.log(loc["Close"] / loc["Open"])
    out["u"] = out["m"] - out["gap"]
    return out.dropna(subset=["m", "gap", "oc"])


def same_day_premium(adr: pd.DataFrame, local: pd.DataFrame, fx: pd.DataFrame) -> pd.Series:
    """ADR premium on calendar dates when both markets traded (closes ~15 hours apart)."""
    fxs = clean_fx(fx["Close"])
    both = adr.index.intersection(local.dropna(subset=["Close"]).index)
    f = fxs.reindex(fxs.index.union(both)).ffill().reindex(both)
    return np.log(adr.loc[both, "Close"] * f / ADR_RATIO) - np.log(local.loc[both, "Close"])


def ols(y, x) -> dict:
    """Univariate OLS with heteroskedasticity-robust (HC1) standard errors."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    ok = np.isfinite(x) & np.isfinite(y)
    y, x = y[ok], x[ok]
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = (X * e[:, None]).T @ (X * e[:, None])
    cov = xtx_inv @ meat @ xtx_inv * n / (n - 2)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return {"n": int(n), "alpha": float(beta[0]), "beta": float(beta[1]), "t_beta": float(beta[1] / se[1]), "r2": float(r2)}


def ar1_half_life(s: pd.Series) -> dict:
    x = s.dropna().to_numpy(float)
    res = ols(x[1:], x[:-1])
    phi = res["beta"]
    hl = math.log(0.5) / math.log(phi) if 0 < phi < 1 else float("inf")
    return {"phi": phi, "half_life_days": hl, "n": res["n"]}


def backtest_daily(panel: pd.DataFrame, direction: int, threshold: float, cost_rt: float) -> pd.DataFrame:
    """Trade 2330 from the opening to the closing auction when ``|u_t| > threshold``.

    ``direction=+1`` follows the ADR's unabsorbed move (momentum), ``-1`` fades it.
    Returns per-day position and net return (fraction of capital, one unit of notional).
    """
    pos = np.where(panel["u"].abs() > threshold, np.sign(panel["u"]) * direction, 0.0)
    gross = pos * (np.exp(panel["oc"]) - 1.0)
    net = gross - np.abs(pos) * cost_rt
    return pd.DataFrame({"pos": pos, "gross": gross, "ret": net}, index=panel.index)
