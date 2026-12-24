"""Build the per-minute option panel used for smile calibration and trading.

For every trade date the panel keeps the *front* expiry (nearest contract that does
not expire that day). Implied volatilities are computed **trade by trade** against a
forward synchronised to the second, then aggregated to one-minute bars:

    F_trade = TX_last(t_trade) + basis(minute)

* ``TX_last``  last TX index-futures trade at or before the option trade
* ``basis``    causal rolling median of (put-call-parity forward - TX), see
               :mod:`twrv.pricing.forward`

Pricing a minute-VWAP option price against a minute-VWAP future (a naive
approach) mixes prices from different moments: when the index moves 30 points inside
a minute, a near-the-money print is mis-measured by more than one volatility point,
which is larger than the typical smile residual. Synchronising per trade removes most
of these spurious "mispricings".

Panel columns per (minute, call/put, strike) bar:

* ``iv``     volume-weighted implied volatility of the bar's trades
* ``F``, ``T``, ``x = ln(K/F)``; ``otm`` flags the out-of-the-money leg used in the smile
* ``noise``  IV uncertainty implied by the bid-ask spread: half-spread / vega
* ``w``      regression weight  sqrt(volume) / (noise^2 + model_err^2)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from twrv.backtest.costs import txo_tick
from twrv.data import calendar as cal
from twrv.data.taifex import front_future
from twrv.pricing import black76 as b76
from twrv.pricing.forward import anchored_forward, pcp_forward_points


@dataclass(frozen=True)
class PanelConfig:
    rate: float = 0.017  # TWD risk-free rate (approx. 1y deposit / CP rate)
    min_price: float = 0.5  # ignore trades below this premium (tick noise)
    max_abs_x: float = 0.10  # keep |ln K/F| <= 10%
    half_spread_ticks: float = 0.5  # quoted half-spread assumed for the IV-noise weight
    model_err: float = 0.005  # 0.5 vol point floor on model error in the weights
    forward_window: int = 30  # minutes in the rolling basis median
    anchor_future: str = "TX"


def _front_ticks(fut_ticks: pd.DataFrame, product: str) -> pd.DataFrame:
    t = fut_ticks[fut_ticks["product"] == product]
    if t.empty:
        return t
    exp = t.groupby("expiry")["qty"].sum().idxmax()
    return t[t["expiry"] == exp]


def build_day_panel(
    opt_ticks: pd.DataFrame,
    opt_bars: pd.DataFrame,
    fut_ticks: pd.DataFrame,
    fut_bars: pd.DataFrame,
    cfg: PanelConfig = PanelConfig(),
) -> pd.DataFrame:
    if opt_bars.empty:
        return pd.DataFrame()
    trade_date = pd.Timestamp(opt_bars["trade_date"].iloc[0])
    expiry = cal.front_expiry(list(opt_bars["expiry"].unique()), trade_date)
    if expiry is None:
        return pd.DataFrame()
    exp_ts = cal.expiry_timestamp(expiry)

    # 1) per-minute basis between the parity forward and the TX future (causal)
    b = opt_bars[opt_bars["expiry"] == expiry].copy()
    b["T"] = cal.year_fraction(b["minute"], pd.Series(exp_ts, index=b.index))
    b = b[b["T"] > 0]
    fut_min = front_future(fut_bars, cfg.anchor_future)[["minute", "vwap"]].rename(columns={"vwap": "fut"})
    fwd = anchored_forward(pcp_forward_points(b, cfg.rate), fut_min, b[["minute", "expiry"]], window=cfg.forward_window)

    # 2) trade-by-trade forward and implied volatility
    t = opt_ticks[(opt_ticks["expiry"] == expiry) & (opt_ticks["price"] >= cfg.min_price)].copy()
    t["minute"] = t["ts"].dt.floor("min")
    t = t.merge(fwd[["minute", "basis"]], on="minute", how="inner").dropna(subset=["basis"])
    tx = _front_ticks(fut_ticks, cfg.anchor_future)[["ts", "price"]].rename(columns={"price": "tx"})
    tx = tx.groupby("ts", as_index=False)["tx"].last()
    t = pd.merge_asof(t.sort_values("ts"), tx.sort_values("ts"), on="ts", direction="backward")
    t = t.dropna(subset=["tx"])
    t["F"] = t["tx"] + t["basis"]
    T_tr = ((exp_ts - t["ts"]).dt.total_seconds().to_numpy() - 0.5) / cal.SECONDS_PER_YEAR
    is_call = (t["cp"] == "C").to_numpy()
    t["iv"] = b76.implied_vol(t["price"].to_numpy(), t["F"].to_numpy(), t["strike"].to_numpy(), T_tr, cfg.rate, is_call)
    t["T"] = T_tr
    t = t.dropna(subset=["iv"])
    t["q_iv"] = t["qty"] * t["iv"]
    t["q_F"] = t["qty"] * t["F"]
    agg = t.groupby(["minute", "cp", "strike"]).agg(q=("qty", "sum"), q_iv=("q_iv", "sum"), q_F=("q_F", "sum"), T=("T", "mean"))
    agg["iv"] = agg["q_iv"] / agg["q"]
    agg["F"] = agg["q_F"] / agg["q"]
    agg = agg[["iv", "F", "T"]].reset_index()

    # 3) join with the bar prices and derive the regression inputs
    p = b.drop(columns=["T"]).merge(agg, on=["minute", "cp", "strike"], how="inner")
    p = p.merge(fwd[["minute", "fut"]], on="minute", how="left")
    is_call = (p["cp"] == "C").to_numpy()
    F, K, T, iv = (p[c].to_numpy(float) for c in ("F", "strike", "T", "iv"))
    p["x"] = np.log(K / F)
    p["vega"] = b76.vega(F, K, T, cfg.rate, iv)
    p["delta"] = b76.delta(F, K, T, cfg.rate, iv, is_call)
    p["otm"] = np.where(is_call, K >= F, K < F)
    p["tick"] = txo_tick(p["vwap"].to_numpy())
    p["noise"] = cfg.half_spread_ticks * p["tick"] / np.maximum(p["vega"], 1e-9)
    p["w"] = np.sqrt(p["volume"]) / (p["noise"] ** 2 + cfg.model_err**2)
    p = p[(p["x"].abs() <= cfg.max_abs_x) & (p["iv"] > 0.01) & (p["iv"] < 3.0)]
    p["trade_date"] = trade_date
    cols = [
        "minute",
        "trade_date",
        "session",
        "expiry",
        "cp",
        "strike",
        "open",
        "high",
        "low",
        "close",
        "vwap",
        "volume",
        "n_trades",
        "T",
        "fut",
        "F",
        "iv",
        "x",
        "vega",
        "delta",
        "otm",
        "tick",
        "noise",
        "w",
    ]
    return p[cols].sort_values(["minute", "strike", "cp"]).reset_index(drop=True)
