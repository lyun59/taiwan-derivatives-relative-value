"""Minimum-variance delta (Hull & White, 2017, *Optimal delta hedging for options*).

Equity-index implied volatility falls when the index rises (TAIEX: about -2.9 vol points
per +1%), so the Black-Scholes delta over-hedges calls. Hull & White model the expected
volatility response as a quadratic in the (call) delta:

    dC - D_BS dF = vega / (F sqrt(T)) * (a + b D + c D^2) * dF + e

    D_MV = D_BS + vega / (F sqrt(T)) * (a + b D + c D^2)

with ``D`` the call-equivalent delta (a put's delta plus the discount factor). The
coefficients are estimated by least squares on one-minute option and forward changes
of the *in-sample* period only, separately for calls and puts: on TAIEX the call wing
is where Black-Scholes deltas are biased, while put deltas are already close to
unbiased (the steep put skew offsets the spot-vol effect).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HullWhiteCoefs:
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0

    def correction(self, delta_call_equiv, vega, F, T) -> np.ndarray:
        d = np.asarray(delta_call_equiv, float)
        scale = np.asarray(vega, float) / (np.asarray(F, float) * np.sqrt(np.asarray(T, float)))
        return scale * (self.a + self.b * d + self.c * d * d)


def one_minute_changes(panel: pd.DataFrame, rate: float = 0.017) -> pd.DataFrame:
    """Consecutive one-minute changes of each option's last price and forward (same session)."""
    p = panel.sort_values(["trade_date", "cp", "strike", "minute"])
    g = p.groupby(["trade_date", "cp", "strike"], sort=False)
    out = pd.DataFrame(
        {
            "dC": g["close"].diff(),
            "dF": g["F"].diff(),
            "gap": g["minute"].diff().dt.total_seconds(),
            "same_session": g["session"].shift() == p["session"],
            "delta": g["delta"].shift(),
            "vega": g["vega"].shift(),
            "F": g["F"].shift(),
            "T": g["T"].shift(),
            "is_call": p["cp"] == "C",
            "trade_date": p["trade_date"],
        }
    )
    out = out[(out["gap"] == 60) & out["same_session"]].dropna(subset=["dC", "dF", "delta", "vega"])
    D = np.exp(-rate * out["T"])
    out["delta_c"] = np.where(out["is_call"], out["delta"], out["delta"] + D)
    return out


def fit_hull_white(changes: pd.DataFrame) -> HullWhiteCoefs:
    c = changes
    y = c["dC"] - c["delta"] * c["dF"]
    s = c["vega"] / (c["F"] * np.sqrt(c["T"])) * c["dF"]
    X = np.column_stack([s, s * c["delta_c"], s * c["delta_c"] ** 2])
    coef, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
    return HullWhiteCoefs(*map(float, coef))


@dataclass(frozen=True)
class MVDelta:
    """Separate Hull-White coefficients for calls and puts."""

    call: HullWhiteCoefs = HullWhiteCoefs()
    put: HullWhiteCoefs = HullWhiteCoefs()

    @classmethod
    def fit(cls, changes: pd.DataFrame) -> MVDelta:
        return cls(call=fit_hull_white(changes[changes["is_call"]]), put=fit_hull_white(changes[~changes["is_call"]]))

    def delta(self, delta_bs, vega, F, T, is_call, rate: float = 0.017) -> np.ndarray:
        d = np.asarray(delta_bs, float)
        D = np.exp(-rate * np.asarray(T, float))
        dc = np.where(is_call, d, d + D)
        corr = np.where(is_call, self.call.correction(dc, vega, F, T), self.put.correction(dc, vega, F, T))
        return d + corr


def hedge_error_reduction(changes: pd.DataFrame, model: HullWhiteCoefs | MVDelta) -> float:
    """1 - SSE(minimum-variance hedge) / SSE(Black-Scholes hedge)."""
    c = changes
    e_bs = c["dC"] - c["delta"] * c["dF"]
    if isinstance(model, MVDelta):
        d_mv = model.delta(c["delta"], c["vega"], c["F"], c["T"], c["is_call"].to_numpy())
    else:
        d_mv = c["delta"] + model.correction(c["delta_c"], c["vega"], c["F"], c["T"])
    e_mv = c["dC"] - d_mv * c["dF"]
    return float(1.0 - np.sum(e_mv**2) / np.sum(e_bs**2))
