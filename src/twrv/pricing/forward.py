"""Put-call-parity implied forwards for TXO expiries.

For a European call/put pair on the same strike, ``C - P = D (F - K)``, so every
strike where both legs traded in the same minute gives an estimate

    F_K = K + exp(rT) (C_K - P_K).

Near-the-money pairs are the most informative (both legs liquid, smallest bid-ask
noise relative to price), so each minute keeps the ``n_strikes`` pairs with the
smallest |C - P| and takes the median. Because option prints are noisy and
asynchronous, the forward used downstream is anchored on the (far more liquid) index
future: ``F_t = Fut_t + basis_t``, where ``basis_t`` is a *causal* rolling median of
``F_pcp - Fut`` over the previous observations of the same expiry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pcp_forward_points(bars: pd.DataFrame, r: float, n_strikes: int = 3) -> pd.DataFrame:
    """Per (minute, expiry) parity forward from minute VWAPs.

    ``bars`` needs columns: minute, expiry, cp, strike, vwap, T.
    Returns columns: minute, expiry, F_pcp, n_pairs.
    """
    px = bars.pivot_table(index=["minute", "expiry", "strike"], columns="cp", values="vwap", aggfunc="first")
    if not {"C", "P"}.issubset(px.columns):
        return pd.DataFrame(columns=["minute", "expiry", "F_pcp", "n_pairs"])
    T = bars.groupby(["minute", "expiry", "strike"])["T"].first()
    px = px.join(T).dropna(subset=["C", "P", "T"]).reset_index()
    px["absdiff"] = (px["C"] - px["P"]).abs()
    px["F_K"] = px["strike"] + np.exp(r * px["T"]) * (px["C"] - px["P"])
    px = px.sort_values(["minute", "expiry", "absdiff"])
    near = px.groupby(["minute", "expiry"], sort=False).head(n_strikes)
    out = near.groupby(["minute", "expiry"]).agg(F_pcp=("F_K", "median"), n_pairs=("F_K", "size")).reset_index()
    return out


def anchored_forward(
    pcp: pd.DataFrame,
    fut: pd.DataFrame,
    minutes: pd.DataFrame,
    window: int = 30,
    max_abs_basis_pct: float = 0.01,
    min_pairs: int = 2,
    min_periods: int = 3,
) -> pd.DataFrame:
    """Combine parity forwards with the index future into a smooth, causal forward.

    Parameters
    ----------
    pcp      output of :func:`pcp_forward_points`
    fut      per-minute futures prices with columns ``minute`` and ``fut`` (e.g. TX VWAP)
    minutes  the (minute, expiry) grid that needs a forward
    window   number of past parity observations in the rolling-median basis
    min_pairs    a minute's parity forward needs at least this many call/put pairs
    min_periods  the basis is undefined (no forward) until this many valid minutes exist
    """
    grid = minutes[["minute", "expiry"]].drop_duplicates().merge(fut[["minute", "fut"]], on="minute", how="left")
    grid = grid.sort_values(["expiry", "minute"])
    grid["fut"] = grid.groupby("expiry")["fut"].ffill()
    g = grid.merge(pcp, on=["minute", "expiry"], how="left")
    g["basis_obs"] = g["F_pcp"] - g["fut"]
    # discard parity points that are obviously broken (stale or erroneous prints)
    bad = ((g["basis_obs"].abs() > max_abs_basis_pct * g["fut"]) | (g["n_pairs"] < min_pairs)).fillna(False).to_numpy(dtype=bool)
    g.loc[bad, "basis_obs"] = np.nan
    g = g.sort_values(["expiry", "minute"])
    # causal: rolling median of the observed basis, inclusive of the current minute
    g["basis"] = g.groupby("expiry")["basis_obs"].transform(lambda s: s.rolling(window, min_periods=min_periods).median())
    # carry the last estimate forward through minutes without new parity information
    g["basis"] = g.groupby("expiry")["basis"].ffill()
    g["F"] = g["fut"] + g["basis"]
    return g[["minute", "expiry", "fut", "F_pcp", "basis", "F"]]
