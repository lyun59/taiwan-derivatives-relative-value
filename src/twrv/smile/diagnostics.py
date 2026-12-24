"""Signal diagnostics: does a smile residual revert, how fast, and how much is tradable?

For every OTM observation (minute t, call/put, strike) with residual r_t, the residual of
the *same* option h minutes later is looked up (only where that option traded again):

    reversion(h)            = r_{t+h} - r_t
    tradable_reversion(h)   = r_{t+h} - r_{t+1}     (what is left after a one-minute delay)

Averaged within z-score buckets this gives the reversion profile of the signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z_BINS = [-np.inf, -4, -3, -2, -1, 1, 2, 3, 4, np.inf]


def reversion_profile(signals: pd.DataFrame, horizons=(1, 2, 5, 10, 20)) -> pd.DataFrame:
    key = ["trade_date", "cp", "strike", "minute"]
    s = signals[key + ["resid", "z"]].copy()
    base = s.set_index(key)["resid"]

    def lookup(h):
        k = s[key].copy()
        k["minute"] = k["minute"] + pd.Timedelta(minutes=h)
        return base.reindex(pd.MultiIndex.from_frame(k)).to_numpy()

    r1 = lookup(1)
    out = {}
    s["zb"] = pd.cut(s["z"], Z_BINS)
    for h in horizons:
        rh = lookup(h)
        s[f"rev_{h}"] = rh - s["resid"].to_numpy()
        s[f"trd_{h}"] = rh - r1 if h > 1 else np.nan
    g = s.groupby("zb", observed=True)
    out["n"] = g.size()
    out["resid_vp"] = g["resid"].mean() * 100
    for h in horizons:
        out[f"rev_{h}m_vp"] = g[f"rev_{h}"].mean() * 100
        if h > 1:
            out[f"tradable_{h}m_vp"] = g[f"trd_{h}"].mean() * 100
    return pd.DataFrame(out)
