"""Rolling, causal smile calibration and residual z-scores.

At the close of every minute ``t`` the smile is fitted on the out-of-the-money
observations of minutes ``(t - window, t]`` (only information available at ``t``).
For each OTM observation of minute ``t``:

    resid_i = iv_i - sigma_fit(x_i)
    z_i     = resid_i / sqrt(scale^2 + noise_i^2)

where ``scale`` is the robust (MAD) residual scale of the window and ``noise_i`` the
spread-implied IV uncertainty of the strike. A deviation smaller than what the bid-ask
spread alone can explain therefore never produces a large z.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from twrv.smile.models import fit_smile

FIT_COLUMNS = ["minute", "trade_date", "session", "level", "c1", "c2", "c3", "k1", "k2", "scale", "n_obs"]


def calibrate_day(
    panel: pd.DataFrame,
    kind: str = "quadratic",
    window: int = 5,
    level: str = "per_minute",
    min_obs: int = 6,
    fit_max_abs_x: float = 0.06,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (signals, fits) for one trade date.

    signals: one row per OTM observation of the fitted minute with fitted_iv, resid, z
    fits:    one row per minute with the smile parameters (used for model marks)
    """
    p = panel[panel["otm"] & (panel["x"].abs() <= fit_max_abs_x)].sort_values("minute", kind="stable")
    if p.empty:
        return pd.DataFrame(), pd.DataFrame(columns=FIT_COLUMNS)
    minutes = p["minute"].to_numpy()
    uniq = np.unique(minutes)
    # positions of each minute block in the sorted array
    starts = np.searchsorted(minutes, uniq, side="left")
    ends = np.searchsorted(minutes, uniq, side="right")
    x_all, y_all, w_all = p["x"].to_numpy(), p["iv"].to_numpy(), p["w"].to_numpy()
    noise_all = p["noise"].to_numpy()
    sess = p["session"].to_numpy()
    win = pd.Timedelta(minutes=window).to_timedelta64()

    sig_idx, fitted, resid, zs, scales = [], [], [], [], []
    fit_rows = []
    for j, m in enumerate(uniq):
        lo_m = m - win
        i0 = starts[np.searchsorted(uniq, lo_m, side="right")]
        i1 = ends[j]
        # never pool across the day/night session break
        same = sess[i0:i1] == sess[i1 - 1]
        x, y, w = x_all[i0:i1][same], y_all[i0:i1][same], w_all[i0:i1][same]
        g = minutes[i0:i1][same]
        if len(x) < min_obs or ends[j] - starts[j] < 1:
            continue
        fit, _ = fit_smile(x, y, w, group=g, kind=kind, level=level)
        if fit is None:
            continue
        cur = slice(starts[j], ends[j])
        f = fit.predict(x_all[cur])
        r = y_all[cur] - f
        z = r / np.sqrt(fit.scale**2 + noise_all[cur] ** 2)
        sig_idx.append(np.arange(starts[j], ends[j]))
        fitted.append(f)
        resid.append(r)
        zs.append(z)
        scales.append(np.full(len(f), fit.scale))
        c = np.full(3, np.nan)
        c[: len(fit.coef)] = fit.coef
        k = np.full(2, np.nan)
        k[: len(fit.knots)] = fit.knots[:2]
        fit_rows.append((m, p["trade_date"].iat[starts[j]], sess[starts[j]], fit.level, *c, *k, fit.scale, fit.n_obs))

    fits = pd.DataFrame(fit_rows, columns=FIT_COLUMNS)
    if not sig_idx:
        return pd.DataFrame(), fits
    idx = np.concatenate(sig_idx)
    sig = p.iloc[idx].copy()
    sig["fitted_iv"] = np.concatenate(fitted)
    sig["resid"] = np.concatenate(resid)
    sig["z"] = np.concatenate(zs)
    sig["scale"] = np.concatenate(scales)
    return sig.reset_index(drop=True), fits


def predict_from_fits(fits: pd.DataFrame, x: np.ndarray, kind: str) -> np.ndarray:
    """Evaluate stored smile parameters (aligned row-by-row with ``x``)."""
    x = np.asarray(x, float)
    if kind == "quadratic":
        return fits["level"].to_numpy() + fits["c1"].to_numpy() * x + fits["c2"].to_numpy() * x * x
    out = fits["level"].to_numpy() + fits["c1"].to_numpy() * x
    for kc, cc in (("k1", "c2"), ("k2", "c3")):
        kk = fits[kc].to_numpy()
        cf = fits[cc].to_numpy()
        out = out + np.where(np.isfinite(kk), np.nan_to_num(cf) * np.maximum(x - np.nan_to_num(kk), 0.0), 0.0)
    return out
