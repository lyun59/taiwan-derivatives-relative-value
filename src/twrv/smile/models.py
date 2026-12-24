"""Implied-volatility smile models fitted by robust weighted least squares.

The smile is modelled in log-moneyness ``x = ln(K / F)``:

* ``quadratic``  sigma(x) = level + b x + c x^2               (weighted quadratic regression)
* ``piecewise``  sigma(x) = level + b x + sum_k g_k (x - c_k)_+ (linear spline, knots at
  the 30% / 70% weighted quantiles of x)

A calibration window pools several minutes. The *shape* (b, c, g_k) is shared by all
minutes in the window while the *level* can be estimated per minute
(``level="per_minute"``): the ATM volatility drifts within a few minutes, and a pooled
level would make every strike in the latest minute look rich (or cheap) at once.

Outliers - exactly the mispricings the strategy looks for - are prevented from
dragging the curve towards themselves by Huber iteratively-reweighted least squares.

Sparse windows (e.g. the small hours of the night session) can make a spline
ill-conditioned: two knots a few strikes apart give huge, offsetting hinge slopes and
a curve far outside the data. Knots therefore need ``min_knot_gap`` of log-moneyness
between them and ``min_seg_strikes`` distinct strikes in every segment, and a fit whose
curve leaves the observed IV range by more than ``max_excursion`` is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HUBER_C = 1.345
MAD_TO_SIGMA = 1.4826


def _basis(x: np.ndarray, kind: str, knots: tuple[float, ...]) -> np.ndarray:
    if kind == "quadratic":
        return np.column_stack([x, x * x])
    if kind == "piecewise":
        return np.column_stack([x, *[np.maximum(x - c, 0.0) for c in knots]])
    raise ValueError(f"unknown smile model {kind!r}")


def _weighted_quantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cw, q * cw[-1])])


def _choose_knots(x: np.ndarray, w: np.ndarray, quantiles, min_gap: float, min_strikes: int) -> tuple[float, ...]:
    """Knots at weighted quantiles of x, merged when closer than ``min_gap`` and dropped
    when a segment would hold fewer than ``min_strikes`` distinct strikes."""
    ks = sorted({_weighted_quantile(x, w, q) for q in quantiles})
    if len(ks) > 1 and min(np.diff(ks)) < min_gap:
        ks = [_weighted_quantile(x, w, 0.5)]
    ux = np.unique(np.round(x, 6))
    kept: list[float] = []
    for k in ks:
        edges = [-np.inf, *kept, k, np.inf]
        if all(((ux > lo) & (ux <= hi)).sum() >= min_strikes for lo, hi in zip(edges[:-1], edges[1:])):
            kept.append(k)
    return tuple(kept)


@dataclass
class SmileFit:
    kind: str
    level: float  # level of the reference (latest) minute
    coef: np.ndarray  # shape coefficients
    knots: tuple[float, ...]
    scale: float  # robust residual scale (volatility units)
    n_obs: int
    n_params: int

    def predict(self, x) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, float))
        return self.level + _basis(x, self.kind, self.knots) @ self.coef


def fit_smile(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    group: np.ndarray | None = None,
    kind: str = "quadratic",
    level: str = "per_minute",
    knot_quantiles: tuple[float, ...] = (0.3, 0.7),
    n_irls: int = 4,
    min_scale: float = 1e-3,
    min_knot_gap: float = 0.01,
    min_seg_strikes: int = 3,
    max_excursion: float = 0.10,
) -> tuple[SmileFit, np.ndarray] | tuple[None, None]:
    """Fit a smile; return the fit and the residuals ``y - fitted``.

    ``group`` labels the minute of each observation (any sortable labels). The
    reference minute for :attr:`SmileFit.level` is the largest label.
    Returns ``(None, None)`` when the window does not identify the model.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w0 = np.asarray(w, float)
    n = len(x)
    if group is None or level == "pooled":
        group = np.zeros(n, int)
    _, gidx = np.unique(group, return_inverse=True)
    n_lv = gidx.max() + 1

    knots: tuple[float, ...] = ()
    if kind == "piecewise":
        knots = _choose_knots(x, w0, knot_quantiles, min_knot_gap, min_seg_strikes)
    B = _basis(x, kind, knots)
    L = np.zeros((n, n_lv))
    L[np.arange(n), gidx] = 1.0
    X = np.hstack([L, B])
    p = X.shape[1]
    if n < p + 2 or np.unique(np.round(x, 6)).size < B.shape[1] + 1:
        return None, None

    w = w0.copy()
    beta = None
    for _ in range(n_irls):
        sw = np.sqrt(w)
        beta, _, rank, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        if rank < p:
            return None, None
        r = y - X @ beta
        s = MAD_TO_SIGMA * _weighted_quantile(np.abs(r), w0, 0.5)
        if not np.isfinite(s) or s <= 1e-12:
            break
        a = np.abs(r) / (HUBER_C * s)
        w = w0 / np.maximum(a, 1.0)  # Huber: weight min(1, c*s/abs(r))
    r = y - X @ beta
    s = MAD_TO_SIGMA * _weighted_quantile(np.abs(r), w0, 0.5) * np.sqrt(n / (n - p))
    # reject curves that leave the observed IV range (ill-conditioned windows)
    grid = np.linspace(x.min(), x.max(), 25)
    curve = beta[n_lv - 1] + _basis(grid, kind, knots) @ beta[n_lv:]
    if curve.min() < max(y.min() - max_excursion, 0.01) or curve.max() > y.max() + max_excursion:
        return None, None
    fit = SmileFit(
        kind=kind,
        level=float(beta[n_lv - 1]),
        coef=beta[n_lv:],
        knots=knots,
        scale=float(max(s, min_scale)),
        n_obs=n,
        n_params=p,
    )
    return fit, r
