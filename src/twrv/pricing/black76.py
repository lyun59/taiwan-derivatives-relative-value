"""Vectorised Black-76 pricing, Greeks and implied volatility.

TXO options are European options on the TAIEX. Pricing them on the *forward*
(Black-76) rather than on the spot index removes the need to model the dividend
yield, which is large and lumpy in Taiwan: the forward is backed out of put-call
parity (see :mod:`twrv.pricing.forward`).

    C = D [F N(d1) - K N(d2)],   P = D [K N(-d2) - F N(-d1)],   D = exp(-rT)
    d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt(T)),          d2 = d1 - sigma sqrt(T)

All functions broadcast over numpy arrays. ``is_call`` is a boolean array/scalar.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _d1_d2(F, K, T, sigma):
    sst = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sst * sst) / sst
    return d1, d1 - sst


def price(F, K, T, r, sigma, is_call):
    """Black-76 price of a European call/put on a forward ``F``."""
    F, K, T, sigma, is_call = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(T, float), np.asarray(sigma, float), np.asarray(is_call, bool)
    )
    D = np.exp(-r * T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = _d1_d2(F, K, T, sigma)
        call = D * (F * ndtr(d1) - K * ndtr(d2))
        put = D * (K * ndtr(-d2) - F * ndtr(-d1))
    out = np.where(is_call, call, put)
    # expired / zero-vol limit: discounted intrinsic value
    intrinsic = D * np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    return np.where((T <= 0) | (sigma <= 0), intrinsic, out)


def delta(F, K, T, r, sigma, is_call):
    """dV/dF (forward delta), per unit of the underlying."""
    D = np.exp(-r * np.asarray(T, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, _ = _d1_d2(np.asarray(F, float), np.asarray(K, float), np.asarray(T, float), np.asarray(sigma, float))
    return np.where(is_call, D * ndtr(d1), -D * ndtr(-d1))


def gamma(F, K, T, r, sigma):
    T = np.asarray(T, float)
    sigma = np.asarray(sigma, float)
    F = np.asarray(F, float)
    D = np.exp(-r * T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, _ = _d1_d2(F, np.asarray(K, float), T, sigma)
        return D * _pdf(d1) / (F * sigma * np.sqrt(T))


def vega(F, K, T, r, sigma):
    """dV/dsigma per 1.00 (i.e. per 100 vol points) of volatility."""
    T = np.asarray(T, float)
    D = np.exp(-r * T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, _ = _d1_d2(np.asarray(F, float), np.asarray(K, float), T, np.asarray(sigma, float))
    return D * np.asarray(F, float) * _pdf(d1) * np.sqrt(T)


def implied_vol(px, F, K, T, r, is_call, lo: float = 1e-4, hi: float = 5.0, tol: float = 1e-10, max_iter: int = 100):
    """Implied volatility by safeguarded Newton-Raphson (bisection fallback).

    Prices outside the no-arbitrage bounds return ``nan``. Puts are converted to
    calls through put-call parity first, so the solver always works on a call price.
    """
    px, F, K, T, is_call = np.broadcast_arrays(
        np.asarray(px, float), np.asarray(F, float), np.asarray(K, float), np.asarray(T, float), np.asarray(is_call, bool)
    )
    D = np.exp(-r * T)
    call_px = np.where(is_call, px, px + D * (F - K))  # parity: C = P + D (F - K)
    intrinsic = D * np.maximum(F - K, 0.0)
    upper = D * F
    valid = np.isfinite(call_px) & (T > 0) & (F > 0) & (K > 0) & (call_px > intrinsic + 1e-12) & (call_px < upper)

    sig = np.full(px.shape, np.nan)
    if not valid.any():
        return sig
    c, f, k, t, d = (a[valid] for a in (call_px, F, K, T, D))
    lo_b = np.full(c.shape, lo)
    hi_b = np.full(c.shape, hi)
    # Brenner-Subrahmanyam ATM approximation as the starting point
    s = np.clip(np.sqrt(2.0 * np.pi / t) * c / (d * f), lo, hi)
    done = np.zeros(c.shape, bool)
    for _ in range(max_iter):
        model = price(f, k, t, r, s, True)
        diff = model - c
        done |= np.abs(diff) < tol * np.maximum(1.0, c)
        if done.all():
            break
        hi_b = np.where(diff > 0, s, hi_b)
        lo_b = np.where(diff <= 0, s, lo_b)
        v = vega(f, k, t, r, s)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = s - diff / v
        bisect = ~np.isfinite(newton) | (newton <= lo_b) | (newton >= hi_b)
        s = np.where(done, s, np.where(bisect, 0.5 * (lo_b + hi_b), newton))
    s[(s <= lo * 1.0001) | (s >= hi * 0.9999)] = np.nan  # pinned to the search bounds
    sig[valid] = s
    return sig
