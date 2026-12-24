import numpy as np
import pytest

from twrv.pricing import black76 as b76


def test_hull_put_on_futures_example():
    # Hull, "Options, Futures, and Other Derivatives": European put on a futures contract,
    # F = K = 20, T = 4 months, r = 9%, sigma = 25%  ->  1.12
    assert float(b76.price(20.0, 20.0, 4 / 12, 0.09, 0.25, False)) == pytest.approx(1.12, abs=0.005)


def test_put_call_parity():
    F, K, T, r, s = 40_000.0, np.array([38_000.0, 40_000.0, 42_000.0]), 0.05, 0.017, 0.3
    c = b76.price(F, K, T, r, s, True)
    p = b76.price(F, K, T, r, s, False)
    np.testing.assert_allclose(c - p, np.exp(-r * T) * (F - K), atol=1e-8)


@pytest.mark.parametrize("is_call", [True, False])
def test_implied_vol_round_trip(is_call):
    F, T, r = 40_000.0, 0.03, 0.017
    K = np.linspace(36_000, 44_000, 17)
    sig = 0.3 + 2.0 * np.log(K / F) ** 2
    px = b76.price(F, K, T, r, sig, is_call)
    iv = b76.implied_vol(px, F, K, T, r, is_call)
    ok = px > 0.05
    np.testing.assert_allclose(iv[ok], sig[ok], atol=1e-6)


def test_implied_vol_is_nan_outside_arbitrage_bounds():
    # a call quoted below its discounted intrinsic value has no implied volatility
    assert np.isnan(b76.implied_vol(np.array([10.0]), 40_000.0, np.array([39_000.0]), 0.02, 0.0, True)).all()


def test_greeks_signs_and_vega_finite_difference():
    F, K, T, r, s = 40_000.0, 40_500.0, 0.04, 0.017, 0.25
    assert 0 < float(b76.delta(F, K, T, r, s, True)) < 1
    assert -1 < float(b76.delta(F, K, T, r, s, False)) < 0
    assert float(b76.gamma(F, K, T, r, s)) > 0
    h = 1e-5
    fd = (b76.price(F, K, T, r, s + h, True) - b76.price(F, K, T, r, s - h, True)) / (2 * h)
    assert float(b76.vega(F, K, T, r, s)) == pytest.approx(float(fd), rel=1e-6)
