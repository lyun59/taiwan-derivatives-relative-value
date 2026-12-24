import numpy as np

from twrv.smile.models import fit_smile


def _smile(x):
    return 0.5 - 0.8 * x + 4.0 * x * x


def test_quadratic_recovers_known_smile_and_flags_outlier():
    rng = np.random.default_rng(0)
    x = np.linspace(-0.05, 0.05, 31)
    y = _smile(x) + rng.normal(0, 0.002, x.size)
    y[10] += 0.05  # a 5-vol-point mispricing
    fit, resid = fit_smile(x, y, np.ones_like(x), kind="quadratic")
    np.testing.assert_allclose(fit.coef, [-0.8, 4.0], atol=0.15)
    assert abs(fit.level - 0.5) < 0.002
    # the robust fit is not dragged towards the outlier: its residual stays ~5 points
    assert resid[10] > 0.045
    assert resid[10] / fit.scale > 10


def test_per_minute_levels_absorb_parallel_shifts():
    x = np.tile(np.linspace(-0.04, 0.04, 15), 3)
    g = np.repeat([0, 1, 2], 15)
    y = _smile(x) + 0.01 * g  # ATM vol drifts up one point per minute
    fit, resid = fit_smile(x, y, np.ones_like(x), group=g, kind="quadratic", level="per_minute")
    assert abs(fit.level - 0.52) < 1e-6  # level of the latest minute
    assert np.abs(resid).max() < 1e-8


def test_piecewise_guards_against_ill_conditioned_windows():
    # few strikes bunched together (a quiet night-session window): the spline must not explode
    x = np.array([0.015, 0.016, 0.017, 0.018, 0.0229, 0.023, 0.026, 0.027])
    y = np.array([0.75, 0.75, 0.76, 0.75, 0.74, 0.76, 0.75, 0.74])
    fit, _ = fit_smile(x, y, np.ones_like(x), kind="piecewise")
    if fit is not None:
        grid = np.linspace(x.min(), x.max(), 50)
        assert np.all(np.abs(fit.predict(grid) - 0.75) < 0.1)


def test_unidentified_window_returns_none():
    fit, resid = fit_smile(np.array([0.01, 0.01, 0.01]), np.array([0.5, 0.5, 0.5]), np.ones(3), kind="quadratic")
    assert fit is None and resid is None
