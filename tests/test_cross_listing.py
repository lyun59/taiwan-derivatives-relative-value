"""Accounting test of the CDF/ADR spread backtest: a gap in the USD/TWD feed at the exit
minute must not turn a trade's P&L into NaN (which pandas sums would silently skip)."""

import numpy as np
import pandas as pd
import pytest

from twrv.strategies.cross_listing import SpreadConfig, backtest_spread

N = 60
CDF, ADR, FX = 2000.0, 300.0, 32.0


def _panel(fx_at_exit: float) -> pd.DataFrame:
    """Flat prices; the spread is small alternating noise with one spike at minute 40.
    Mean reversion sells the spike (entry at 41, z back to ~0 at 41, exit at 42)."""
    ts = pd.date_range("2026-12-01 15:00", periods=N, freq="min", tz="UTC")
    spread = np.where(np.arange(N) % 2 == 0, 1e-4, -1e-4)
    spread[40] = 1e-2
    fx = np.full(N, FX)
    fx[42] = fx_at_exit
    return pd.DataFrame(
        {
            "ts_utc": ts,
            "us_date": pd.Timestamp("2026-12-01"),
            "trade_date": pd.Timestamp("2026-12-02"),
            "spread": spread,
            "cdf_open": CDF,
            "cdf_last": CDF,
            "adr_open": ADR,
            "adr_close": ADR,
            "fx": fx,
            "cdf_age_min": 0.0,
            "min_to_end": (N - 1 - np.arange(N)).astype(float),
        }
    )


@pytest.mark.parametrize("fx_at_exit, fx_used", [(np.nan, FX), (33.0, 33.0)])
def test_exit_is_valued_at_the_last_fx_quote(fx_at_exit, fx_used):
    cfg = SpreadConfig(mode="mean_reversion", window=10, z_entry=2.0, z_exit=0.5, max_hold_min=15)
    t = backtest_spread(_panel(fx_at_exit), cfg)["trades"]
    assert len(t) == 1
    tr = t.iloc[0]
    assert tr["side"] == "short_cdf" and tr["exit_reason"] == "z_exit"
    assert tr["exit_time"] == pd.Timestamp("2026-12-01 15:42", tz="UTC")  # the exit timing does not change
    n_adr = round(2000 * CDF / (ADR * FX))
    assert tr["n_adr"] == n_adr
    assert tr["gross_pnl"] == pytest.approx(0.0)  # flat prices
    assert tr["cdf_pnl"] == pytest.approx(-2000 * 1.0)  # half a 1-TWD tick each way on 2,000 shares
    assert tr["adr_pnl"] == pytest.approx(-n_adr * ADR * 2e-4 * fx_used)  # 1 bp half-spread each way, at the exit FX
    fees = 2 * 7.0 + 2e-5 * 2000 * (CDF - 0.5 + CDF + 0.5) + 2 * n_adr * 0.0035 * fx_used
    assert tr["fees"] == pytest.approx(fees)
    assert np.isfinite(tr["pnl"]) and tr["pnl"] == pytest.approx(tr["cdf_pnl"] + tr["adr_pnl"] - tr["fees"])
