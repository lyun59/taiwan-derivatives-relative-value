"""Accounting tests of the TXO backtest engine on a synthetic, perfectly flat market:
with constant prices, the P&L of a round trip must be exactly minus its costs, and
exits must happen at traded prices only."""

import numpy as np
import pandas as pd
import pytest

from twrv.backtest.costs import FutureCosts
from twrv.strategies.vol_mean_reversion import TXOConfig, backtest

DATE = pd.Timestamp("2026-12-01")
MINUTES = pd.date_range("2026-12-01 08:45", "2026-12-01 13:44", freq="min")
F, K_CALL, K_PUT = 40_000.0, 40_000.0, 39_000.0


def _inputs(call_last_print=None, z_call=None, fit_level=lambda m: 0.2):
    """A call that prints at 100 every minute (until ``call_last_print``) and a put that
    prints every minute (keeps the clock running); ``z_call(m)`` gives the call's z-score."""
    rows, sig = [], []
    for m in MINUTES:
        legs = [("P", K_PUT)]
        if call_last_print is None or m <= call_last_print:
            legs.append(("C", K_CALL))
        for cp, k in legs:
            rows.append(
                dict(
                    minute=m, cp=cp, strike=k, open=100.0, high=100.0, low=100.0, close=100.0, volume=10.0, iv=0.2, F=F, T=0.02, session="day", trade_date=DATE
                )
            )
            z = z_call(m) if cp == "C" else 0.0
            sig.append(dict(minute=m, cp=cp, strike=k, z=z, resid=z * 0.005, vwap=100.0, x=np.log(k / F), volume=10.0, vega=2000.0))
    fits = pd.DataFrame([dict(minute=m, level=fit_level(m), c1=0.0, c2=0.0, c3=np.nan, k1=np.nan, k2=np.nan) for m in MINUTES])
    tmf = pd.DataFrame({"minute": MINUTES, "open": F, "close": F})
    return {DATE: pd.DataFrame(rows)}, {DATE: pd.DataFrame(sig)}, {DATE: fits}, {DATE: tmf}


def _cfg(**kw):
    return TXOConfig(model="quadratic", hedge_delta="bs", mv=None, z_entry=3.0, z_exit=0.5, **kw)


def test_flat_market_round_trip_costs_exactly_its_costs():
    signal_at = pd.Timestamp("2026-12-01 09:00")
    inputs = _inputs(z_call=lambda m: -5.0 if m == signal_at else 0.0)
    res = backtest(*inputs, _cfg(max_hold_min=10))
    t = res["trades"]
    assert len(t) == 1
    tr = t.iloc[0]
    assert tr["side"] == 1 and tr["exit_reason"] == "reverted" and not tr["stale_exit"]
    assert tr["entry_px"] == 101.0 and tr["exit_px"] == 99.0  # one tick (half-spread + slippage) each way
    assert tr["option_pnl"] == pytest.approx(-2 * 50.0)
    hc = FutureCosts()
    n_tmf = 3  # round(5 * Black-76 delta ~0.505)
    hedge_fees = hc.fees(F - 0.5, n_tmf) + hc.fees(F + 0.5, n_tmf)
    assert tr["hedge_pnl"] == pytest.approx(-n_tmf * 1.0 * 10)  # half a point of slippage per side
    option_fees = (14 + 0.001 * 101 * 50) + (14 + 0.001 * 99 * 50)
    assert tr["costs"] == pytest.approx(option_fees + hedge_fees)
    assert tr["pnl"] == pytest.approx(tr["option_pnl"] + tr["hedge_pnl"] - tr["costs"])
    assert res["daily"].sum() == pytest.approx(tr["pnl"])


def test_exit_never_uses_model_prices():
    # the call stops trading right after the entry and the smile fit turns absurd (200% vol);
    # the exit must still be booked at the last traded price, flagged as stale
    signal_at = pd.Timestamp("2026-12-01 09:00")
    last = pd.Timestamp("2026-12-01 09:01")
    inputs = _inputs(call_last_print=last, z_call=lambda m: -5.0 if signal_at <= m <= last else 0.0, fit_level=lambda m: 0.2 if m <= last else 2.0)
    res = backtest(*inputs, _cfg(max_hold_min=10))
    t = res["trades"]
    assert len(t) == 1
    tr = t.iloc[0]
    assert tr["entry_time"] == last and tr["exit_reason"] == "time_stop"
    assert bool(tr["stale_exit"]) and tr["exit_px"] == 99.0
    assert tr["option_pnl"] == pytest.approx(-100.0)


def test_no_position_survives_the_session():
    # a signal 10 minutes before the close: the position must be closed by the session-end rule
    signal_at = pd.Timestamp("2026-12-01 13:33")
    inputs = _inputs(z_call=lambda m: -5.0 if m >= signal_at else 0.0)
    res = backtest(*inputs, _cfg(max_hold_min=60))
    t = res["trades"]
    assert len(t) >= 1
    assert (t["exit_reason"] == "session_end").all()
    assert t["exit_time"].max() <= MINUTES[-1]
