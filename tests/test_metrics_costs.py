import numpy as np
import pandas as pd
import pytest

from twrv.backtest.costs import OptionCosts, txo_tick
from twrv.backtest.metrics import deflated_sharpe, max_drawdown, probabilistic_sharpe, sharpe, trade_stats
from twrv.backtest.splits import chronological_split


def test_sharpe_annualisation():
    x = np.array([1.0, -1.0] * 50) + 0.1
    assert sharpe(x) == pytest.approx(0.1 / np.std(x, ddof=1) * np.sqrt(252))


def test_max_drawdown():
    eq = pd.Series([100, 120, 90, 130, 104], dtype=float)
    m = max_drawdown(eq)
    assert m["mdd"] == pytest.approx(-30.0)
    assert m["mdd_pct"] == pytest.approx(-0.25)


def test_trade_stats():
    s = trade_stats([10.0, -5.0, 20.0, -5.0])
    assert s["win_rate"] == 0.5 and s["profit_factor"] == pytest.approx(3.0)


def test_psr_and_dsr_ordering():
    rng = np.random.default_rng(1)
    x = rng.normal(0.1, 1.0, 250)
    psr = probabilistic_sharpe(x)
    dsr = deflated_sharpe(x, rng.normal(0, 0.1, 500))
    assert 0.5 < psr <= 1.0
    assert dsr < psr  # searching many strategies raises the bar


def test_chronological_split_never_mixes_time():
    d = pd.bdate_range("2026-01-01", periods=30)
    is_d, oos_d = chronological_split(d)
    assert len(is_d) == 20 and len(oos_d) == 10 and max(is_d) < min(oos_d)


def test_txo_tick_schedule_and_execution_side():
    np.testing.assert_array_equal(txo_tick([5, 30, 120, 700, 1500]), [0.1, 0.5, 1.0, 5.0, 10.0])
    oc = OptionCosts(half_spread_ticks=0.5, slippage_ticks=0.5)
    assert float(oc.exec_price(100.0, +1)) == pytest.approx(101.0)  # buy one tick worse
    assert float(oc.exec_price(100.0, -1)) == pytest.approx(99.0)
    assert oc.fees(100.0, 2) == pytest.approx(2 * (14 + 0.001 * 100 * 50))
