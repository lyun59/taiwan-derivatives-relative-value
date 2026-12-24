"""Performance and statistical-significance metrics.

Sharpe ratios are computed from *daily* P&L (one observation per trading date) and
annualised with sqrt(252). Short samples make Sharpe estimates very noisy, so the
module also provides

* a bootstrap confidence interval for the Sharpe ratio,
* the Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012): P(true SR > SR*),
  adjusted for skewness and fat tails, and
* the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): the PSR against the
  Sharpe ratio one would expect from the *best of N* unskilled strategies - the
  correction for having searched over many parameter sets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def sharpe(daily: pd.Series | np.ndarray, periods: int = TRADING_DAYS) -> float:
    x = np.asarray(daily, float)
    if len(x) < 2 or np.std(x, ddof=1) == 0:
        return float("nan")
    return float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(periods))


def sortino(daily: pd.Series | np.ndarray, periods: int = TRADING_DAYS) -> float:
    x = np.asarray(daily, float)
    downside = np.sqrt(np.mean(np.minimum(x, 0.0) ** 2))
    if len(x) < 2 or downside == 0:
        return float("nan")
    return float(np.mean(x) / downside * np.sqrt(periods))


def max_drawdown(equity: pd.Series) -> dict:
    """Largest peak-to-trough decline of an equity curve (in currency and in % of the peak)."""
    eq = pd.Series(equity, dtype=float)
    peak = eq.cummax()
    dd = eq - peak
    trough = dd.idxmin()
    peak_at = eq.loc[:trough].idxmax()
    pct = (dd / peak).min()
    return {"mdd": float(dd.min()), "mdd_pct": float(pct), "peak": peak_at, "trough": trough}


def trade_stats(pnl: np.ndarray | pd.Series, hold_minutes: np.ndarray | pd.Series | None = None) -> dict:
    p = np.asarray(pnl, float)
    if len(p) == 0:
        return {"n_trades": 0}
    wins, losses = p[p > 0], p[p <= 0]
    out = {
        "n_trades": int(len(p)),
        "win_rate": float(len(wins) / len(p)),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
        "expectancy": float(p.mean()),
        "t_stat_trades": float(p.mean() / (p.std(ddof=1) / np.sqrt(len(p)))) if len(p) > 1 and p.std(ddof=1) > 0 else float("nan"),
    }
    if hold_minutes is not None and len(hold_minutes):
        out["avg_hold_min"] = float(np.mean(hold_minutes))
    return out


def probabilistic_sharpe(daily: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR: probability that the true (per-period) Sharpe exceeds ``sr_benchmark``."""
    x = np.asarray(daily, float)
    n = len(x)
    if n < 3 or np.std(x, ddof=1) == 0:
        return float("nan")
    sr = np.mean(x) / np.std(x, ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    denom = np.sqrt(max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` zero-skill strategies."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_trials) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(daily: np.ndarray, trial_sharpes_per_period: np.ndarray) -> float:
    """DSR: PSR evaluated against the expected best Sharpe of the trials that were searched."""
    sr = np.asarray(trial_sharpes_per_period, float)
    sr = sr[np.isfinite(sr)]
    if len(sr) < 2:
        return probabilistic_sharpe(daily)
    return probabilistic_sharpe(daily, expected_max_sharpe(len(sr), float(np.var(sr, ddof=1))))


def bootstrap_sharpe_ci(daily: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    x = np.asarray(daily, float)
    if len(x) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    s = x[idx]
    sd = s.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.where(sd > 0, s.mean(axis=1) / sd * np.sqrt(TRADING_DAYS), np.nan)
    lo, hi = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize(daily_pnl: pd.Series, capital: float, trades: pd.DataFrame | None = None, trial_sharpes: np.ndarray | None = None) -> dict:
    """One-stop summary used in the reports. ``daily_pnl`` is indexed by trading date."""
    d = pd.Series(daily_pnl, dtype=float).sort_index()
    equity = capital + d.cumsum()
    equity = pd.concat([pd.Series([capital], index=[d.index[0] - pd.Timedelta(days=1)]), equity]) if len(d) else equity
    ret = d / capital
    out = {
        "n_days": int(len(d)),
        "total_pnl": float(d.sum()),
        "total_return": float(d.sum() / capital),
        "ann_return": float(ret.mean() * TRADING_DAYS) if len(d) else float("nan"),
        "ann_vol": float(ret.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(d) > 1 else float("nan"),
        "sharpe": sharpe(ret),
        "sortino": sortino(ret),
        "hit_rate_days": float((d > 0).mean()) if len(d) else float("nan"),
        "psr_vs_0": probabilistic_sharpe(ret.to_numpy()),
    }
    lo, hi = bootstrap_sharpe_ci(ret.to_numpy())
    out["sharpe_ci95"] = [lo, hi]
    mdd = max_drawdown(equity)
    out.update({"max_drawdown": mdd["mdd"], "max_drawdown_pct": mdd["mdd_pct"]})
    if trial_sharpes is not None:
        out["deflated_sharpe"] = deflated_sharpe(ret.to_numpy(), np.asarray(trial_sharpes) / np.sqrt(TRADING_DAYS))
        out["n_trials"] = int(np.isfinite(np.asarray(trial_sharpes, float)).sum())
    if trades is not None and len(trades):
        out.update(trade_stats(trades["pnl"], trades.get("hold_min")))
    return out
