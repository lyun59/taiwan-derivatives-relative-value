"""Delta-hedged TXO implied-volatility mean-reversion strategy (event-driven backtest).

Logic (decisions at the close of minute t, executions in minute t+1 or later):

* **Signal** - residual z-score of an out-of-the-money, near-the-money option against the
  rolling smile (:mod:`twrv.smile.calibrate`). ``z >= z_entry`` -> option rich -> sell it;
  ``z <= -z_entry`` -> cheap -> buy it.
* **Exits** - (i) reversion: the z-score in the entry direction falls to ``z_exit``;
  (ii) stop: it widens to ``z_stop``; (iii) time stop ``max_hold_min``; (iv) position
  P&L stop ``max_loss_ntd`` (option + hedge, marked to market); (v) flat
  ``flat_before_close_min`` minutes before each session close - never held overnight.
* **Delta hedge** - micro TAIEX futures (TMF, NT$10/pt) against the option's Black-76
  forward delta (TXO is NT$50/pt, so one option needs ``5 * delta`` TMF). The hedge is
  re-balanced whenever the target drifts by ``hedge_band`` contracts or more.
* **Execution** - both entries and exits only ever trade at observed prices:
  ``marketable``: an entry fills at the first print of the strike in the minute after the
  decision (bar open), worse by half-spread + slippage (ticks of the TAIFEX schedule);
  no print in that minute -> no trade. An exit fills at the option's next print in the
  same session (bar open, same cost adjustment); if it never trades again before the
  close, at its last traded price ("stale" exit, flagged in the trade record).
  ``passive``: a limit at the last observed price, filled only if a later print trades
  *through* it (conservative trade-through rule, ``fill_timeout_min`` minutes);
  exits stay marketable.
* **Marks** - each minute an open option is marked at its last traded price (never at a
  model price - sparse night-session smiles can be far off); the hedge at the TMF close.

Every position is closed and accounted for (a naive engine silently drops positions
that had no print in the final minute and exited at theoretical, non-tradable prices).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from datetime import time as dtime
from typing import NamedTuple

import numpy as np
import pandas as pd

from twrv.backtest.costs import TMF_MULTIPLIER, TXO_MULTIPLIER, FutureCosts, OptionCosts
from twrv.pricing.mv_delta import MVDelta

HEDGE_RATIO = TXO_MULTIPLIER / TMF_MULTIPLIER  # TMF contracts per unit of option delta
SESSION_CLOSE = {"day": dtime(13, 45), "night": dtime(5, 0)}
SESSION_OPEN = {"day": dtime(8, 45), "night": dtime(15, 0)}


@dataclass
class TXOConfig:
    model: str = "quadratic"
    window: int = 5
    z_entry: float = 3.0
    z_exit: float = 0.5
    z_stop: float = 8.0
    max_hold_min: int = 10
    max_loss_ntd: float = 3000.0
    band: float = 0.03  # trade only |ln K/F| <= band (about 0.97 <= K/F <= 1.03)
    min_premium: float = 5.0
    min_bar_volume: float = 2.0
    max_positions: int = 5
    max_new_per_min: int = 2
    cooldown_min: int = 2
    skip_open_min: int = 5
    flat_before_close_min: int = 5
    direction: str = "both"  # "both", "long" (buy cheap options only) or "short"
    min_edge_ntd: float = 0.0  # require |resid| * vega * 50 >= this (NT$ value of full reversion)
    hedge: bool = True
    hedge_delta: str = "mv"  # "mv" (Hull-White minimum variance, needs ``mv``) or "bs"
    mv: MVDelta | None = None
    hedge_band: float = 1.0
    execution: str = "marketable"  # or "passive"
    fill_timeout_min: int = 1
    rate: float = 0.017
    option_costs: OptionCosts = field(default_factory=OptionCosts)
    hedge_costs: FutureCosts = field(default_factory=FutureCosts)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["option_costs"] = asdict(self.option_costs)
        d["hedge_costs"] = asdict(self.hedge_costs)
        d["mv"] = asdict(self.mv) if self.mv is not None else None
        return d


def _minutes_to_close(m: pd.Timestamp, session: str) -> float:
    close = SESSION_CLOSE[session]
    c = pd.Timestamp.combine(m.date(), close)
    if session == "night" and m.time() >= dtime(12, 0):
        c += pd.Timedelta(days=1)
    return (c - m).total_seconds() / 60.0


def _minutes_since_open(m: pd.Timestamp, session: str) -> float:
    o = pd.Timestamp.combine(m.date(), SESSION_OPEN[session])
    if session == "night" and m.time() < dtime(12, 0):
        o -= pd.Timedelta(days=1)
    return (m - o).total_seconds() / 60.0


_SQRT2 = math.sqrt(2.0)


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _b76_scalar(F: float, K: float, T: float, r: float, sig: float, is_call: bool) -> tuple[float, float, float]:
    """(price, delta, vega) for one option - plain floats, much faster than numpy scalars."""
    D = math.exp(-r * T)
    sst = sig * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sst * sst) / sst
    d2 = d1 - sst
    if is_call:
        px = D * (F * _ncdf(d1) - K * _ncdf(d2))
        de = D * _ncdf(d1)
    else:
        px = D * (K * _ncdf(-d2) - F * _ncdf(-d1))
        de = -D * _ncdf(-d1)
    vega = D * F * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * math.sqrt(T)
    return px, de, vega


class Cand(NamedTuple):
    cp: str
    strike: float
    z: float
    resid: float
    vwap: float


class DayData:
    """Configuration-independent look-ups for one trade date (built once, then cached)."""

    def __init__(self, panel: pd.DataFrame, signals: pd.DataFrame, fits: pd.DataFrame, tmf: pd.DataFrame):
        m_list = pd.to_datetime(panel["minute"]).tolist()
        cp_list = panel["cp"].astype(str).tolist()
        k_list = panel["strike"].astype(float).tolist()
        keys = list(zip(m_list, cp_list, k_list))
        self.bar = dict(zip(keys, zip(*(panel[c].astype(float).tolist() for c in ("open", "high", "low", "close", "volume")))))
        self.iv_last = dict(zip(keys, panel["iv"].astype(float).tolist()))
        first = panel.groupby("minute").agg(F=("F", "first"), T=("T", "first"), session=("session", "first"))
        mins = pd.to_datetime(first.index).tolist()
        self.minutes = mins
        self.session = dict(zip(mins, first["session"].astype(str).tolist()))
        self.F = dict(zip(mins, first["F"].astype(float).tolist()))
        self.T = dict(zip(mins, first["T"].astype(float).tolist()))
        self.to_close = {m: _minutes_to_close(m, self.session[m]) for m in mins}
        self.since_open = {m: _minutes_since_open(m, self.session[m]) for m in mins}
        if len(fits):
            cols = [fits[c].astype(float).tolist() for c in ("level", "c1", "c2", "c3", "k1", "k2")]
            self.fits = dict(zip(pd.to_datetime(fits["minute"]).tolist(), zip(*cols)))
        else:
            self.fits = {}
        sm = pd.to_datetime(signals["minute"]).tolist()
        scp = signals["cp"].astype(str).tolist()
        sk = signals["strike"].astype(float).tolist()
        self.z = dict(zip(zip(sm, scp, sk), signals["z"].astype(float).tolist()))
        # candidate table as plain arrays, filtered per configuration in _Day
        self.sig_minutes = sm
        self.sig_cp = scp
        self.sig_strike = sk
        self.sig_arr = {c: signals[c].to_numpy(float) for c in ("z", "resid", "vwap", "x", "volume", "vega")}
        self.sig_minute_ns = signals["minute"].to_numpy("datetime64[ns]").astype("int64")
        t = tmf.set_index("minute").sort_index()
        grid = pd.Index(mins, name="minute")
        t = t.reindex(t.index.union(grid)).ffill().reindex(grid)
        self.tmf_open = dict(zip(mins, t["open"].astype(float).tolist()))
        self.tmf_close = dict(zip(mins, t["close"].astype(float).tolist()))


class _Day:
    """A :class:`DayData` seen through one configuration (entry candidates filtered)."""

    def __init__(self, data: DayData, cfg: TXOConfig):
        self.__dict__.update(data.__dict__)
        self.cfg = cfg
        a = data.sig_arr
        edge = np.abs(a["resid"]) * a["vega"] * TXO_MULTIPLIER
        keep = (
            (np.abs(a["x"]) <= cfg.band)
            & (np.abs(a["z"]) >= cfg.z_entry)
            & (a["vwap"] >= cfg.min_premium)
            & (a["volume"] >= cfg.min_bar_volume)
            & (edge >= cfg.min_edge_ntd)
        )
        if cfg.direction == "long":  # cheap options (z < 0) are bought
            keep &= a["z"] < 0
        elif cfg.direction == "short":
            keep &= a["z"] > 0
        idx = np.nonzero(keep)[0]
        idx = idx[np.lexsort((-np.abs(a["z"][idx]), data.sig_minute_ns[idx]))]
        cand: dict = {}
        for i in idx:
            cand.setdefault(data.sig_minutes[i], []).append(
                Cand(data.sig_cp[i], data.sig_strike[i], float(a["z"][i]), float(a["resid"][i]), float(a["vwap"][i]))
            )
        self.cand = cand

    def fit_iv(self, m, strike) -> float:
        f = self.fits.get(m)
        F = self.F.get(m)
        if f is None or F is None:
            return math.nan
        level, c1, c2, c3, k1, k2 = f
        x = math.log(strike / F)
        if self.cfg.model == "quadratic":
            return level + c1 * x + c2 * x * x
        out = level + c1 * x
        if k1 == k1:  # not NaN
            out += c2 * max(x - k1, 0.0)
        if k2 == k2:
            out += c3 * max(x - k2, 0.0)
        return out

    def _greeks(self, m, cp, strike):
        iv = self.fit_iv(m, strike)
        if not (iv == iv) or iv <= 0:
            iv = self.iv_last.get((m, cp, strike), math.nan)
        F = self.F.get(m)
        if F is None or not (iv == iv) or iv <= 0:
            return None
        return _b76_scalar(F, strike, self.T[m], self.cfg.rate, iv, cp == "C")

    def delta(self, m, cp, strike) -> float:
        """Hedge delta: Black-76, or Hull-White minimum-variance when configured."""
        g = self._greeks(m, cp, strike)
        if g is None:
            return math.nan
        _, d, vega = g
        mv = self.cfg.mv
        if self.cfg.hedge_delta == "mv" and mv is not None:
            T, F = self.T[m], self.F[m]
            is_call = cp == "C"
            coefs = mv.call if is_call else mv.put
            dc = d if is_call else d + math.exp(-self.cfg.rate * T)
            d += vega / (F * math.sqrt(T)) * (coefs.a + coefs.b * dc + coefs.c * dc * dc)
        return d


def _run_day(day: _Day, cfg: TXOConfig, trade_date) -> tuple[list[dict], list[tuple]]:
    oc, hc = cfg.option_costs, cfg.hedge_costs
    minutes = day.minutes
    pos_of = {m: i for i, m in enumerate(minutes)}
    ids = itertools.count()
    open_pos: list[dict] = []
    pending: list[dict] = []  # passive entry orders
    trades: list[dict] = []
    equity_path: list[tuple] = []
    cash = 0.0
    last_exit: dict = {}
    last_mark: dict = {}

    def opt_mark(m, pos):
        """Last traded price of the option up to minute ``m`` (the entry price before any print)."""
        b = day.bar.get((m, pos["cp"], pos["strike"]))
        if b is not None and m >= pos["entry_time"]:
            last_mark[pos["id"]] = b[3]
        return last_mark.get(pos["id"], pos["entry_px"])

    def hedge_trade(pos, m_exec, target, at_close=False):
        """Trade TMF to ``target`` at the open of ``m_exec`` (or its close: passive fills
        happen at an unknown moment inside the minute, so their hedge waits for the close)."""
        nonlocal cash
        dq = target - pos["hedge_qty"]
        if dq == 0:
            return
        ref = (day.tmf_close if at_close else day.tmf_open).get(m_exec, math.nan)
        if not math.isfinite(ref):
            return
        px = hc.exec_price(ref, 1 if dq > 0 else -1)
        fee = hc.fees(px, dq)
        cash -= dq * px * TMF_MULTIPLIER + fee
        pos["hedge_cash"] -= dq * px * TMF_MULTIPLIER
        pos["costs"] += fee
        pos["hedge_qty"] = target
        pos["hedge_trades"] += 1

    def close_position(pos, m_dec, reason):
        """Marketable exit decided at the close of ``m_dec``: filled at the option's next print
        in the same session, or - if it never trades again - at its last traded price."""
        nonlocal cash
        idx = pos_of[m_dec]
        sess = day.session[m_dec]
        ref, m_exec, stale = None, m_dec, False
        j = idx + 1
        while j < len(minutes) and day.session[minutes[j]] == sess:
            b = day.bar.get((minutes[j], pos["cp"], pos["strike"]))
            if b is not None:
                ref, m_exec = b[0], minutes[j]
                break
            j += 1
        if ref is None:
            ref = last_mark.get(pos["id"], pos["entry_px"])
            m_exec = minutes[j - 1] if j - 1 > idx else m_dec
            stale = True
        side_close = -pos["side"]
        px = float(oc.exec_price(ref, side_close))
        fee = oc.fees(px, 1)
        cash += pos["side"] * px * TXO_MULTIPLIER - fee
        pos["costs"] += fee
        if pos["hedge_qty"] != 0:  # the liquid futures hedge is lifted in the next minute
            if idx + 1 < len(minutes) and day.session[minutes[idx + 1]] == sess:
                hedge_trade(pos, minutes[idx + 1], 0)
            else:
                hedge_trade(pos, m_dec, 0, at_close=True)
        opt_pnl = pos["side"] * (px - pos["entry_px"]) * TXO_MULTIPLIER
        trades.append(
            {
                "trade_date": trade_date,
                "session": day.session[m_dec],
                "cp": pos["cp"],
                "strike": pos["strike"],
                "side": pos["side"],
                "entry_time": pos["entry_time"],
                "exit_time": m_exec,
                "entry_px": pos["entry_px"],
                "exit_px": px,
                "entry_z": pos["entry_z"],
                "entry_resid_vp": pos["entry_resid"] * 100,
                "exit_reason": reason,
                "option_pnl": opt_pnl,
                "hedge_pnl": pos["hedge_cash"],
                "costs": pos["costs"],
                "pnl": opt_pnl + pos["hedge_cash"] - pos["costs"],
                "hold_min": (m_exec - pos["entry_time"]).total_seconds() / 60.0,
                "hedge_trades": pos["hedge_trades"],
                "stale_exit": stale,
            }
        )
        last_exit[(pos["cp"], pos["strike"])] = m_exec

    def open_position(row, m_exec, px_fill, z, resid, m_info, passive=False):
        """Open at ``m_exec``; the hedge ratio uses information up to ``m_info``."""
        nonlocal cash
        side = -1 if z > 0 else 1
        fee = oc.fees(px_fill, 1)
        cash -= side * px_fill * TXO_MULTIPLIER + fee
        pos = {
            "id": next(ids),
            "cp": row.cp,
            "strike": row.strike,
            "side": side,
            "entry_time": m_exec,
            "entry_px": px_fill,
            "entry_z": z,
            "entry_resid": resid,
            "hedge_qty": 0,
            "hedge_cash": 0.0,
            "hedge_trades": 0,
            "costs": fee,
        }
        if cfg.hedge:
            d = day.delta(m_info, row.cp, row.strike)
            if math.isfinite(d):
                hedge_trade(pos, m_exec, -int(round(side * d * HEDGE_RATIO)), at_close=passive)
        open_pos.append(pos)

    for i, m in enumerate(minutes):
        sess = day.session[m]
        to_close = day.to_close[m]
        nxt = minutes[i + 1] if i + 1 < len(minutes) and day.session[minutes[i + 1]] == sess else None

        # 1) passive orders: fill if a print in this minute trades through the limit
        if pending:
            still = []
            for o in pending:
                b = day.bar.get((m, o["row"].cp, o["row"].strike))
                filled = False
                if b is not None and m > o["placed"]:
                    lo, hi = b[2], b[1]
                    if (o["side"] > 0 and lo < o["limit"]) or (o["side"] < 0 and hi > o["limit"]):
                        if len(open_pos) < cfg.max_positions:
                            open_position(o["row"], m, o["limit"], o["z"], o["resid"], o["placed"], passive=True)
                        filled = True
                if not filled and (m - o["placed"]).total_seconds() / 60.0 < cfg.fill_timeout_min and to_close > cfg.flat_before_close_min:
                    still.append(o)
            pending = still

        # 2) exits and hedge maintenance for open positions
        remaining = []
        for pos in open_pos:
            if m < pos["entry_time"]:
                remaining.append(pos)
                continue
            z = day.z.get((m, pos["cp"], pos["strike"]))
            sgn = -pos["side"]  # sign of the entry z
            held = (m - pos["entry_time"]).total_seconds() / 60.0
            mark = opt_mark(m, pos)
            hm = day.tmf_close.get(m, math.nan)
            mtm = pos["side"] * (mark - pos["entry_px"]) * TXO_MULTIPLIER + pos["hedge_cash"] + pos["hedge_qty"] * hm * TMF_MULTIPLIER - pos["costs"]
            reason = None
            if to_close <= cfg.flat_before_close_min or nxt is None:
                reason = "session_end"
            elif z is not None and sgn * z <= cfg.z_exit:
                reason = "reverted"
            elif z is not None and sgn * z >= cfg.z_stop:
                reason = "z_stop"
            elif math.isfinite(mtm) and mtm <= -cfg.max_loss_ntd:
                reason = "loss_stop"
            elif held >= cfg.max_hold_min:
                reason = "time_stop"
            if reason:
                close_position(pos, m, reason)
                continue
            if cfg.hedge and nxt is not None:
                d = day.delta(m, pos["cp"], pos["strike"])
                if math.isfinite(d):
                    target = -int(round(pos["side"] * d * HEDGE_RATIO))
                    if abs(target - pos["hedge_qty"]) >= cfg.hedge_band:
                        hedge_trade(pos, nxt, target)
            remaining.append(pos)
        open_pos = remaining

        # 3) entries (decided at the close of m, executed from m+1)
        can_enter = nxt is not None and m in day.cand and day.since_open[m] >= cfg.skip_open_min and to_close > cfg.flat_before_close_min + 1
        if can_enter:
            n_new = 0
            busy = {(p["cp"], p["strike"]) for p in open_pos} | {(o["row"].cp, o["row"].strike) for o in pending}
            for row in day.cand[m]:
                if n_new >= cfg.max_new_per_min or len(open_pos) + len(pending) >= cfg.max_positions:
                    break
                k = (row.cp, row.strike)
                if k in busy:
                    continue
                le = last_exit.get(k)
                if le is not None and (m - le).total_seconds() / 60.0 < cfg.cooldown_min:
                    continue
                side = -1 if row.z > 0 else 1
                if cfg.execution == "passive":
                    pending.append({"row": row, "side": side, "limit": float(row.vwap), "placed": m, "z": row.z, "resid": row.resid})
                    busy.add(k)
                    n_new += 1
                    continue
                b = day.bar.get((nxt, row.cp, row.strike))
                if b is None:
                    continue
                px = float(oc.exec_price(b[0], side))
                open_position(row, nxt, px, row.z, row.resid, m)
                busy.add(k)
                n_new += 1

        # 4) mark to market
        mtm = cash
        for pos in open_pos:
            if m >= pos["entry_time"]:
                mtm += pos["side"] * opt_mark(m, pos) * TXO_MULTIPLIER
            else:
                mtm += pos["side"] * pos["entry_px"] * TXO_MULTIPLIER
            hm = day.tmf_close.get(m, math.nan)
            mtm += pos["hedge_qty"] * (hm if math.isfinite(hm) else 0.0) * TMF_MULTIPLIER
        equity_path.append((m, mtm))

    # safety net: nothing may survive the day
    for pos in list(open_pos):
        close_position(pos, minutes[-1], "final")
    return trades, equity_path


def backtest(
    panels: dict,
    signals: dict,
    fits: dict,
    tmf: dict,
    cfg: TXOConfig,
    dates: list | None = None,
    cache: dict | None = None,
) -> dict:
    """Run the strategy over the given trade dates.

    All inputs are dicts keyed by trade date (``pd.Timestamp``). ``cache`` (optional,
    keyed by trade date) stores the per-day :class:`DayData` so that a parameter search
    over one signal set builds them only once. Returns trades, the per-minute intraday
    P&L path and daily P&L.
    """
    dates = sorted(dates if dates is not None else panels.keys())
    all_trades, paths = [], []
    for d in dates:
        p = panels.get(d)
        s = signals.get(d)
        if p is None or p.empty or s is None or s.empty:
            continue
        data = cache.get(d) if cache is not None else None
        if data is None:
            data = DayData(p, s, fits[d], tmf[d])
            if cache is not None:
                cache[d] = data
        tr, path = _run_day(_Day(data, cfg), cfg, d)
        all_trades += tr
        paths += [(d, m, e) for m, e in path]
    trades = pd.DataFrame(all_trades)
    eq = pd.DataFrame(paths, columns=["trade_date", "minute", "intraday_pnl"])
    if len(trades):
        daily = trades.groupby("trade_date")["pnl"].sum().reindex(dates, fill_value=0.0)
    else:
        daily = pd.Series(0.0, index=dates)
    daily.index.name = "trade_date"
    return {"trades": trades, "equity": eq, "daily": daily}
