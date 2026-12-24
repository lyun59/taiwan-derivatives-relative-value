"""Contract specifications, tick sizes and transaction costs (all amounts in TWD).

Sources: TAIFEX contract specifications and the public TAIFEX fee schedule
(https://www.taifex.com.tw/cht/4/feeSchedules): TXO NT$14 per contract per side =
trading 6 + clearing 4 + settlement 4; single-stock futures (CDF) NT$7 = 3 + 2 + 2;
option tax 0.1% of premium; futures tax 0.002% of notional. Charging the settlement fee
on every side is conservative. The TMF fee, the Taiwan stock commission discount and the
US-side costs are assumptions. All of them are dataclass fields, so every value can be
changed per backtest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TXO_MULTIPLIER = 50.0  # TWD per index point
TMF_MULTIPLIER = 10.0  # micro TAIEX futures, TWD per index point
MTX_MULTIPLIER = 50.0
TX_MULTIPLIER = 200.0
CDF_SHARES = 2000.0  # TSMC single-stock futures, shares per contract
# CDF trades in 1-TWD steps at 2,000-2,400 TWD (checked on the TAIFEX tick files used
# here), i.e. about 4.5 bp of price - unlike TWSE shares above 1,000 TWD (5-TWD tick).
CDF_TICK = 1.0


def txo_tick(premium) -> np.ndarray:
    """TAIFEX TXO minimum price fluctuation as a function of the premium (index points)."""
    p = np.asarray(premium, float)
    return np.select([p < 10, p < 50, p < 500, p < 1000], [0.1, 0.5, 1.0, 5.0], default=10.0)


def twse_tick(price) -> np.ndarray:
    """TWSE stock tick size (TWD per share) as a function of the share price."""
    p = np.asarray(price, float)
    return np.select([p < 10, p < 50, p < 100, p < 500, p < 1000], [0.01, 0.05, 0.1, 0.5, 1.0], default=5.0)


@dataclass(frozen=True)
class OptionCosts:
    fee_per_contract: float = 14.0  # per side
    tax_rate: float = 0.001  # on premium value, per side
    half_spread_ticks: float = 0.5  # assumed quoted half-spread
    slippage_ticks: float = 0.5  # extra adverse execution beyond the half-spread

    def exec_price(self, ref_price, side: int) -> np.ndarray:
        """Price paid (side=+1, buy) or received (side=-1, sell) for a marketable order."""
        ref = np.asarray(ref_price, float)
        adj = (self.half_spread_ticks + self.slippage_ticks) * txo_tick(ref)
        return np.maximum(ref + side * adj, 0.1)

    def fees(self, price, qty) -> float:
        return float(np.abs(qty) * (self.fee_per_contract + self.tax_rate * price * TXO_MULTIPLIER))


@dataclass(frozen=True)
class FutureCosts:
    multiplier: float = TMF_MULTIPLIER
    fee_per_contract: float = 5.0  # per side (assumption for TMF)
    tax_rate: float = 0.00002  # on notional, per side
    slippage_ticks: float = 0.5  # 1-point tick
    tick: float = 1.0

    def exec_price(self, ref_price, side: int) -> float:
        return float(ref_price + side * self.slippage_ticks * self.tick)

    def fees(self, price, qty) -> float:
        return float(np.abs(qty) * (self.fee_per_contract + self.tax_rate * price * self.multiplier))
