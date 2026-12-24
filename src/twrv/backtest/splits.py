"""Chronological sample splits (no shuffling - the future never informs the past)."""

from __future__ import annotations

import pandas as pd


def chronological_split(dates, is_fraction: float = 2 / 3) -> tuple[list, list]:
    """Split unique, sorted dates into an in-sample head and an out-of-sample tail."""
    ds = sorted(pd.Timestamp(x) for x in pd.unique(pd.Series(list(dates))))
    k = max(1, min(len(ds) - 1, int(round(len(ds) * is_fraction))))
    return ds[:k], ds[k:]


def walk_forward(dates, train: int, test: int) -> list[tuple[list, list]]:
    """Rolling (train, test) windows of consecutive dates."""
    ds = sorted(pd.Timestamp(x) for x in pd.unique(pd.Series(list(dates))))
    folds = []
    start = 0
    while start + train + test <= len(ds):
        folds.append((ds[start : start + train], ds[start + train : start + train + test]))
        start += test
    return folds
