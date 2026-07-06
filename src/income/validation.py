"""validation.py — out-of-time (OOT) validation, matched to the data's real split.

Reality: train = 2024-01..06, test = 2024-07..11, NO overlap. So folds are
forward-chaining by ``dt`` month (train earlier, validate on a later month) —
random KFold would leak future info and over-state the score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_oot_folds(dates, n_folds: int = 5, gap: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining folds by month.

    Each fold trains on all months strictly before a validation month (minus
    ``gap`` months) and validates on that single month. The last ``n_folds``
    eligible months are used as validation folds.
    """
    dates = pd.to_datetime(pd.Series(np.asarray(dates)).reset_index(drop=True))
    periods = dates.dt.to_period("M")
    uniq = sorted(periods.dropna().unique())
    val_periods = uniq[-n_folds:] if len(uniq) > n_folds else uniq[1:]

    folds = []
    for vp in val_periods:
        cutoff = vp - gap
        tr_idx = np.where((periods < cutoff).to_numpy())[0]
        va_idx = np.where((periods == vp).to_numpy())[0]
        if len(tr_idx) and len(va_idx):
            folds.append((tr_idx, va_idx))
    return folds


def last_month_holdout(dates) -> tuple[np.ndarray, np.ndarray]:
    """Single split: newest month = validation (best proxy for the test period)."""
    folds = make_oot_folds(dates, n_folds=1)
    return folds[-1]


def save_folds(folds, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = [{"train": tr.tolist(), "val": va.tolist()} for tr, va in folds]
    Path(path).write_text(json.dumps(payload))


def load_folds(path: str | Path) -> list[tuple[np.ndarray, np.ndarray]]:
    payload = json.loads(Path(path).read_text())
    return [(np.array(f["train"]), np.array(f["val"])) for f in payload]
