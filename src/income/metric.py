"""metric.py — WMAE, the competition objective (lower is better).

Two conventions are kept side by side:
  * ``wmae``          -> sum(w*|e|) / sum(w)   (leaderboard definition)
  * ``wmae_starter``  -> mean(w*|e|)           (from starter_notebook.ipynb)

Both are implemented because the starter and the leaderboard disagree on
normalisation; report both so we never mis-read our own scores.
"""
from __future__ import annotations

import numpy as np


def _prep(y_true, y_pred, weights):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    w = np.asarray(weights, dtype=float)
    return y_true, y_pred, w


def wmae(y_true, y_pred, weights) -> float:
    """Weighted MAE, leaderboard convention: sum(w*|y-yhat|) / sum(w)."""
    y_true, y_pred, w = _prep(y_true, y_pred, weights)
    return float(np.sum(w * np.abs(y_true - y_pred)) / np.sum(w))


def wmae_starter(y_true, y_pred, weights) -> float:
    """Weighted MAE, starter-notebook convention: mean(w*|y-yhat|)."""
    y_true, y_pred, w = _prep(y_true, y_pred, weights)
    return float(np.mean(w * np.abs(y_true - y_pred)))


# reverse-engineered from train (2026-07-05): per-row pivot p5=p50=p95=84017.1,
# and the cap 2.570703 is hit exactly from y=300k up. So the organisers weight each
# row by the RELATIVE deviation of the true income from ~84k, top-coded at 300k.
W_PIVOT = 84017.1
W_CAP = 2.570703


def weight_of_target(y) -> np.ndarray:
    """w(y) = min(|y - 84017| / 84017, 2.5707) — exact train formula, applies to test too.

    Consequences: the metric is dominated by the tails (w ~ 0 near 84k), and all
    incomes >= 300k carry the SAME weight — the metric stops escalating there.
    """
    y = np.asarray(y, dtype=float)
    return np.minimum(np.abs(y - W_PIVOT) / W_PIVOT, W_CAP)


def _scorer_fn(y_true, y_pred, sample_weight=None) -> float:
    if sample_weight is None:
        sample_weight = np.ones_like(np.asarray(y_true, dtype=float))
    return wmae(y_true, y_pred, sample_weight)


def make_sklearn_scorer():
    """sklearn scorer (greater_is_better=False) honouring ``sample_weight``."""
    from sklearn.metrics import make_scorer

    return make_scorer(_scorer_fn, greater_is_better=False)
