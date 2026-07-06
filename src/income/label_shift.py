"""label_shift.py — the test set is RICHER than train; correct for it.

Evidence (2026-07-05): BBSE (Lipton et al., ICML 2018) on saved OOF/test
predictions estimates +26% more >=300k clients in test (3.66% -> 4.63%);
official income proxies agree (ILS salary median +11%, payout +10%). Under the
tail-heavy WMAE weights this composition shift explains ~44% of the CV<->LB gap
(64.1k local vs 77.1k LB): mixture-shifted CV = 69.8k.

Two uses:
  * ``shifted_weights(y, w)``  -> validation weights matching the TEST income
    mixture: the honest local LB proxy. Select models on this, not plain CV.
  * ``training_weights(y, w)`` -> same reweighting applied at fit time
    (upweight tail rows the test has more of). Low-dimensional and
    well-conditioned, unlike feature-space density ratios (which failed here).

``estimate_ratios`` recomputes pi_test/pi_train from any regressor's OOF and
test predictions via the BBSE linear system C @ pi_test = q_test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EDGES = [0, 50000, 84017, 150000, 300000, np.inf]
SEGMENTS = ["<50k", "50-84k", "84-150k", "150-300k", ">=300k"]

# BBSE estimate from xgb_cuda OOF vs test preds (see module docstring)
PI_TRAIN = np.array([0.3549, 0.3161, 0.2063, 0.0861, 0.0366])
PI_TEST = np.array([0.3603, 0.3292, 0.1757, 0.0884, 0.0463])


def estimate_ratios(y_train, oof_pred, test_pred, edges=EDGES) -> dict:
    """BBSE: solve C @ pi_test = q_test; return per-bin priors and ratios."""
    y = np.asarray(y_train, float)
    m = np.isfinite(np.asarray(oof_pred, float))
    # pd.cut(ndarray, labels=False) returns an ndarray already
    tb = np.asarray(pd.cut(y[m], edges, labels=False), int)
    pb = np.asarray(pd.cut(np.asarray(oof_pred, float)[m], edges, labels=False), int)
    qb = np.asarray(pd.cut(np.asarray(test_pred, float), edges, labels=False), int)
    K = len(edges) - 1
    C = np.zeros((K, K))
    for j in range(K):
        idx = tb == j
        for i in range(K):
            C[i, j] = np.mean(pb[idx] == i)
    q_test = np.array([np.mean(qb == i) for i in range(K)])
    pi_train = np.array([np.mean(tb == j) for j in range(K)])
    pi_test = np.linalg.lstsq(C, q_test, rcond=None)[0]
    pi_test = np.clip(pi_test, 0, None)
    pi_test /= pi_test.sum()
    return {"pi_train": pi_train, "pi_test": pi_test, "ratios": pi_test / pi_train}


def segment_ratios(edges=None) -> np.ndarray:
    """pi_test/pi_train per bin of ``edges`` (must be a coarsening of EDGES).

    This is how the label-shift evidence enters the ARCHITECTURE: a gate
    classifier learns P_train(seg|x), and Bayes reweighting by these ratios
    (models.calibration.prior_correct) turns it into P_test(seg|x).
    E.g. a 150k split: r = [0.986, 1.098] — the test gate leans richer.
    """
    edges = EDGES if edges is None else list(edges)
    src = list(EDGES)
    if edges[0] != src[0] or edges[-1] != src[-1] or any(b not in src for b in edges):
        raise ValueError(f"edges must be a coarsening of {src}")
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        i, j = src.index(a), src.index(b)
        out.append(PI_TEST[i:j].sum() / PI_TRAIN[i:j].sum())
    return np.array(out)


def _row_ratios(y, ratios=None) -> np.ndarray:
    r = PI_TEST / PI_TRAIN if ratios is None else np.asarray(ratios, float)
    bins = np.asarray(pd.cut(np.asarray(y, float), EDGES, labels=False), int)
    return r[bins]


def shifted_weights(y, w, ratios=None) -> np.ndarray:
    """Validation weights matching the test income mixture (local LB proxy)."""
    return np.asarray(w, float) * _row_ratios(y, ratios)


def training_weights(y, w, ratios=None) -> np.ndarray:
    """Fit-time label-shift correction: same reweighting, mean-preserved."""
    omega = shifted_weights(y, w, ratios)
    return omega * (np.sum(w) / np.sum(omega))
