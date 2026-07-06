"""calibration.py — post-hoc gate calibration (DSpark §3.2.1 -> tabular).

The soft mixture ŷ = Σ_k P(seg_k|x)·E[y|x, seg_k] consumes ABSOLUTE gate
probabilities, not rankings (same argument as the paper's scheduler: expected
return needs magnitudes, and "neural confidence estimates are often
overconfident"). Two order-preserving corrections:

  * Temperature scaling — the paper's Sequential Temperature Scaling reduced to
    our single-step case: 1-D grid search on a HELD-OUT slice minimizing ECE
    (binary gate) or NLL (multi-class gate). Order-preserving, so it can only
    fix magnitudes, never the ranking the gate learned.
  * Prior correction (Saerens et al., 2002) — the gate learns P_train(seg|x),
    but the test mixture differs (label shift, income.label_shift):
        P_test(seg_k|x) ∝ r_k · P_train(seg_k|x),  r_k = pi_test_k / pi_train_k.
    This moves the label-shift evidence INSIDE the architecture instead of
    leaving it as a metric-side reweighting.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-6


def ece(p, y, bins: int = 15) -> float:
    """Expected Calibration Error of binary probabilities vs 0/1 outcomes."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def fit_temperature(p, y, grid=None, bins: int = 15) -> float:
    """Binary gate: T minimizing held-out ECE of sigmoid(logit(p)/T)."""
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    z = np.log(p / (1 - p))
    grid = np.geomspace(0.25, 4.0, 61) if grid is None else grid
    return float(min(grid, key=lambda T: ece(1 / (1 + np.exp(-z / T)), y, bins)))


def apply_temperature(p, T: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    z = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-z / T))


def fit_temperature_mc(P, y_idx, grid=None) -> float:
    """Multi-class gate: T minimizing held-out NLL of softmax(log P / T)."""
    logp = np.log(np.clip(np.asarray(P, float), 1e-12, None))
    y_idx = np.asarray(y_idx, int)
    grid = np.geomspace(0.25, 4.0, 61) if grid is None else grid

    def nll(T: float) -> float:
        S = apply_temperature_mc(np.exp(logp), T)
        return float(-np.mean(np.log(S[np.arange(len(y_idx)), y_idx] + 1e-12)))

    return float(min(grid, key=nll))


def apply_temperature_mc(P, T: float) -> np.ndarray:
    Z = np.log(np.clip(np.asarray(P, float), 1e-12, None)) / T
    Z -= Z.max(axis=1, keepdims=True)
    S = np.exp(Z)
    return S / S.sum(axis=1, keepdims=True)


def prior_correct(P, ratios) -> np.ndarray:
    """Saerens posterior reweighting: P_test(k|x) ∝ r_k · P_train(k|x)."""
    Q = np.asarray(P, float) * np.asarray(ratios, float)
    return Q / Q.sum(axis=1, keepdims=True)
