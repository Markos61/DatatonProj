"""fastlab.py — dev-loop accelerator: fit once, evaluate everything after.

The DSpark lesson applied to OUR bottleneck. In the paper the scarce resource
is target-model verification and they route it only where the expected return
is positive; here the scarce resource is GPU boosting rounds. So:

  * ``block_components_oot`` — per-fold block fits run ONCE and the OOF
    components (P, E) are persisted to ``oof/components``. Every predict-time
    knob — temperature, prior shift, alternative mixing, blend weights — is
    then a millisecond re-evaluation via ``mix_wmae``, never a refit (the
    paper's "profile once, schedule cheaply" cost table). Build blocks with
    ``prior_shift=False`` and sweep priors post-hoc, or the cache stores
    already-shifted P.
  * ``tree_curve`` — one max-length fit per fold, evaluated at several
    ``iteration_range`` cuts. A truncated ensemble IS the model early stopping
    would have produced at that round, so this answers "how many trees does
    the metric actually need" with zero extra training.
  * ``fast_folds`` — screen candidates on the last k folds (paired, same
    folds for every candidate), confirm finalists on all 5.

Cache keys hash params + features + fold indices, so caches self-invalidate
when the setup changes. All scores come back as (plain, shifted) — select on
the SHIFTED one (see income.label_shift).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import label_shift
from .config import ROOT
from .metric import wmae
from .models.calibration import apply_temperature_mc, prior_correct
from .models.moe import _block_outputs

COMP_DIR = ROOT / "oof" / "components"


def fast_folds(folds, k: int = 2):
    """The last k (largest-train) folds — the screening subset."""
    return folds[-k:]


def _key(name: str, signature: dict, feats: list[str], folds) -> str:
    h = hashlib.sha1()
    h.update(json.dumps(signature, sort_keys=True, default=str).encode())
    h.update(",".join(feats).encode())
    for tr, va in folds:
        h.update(np.asarray(tr).tobytes())
        h.update(np.asarray(va).tobytes())
    return f"{name}_{h.hexdigest()[:10]}"


def block_components_oot(make_block, X: pd.DataFrame, y, w, folds, name: str,
                         signature: dict | None = None, refresh: bool = False) -> dict:
    """Per-fold OOF components of a block, disk-cached.

    ``signature`` must contain every argument that changes the FIT (thr,
    gate/reg params, soft_tau, calibrate, shift_weights, halo, edges ...) —
    it is the cache key, not documentation. Returns
    {"P": [per-fold (n_va,K)], "E": [...], "va": [...], "key": str}.
    """
    y = np.asarray(y, float); w = np.asarray(w, float)
    key = _key(name, signature or {}, list(X.columns), folds)
    path = COMP_DIR / f"{key}.npz"
    if path.exists() and not refresh:
        z = np.load(path)
        n = int(z["n_folds"])
        return {"P": [z[f"P{i}"] for i in range(n)],
                "E": [z[f"E{i}"] for i in range(n)],
                "va": [z[f"va{i}"] for i in range(n)], "key": key}

    out = {"P": [], "E": [], "va": [], "key": key}
    payload: dict[str, np.ndarray] = {"n_folds": np.array(len(folds))}
    for i, (tr, va) in enumerate(folds):
        blk = make_block()
        blk.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        P, E, _ = _block_outputs(blk, X.iloc[va])
        out["P"].append(P); out["E"].append(E); out["va"].append(np.asarray(va))
        payload |= {f"P{i}": P, f"E{i}": E, f"va{i}": np.asarray(va)}
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return out


def mix_wmae(comp: dict, y, w, ratios=None, T: float | None = None,
             clip: tuple | None = None) -> tuple[float, float]:
    """(plain, shifted) mean per-fold WMAE of the mixture Σ pₖ·eₖ for a
    post-hoc variant — milliseconds per call on cached components."""
    y = np.asarray(y, float); w = np.asarray(w, float)
    sw = label_shift.shifted_weights(y, w)
    plain, shifted = [], []
    for P, E, va in zip(comp["P"], comp["E"], comp["va"]):
        Q = P
        if T is not None:
            Q = apply_temperature_mc(Q, T)
        if ratios is not None:
            Q = prior_correct(Q, ratios)
        pred = (Q * E).sum(axis=1)
        if clip is not None:
            pred = np.clip(pred, *clip)
        plain.append(wmae(y[va], pred, w[va]))
        shifted.append(wmae(y[va], pred, sw[va]))
    return float(np.mean(plain)), float(np.mean(shifted))


def blend_wmae(oofs: list[np.ndarray], weights, y, w, folds) -> tuple[float, float]:
    """(plain, shifted) for a convex blend of full-length OOF prediction arrays."""
    y = np.asarray(y, float); w = np.asarray(w, float)
    sw = label_shift.shifted_weights(y, w)
    pred = sum(a * o for a, o in zip(weights, oofs))
    plain, shifted = [], []
    for _, va in folds:
        plain.append(wmae(y[va], pred[va], w[va]))
        shifted.append(wmae(y[va], pred[va], sw[va]))
    return float(np.mean(plain)), float(np.mean(shifted))


def tree_curve(X: pd.DataFrame, y, w, folds, cat: list[str],
               grid=(500, 1000, 1500, 2000), params: dict | None = None,
               log_target: bool = True) -> pd.DataFrame:
    """WMAE (plain+shifted) vs number of trees, one full fit per fold.

    ``iteration_range`` predicts from the SAME booster truncated at n rounds —
    exactly the model early stopping would return there, at zero extra cost.
    Also reports the full-length fit time per fold.
    """
    from .models.xgb import XGBModel

    y = np.asarray(y, float); w = np.asarray(w, float)
    sw = label_shift.shifted_weights(y, w)
    clip = (y.min(), y.max())
    acc: dict[int, list] = {n: [] for n in grid}
    fit_sec = []
    for tr, va in folds:
        m = XGBModel(cat=cat, log_target=log_target,
                     params={**(params or {}), "n_estimators": int(max(grid))})
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        fit_sec.append(time.perf_counter() - t0)
        Xva = m._prep(X.iloc[va][m._feats])
        for n in grid:
            raw = m.model.predict(Xva, iteration_range=(0, int(n)))
            pred = np.clip(np.expm1(raw) if log_target else raw, *clip)
            acc[n].append((wmae(y[va], pred, w[va]), wmae(y[va], pred, sw[va])))
    rows = [{"n_trees": n,
             "wmae": float(np.mean([a[0] for a in acc[n]])),
             "wmae_shifted": float(np.mean([a[1] for a in acc[n]]))}
            for n in grid]
    df = pd.DataFrame(rows)
    df.attrs["fit_sec"] = [round(s, 1) for s in fit_sec]
    return df
