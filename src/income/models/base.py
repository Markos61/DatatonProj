"""base.py — the shared OOT harness + experiment logging.

Every model block exposes fit(X, y, sample_weight) / predict(X) and is run through
``run_oot`` so out-of-fold predictions and per-fold WMAE are produced identically
for every algorithm — comparisons are paired over the same folds. Results land in
experiments/results.csv (with a git hash) so the ablation table is auditable.
"""
from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from ..config import ROOT
from ..metric import wmae


class IncomeModel(Protocol):
    def fit(self, X, y, sample_weight=None): ...
    def predict(self, X): ...


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def run_oot(make_model: Callable[[], IncomeModel], X: pd.DataFrame, y, w,
            folds, clip: tuple | None = None) -> dict:
    """Fit ``make_model()`` on each OOT fold; return OOF preds + per-fold WMAE.

    Only rows that appear in some validation fold get an OOF prediction (the
    earliest month is train-only). The headline metric is the mean of per-fold WMAE.
    """
    y = np.asarray(y, float); w = np.asarray(w, float)
    oof = np.full(len(y), np.nan)
    per_fold = []
    for tr, va in folds:
        m = make_model()
        m.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        p = np.asarray(m.predict(X.iloc[va]), float)
        if clip is not None:
            p = np.clip(p, *clip)
        oof[va] = p
        per_fold.append(wmae(y[va], p, w[va]))
    per_fold = np.array(per_fold)
    cov = ~np.isnan(oof)
    return {
        "oof": oof,
        "per_fold": per_fold,
        "wmae_mean": float(per_fold.mean()),
        "wmae_std": float(per_fold.std()),
        "wmae_pooled": float(wmae(y[cov], oof[cov], w[cov])),
    }


def fit_full_predict(make_model, X, y, w, X_test, clip: tuple | None = None) -> np.ndarray:
    """Refit on ALL train and predict test (for the final submission)."""
    m = make_model()
    m.fit(X, np.asarray(y, float), sample_weight=np.asarray(w, float))
    p = np.asarray(m.predict(X_test), float)
    return np.clip(p, *clip) if clip is not None else p


def log_result(name: str, res: dict, n_feats: int, notes: str = "",
               track: str = "A", variant: str = "", target_transform: str = "log1p",
               weight_scheme: str = "w", path: str | Path | None = None) -> None:
    """Append one row to experiments/results.csv."""
    path = Path(path) if path else ROOT / "experiments" / "results.csv"
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_hash": git_hash(), "track": track, "model": name, "variant": variant,
        "target_transform": target_transform, "weight_scheme": weight_scheme,
        "features": n_feats,
        "wmae_oof": round(res["wmae_mean"], 1),
        "wmae_oof_starter": round(res["wmae_std"], 1),   # reuse col for per-fold std
        "config": f"folds={len(res['per_fold'])} pooled={res['wmae_pooled']:.0f}",
        "notes": notes,
    }
    header = list(row)
    df = pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame(columns=header)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
