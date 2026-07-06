"""pipeline.py — thin stage functions the Snakefile wires together.

No business logic here beyond orchestration: each stage reads/writes repo
artifacts and delegates to io / features / validation / models / arena. This
is the single place that knows the artifact layout AND the champion config.

CHAMPION (LB 75,689.50, 2026-07-06) — cascade_v4 = ArenaCascade blend:
    0.7 * ArenaCascade + 0.3 * labelshift-xgb, where
    ArenaCascade = cascade (shift_weights + calibrated gate + prior_shift +
                   expert_ctx) moving along arena channel-view features.

Fast reproduce path (~15 min GPU, no OOF):   snakemake --cores 8
    parse -> features -> arm_test + submit  ->  submissions/cascade_v4.csv
Research/validation path (optional, ~35 min): snakemake validate --cores 8
    adds 5-fold OOF for both the blend arm and the champion block; every train
    stage prints plain AND shifted WMAE — select configs on the SHIFTED one
    (income.label_shift): plain CV does not predict the leaderboard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features, io, label_shift, validation
from .arena import make_arena_cascade
from .config import ROOT, load_config
from .metric import wmae
from .models import base
from .models.xgb import make_xgb

CFG = load_config()
D = CFG["data"]
PROC = ROOT / CFG["paths"]["processed"]
OOF = ROOT / CFG["paths"]["oof"]
SUBS = ROOT / CFG["paths"]["submissions"]

# --- the champion configuration (single source of truth) ------------------- #
BLEND_A = 0.7                                     # champion * a + arm * (1 - a)
FAST_ARENA = dict(n_estimators=1000, max_bin=64)  # feature generators stay fast
ARENA_KW = dict(inner_folds=2, expert_params=FAST_ARENA, shift_weights=True,
                parallel=True)
CASCADE_KW = dict(parallel=True, shift_weights=True, calibrate=True,
                  prior_shift=True, expert_ctx=(100000.0, 0.3))


def _load_arm_d():
    """(train_feat, y, w, feats, cats) — the champion data setup, from cache."""
    raw = pd.read_parquet(PROC / "train.parquet")
    roles = io.infer_roles(raw)
    train = pd.read_parquet(PROC / "train_feat.parquet")
    feats, cats = features.arm_d(train, roles)
    y = train[D["target_col"]].to_numpy()
    w = train[D["weight_col"]].to_numpy()
    return train, y, w, feats, cats


def _make_champion(train, cats):
    return make_arena_cascade(cat=cats, dt=train[D["date_col"]],
                              arena_kwargs=ARENA_KW, cascade_kwargs=CASCADE_KW)


def _report(name: str, oof: np.ndarray, y, w, folds) -> None:
    """Per-fold plain + shifted WMAE (the shifted one is the LB compass)."""
    sw = label_shift.shifted_weights(y, w)
    plain = np.mean([wmae(y[va], oof[va], w[va]) for _, va in folds])
    shifted = np.mean([wmae(y[va], oof[va], sw[va]) for _, va in folds])
    print(f"[{name}] plain {plain:,.0f} | SHIFTED {shifted:,.0f}  <- select on this",
          flush=True)


# --- stages ---------------------------------------------------------------- #
def parse() -> None:
    io.load("train"); io.load("test")       # -> data/processed/{train,test}.parquet


def features_stage() -> None:
    """raw + domain features -> *_feat.parquet (train's roles drive both splits)."""
    train = pd.read_parquet(PROC / "train.parquet")
    roles = io.infer_roles(train)
    for which, df in (("train", train), ("test", pd.read_parquet(PROC / "test.parquet"))):
        out = pd.concat([df, features.build_domain_features(df, roles)], axis=1)
        out.to_parquet(PROC / f"{which}_feat.parquet")


def folds() -> None:
    train = pd.read_parquet(PROC / "train_feat.parquet")
    f = validation.make_oot_folds(train[D["date_col"]], n_folds=CFG["validation"]["n_folds"])
    validation.save_folds(f, OOF / "folds.json")


def arm_test() -> None:
    """Blend arm (labelshift-xgb), FULL-train fit -> test prediction only."""
    train, y, w, feats, cats = _load_arm_d()
    test = pd.read_parquet(PROC / "test_feat.parquet")
    w_shift = label_shift.training_weights(y, w)
    pred = base.fit_full_predict(make_xgb(cat=cats), train[feats], y, w_shift,
                                 test[feats], clip=(y.min(), y.max()))
    np.save(OOF / "labelshift2_test.npy", pred)
    print(f"[arm_test] -> oof/labelshift2_test.npy | median {np.median(pred):,.0f}", flush=True)


def submit() -> None:
    """Champion recipe: 0.7*ArenaCascade + 0.3*labelshift-xgb on full train."""
    train, y, w, feats, cats = _load_arm_d()
    test = pd.read_parquet(PROC / "test_feat.parquet")
    clip = (y.min(), y.max())
    pred_c = base.fit_full_predict(_make_champion(train, cats), train[feats], y, w,
                                   test[feats], clip=clip)
    np.save(OOF / "final_v4_test.npy", pred_c)
    pred = BLEND_A * pred_c + (1 - BLEND_A) * np.load(OOF / "labelshift2_test.npy")
    path = io.write_submission(test[D["id_col"]], pred, SUBS / "cascade_v4.csv")
    print(f"[submit] -> {path} | median {np.median(pred):,.0f} "
          f"| >=300k {(pred >= 300000).mean():.2%} (BBSE test: 4.63%)", flush=True)


# --- optional validation targets (research; not needed for the submit) ----- #
def validate_arm() -> None:
    """Blend arm 5-fold OOF (paired comparisons live in experiments/results.csv)."""
    train, y, w, feats, cats = _load_arm_d()
    fold = validation.load_folds(OOF / "folds.json")
    w_shift = label_shift.training_weights(y, w)
    res = base.run_oot(make_xgb(cat=cats), train[feats], y, w_shift, fold,
                       clip=(y.min(), y.max()))
    np.save(OOF / "labelshift2_oof.npy", res["oof"])
    base.log_result("labelshift2_xgb", res, n_feats=len(feats),
                    notes="blend arm: single xgb, training_weights")
    _report("arm", res["oof"], y, w, fold)


def validate_champion() -> None:
    """Champion block 5-fold OOF + blend readout vs the arm."""
    train, y, w, feats, cats = _load_arm_d()
    fold = validation.load_folds(OOF / "folds.json")
    res = base.run_oot(_make_champion(train, cats), train[feats], y, w, fold,
                       clip=(y.min(), y.max()))
    np.save(OOF / "final_v4_oof.npy", res["oof"])
    base.log_result("arena_cascade_v4", res, n_feats=len(feats),
                    notes="champion block: arena feats + cascade mech")
    _report("champion block", res["oof"], y, w, fold)
    arm_path = OOF / "labelshift2_oof.npy"
    if arm_path.exists():
        bl = BLEND_A * res["oof"] + (1 - BLEND_A) * np.load(arm_path)
        _report(f"blend a={BLEND_A}", bl, y, w, fold)
