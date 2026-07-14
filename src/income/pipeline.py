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

from . import features, io, label_shift, validation
from .arena import make_arena_cascade
from .config import ROOT, load_config
from .metric import wmae
from .models import base
from .models.xgb import make_xgb
from .models.tabfm import *

CFG = load_config()
D = CFG["data"]
PROC = ROOT / CFG["paths"]["processed"]
OOF = ROOT / CFG["paths"]["oof"]
SUBS = ROOT / CFG["paths"]["submissions"]

# --- the champion configuration (single source of truth) ------------------- #
BLEND_A = 0.75
BLEND_XGB = 0.25

# champion * a + arm * (1 - a)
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
    io.load("train");
    io.load("test")  # -> data/processed/{train,test}.parquet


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


def rich_clf_test() -> None:
    """Обучение бинарного классификатора через 5 фолдов.
    Сохраняет калиброванный тест и OOF для трейна
    """
    train, y, w, feats, cats = _load_arm_d()
    test = pd.read_parquet(PROC / "test_feat.parquet")

    clf, test_preds, oof_preds = learning_classifier(train, y, w, feats, cats, test)

    np.save(OOF / "rich_prob_oof.npy", oof_preds)
    out_path = OOF / "rich_prob_test.npy"
    np.save(out_path, test_preds)
    clf.save_model(OOF / "rich_clf.json")

    print(
        f"[rich_clf_test] -> {out_path} | mean prob: {np.mean(test_preds):.4f} | >0.5 count: {np.sum(test_preds > 0.5)}",
        flush=True)


def tabfm_test() -> None:
    """Обучение ансамбля моделей TabFM на разных сидах и сэмплах
    с последующим усреднением предсказаний на тесте.
    """
    train, y, w, feats, cats = _load_arm_d()
    test = pd.read_parquet(PROC / "test_feat.parquet")
    final_pred = learning_tabfm(train, y, w, feats, cats, test)
    np.save(OOF / "tabfm_test.npy", final_pred)
    print(f"[tabfm_test] -> oof/tabfm_test.npy сохранен | median {np.median(final_pred):,.0f}", flush=True)


def submit() -> None:
    train, y, w, feats, cats = _load_arm_d()
    test = pd.read_parquet(PROC / "test_feat.parquet")
    clip = (y.min(), y.max())
    print(f"[submit] обучение baseline")
    pred_c = base.fit_full_predict(_make_champion(train, cats), train[feats], y, w,
                                   test[feats], clip=clip)

    print(f"[submit] baseline обучен")
    pred_xgb = np.load(OOF / "labelshift2_test.npy")
    pred_tabfm = np.load(OOF / "tabfm_test.npy")

    prob_rich = np.load(OOF / "rich_prob_test.npy")
    print(f"[submit] -> Загружены вероятности | mean prob: {np.mean(prob_rich):.4f}", flush=True)

    pred_base = BLEND_A * pred_c + BLEND_XGB * pred_xgb

    threshold = 0.45
    gate_weight = (prob_rich - threshold) / (1.0 - threshold)
    gate_weight = np.clip(gate_weight, 0.0, 1.0) ** 1.1

    gate_weight = np.clip(gate_weight, 0.0, 0.40)
    pred_cascade = (1 - gate_weight) * pred_base + gate_weight * pred_tabfm
    print(f"[submit] Создано предсказание baseline")
    max_allowed_boost = 150000
    pred = np.minimum(pred_cascade, pred_base + max_allowed_boost)
    pred = np.clip(pred, clip[0], clip[1])
    print(f"[submit] Создано предсказание blend")
    path = io.write_submission(test[D["id_col"]], pred, SUBS / "cascade_v4.csv")
    np.save(OOF / "final_v4_oof.npy", pred)
    print(f"[submit] -> {path} | Бленд готов")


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
    """Champion block + TabFM + XGBoost (Triple Blend)."""
    train, y, w, feats, cats = _load_arm_d()
    fold = validation.load_folds(OOF / "folds.json")
    BLEND_A = 0.6
    BLEND_XGB = 0.2
    BLEND_TABFM = 0.2

    res = base.run_oot(_make_champion(train, cats), train[feats], y, w, fold,
                       clip=(y.min(), y.max()))

    np.save(OOF / "final_v4_oof.npy", res["oof"])
    base.log_result("arena_cascade_v4", res, n_feats=len(feats))
    _report("champion block", res["oof"], y, w, fold)

    arm_path = OOF / "labelshift2_oof.npy"
    tabfm_path = OOF / "tabfm_oof.npy"

    if arm_path.exists() and tabfm_path.exists():
        oof_champion = res["oof"]
        oof_xgb = np.load(arm_path)
        oof_tabfm = np.load(tabfm_path)

        bl = (BLEND_A * oof_champion +
              BLEND_XGB * oof_xgb +
              BLEND_TABFM * oof_tabfm)

        _report(f"TRIPLE BLEND (c={BLEND_A}, x={BLEND_XGB}, t={BLEND_TABFM})",
                bl, y, w, fold)
