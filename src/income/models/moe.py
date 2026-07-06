"""moe.py — segment mixture-of-experts + correction head (DSpark -> tabular).

Mechanisms transferred from the DSpark paper and their exact counterparts here:

  * K-way routing (the paper's core: route capacity where the expected return
    is). ``SegmentMoE`` generalizes models.cascade from K=2 to K income
    segments — by default the BBSE bins of income.label_shift, so the segments
    the gate classifies are the same segments whose priors we know shift
    between train and test. Prediction is the exact mixture decomposition

        E[y|x] = Σ_k P(seg_k|x) · E[y|x, seg_k],

    with a multi:softprob XGB gate and one XGB expert per segment.
  * Calibrated absolute confidence (§3.2.1): the mixture consumes absolute
    probabilities, so the gate can be temperature-scaled on an inner OOT
    holdout and prior-corrected (Saerens) by pi_test/pi_train — label shift
    acts inside the architecture (see models.calibration).
  * Thin-expert stabilisation: extreme segments hold few rows (>=300k is ~3.7%
    of train), so ``halo`` lets each expert also see its neighbour segments'
    rows at a reduced weight — local experts with overlapping receptive
    fields, the tabular analogue of the drafter peeking at nearby context.
  * Semi-autoregressive correction head (§3.1): the gate and the experts are
    fit independently ("in parallel"), so the mixture can land BETWEEN
    conditional modes — the paper's multi-modal collision, in rubles: at
    p≈0.5 the blend matches neither the rich nor the poor mode.
    ``CorrectedCascade`` adds the paper's remedy — a LIGHTWEIGHT sequential
    stage on top of the heavy parallel block: a small XGB is trained on
    inner-OOT out-of-fold block outputs (gate probabilities, per-arm
    predictions, mixture, gate entropy) to predict a residual on top of
    log1p(mix). Final logits = parallel logits + cheap dependency-aware bias,
    exactly U_k + B_k(prefix) in spirit.

Both classes are IncomeModel-compatible (fit/predict) for models.base.run_oot;
``predict_components`` exposes the block outputs for diagnostics and stacking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import label_shift, validation
from .calibration import apply_temperature_mc, fit_temperature_mc, prior_correct
from .cascade import DEFAULT_GATE
from .xgb import XGBModel, pin_categories

# lightweight by design (the paper's T_sequential << T_parallel): the corrector
# sees ~10 block-output columns, not the 246 raw features.
DEFAULT_CORR = dict(
    n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=100,
    subsample=0.9, colsample_bytree=0.9, objective="reg:absoluteerror",
    tree_method="hist", device="cuda", random_state=42, verbosity=0,
)


class SegmentMoE:
    """Multi-class gate over income segments + one expert per segment."""

    def __init__(self, cat: list[str] | None = None, edges: list | None = None,
                 log_target: bool = True, gate_params: dict | None = None,
                 reg_params: dict | None = None, halo: float = 0.0,
                 shift_weights: bool = False, calibrate: bool = False,
                 prior_shift: bool = False, dt: pd.Series | None = None,
                 parallel: bool = False):
        self.cat = list(cat or [])
        self.edges = list(label_shift.EDGES if edges is None else edges)
        self.log_target = log_target
        self.gate_params = {**DEFAULT_GATE, "objective": "multi:softprob",
                            **(gate_params or {})}
        self.reg_params = reg_params or {}
        self.halo = halo                     # neighbour-segment rows at halo*w
        self.shift_weights = shift_weights
        self.calibrate = calibrate
        self.prior_shift = prior_shift
        self.dt = dt
        self.parallel = parallel             # fit gate + experts concurrently

    def _fit_gate(self, Xp: pd.DataFrame, bins: np.ndarray, w: np.ndarray):
        import xgboost as xgb

        g = xgb.XGBClassifier(**self.gate_params)
        g.fit(Xp, bins, sample_weight=w)
        return g

    def _calib_holdout(self, X: pd.DataFrame) -> np.ndarray:
        # same single-month guard as CascadeModel._calib_holdout: an all-True
        # month-holdout means an empty prefit (xgboost accepts it silently)
        if self.dt is not None:
            m = self.dt.loc[X.index].dt.to_period("M")
            hold = (m == m.max()).to_numpy()
            if 0.0 < hold.mean() < 1.0:
                return hold
        return np.random.default_rng(42).random(len(X)) < 0.15

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "SegmentMoE":
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        if self.shift_weights:
            w = label_shift.training_weights(y, w)
        self._cat = [c for c in self.cat if c in X.columns]
        self._feats = list(X.columns)

        bins = np.asarray(pd.cut(y, self.edges, labels=False), int)
        K = len(self.edges) - 1
        counts = np.bincount(bins, minlength=K)
        if (counts < 50).any():
            raise ValueError(f"segment too thin for an expert: {counts.tolist()}")

        Xp, self._levels = pin_categories(X, self._cat)

        def gate_branch():
            self.gate_T = None
            if self.calibrate:
                hold = self._calib_holdout(X)
                g0 = self._fit_gate(Xp[~hold], bins[~hold], w[~hold])
                self.gate_T = fit_temperature_mc(g0.predict_proba(Xp[hold]), bins[hold])
            self.gate = self._fit_gate(Xp, bins, w)

        def expert_branch(k: int):
            own = bins == k
            if self.halo > 0:
                take = own | (np.abs(bins - k) == 1)
                wk = np.where(own, w, self.halo * w)[take]
            else:
                take, wk = own, w[own]
            m = XGBModel(cat=self._cat, log_target=self.log_target,
                         params=self.reg_params)
            m.fit(X[take], y[take], sample_weight=wk)
            self.experts[k] = m

        self.experts: list = [None] * K
        jobs = [gate_branch] + [lambda k=k: expert_branch(k) for k in range(K)]
        if self.parallel:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=3) as ex:
                for f in [ex.submit(j) for j in jobs]:
                    f.result()
        else:
            for j in jobs:
                j()
        return self

    def predict_components(self, X: pd.DataFrame):
        """(P (n,K) gate posteriors, E (n,K) expert predictions)."""
        Xp, _ = pin_categories(X[self._feats], self._cat, self._levels)
        P = self.gate.predict_proba(Xp)
        if self.gate_T is not None:
            P = apply_temperature_mc(P, self.gate_T)
        if self.prior_shift:
            P = prior_correct(P, label_shift.segment_ratios(self.edges))
        E = np.column_stack([m.predict(X) for m in self.experts])
        return P, E

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        P, E = self.predict_components(X)
        return (P * E).sum(axis=1)


def _block_outputs(block, X: pd.DataFrame):
    """Normalize any block's components to (P (n,K), E (n,K), mix)."""
    comps = block.predict_components(X)
    if len(comps) == 3:                       # CascadeModel: (p, expert, base)
        p, pe, pb = comps
        P = np.column_stack([1 - p, p])
        E = np.column_stack([pb, pe])
    else:                                     # SegmentMoE: (P, E)
        P, E = comps
    return P, E, (P * E).sum(axis=1)


def _stage1_features(P: np.ndarray, E: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Corrector inputs: the block's own outputs, nothing else (lightweight)."""
    entropy = -(P * np.log(P + 1e-12)).sum(axis=1)
    return np.column_stack([P, np.log1p(E), np.log1p(mix), entropy])


class CorrectedCascade:
    """A block (cascade / MoE) + a small residual head fit on inner-OOT OOF.

    fit: forward-chaining inner folds (by ``dt`` months when given, contiguous
    row blocks otherwise) produce leak-free out-of-fold block outputs; the
    corrector learns t = log1p(y) - log1p(mix) from them; the block itself is
    then refit on all rows. predict: expm1(log1p(mix) + t̂).
    """

    def __init__(self, base_factory, dt: pd.Series | None = None,
                 inner_folds: int = 3, corr_params: dict | None = None):
        self.base_factory = base_factory     # zero-arg ctor of the block
        self.dt = dt
        self.inner_folds = inner_folds
        self.corr_params = {**DEFAULT_CORR, **(corr_params or {})}

    def _inner_folds(self, X: pd.DataFrame):
        folds = []
        if self.dt is not None:
            folds = validation.make_oot_folds(self.dt.loc[X.index],
                                              n_folds=self.inner_folds)
        if not folds:   # no dt, or the fit data spans a single month
            chunks = np.array_split(np.arange(len(X)), self.inner_folds + 1)
            folds = [(np.concatenate(chunks[:i]), chunks[i])
                     for i in range(1, self.inner_folds + 1)]
        return folds

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "CorrectedCascade":
        import xgboost as xgb

        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)

        F, t, wt = [], [], []
        for tr, va in self._inner_folds(X):
            blk = self.base_factory()
            blk.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
            P, E, mix = _block_outputs(blk, X.iloc[va])
            F.append(_stage1_features(P, E, mix))
            t.append(np.log1p(y[va]) - np.log1p(np.clip(mix, 0, None)))
            wt.append(w[va])
        self.corr = xgb.XGBRegressor(**self.corr_params)
        self.corr.fit(np.vstack(F), np.concatenate(t),
                      sample_weight=np.concatenate(wt))

        self.block = self.base_factory()
        self.block.fit(X, y, sample_weight=w)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        P, E, mix = _block_outputs(self.block, X)
        t_hat = self.corr.predict(_stage1_features(P, E, mix))
        return np.expm1(np.log1p(np.clip(mix, 0, None)) + t_hat)


def make_segment_moe(**kwargs):
    """Factory returning a zero-arg constructor for the OOT harness."""
    return lambda: SegmentMoE(**kwargs)


def make_corrected(base_factory, **kwargs):
    """Factory: ``make_corrected(make_cascade(cat=cats), dt=train['dt'])``."""
    return lambda: CorrectedCascade(base_factory, **kwargs)
