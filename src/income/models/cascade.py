"""cascade.py — THE architecture (LB 76,106 vs 78,874 flat anchor, 2026-07-05).

DSpark-inspired routing (route capacity where the expected metric return is):
~4% of clients (>=300k) carry >50% of WMAE, so a gate classifier routes between
two specialists, mixed softly by the mixture decomposition

    E[y|x] = P(rich|x) * E[y|x, rich] + (1 - P(rich|x)) * E[y|x, poor]

  * gate   — XGB classifier P(y >= thr | x), thr=150k (77% of metric above it)
  * expert — XGB regressor fit only on rich rows (conditional tail distribution)
  * base   — XGB regressor fit only on the rest

All three run on GPU. Soft mixing beat hard routing (64,020 vs 65,580 CV) and
cut the tail segments by ~4.5k each vs a single model.

DSpark mechanisms (paper, 2026), all OFF by default — defaults reproduce the
LB champion exactly:
  * ``gate_soft_tau`` — soft gate labels sigmoid((y-thr)/(tau*thr)) instead of
    a brittle 0/1 near the boundary (paper Eq. 8: supervise confidence with a
    soft signal). Income y is itself a noisy regulatory estimate, so a client
    at 149k vs 151k is not two different classes.
  * ``calibrate`` — temperature scaling of the gate on an inner OOT holdout
    (last month of the fit data when ``dt`` is given): the soft mixture
    consumes ABSOLUTE probabilities, so magnitudes matter, not just ranking.
  * ``prior_shift`` — Saerens prior correction of the gate posterior by the
    BBSE ratios (income.label_shift): the test set is richer than train, so
    P_test(rich|x) > P_train(rich|x) pointwise. Label shift enters the
    architecture instead of only the validation metric.
  * ``shift_weights`` — label-shift corrected TRAINING weights (all three
    submodels see the test mixture during fit).

IncomeModel-compatible: fit(X, y, sample_weight) / predict(X) plug into
models.base.run_oot unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import label_shift
from .calibration import apply_temperature, fit_temperature, prior_correct
from .xgb import XGBModel, pin_categories

DEFAULT_GATE = dict(
    n_estimators=800, learning_rate=0.05, max_depth=0, max_leaves=63,
    grow_policy="lossguide", min_child_weight=60, subsample=0.8,
    colsample_bytree=0.7, objective="binary:logistic",
    tree_method="hist", device="cuda", enable_categorical=True,
    random_state=42, verbosity=0,
)


class CascadeModel:
    """Gate + tail-expert + base, softly mixed by gate probability."""

    def __init__(self, cat: list[str] | None = None, thr: float = 150000.0,
                 log_target: bool = True, gate_params: dict | None = None,
                 reg_params: dict | None = None, shift_weights: bool = False,
                 gate_soft_tau: float | None = None, calibrate: bool = False,
                 prior_shift: bool = False, dt: pd.Series | None = None,
                 parallel: bool = False,
                 expert_ctx: tuple[float, float] | None = None):
        self.cat = list(cat or [])
        self.thr = thr
        self.log_target = log_target
        self.gate_params = {**DEFAULT_GATE, **(gate_params or {})}
        self.reg_params = reg_params or {}
        self.shift_weights = shift_weights   # label-shift corrected training
        self.gate_soft_tau = gate_soft_tau   # soft gate labels (paper Eq. 8)
        self.calibrate = calibrate           # temperature on inner OOT holdout
        self.prior_shift = prior_shift       # Saerens P_train->P_test posterior
        self.dt = dt                         # full-train dates (for the holdout)
        self.parallel = parallel             # fit gate/expert/base concurrently
        # (lo_thr, frac): the expert ALSO sees rows with lo_thr <= y < thr at
        # frac*w — context against median shrinkage at the 150k boundary
        # (screened 2026-07-05: -59 shifted, -168 plain vs rich-only expert)
        self.expert_ctx = expert_ctx

    # --- gate helpers ------------------------------------------------------ #
    def _fit_gate(self, Xp: pd.DataFrame, gy: np.ndarray, w: np.ndarray):
        import xgboost as xgb

        # soft labels need the regression API (XGBClassifier validates classes);
        # binary:logistic with y in [0,1] is the same loss either way.
        cls = xgb.XGBClassifier if self.gate_soft_tau is None else xgb.XGBRegressor
        g = cls(**self.gate_params)
        g.fit(Xp, gy, sample_weight=w)
        return g

    @staticmethod
    def _proba(g, Xp: pd.DataFrame) -> np.ndarray:
        if hasattr(g, "predict_proba"):
            return g.predict_proba(Xp)[:, 1]
        return np.clip(np.asarray(g.predict(Xp), float), 1e-6, 1 - 1e-6)

    def _calib_holdout(self, X: pd.DataFrame) -> np.ndarray:
        """Rows for temperature fitting: the LAST month of the fit data
        (OOT-consistent, like the paper's held-out set) or a random 15%.

        Guard: when the fit data spans a single month the month-holdout is
        100% of rows — the prefit gate then trains on an EMPTY frame, which
        xgboost accepts SILENTLY and calibration turns to garbage (found the
        hard way on fold 1, +17k). Fall back to the random split there."""
        if self.dt is not None:
            m = self.dt.loc[X.index].dt.to_period("M")
            hold = (m == m.max()).to_numpy()
            if 0.0 < hold.mean() < 1.0:
                return hold
        return np.random.default_rng(42).random(len(X)) < 0.15

    # --- IncomeModel protocol ---------------------------------------------- #
    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "CascadeModel":
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        if self.shift_weights:
            w = label_shift.training_weights(y, w)
        self._cat = [c for c in self.cat if c in X.columns]
        self._feats = list(X.columns)
        rich = y >= self.thr

        if self.gate_soft_tau is None:
            gate_y = rich.astype(int)
        else:
            gate_y = 1.0 / (1.0 + np.exp(-(y - self.thr) / (self.gate_soft_tau * self.thr)))

        Xp, self._levels = pin_categories(X, self._cat)

        def gate_branch():
            self.gate_T = None
            if self.calibrate:
                hold = self._calib_holdout(X)
                g0 = self._fit_gate(Xp[~hold], gate_y[~hold], w[~hold])
                # calibrate against the HARD outcome even when training was soft
                self.gate_T = fit_temperature(self._proba(g0, Xp[hold]),
                                              rich[hold].astype(int))
            self.gate = self._fit_gate(Xp, gate_y, w)

        def expert_branch():
            self.expert = XGBModel(cat=self._cat, log_target=self.log_target,
                                   params=self.reg_params)
            if self.expert_ctx is not None:
                lo, frac = self.expert_ctx
                take = y >= lo
                wk = np.where(y[take] >= self.thr, w[take], frac * w[take])
                self.expert.fit(X[take], y[take], sample_weight=wk)
            else:
                self.expert.fit(X[rich], y[rich], sample_weight=w[rich])

        def base_branch():
            self.base = XGBModel(cat=self._cat, log_target=self.log_target,
                                 params=self.reg_params)
            self.base.fit(X[~rich], y[~rich], sample_weight=w[~rich])

        branches = (gate_branch, expert_branch, base_branch)
        if self.parallel:
            # independent boosters; xgboost releases the GIL while training,
            # so CPU-side work overlaps and the GPU stays busy
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=3) as ex:
                for f in [ex.submit(b) for b in branches]:
                    f.result()
        else:
            for b in branches:
                b()
        return self

    def predict_components(self, X: pd.DataFrame):
        """(gate_p, expert_pred, base_pred) — for diagnostics and stacking."""
        Xp, _ = pin_categories(X[self._feats], self._cat, self._levels)
        p = self._proba(self.gate, Xp)
        if self.gate_T is not None:
            p = apply_temperature(p, self.gate_T)
        if self.prior_shift:
            r = label_shift.segment_ratios([0, self.thr, np.inf])
            p = prior_correct(np.column_stack([1 - p, p]), r)[:, 1]
        return p, self.expert.predict(X), self.base.predict(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p, pe, pb = self.predict_components(X)
        return p * pe + (1 - p) * pb


def make_cascade(**kwargs):
    """Factory returning a zero-arg constructor for the OOT harness."""
    return lambda: CascadeModel(**kwargs)
