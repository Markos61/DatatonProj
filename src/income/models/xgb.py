"""xgb.py — XGBoost-CUDA arm (track A), IncomeModel-compatible.

Third algorithm family for the blend (level-wise hist trees, different split
finding and regularisation from both LightGBM and CatBoost). Runs on GPU out of
the box (device="cuda"), native categorical support, L1 objective.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_XGB = dict(
    n_estimators=2000, learning_rate=0.03, max_depth=0, max_leaves=127,
    grow_policy="lossguide", min_child_weight=60, subsample=0.8,
    colsample_bytree=0.7, objective="reg:absoluteerror",
    tree_method="hist", device="cuda", enable_categorical=True,
    random_state=42, verbosity=0,
)


def pin_categories(X: pd.DataFrame, cat: list[str],
                   levels: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Cast ``cat`` columns to 'category'. With ``levels=None`` the levels are
    learned and returned; otherwise columns are pinned to the given (train)
    levels so unseen values become NaN — else xgboost raises
    "category not in the training set" at predict time."""
    X = X.copy()
    fit = levels is None
    levels = {} if fit else levels
    for c in cat:
        if fit:
            X[c] = X[c].astype("category")
            levels[c] = X[c].cat.categories
        else:
            X[c] = pd.Categorical(X[c], categories=levels[c])
    return X, levels


class XGBModel:
    """XGBoost regressor with log-target and native categoricals (GPU)."""

    def __init__(self, cat: list[str] | None = None, log_target: bool = True,
                 params: dict | None = None):
        self.cat = list(cat or [])
        self.log_target = log_target
        self.params = {**DEFAULT_XGB, **(params or {})}

    def _prep(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X, levels = pin_categories(X, self._cat, None if fit else self._cat_levels)
        if fit:
            self._cat_levels = levels
        return X

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "XGBModel":
        import xgboost as xgb

        self._cat = [c for c in self.cat if c in X.columns]
        self._cat_levels: dict = {}
        self._feats = list(X.columns)
        yt = np.log1p(np.asarray(y, float)) if self.log_target else np.asarray(y, float)
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(self._prep(X, fit=True), yt, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = self.model.predict(self._prep(X[self._feats]))
        return np.expm1(p) if self.log_target else p


def make_xgb(**kwargs):
    """Factory returning a zero-arg constructor for the OOT harness."""
    return lambda: XGBModel(**kwargs)
