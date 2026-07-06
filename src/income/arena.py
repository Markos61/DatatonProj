"""arena.py — the data-level arena: channel experts + confidence-scheduled fusion.

The user's design (2026-07-06): blends at the DATA level, not the model level.
The 255 columns are not one flat table — they are a union of independent
EVIDENCE CHANNELS about income, with block missingness (co-missingness
clustering: crisp column blocks; only 37 of 128 coverage patterns occur, and
the pattern alone separates income: 1.6%..12.3% rate of >=300k clients).

Arena = a pool of per-channel views that each produce an income estimate from
their own evidence, plus the DSpark scheduler analogue on top:

  * channel expert k — XGB fit on [shared core + channel-k columns] only:
    the income estimate given ONE kind of evidence (official records, credit
    bureau, money flow, spending, digital behaviour, everything-union);
  * confidence — per-row channel coverage (how visible the client is to that
    channel) + cross-channel disagreement stats: the analogue of DSpark's
    per-position survival estimates;
  * gate (scheduler) — a small XGB trained on leak-free inner-OOT out-of-fold
    channel predictions; it routes trust across channels PER CLIENT (naive
    global rules provably fail: "declared<100k & bki_limit>1M" is more common
    among the poor than the rich, so the binding must be learned).

IncomeModel-compatible (fit/predict) — plugs into run_oot / fastlab unchanged.
The pool is deliberately easy to extend: add a prefix list to CHANNELS and the
view enters the arena on the next fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import label_shift, validation
from .models.xgb import XGBModel

# shared context every view gets: who/where the client is + what they declared
CORE_PREFIXES = (
    "gender", "age", "adminarea", "city_smart_name", "addrref", "per_capita",
    "salary_median_in_gex", "label_", "incomeValue", "uniV5", "loan_cur_amt",
)

# evidence channels (from co-missingness clustering + prefix semantics)
CHANNELS = {
    "official": ("dp_ils_", "dp_payout", "salary_6to12m", "dp_ewb", "pos_"),
    "bki": ("hdb_", "bki_"),
    "flow": ("turn_", "avg_balance", "min_balance", "curr_rur", "total_rur",
             "dda_rur", "loanacc_rur", "avg_cur_", "avg_fdep", "avg_credit_turn",
             "curbal", "profit_income"),
    "tx": ("by_category__", "avg_by_category__", "avg_3m_", "avg_6m_",
           "summarur", "avg_amount_daily"),
    "behav": ("vert_", "sms", "cntVoice", "cntRegionTrips", "mob_", "device_"),
}

DEFAULT_GATE = dict(
    n_estimators=600, learning_rate=0.05, max_depth=0, max_leaves=31,
    grow_policy="lossguide", min_child_weight=200, subsample=0.9,
    colsample_bytree=0.9, objective="reg:absoluteerror", tree_method="hist",
    device="cuda", random_state=42, verbosity=0,
)


class Arena:
    """Pool of channel views fused by a learned per-client scheduler."""

    def __init__(self, cat: list[str] | None = None, dt: pd.Series | None = None,
                 inner_folds: int = 2, expert_params: dict | None = None,
                 gate_params: dict | None = None, shift_weights: bool = False,
                 include_union: bool = True, parallel: bool = False):
        self.cat = list(cat or [])
        self.dt = dt
        self.inner_folds = inner_folds
        self.expert_params = expert_params or {}
        self.gate_params = {**DEFAULT_GATE, **(gate_params or {})}
        self.shift_weights = shift_weights
        self.include_union = include_union
        self.parallel = parallel             # fit channel experts concurrently

    # --- pool construction -------------------------------------------------- #
    def _views(self, X: pd.DataFrame) -> dict[str, dict]:
        cols = list(X.columns)
        core = [c for c in cols if c.startswith(CORE_PREFIXES)]
        views, used = {}, set(core)
        for name, prefs in CHANNELS.items():
            ch = [c for c in cols if c.startswith(prefs) and c not in used]
            used |= set(ch)
            views[name] = {"cols": core + ch, "own": ch}
        if self.include_union:
            views["union"] = {"cols": cols, "own": [c for c in cols if c not in used]}
        return views

    def _coverage(self, X: pd.DataFrame) -> np.ndarray:
        """(n, K) fraction of each view's OWN columns that are non-null."""
        out = []
        for v in self.views.values():
            own = v["own"] or v["cols"]
            out.append(X[own].notna().mean(axis=1).to_numpy())
        return np.column_stack(out)

    def _gate_features(self, preds: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Scheduler inputs: estimates, confidences, disagreement."""
        L = np.log1p(np.clip(preds, 0, None))
        mean = L.mean(axis=1, keepdims=True)
        return np.column_stack([
            L, cov, (cov > 0).astype(float),          # estimates + confidences
            L - mean,                                 # per-channel deviation
            L.std(axis=1), L.max(axis=1) - L.min(axis=1),
        ])

    def _fit_experts(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> dict:
        def fit_one(name: str, v: dict):
            cat = [c for c in self.cat if c in v["cols"]]
            m = XGBModel(cat=cat, log_target=True, params=self.expert_params)
            m.fit(X[v["cols"]], y, sample_weight=w)
            return name, m

        if self.parallel:
            # independent boosters, GIL released while training (bit-identical)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=3) as ex:
                futs = [ex.submit(fit_one, n, v) for n, v in self.views.items()]
                return dict(f.result() for f in futs)
        return dict(fit_one(n, v) for n, v in self.views.items())

    def _predict_experts(self, experts: dict, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([experts[n].predict(X[v["cols"]])
                                for n, v in self.views.items()])

    def _inner_folds(self, X: pd.DataFrame):
        folds = []
        if self.dt is not None:
            folds = validation.make_oot_folds(self.dt.loc[X.index],
                                              n_folds=self.inner_folds)
        if not folds:
            chunks = np.array_split(np.arange(len(X)), self.inner_folds + 1)
            folds = [(np.concatenate(chunks[:i]), chunks[i])
                     for i in range(1, self.inner_folds + 1)]
        return folds

    # --- IncomeModel protocol ----------------------------------------------- #
    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "Arena":
        import xgboost as xgb

        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        if self.shift_weights:
            w = label_shift.training_weights(y, w)
        self.views = self._views(X)

        # leak-free scheduler training set from inner-OOT out-of-fold estimates
        F, t, wt = [], [], []
        for tr, va in self._inner_folds(X):
            ex = self._fit_experts(X.iloc[tr], y[tr], w[tr])
            preds = self._predict_experts(ex, X.iloc[va])
            F.append(self._gate_features(preds, self._coverage(X.iloc[va])))
            t.append(np.log1p(y[va])); wt.append(w[va])
        self.gate = xgb.XGBRegressor(**self.gate_params)
        self.gate.fit(np.vstack(F), np.concatenate(t),
                      sample_weight=np.concatenate(wt))

        self.experts = self._fit_experts(X, y, w)
        return self

    def predict_components(self, X: pd.DataFrame):
        """(coverage (n,K), per-view estimates (n,K)) — pool diagnostics."""
        return self._coverage(X), self._predict_experts(self.experts, X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cov, preds = self.predict_components(X)
        return np.expm1(self.gate.predict(self._gate_features(preds, cov)))


class ArenaFeatures(Arena):
    """Channel views as FEATURES the main model moves along (bout #1 verdict:
    the flat gate loses to the cascade overall but wins the >=300k segment by
    ~3.3k — so the pool's information goes INTO the cascade instead of
    replacing it). fit_transform returns leak-free features for the training
    rows (inner-OOT out-of-fold view estimates); transform serves new rows
    from experts refit on all data. Rows outside the inner validation months
    keep NaN — native GBDT missing handling."""

    def __init__(self, cat=None, dt=None, inner_folds: int = 2,
                 expert_params=None, shift_weights: bool = False,
                 include_union: bool = False,     # main model already sees raw cols
                 parallel: bool = False):
        super().__init__(cat=cat, dt=dt, inner_folds=inner_folds,
                         expert_params=expert_params, shift_weights=shift_weights,
                         include_union=include_union, parallel=parallel)

    def _frame(self, preds: np.ndarray, cov: np.ndarray, index) -> pd.DataFrame:
        names = list(self.views)
        cols = ([f"v_{n}" for n in names] + [f"cov_{n}" for n in names]
                + [f"has_{n}" for n in names] + [f"dev_{n}" for n in names]
                + ["view_std", "view_range"])
        return pd.DataFrame(self._gate_features(preds, cov),
                            index=index, columns=cols).astype("float32")

    def fit_transform(self, X: pd.DataFrame, y, sample_weight=None) -> pd.DataFrame:
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        if self.shift_weights:
            w = label_shift.training_weights(y, w)
        self.views = self._views(X)
        F = None
        for tr, va in self._inner_folds(X):
            ex = self._fit_experts(X.iloc[tr], y[tr], w[tr])
            f_va = self._frame(self._predict_experts(ex, X.iloc[va]),
                               self._coverage(X.iloc[va]), X.index[va])
            if F is None:
                F = pd.DataFrame(np.nan, index=X.index, columns=f_va.columns,
                                 dtype="float32")
            F.loc[f_va.index] = f_va
        self.experts = self._fit_experts(X, y, w)
        return F

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._frame(self._predict_experts(self.experts, X),
                           self._coverage(X), X.index)


class ArenaCascade:
    """THE synthesis: cascade moving along arena view features (data-level)."""

    def __init__(self, cat=None, dt=None, arena_kwargs: dict | None = None,
                 cascade_kwargs: dict | None = None):
        from .models.cascade import CascadeModel
        self.af = ArenaFeatures(cat=cat, dt=dt, **(arena_kwargs or {}))
        self.cascade = CascadeModel(cat=cat, dt=dt, **(cascade_kwargs or {}))

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "ArenaCascade":
        F = self.af.fit_transform(X, y, sample_weight)
        self.cascade.fit(pd.concat([X, F], axis=1), y, sample_weight)
        return self

    def _augment(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([X, self.af.transform(X)], axis=1)

    def predict_components(self, X: pd.DataFrame):
        return self.cascade.predict_components(self._augment(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.cascade.predict(self._augment(X))


def make_arena(**kwargs):
    """Factory returning a zero-arg constructor for the OOT harness."""
    return lambda: Arena(**kwargs)


def make_arena_cascade(**kwargs):
    """Factory returning a zero-arg constructor for the OOT harness."""
    return lambda: ArenaCascade(**kwargs)
