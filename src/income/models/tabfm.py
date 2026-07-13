import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from tabpfn import TabPFNRegressor
import gc
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


def make_tabfm(cat_cols: list[str]):
    """Возвращает функцию-фабрику TABFM"""

    def _factory():
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])

        num_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', cat_transformer, cat_cols)
            ],
            remainder=num_transformer
        )

        base_pipe = Pipeline([
            ('prep', preprocessor),
            ('model', TabPFNRegressor(device='cuda', random_state=42))
        ])

        return TransformedTargetRegressor(
            regressor=base_pipe,
            func=np.log1p,
            inverse_func=np.expm1
        )

    return _factory


def clear_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def learning_tabfm(train, y, w, feats, cats, test):
    """Функция обучения TABFM"""

    high_income_idx = np.where(y > 200_000)[0]
    total_rich_available = len(high_income_idx)
    print(f"[tabfm_test] Всего доступно уникальных строк с доходом >200k: {total_rich_available}")

    sample_size = max(8000, total_rich_available)
    print(f"[tabfm_test] Размер подвыборки для каждого сида: {sample_size}")

    seeds = [42, 100, 2026]
    test_preds_accum = np.zeros(len(test))
    batch_size = 7000
    print(f"[tabfm_test] Запуск обучения ансамбля из {len(seeds)} моделей TabFM...", flush=True)

    for fold_idx, seed in enumerate(seeds):
        print(f" -> Обучение модели {fold_idx + 1}/{len(seeds)} (Seed: {seed})...", flush=True)
        rng = np.random.default_rng(seed)

        idx = rng.choice(high_income_idx, size=sample_size, replace=True)
        X_sample = train[feats].iloc[idx]
        y_sample = y[idx]

        clear_cuda_memory()
        model = make_tabfm(cat_cols=cats)()

        model.fit(X_sample, y_sample)

        preds = []
        for i in range(0, len(test), batch_size):
            batch = test[feats].iloc[i: i + batch_size]
            batch_pred = model.predict(batch)
            preds.append(batch_pred)

        current_pred = np.concatenate(preds)
        test_preds_accum += current_pred / len(seeds)

    final_pred = np.clip(test_preds_accum, y.min(), y.max())
    return final_pred


def learning_classifier(train, y, w, feats, cats, test):
    """Функция для обучения бинарного классификатора по доходу"""
    threshold = 200_000
    y_bin = (y > threshold).astype(int)

    X = train[feats].copy()
    X_test = test[feats].copy()

    for c in cats:
        if c in X.columns and c in X_test.columns:
            s_train = X[c].astype(object).fillna("<MISSING>").astype(str)
            s_test = X_test[c].astype(object).fillna("<MISSING>").astype(str)
            all_categories = pd.concat([s_train, s_test]).unique()
            cat_type = pd.CategoricalDtype(categories=all_categories, ordered=False)
            X[c] = s_train.astype(cat_type)
            X_test[c] = s_test.astype(cat_type)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))

    print(f"[rich_clf] Запуск 5-Fold Stratified CV...", flush=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_bin)):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y_bin[train_idx], y_bin[val_idx]
        w_tr = w[train_idx]

        clf = XGBClassifier(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=6,
            max_leaves=63,
            grow_policy="lossguide",
            scale_pos_weight=2,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=50,
            device="cpu",
            n_jobs=-1,
            random_state=42 + fold,
            eval_metric="logloss"
        )

        clf.fit(
            X_tr, y_tr, sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )

        oof_preds[val_idx] = clf.predict_proba(X_va)[:, 1]
        test_preds += clf.predict_proba(X_test)[:, 1] / skf.n_splits

        fold_auc = roc_auc_score(y_va, oof_preds[val_idx])
        print(f" -> Fold {fold} AUC: {fold_auc:.4f}", flush=True)

    print(f"[rich_clf] Полный OOF AUC: {roc_auc_score(y_bin, oof_preds):.4f}", flush=True)
    return clf, test_preds, oof_preds
