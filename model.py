##
import joblib
from sklearn.model_selection import KFold
from train_functions import *
import warnings

warnings.filterwarnings('ignore')

iteration = '1'
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ ---------------------------------------
df = pd.read_csv('train.csv', sep=';')
df = clean_data(df)

df = create_new_features(df)

if "id" in df.columns:
    df = df.drop(columns=["id"])

X = df.drop("target", axis=1)
y = df["target"]

X = X.drop("w", axis=1)
weights = df["w"]

# 1.1 ЗАГРУЗКА ТЕСТОВЫХ ДАННЫХ ----------------------------------

test_orig = pd.read_csv("test.csv", sep=';')
test_orig = clean_data(test_orig)
test_orig = create_new_features(test_orig)
test_id = test_orig['id']

if "id" in test_orig.columns:
    test_orig = test_orig.drop(columns=["id"])

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

# ЗАГРУЗКА ЗНАЧИМЫХ ПРИЗНАКОВ ---------------------------------------------------
# selected_features = get_selected_features()

# 2. НАСТРОЙКИ КРОСС-ВАЛИДАЦИИ И ПАРАМЕТРЫ ------------------------------
n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# params, model_type = get_best_params(categorical_features, "CatBoost")

models = []
oof_preds = np.zeros(len(X))  # Массив для Out-of-Fold предсказаний
all_preds = []  # Для предсказаний на тестовой выборке

model_types = ["CatBoost"]
oof_dict = {model: np.zeros(len(X)) for model in model_types}
test_preds_dict = {model: np.zeros(len(test_orig)) for model in model_types}

print(f"Обучение ансамбля на {n_splits}-fold кросс-валидации...\n")


# 3. ЦИКЛ ОБУЧЕНИЯ ПО ФОЛДАМ --------------------------------------------
for model_type in model_types:
    print(f"Обучение модели {model_type}...")
    model_test_preds = np.zeros(len(test_orig))
    fold_wmaes = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):

        params, model_type = get_best_params(categorical_features, model_type)

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        w_train, w_val = weights.iloc[train_idx], weights.iloc[val_idx]
        X_test = test_orig.copy()

        categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

        # mean TE (Target Encoding)
        for cat_feature in categorical_features:
            X_train, X_val, X_test = mean_target_encoding(X_train, X_val, cat_feature, y_train, X_test)

        # X_train, X_val = X_train[selected_features], X_val[selected_features]
        # X_test = X_test[selected_features]

        categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

        if model_type == 'CatBoost':
            params['cat_features'] = categorical_features
            # params['loss_function'] = 'MAE'
            # params['eval_metric'] = 'MAE'

        model, fold_pred, test_predict = fit_model(
            model_type, params, X_train, y_train, X_val, y_val, X_test, w_train=w_train
        )

        all_preds.append(test_predict)

        oof_preds[val_idx] = fold_pred

        oof_dict[model_type][val_idx] = fold_pred

        model_test_preds += test_predict / n_splits

        models.append(model)

        current_wmae = weighted_mean_absolute_error(y_val.values, fold_pred, w_val.values)
        fold_wmaes.append(current_wmae)

        print(f"Fold {fold + 1} завершен. Weighted MAE: {current_wmae:.5f}")
        joblib.dump(model, fr"models/{model_type}_{iteration}_fold_{fold + 1}.pkl")

    test_preds_dict[model_type] = model_test_preds

    total_model_wmae = weighted_mean_absolute_error(y.values, oof_dict[model_type], weights.values)
    print(f"[{model_type}] СРЕДНИЙ OOF Weighted MAE: {total_model_wmae:.5f}")

create_submission_file(all_preds, test_id, iteration, 'CatBoost')

# 4. ИТОГОВЫЕ МЕТРИКИ (OOF) --------------------------------------------
mean_wmae = np.mean(fold_wmaes)
std_wmae = np.std(fold_wmaes)
total_oof_wmae = weighted_mean_absolute_error(y.values, oof_preds, weights.values)

print("\n" + "=" * 30)
print(f"СРЕДНИЙ Weighted MAE ПО ФОЛДАМ: {mean_wmae:.5f} (+/- {std_wmae:.5f})")
print(f"ОБЩИЙ OOF Weighted MAE: {total_oof_wmae:.5f}")
print("=" * 30 + "\n")
