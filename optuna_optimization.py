##
import optuna
import optuna.visualization as vis
from sklearn.model_selection import train_test_split
from catboost import Pool
from train_functions import *


# Загрузка и базовая предобработка
df = pd.read_csv('train.csv', sep=';')
df = clean_data(df)

df = create_new_features(df)

if "id" in df.columns:
    df = df.drop(columns=["id"])

X = df.drop("target", axis=1)
y = df["target"]

X = X.drop("w", axis=1)
weights = df["w"]

X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
    X,
    y,
    weights,
    test_size=0.2,
    random_state=42
)

categorical_features = X_train.select_dtypes(include=["object", 'string']).columns.tolist()

# Target Encoding
for cat_feature in categorical_features:
    X_train, X_test = mean_target_encoding(X_train, X_test, cat_feature, y_train)

model_type = "CatBoost"
name = "1"

# X_train_final = X_train[selected_features]
# X_test_final = X_test[selected_features]

X_train_final = X_train.copy()
X_test_final = X_test.copy()


def objective(trial):
    try:
        current_categorical_features = [f for f in categorical_features if f in X_train_final]
        params = get_catboost_regression_params(trial)

        train_pool = Pool(X_train_final, y_train, weight=w_train, cat_features=current_categorical_features)
        test_pool = Pool(X_test_final, y_test, weight=w_test, cat_features=current_categorical_features)

        model = CatBoostRegressor(**params, cat_features=categorical_features)
        model.fit(train_pool, eval_set=test_pool, early_stopping_rounds=150, verbose=False)

        preds = model.predict(X_test_final)

        mae = weighted_mean_absolute_error(y_test, preds, w_test)

        return mae

    except Exception as e:
        print(f"Попытка {trial.number} упала из-за ошибки: {e}")
        raise optuna.TrialPruned()


# ЗАПУСК ПОИСКА ПОД РЕГРЕССИЮ ----------------------------------------------------

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50)

print("--- ПОИСК ЗАВЕРШЕН ---")
print("Лучшие параметры:", study.best_params)
print("Лучший MAE:", study.best_value)
##
# 1. График важности гиперпараметров
fig_importances = vis.plot_param_importances(study)
fig_importances.show()

# 2. История оптимизации (график падения ошибки)
fig_history = vis.plot_optimization_history(study)
fig_history.write_image(f"hyperparameters_analysis/mae_history_{model_type}_{name}.png")
fig_history.show()

# 3. Графики зависимости параметров (Parallel Coordinate Plot)
# Изменил имена параметров на регрессионные (убрали scale_pos_weight, добавили l2_leaf_reg)
fig_parallel = vis.plot_parallel_coordinate(
    study,
    params=["learning_rate", "depth", "subsample", "l2_leaf_reg"]
)
fig_parallel.write_image(f"hyperparameters_analysis/params_combinations_{model_type}_{name}.png")
fig_parallel.show()

# 4. Сохранение всей истории в таблицу
df_results = study.trials_dataframe()
df_results = df_results.sort_values(by='value', ascending=True)  # Для регрессии сортируем от МЕНЬШЕГО к большему
df_results.to_csv(f"hyperparameters_analysis/optuna_trials_history_{model_type}_{name}.csv", index=False)
print("История всех 50 попыток сохранена!")
