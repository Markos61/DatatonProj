import matplotlib
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from pytabkit import TabM_D_Regressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def clean_data(df, fill_nan=True):
    """
    Функция для предобработки данных:
    1. Переводит текстовые числа с запятой в float.
    2. Заполняет пропуски в категориальных признаках строкой 'Нет данных'.
    3. Заполняет пропуски в числовых 'avg' признаках медианой.
    4. Заполняет пропуски в остальных числовых признаках нулями.
    """
    df = df.copy()

    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col].str.replace(',', '.', regex=False), errors='raise')
            except (ValueError, TypeError):
                pass

        if fill_nan:
            if df[col].dtype == 'object':
                df[col] = df[col].fillna('Нет данных')

            elif pd.api.types.is_numeric_dtype(df[col]):
                if 'avg' in col.lower() or 'max' in col.lower():
                    median_val = df[col].median()
                    if pd.isna(median_val):
                        median_val = 0
                    df[col] = df[col].fillna(median_val)
                else:
                    df[col] = df[col].fillna(0)

    df['dt'] = pd.to_datetime(df['dt'])
    # df['year'] = df['dt'].dt.year
    # df['month'] = df['dt'].dt.month
    # df['day'] = df['dt'].dt.day

    # df = df.drop(columns=['dt'])

    return df


def weighted_mean_absolute_error(y_true, y_pred, weights):
    '''

    Weighted mean absolute error.

    Parameters
    ----------
    y_true: ndarray
        Ground truth
    y_pred: ndarray
        Array of predictions

    Returns
    -------
    rmsle: float
        Weighted mean absolute error

    References
    ----------
    .. [1] https://kaggle-metrics.readthedocs.io/en/latest/_modules/kaggle_metrics/regression.html

    '''

    return (weights * np.abs(y_true - y_pred)).mean()


def create_submission_file(all_preds, test_id, name, model_type):
    """
    Функция для создания файла с предсказаниями на тестовой выборке
    :param all_preds: список с предсказаниями (от фолдов) или 1D-массив (от мета-модели)
    :param test_id: индексы тестовой выборки
    :param name: имя итерации обучения
    :param model_type: тип модели
    :return: None
    """

    if isinstance(all_preds, list) or (isinstance(all_preds, np.ndarray) and all_preds.ndim > 1):
        final_submission_probs = np.mean(all_preds, axis=0)
    else:
        final_submission_probs = all_preds

    submission = pd.DataFrame({
        "id": test_id,
        "predict": final_submission_probs})

    submission.to_csv(fr"submissions/submission_{model_type}_{name}_folds.csv", index=False, sep=';')
    print(f"Файл submission_{model_type}_{name}_folds.csv успешно сохранен!")


def mean_target_encoding(X_train, X_val, column, y_train, X_test=None):
    """
    Функция для target encoding
    :param X_train: обучающая выборка
    :param X_val: валидационная выборка
    :param column: колонка для преобразования target encoding mean
    :param y_train: метки обучающей выборки
    :param X_test: тестовая выборка (опционально)
    :return: X_train, X_val
    """
    target_means = y_train.groupby(X_train[column]).mean()
    X_train[f'{column}_TE'] = X_train[column].map(target_means)
    X_val[f'{column}_TE'] = X_val[column].map(target_means)

    global_mean = y_train.mean()

    X_train[f'{column}_TE'] = X_train[f'{column}_TE'].fillna(global_mean)
    X_val[f'{column}_TE'] = X_val[f'{column}_TE'].fillna(global_mean)

    noise = np.random.normal(0, 0.001, X_train[f'{column}_TE'].shape)
    X_train[f'{column}_TE'] += noise

    if X_test is not None:
        X_test[f'{column}_TE'] = X_test[column].map(target_means)
        X_test[f'{column}_TE'] = X_test[f'{column}_TE'].fillna(global_mean)
        return X_train, X_val, X_test
    else:
        return X_train, X_val


def count_encoding(df, column1, column2=None):
    """
    Функция для частотного кодирования категориальных признаков (count encoding)
    :param df: набор данных
    :param column1: признак №1
    :param column2: признак №2
    :return: Набор данных с новой колонкой
    """
    if column2:
        df[f'{column1}_{column2}'] = df[column1].astype(str) + "_" + df[column2].astype(str)
        df[f'{column1}_{column2}_counts'] = df.groupby(f'{column1}_{column2}')[f'{column1}_{column2}'].transform(
            'count')
    else:
        df[f'{column1}_counts'] = df.groupby(f'{column1}')[f'{column1}'].transform('count')
    return df


def create_new_features(df):
    """Функция для создания нескольких признаков для использования в обучении.
    :param df - исходный df
    :return df с новыми фичами
    """
    skewed_features = [
        "dp_ils_avg_salary_1y",
        "dp_ils_salary_ratio_1y3y",
        "turn_cur_cr_7avg_avg_v2",
        "curbal_usd_amt_cm_avg",
        "avg_by_category__amount__sum__cashflowcategory_name__gipermarkety",
        "turn_other_db_max_v2",
        "dda_rur_amt_curr_v2",
        "hdb_bki_total_max_overdue_sum",
        "min_balance_rur_amt_6m_af",
        "total_rur_amt_cm_avg",
        "curr_rur_amt_3m_avg",
        "turn_cur_db_7avg_avg_v2",
        "avg_6m_hotels",
        "hdb_ovrd_sum",
        "smsInWavg6m",
        "avg_fdep_db_turn",
        "by_category__amount__sum__eoperation_type_name__platezh_za_mobilnyj_cherez_ps",
        "avg_balance_rur_amt_1m_af",
        "curr_rur_amt_cm_avg_period_days_ago_v2",
        "dda_rur_amt_3m_avg",
        "min_balance_rur_amt_1m_af",
        "avg_by_category__amount__sum__cashflowcategory_name__zarubezhnye_finansovye_operatsii",
        "turn_other_cr_avg_act_v2",
        "avg_fdep_cr_turn",
        "bki_total_max_limit",
        "avg_by_category__amount__sum__cashflowcategory_name__reklama_v_internete",
        "turn_other_cr_sum_v2",
        "hdb_bki_total_micro_max_overdue",
        "profit_income_out_rur_amt_l2m",
        "avg_3m_healthcare_services",
        "ovrd_sum",
        "express_rur_amt_cm_avg",
        "loanacc_rur_amt_cm_avg_inc_v2",
        "cred_dda_rur_amt_3m_avg",
        "total_sum",
        "avg_6m_government_services",
        "total_rur_amt_cm_avg_period_days_ago_v2",
        "max_balance_rur_amt_1m_af"
    ]

    for skewed_feature in skewed_features:
        df = add_feature(df, skewed_feature, 'log')

    # CE (Count Encoding) для всех фичей
    categorical_features = df.select_dtypes(include=["object"]).columns.tolist()

    for cat_feature in categorical_features:
        df = count_encoding(df, cat_feature)

    # ФИНАНСОВЫЕ КОЭФФИЦИЕНТЫ
    eps = 1e-6  # Защита от деления на ноль

    # Блок БКИ и Кредитной нагрузки
    if 'hdb_outstand_sum' in df.columns and 'hdb_bki_total_max_limit' in df.columns:
        df['fin_bki_limit_utilization'] = df['hdb_outstand_sum'] / (df['hdb_bki_total_max_limit'] + eps)

    if 'hdb_outstand_sum' in df.columns and 'salary_6to12m_avg' in df.columns:
        df['fin_dti_ratio'] = df['hdb_outstand_sum'] / (df['salary_6to12m_avg'] + eps)

    if 'hdb_ovrd_sum' in df.columns and 'hdb_outstand_sum' in df.columns:
        df['fin_overdue_to_debt_ratio'] = df['hdb_ovrd_sum'] / (df['hdb_outstand_sum'] + eps)

    # Блок Стабильности доходов
    if 'dp_ils_avg_salary_1y' in df.columns and 'salary_6to12m_avg' in df.columns:
        df['fin_salary_trend'] = df['dp_ils_avg_salary_1y'] / (df['salary_6to12m_avg'] + eps)

    if 'total_rur_amt_cm_avg' in df.columns and 'dp_ils_avg_salary_1y' in df.columns:
        df['fin_savings_to_income_ratio'] = df['total_rur_amt_cm_avg'] / (df['dp_ils_avg_salary_1y'] + eps)

    if 'dp_ils_avg_salary_1y' in df.columns and 'per_capita_income_rur_amt' in df.columns:
        df['fin_income_to_region_ratio'] = df['dp_ils_avg_salary_1y'] / (df['per_capita_income_rur_amt'] + eps)

    # Блок Оборотов и Потоков денег
    if 'turn_cur_cr_sum_v2' in df.columns and 'turn_cur_db_sum_v2' in df.columns:
        df['fin_net_flow_ratio'] = (df['turn_cur_cr_sum_v2'] - df['turn_cur_db_sum_v2']) / (
                df['turn_cur_cr_sum_v2'] + df['turn_cur_db_sum_v2'] + eps)

    if 'turn_cur_cr_7avg_avg_v2' in df.columns and 'avg_cur_cr_turn' in df.columns:
        df['fin_short_term_credit_intensity'] = df['turn_cur_cr_7avg_avg_v2'] / (df['avg_cur_cr_turn'] + eps)

    # Структура расходов
    if 'avg_by_category__amount__sum__cashflowcategory_name__supermarkety' in df.columns and 'dp_ils_avg_salary_1y' in df.columns:
        df['fin_essential_goods_share'] = df[
                                              'avg_by_category__amount__sum__cashflowcategory_name__supermarkety'] / (
                                                  df['dp_ils_avg_salary_1y'] + eps)

    # Долговая нагрузка (Просрочка БКИ / Зарплата)
    if 'hdb_ovrd_sum' in df.columns and 'dp_ils_avg_salary_1y' in df.columns:
        df['debt_to_salary_ratio'] = df['hdb_ovrd_sum'] / (df['dp_ils_avg_salary_1y'] + 1e-6)

    # Соотношение дебетового и кредитного оборотов
    if 'turn_cur_db_7avg_avg_v2' in df.columns and 'turn_cur_cr_7avg_avg_v2' in df.columns:
        df['db_to_cr_turn_ratio'] = df['turn_cur_db_7avg_avg_v2'] / (df['turn_cur_cr_7avg_avg_v2'] + 1e-6)

    # Доля трат на гипермаркеты от общей суммы
    if 'avg_by_category__amount__sum__cashflowcategory_name__gipermarkety' in df.columns and 'total_sum' in df.columns:
        df['giper_to_total_ratio'] = df['avg_by_category__amount__sum__cashflowcategory_name__gipermarkety'] / (
                df['total_sum'] + 1e-6)

    # БИНАРНЫЕ ФЛАГИ (Наличие просрочки/активности)
    if 'ovrd_sum' in df.columns:
        df['is_defaulted'] = (df['ovrd_sum'] > 0).astype(int)
    if 'hdb_bki_total_max_overdue_sum' in df.columns:
        df['has_bki_overdue'] = (df['hdb_bki_total_max_overdue_sum'] > 0).astype(int)

    # ЦИКЛИЧЕСКИЕ ТРИГОНОМЕТРИЧЕСКИЕ ФИЧИ (Если есть колонка даты/времени) ---
    if 'dt' in df.columns:
        # Превращаем в datetime, если это еще строка
        dt_series = pd.to_datetime(df['dt'])
        df['month_sin'] = np.sin(2 * np.pi * dt_series.dt.month / 12)
        df['month_cos'] = np.cos(2 * np.pi * dt_series.dt.month / 12)
        df['day_sin'] = np.sin(2 * np.pi * dt_series.dt.dayofweek / 7)
        df['day_cos'] = np.cos(2 * np.pi * dt_series.dt.dayofweek / 7)
        df = df.drop(columns=['dt'])

    # исключение фичей
    df = df.drop(columns=skewed_features)

    return df


def add_feature(df, column1, operation, column2=None):
    """
        Функция для создания нового признака
        :param df - исходный DataFrame
        :param column1 - колонка 1 (используется в первую очередь)
        :param column2 - колонка 1 (используется при совмещении фичей)
        :param operation - операция для создания новой фичи
        :return df с новой колонкой
        """
    # имя новой колонки
    new_col_name = f"{column1}_{operation}" + (f"_{column2}" if column2 else "")

    if operation == "log":
        # df[new_col_name] = np.log1p(df[column1].clip(lower=0))
        df[new_col_name] = np.sign(df[column1]) * np.log1p(np.abs(df[column1]))

    elif operation == "sqrt":
        df[new_col_name] = np.sqrt(df[column1].clip(lower=0))

    elif operation == "square":
        df[new_col_name] = df[column1] ** 2

    elif operation == "cube":
        df[new_col_name] = df[column1] ** 3

    elif operation == "abs":
        df[new_col_name] = np.abs(df[column1])

    elif operation == "add":
        df[new_col_name] = df[column1] + df[column2]

    elif operation == "sub":
        df[new_col_name] = df[column1] - df[column2]

    elif operation == "mul":
        df[new_col_name] = df[column1] * df[column2]

    elif operation == "ratio":
        df[new_col_name] = df[column1] / (df[column2] + 1e-6)

    elif operation == "poly3":
        df[new_col_name] = df[column1] * df[column2] * df[column1]

    elif operation == "cat_comb":
        df[new_col_name] = (df[column1].astype(str) + "_" + df[column2].astype(str))

    elif operation == "diff":
        df[new_col_name] = df[column1] - df[column2]

    elif operation == "pct_diff":
        df[new_col_name] = (df[column1] - df[column2]) / (df[column2] + 1e-6)

    else:
        raise ValueError(f"Unknown operation: {operation}")

    return df


def get_selected_features(file='confirmed_features.txt'):
    """
    :param file: Путь к txt файлу с признаками
    :return: list с признаками
    """
    with (open(file, 'r') as f):
        selected_features = f.read()
        selected_features = selected_features.replace("' ", ' ').replace('[', '').replace(']', '').replace("'",
                                                                                                           '').replace(
            ' ', '')
        selected_features = selected_features.split(',')
    return selected_features


def get_best_params(categorical_features, model_type):
    if model_type == "CatBoost":
        params = {
            'iterations': 5000,  # 50k не нужно, 5000 с хорошим шагом — отлично
            'learning_rate': 0.1,  # Увеличиваем шаг, чтобы модель активно пошла учиться
            'depth': 6,  # Классическая дефолтная глубина
            'loss_function': "MAE",
            'eval_metric': "MAE",
            'cat_features': categorical_features,

            # УДАЛЯЕМ жесткий subsample и grow_policy, возвращаем дефолты:
            'bootstrap_type': 'MVS',  # Родной и лучший бутстрап для MAE

            'verbose': 100,  # Выводим логи каждые 100 итераций, чтобы видеть прогресс
            # 'task_type': "GPU",
            # 'devices': "0",
            'random_seed': 42
        }
        return params, model_type

    elif model_type == "TabM":
        params = {
            'device': 'cuda',
            'random_state': 42,
            'n_epochs': 20,
            'batch_size': 256,
            'val_fraction': 0.2,
            'verbosity': 2,
        }

        return params, model_type

    elif model_type == "TabM_Classifier":
        params = {'device': 'cuda',
                  'val_metric_name': '1-auc_ovr',
                  'random_state': 100,
                  'verbosity': 2,
                  'arch_type': 'tabm-mini',
                  'tabm_k': 32,
                  'num_emb_type': 'pwl',
                  'd_embedding': 12,
                  'batch_size': 256,
                  'lr': 1e-3,
                  'n_epochs': 11,
                  'dropout': 0.1,
                  'd_block': 512,
                  'n_blocks': 3
                  }

        return params, model_type


def fit_model(model_type, params, X_train, y_train, X_val, y_val, X_test, w_train=None):
    """
    Функция для загрузки модели с параметрами и обучения под задачу регрессии
    :param model_type: тип модели
    :param params: лучшие параметры
    :param X_train: обучающий датасет
    :param y_train: метки обучающего датасета
    :param X_val: валидационный датасет
    :param y_val: метки валидационного датасета
    :param X_test: тестовый датасет
    :param w_train: веса для обучающего датасета (pd.Series или np.array)
    :return: model, fold_pred, test_predict
    """

    if model_type not in ['TabM', "CatBoost"]:
        print(f'Нет регрессионной модели {model_type}!')
        return None

    if model_type == "CatBoost":
        model = CatBoostRegressor(**params)

        model.fit(
            X_train, y_train,
            sample_weight=w_train,
            eval_set=(X_val, y_val),
            use_best_model=True,
            early_stopping_rounds=200,
            verbose=500
        )

        fold_pred = model.predict(X_val)
        test_predict = model.predict(X_test)

        return model, fold_pred, test_predict

    elif model_type == "TabM":
        X_train_w = X_train.copy()
        X_val_w = X_val.copy()
        X_test_w = X_test.copy()

        cat_cols = X_train_w.select_dtypes(include=["object", "category"]).columns.tolist()

        model = TabM_D_Regressor(**params)
        model.fit(X_train_w, y_train, X_val_w, y_val, cat_col_names=cat_cols)

        fold_pred = model.predict(X_val_w)
        test_predict = model.predict(X_test_w)

        return model, fold_pred, test_predict


def get_catboost_regression_params(trial):
    params = {
        "iterations": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.15, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 20.0, log=True),

        # Для регрессии на CPU слишком большой random_strength может задушить модель.
        # Сузили верхнюю границу с 10.0 до 5.0.
        "random_strength": trial.suggest_float("random_strength", 1e-3, 5.0, log=True),

        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 100),

        # max_bin на CPU называется border_count. Оставляем для гибкости.
        "border_count": trial.suggest_int("border_count", 32, 254),

        # Метод оптимизации значений в листьях. Для MAE на CPU часто хорош 'Exact' или 'Newton'
        "leaf_estimation_method": trial.suggest_categorical("leaf_estimation_method", ["Newton", "Gradient"]),
        "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 10),

        "grow_policy": trial.suggest_categorical("grow_policy", ["SymmetricTree", "Depthwise", "Lossguide"]),

        # Добавили 'MVS' — это продвинутый бутстрап, доступный на CPU. Отлично заменяет Bernoulli.
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),

        # Настройки под вашу текущую задачу регрессии
        "task_type": "CPU",
        "loss_function": "MAE",  # Оптимизируем MAE напрямую
        "eval_metric": "MAE",  # Валидируем по MAE
        "verbose": False,

        # Встроенный early stopping внутри параметров (Overfitting Detector)
        "od_type": "Iter",
        "od_wait": 200  # На CPU можно дать чуть больше простора — 150 раундов
    }

    # Условные параметры CatBoost
    if params["grow_policy"] == "Lossguide":
        params["max_leaves"] = trial.suggest_int("max_leaves", 16, 64)

    # Привязка подвыборок к типу бутстрапа
    if params["bootstrap_type"] in ["Bernoulli", "MVS"]:
        params["subsample"] = trial.suggest_float("subsample", 0.5,
                                                  1.0)  # Ограничили снизу 0.5, чтобы не терять данные
    elif params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 5.0)

    # --- ЧТО МЫ ДОБАВИЛИ ЕЩЕ ---

    # Регуляризация подвыборки признаков (аналог colsample_bytree в XGBoost/LightGBM)
    # Позволяет деревьям быть более разнообразными и защищает от оверфиттинга.
    # Доступно только для систем Bernoulli/MVS. На SymmetricTree работает при некоторых условиях, но лучше добавить.
    if params["bootstrap_type"] in ["Bernoulli", "MVS"]:
        params["colsample_bylevel"] = trial.suggest_float("colsample_bylevel", 0.6, 1.0)

    return params
