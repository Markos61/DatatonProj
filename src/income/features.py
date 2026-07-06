"""features.py — domain feature engineering, grounded on the EDA.

Reality that drives these:
  * target is a REGULATORY income estimate (ПДН methodology) floored ~МРОТ, so the
    strongest inputs are declared/verifiable income sources — consolidate them.
  * strong income features are SPARSE -> "signal count" and missing-block ratios
    are themselves informative.
  * families live across horizons (ИЛС salary 1y/2y/3y, accpayment 3m/6m/12m ...)
    -> cross-horizon vectors: trend / volatility / acceleration.
  * credit: BKI limits + balances -> utilisation & carousel intensity vs income.

``build_domain_features`` returns a float32 frame of NEW columns (index-aligned),
safe to missing inputs. ``arm_d`` is the champion feature selection (LB 76,106).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# declared / verifiable income sources the regulatory estimate would draw on.
# first_salary_income is EXCLUDED: coverage 11.3% in train -> 0.0% in test, so any
# feature built on it silently differs between train and test (found 2026-07-05).
INCOME_SOURCES = [
    "salary_6to12m_avg", "dp_ils_avg_salary_1y", "dp_ils_paymentssum_avg_12m",
    "dp_payoutincomedata_payout_avg_6_month", "incomeValue",
]

# time-mechanical shortcuts: top adversarial train-vs-test discriminators
# ("days since X" counters that grow with calendar time). Dropping them cuts
# adversarial AUC 0.97 -> 0.95 without hurting OOT CV.
TIME_SHORTCUTS = [
    "dp_ils_days_from_last_doc", "days_to_last_transaction", "tz_msk_timedelta",
    "winback_cnt", "days_after_last_request", "vert_ghost_close_dpay3_last_days",
    "dp_ils_days_multiple_job_share_2y", "hdb_bki_total_pil_last_days",
    "hdb_bki_last_product_days", "dp_ils_days_multiple_job_cnt_5y", "period_last_act_ad",
]


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index, dtype="float64")


# dp_ewb_last_employment_position: the only untapped high-cardinality column
# (6,060 levels, coverage 19.6% train -> 25.0% test — ALIVE, unlike
# first_salary_income). Keyword stems are drift-safe (no target statistics —
# TE on this column was tested and rejected). Measured train enrichment of the
# >=300k rate (base 3.8%): exec 23.2% (x6), mgmt 13.6%, chief 8.9%.
# Tier rank doubles as an ordinal seniority score (higher = richer league).
POSITION_TIERS = [
    # (flag name, rank, stems matched as substrings of the lowercased title)
    ("pos_worker", 1.0, ["водител", "слесар", "монтаж", "оператор", "продавец",
                         "кассир", "охран", "уборщ", "грузчик", "рабоч", "повар",
                         "официант", "кладовщик", "комплектовщ", "курьер"]),
    ("pos_prof",   2.0, ["врач", "юрист", "бухгалтер", "экономист",
                         "преподавател", "учител"]),
    ("pos_eng_it", 3.0, ["инженер", "программист", "разработ", "аналитик",
                         "архитектор"]),
    ("pos_senior", 3.0, ["ведущ", "старш"]),
    ("pos_chief",  4.0, ["главн"]),
    ("pos_mgmt",   5.0, ["руководител", "начальник", "заведующ", "заместител"]),
    ("pos_exec",   6.0, ["генеральн", "директор", "председатель", "управляющ",
                         "учредител", "владел"]),
]


def position_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keyword-tier flags + ordinal seniority from the job title (tail signal)."""
    col = "dp_ewb_last_employment_position"
    known = _col(df, col).notna()
    txt = _col(df, col).astype(str).str.lower().where(known, "")
    out = {"pos_known": known.astype(float)}
    tier = pd.Series(np.nan, index=df.index)
    tier[known] = 0.0                       # known but unmatched titles
    for name, rank, stems in POSITION_TIERS:
        hit = txt.str.contains("|".join(stems), regex=True)
        out[name] = hit.astype(float)
        tier = tier.where(~hit, np.maximum(tier.fillna(0.0), rank))
    out["pos_tier"] = tier                  # NaN when the title is missing
    return pd.DataFrame(out, index=df.index)


def gray_index(df: pd.DataFrame) -> pd.DataFrame:
    """Spend/turnover vs declared income — the 'gray income' signal."""
    inc = pd.concat([_col(df, c) for c in INCOME_SOURCES], axis=1).max(1)
    cr = _col(df, "turn_cur_cr_sum_v2")
    bal = _col(df, "curr_rur_amt_cm_avg")
    return pd.DataFrame({
        "gray_turn_to_income": cr / (inc + 1),
        "savings_to_income": bal / (inc + 1),
    }, index=df.index)


def carousel_discount(df: pd.DataFrame) -> pd.DataFrame:
    """Credit backbone: BKI limits, utilisation, carousel intensity vs income."""
    inc = pd.concat([_col(df, c) for c in INCOME_SOURCES], axis=1).max(1)
    limit_cols = [c for c in df.columns if "bki" in c.lower() and "limit" in c]
    lim = df[limit_cols].sum(1, min_count=1) if limit_cols else pd.Series(np.nan, index=df.index)
    cr = _col(df, "turn_cur_cr_sum_v2")
    abal = _col(df, "avg_balance_rur_amt_1m_af")
    return pd.DataFrame({
        "bki_total_limit": lim,
        "credit_limit_to_income": lim / (inc + 1),
        "credit_turn_to_income": cr / (inc + 1),   # carousel intensity
        "utilization": abal / (lim + 1),
    }, index=df.index)


def horizon_vectors(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-horizon vectors: income trajectory (trend), volatility, acceleration."""
    sal = pd.concat([_col(df, f"dp_ils_avg_salary_{h}") for h in ("1y", "2y", "3y")], axis=1)
    acc = pd.concat([_col(df, f"dp_ils_accpayment_avg_{h}") for h in ("3m", "6m", "12m")], axis=1)
    return pd.DataFrame({
        "salary_trend_1y_3y": _col(df, "dp_ils_avg_salary_1y") / _col(df, "dp_ils_avg_salary_3y"),
        "salary_cv": sal.std(1) / (sal.mean(1).abs() + 1),
        "accpay_accel_3m_12m": _col(df, "dp_ils_accpayment_avg_3m") / _col(df, "dp_ils_accpayment_avg_12m"),
    }, index=df.index)


def decompose_inflow(df: pd.DataFrame) -> pd.DataFrame:
    """Turnover magnitude & net flow; transaction-category fingerprint."""
    cr, db = _col(df, "turn_cur_cr_sum_v2"), _col(df, "turn_cur_db_sum_v2")
    out = {"turn_net_flow": cr - db, "turn_cr_db_ratio": cr / (db.abs() + 1)}
    tx = [c for c in df.columns if c.startswith(("by_category__", "avg_by_category__"))]
    if tx:
        M = df[tx]
        out["tx_total_spend"] = M.abs().sum(1, min_count=1)
        out["tx_active_count"] = (M.fillna(0) != 0).sum(1).astype("float64")
    return pd.DataFrame(out, index=df.index)


def missing_blocks(df: pd.DataFrame, numeric: list[str] | None = None) -> pd.DataFrame:
    """Missing-ratio per semantic block — sparsity is signal (no such behaviour)."""
    out = {}
    for pref in ("dp_ils_", "dp_payout", "hdb_bki_", "turn_", "by_category"):
        cols = [c for c in df.columns if c.startswith(pref)]
        if cols:
            out[f"na_{pref.strip('_')}"] = df[cols].isna().mean(1)
    cols = numeric or df.select_dtypes("number").columns.tolist()
    out["na_overall"] = df[cols].isna().mean(1)
    inc = pd.concat([_col(df, c) for c in INCOME_SOURCES], axis=1)
    out["income_proxy_max"] = inc.max(1)
    out["income_proxy_mean"] = inc.mean(1)
    out["income_signal_count"] = inc.notna().sum(1).astype("float64")
    return pd.DataFrame(out, index=df.index)


def wealth_tail_features(df: pd.DataFrame) -> pd.DataFrame:
    """Right-tail discriminators: ~3.8% of clients (>=300k) carry >50% of the metric.

    Banking logic: a bank has ALREADY verified income when it granted a limit
    (BKI max limits), money actually arriving on accounts bounds income from above
    (credit turnover), wealth stock and consumption level scale with income.
    The value added here is divisions and cross-family maxima — combinations
    trees cannot synthesise from raw columns on their own.
    """
    inc = pd.concat([_col(df, c) for c in INCOME_SOURCES], axis=1)
    declared = inc.max(1)

    lim_cols = ["hdb_bki_total_max_limit", "hdb_bki_total_cc_max_limit",
                "hdb_bki_active_cc_max_limit", "hdb_bki_total_pil_max_limit",
                "hdb_bki_active_pil_max_limit", "bki_total_max_limit", "bki_total_il_max_limit"]
    best_limit = pd.concat([_col(df, c) for c in lim_cols], axis=1).max(1)
    inflow = pd.concat([_col(df, "turn_cur_cr_avg_v2"),
                        _col(df, "avg_credit_turn_rur")], axis=1).max(1)
    own = _col(df, "total_rur_amt_cm_avg")
    spend = pd.concat([_col(df, "summarur_1m_purch"),
                       _col(df, "avg_amount_daily_transactions_90d") * 30], axis=1).max(1)
    lux_cols = [c for c in df.columns
                if any(k in c for k in ("oteli", "hotel", "restaurant", "puteshestv", "zarubezh"))
                and pd.api.types.is_numeric_dtype(df[c])]
    lux = df[lux_cols].abs().sum(1, min_count=1) if lux_cols else pd.Series(np.nan, index=df.index)
    region = _col(df, "salary_median_in_gex_r1").fillna(_col(df, "per_capita_income_rur_amt"))

    def r(a, b):  # safe ratio: NaN when denominator missing/non-positive
        return a / b.where(b > 0)

    return pd.DataFrame({
        "best_credit_limit": best_limit,
        "mortgage_limit": _col(df, "hdb_bki_total_ip_max_limit"),
        "auto_limit": _col(df, "hdb_bki_total_auto_max_limit"),
        "limit_to_declared": r(best_limit, declared),
        "limit_to_region": r(best_limit, region),
        "inflow_monthly": inflow,
        "inflow_to_declared": r(inflow, declared),
        "inflow_to_region": r(inflow, region),
        "own_funds_to_declared": r(own, declared),
        "spend_monthly": spend,
        "spend_to_declared": r(spend, declared),
        "lux_spend": lux,
        "lux_share": r(lux, spend),
        "declared_to_region": r(declared, region),
        "loan_req_to_declared": r(_col(df, "loan_cur_amt"), declared),
        "income_src_cv": inc.std(1) / inc.mean(1).where(inc.mean(1) > 0),
        "income_src_maxmin": r(inc.max(1), inc.min(1)),
    }, index=df.index)


def build_domain_features(df: pd.DataFrame, roles: dict | None = None) -> pd.DataFrame:
    """All engineered blocks as one float32 frame of NEW columns."""
    numeric = roles["numeric"] if roles else None
    parts = [
        missing_blocks(df, numeric),   # income proxies + sparsity signals
        horizon_vectors(df),
        gray_index(df),
        carousel_discount(df),
        decompose_inflow(df),
        wealth_tail_features(df),
        position_features(df),         # job-title tiers (tail signal, 2026-07-06)
    ]
    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def arm_d(df_feat: pd.DataFrame, roles: dict) -> tuple[list[str], list[str]]:
    """Champion feature selection (the exact setup behind LB 76,106).

    (feats, cats) from a *_feat frame (raw + domain columns): numeric minus the
    test-dead ``first_salary_income``, categoricals with <=200 levels, both minus
    TIME_SHORTCUTS, plus every engineered domain column. ``roles`` must be
    inferred from the RAW frame so domain columns are recognised as new.
    """
    num = [c for c in roles["numeric"] if c != "first_salary_income"]
    cat = [c for c in roles["categorical"]
           if c != roles["date"] and df_feat[c].nunique() <= 200]
    raw = set(roles["numeric"]) | set(roles["categorical"]) \
        | {roles["id"], roles["date"], roles["target"], roles["weight"]}
    dom = [c for c in df_feat.columns if c not in raw]
    feats = list(dict.fromkeys([c for c in num + cat if c not in TIME_SHORTCUTS] + dom))
    cats = [c for c in cat if c not in TIME_SHORTCUTS]
    return feats, cats
