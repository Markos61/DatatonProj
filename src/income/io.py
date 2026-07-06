"""io.py — robust loader (all the file quirks live here, nowhere else).

Grounded on the real data (see notebooks/01_eda):
  * sep=';'. Decimals are mixed ACROSS columns but consistent WITHIN a column
    (182 comma-cols, 33 dot-cols, 0 mixed) -> per-column ``str.replace(',', '.')``
    then ``to_numeric(errors='coerce')`` is safe.
  * 'None'/'nan'/'' etc. -> NaN.
  * 7 non-numeric columns (gender, adminarea, city_smart_name, addrref,
    dp_ewb_last_employment_position, period_last_act_ad, dt) -> kept as category.
  * train = test + {target, w}; feature order identical -> but we always
    select by NAME, never by position.
  * feature_description.csv is CP1251.

Column roles are inferred from parse-rate so the loader is robust to schema drift.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, load_config

_NA = ["", "None", "none", "nan", "NaN", "NAN", "null", "NULL", "NA", "N/A", "<NA>", "-"]
_NUMERIC_MIN_PARSE_RATE = 0.99  # a column is numeric if >=99% of non-null values parse


def _num(s: pd.Series) -> pd.Series:
    """Comma-or-dot decimal string column -> float."""
    return pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")


def load_raw(which: str, cfg: dict | None = None) -> pd.DataFrame:
    """Read a raw csv entirely as strings (NA tokens -> NaN, nothing coerced yet)."""
    cfg = cfg or load_config()
    path = ROOT / cfg["data"][which]
    return pd.read_csv(
        path, sep=cfg["data"]["sep"], dtype=str,
        keep_default_na=False, na_values=_NA,
        encoding=cfg["data"]["encoding_main"],
    )


def _detect_roles(raw: pd.DataFrame, special: set) -> tuple[list, list]:
    """Split feature columns into numeric vs categorical by numeric parse-rate."""
    numeric, categorical = [], []
    for col in raw.columns:
        if col in special:
            continue
        s = raw[col]
        conv = _num(s)
        nonnull = s.notna().sum()
        fail = (conv.isna() & s.notna()).sum()
        if nonnull > 0 and fail / nonnull <= (1 - _NUMERIC_MIN_PARSE_RATE):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def clean(raw: pd.DataFrame, cfg: dict | None = None,
          numeric: list | None = None, categorical: list | None = None) -> tuple[pd.DataFrame, dict]:
    """Coerce a raw string frame into typed columns; return (df, roles).

    roles = {id, date, target, weight, numeric:[...], categorical:[...]}.
    Numeric -> float32, categoricals -> stripped 'category'. Pass ``numeric``/
    ``categorical`` to FORCE a schema (so train and test get identical dtypes).
    Columns are assembled at once (no fragmentation).
    """
    cfg = cfg or load_config()
    d = cfg["data"]
    special = {d["id_col"], d["date_col"], d["target_col"], d["weight_col"]}
    if numeric is None or categorical is None:
        numeric, categorical = _detect_roles(raw, special)

    cols: dict[str, pd.Series] = {}
    if d["id_col"] in raw:
        cols[d["id_col"]] = pd.to_numeric(raw[d["id_col"]], errors="coerce").astype("int64")
    if d["date_col"] in raw:
        cols[d["date_col"]] = pd.to_datetime(raw[d["date_col"]], errors="coerce")
    for col in (d["target_col"], d["weight_col"]):
        if col in raw:
            cols[col] = _num(raw[col]).astype("float64")
    for col in numeric:
        if col in raw:
            cols[col] = _num(raw[col]).astype("float32")
    for col in categorical:
        if col in raw:
            cols[col] = raw[col].str.strip().str.replace(r"\s+", " ", regex=True).astype("category")

    out = pd.DataFrame(cols, index=raw.index)
    out = out[[c for c in raw.columns if c in out.columns]]  # keep original order

    roles = {
        "id": d["id_col"] if d["id_col"] in raw else None,
        "date": d["date_col"] if d["date_col"] in raw else None,
        "target": d["target_col"] if d["target_col"] in raw else None,
        "weight": d["weight_col"] if d["weight_col"] in raw else None,
        "numeric": [c for c in numeric if c in raw],
        "categorical": [c for c in categorical if c in raw],
    }
    return out, roles


def load(which: str, cfg: dict | None = None, cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load + clean a split, caching typed parquet. TRAIN dictates the schema so
    test columns get identical dtypes (avoids train/test dtype disagreements)."""
    cfg = cfg or load_config()
    cache_path = ROOT / cfg["paths"]["processed"] / f"{which}.parquet"
    if cache and cache_path.exists():
        df = pd.read_parquet(cache_path)
        return df, infer_roles(df, cfg)

    raw = load_raw(which, cfg)
    if which != "train":
        train_df, _ = load("train", cfg, cache=cache)          # authority
        tr = infer_roles(train_df, cfg)
        df, roles = clean(raw, cfg, numeric=tr["numeric"], categorical=tr["categorical"])
    else:
        df, roles = clean(raw, cfg)

    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path)
    return df, roles


def infer_roles(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Recover roles from an already-typed frame (for cached parquet loads)."""
    cfg = cfg or load_config()
    d = cfg["data"]
    numeric = [c for c in df.columns
               if c not in {d["id_col"], d["target_col"], d["weight_col"]}
               and pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in df.columns
                   if isinstance(df[c].dtype, pd.CategoricalDtype)
                   or df[c].dtype == object]
    return {
        "id": d["id_col"] if d["id_col"] in df else None,
        "date": d["date_col"] if d["date_col"] in df else None,
        "target": d["target_col"] if d["target_col"] in df else None,
        "weight": d["weight_col"] if d["weight_col"] in df else None,
        "numeric": numeric,
        "categorical": categorical,
    }


def load_feature_description(cfg: dict | None = None) -> pd.DataFrame:
    """The CP1251 признак/описание table, indexed by feature name."""
    cfg = cfg or load_config()
    path = ROOT / cfg["data"]["feature_description"]
    fd = pd.read_csv(path, sep=cfg["data"]["sep"], dtype=str,
                     encoding=cfg["data"]["encoding_feature_desc"])
    fd.columns = ["feature", "description"]
    return fd.set_index("feature")


def write_submission(ids, preds, path: str | Path, cfg: dict | None = None) -> Path:
    """Write id;predict (sep=';', decimal=',') exactly as the grader expects."""
    cfg = cfg or load_config()
    s = cfg["submission"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({s["index_col"]: np.asarray(ids), s["pred_col"]: np.asarray(preds)})
    out.set_index(s["index_col"]).to_csv(path, sep=s["sep"], decimal=s["decimal"])
    return path
