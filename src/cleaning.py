"""Stateless cleaning steps.

Every function here is a pure row-wise or column-wise rewrite that learns *nothing* from the
data (no means, medians, percentiles or category frequencies). That is what makes it safe to
apply before the train/validation/test split. Anything that has to learn a statistic lives in
``transformers.py`` and is fitted on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

BUREAU_REQ_COLS = [
    "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_DAY", "AMT_REQ_CREDIT_BUREAU_WEEK",
    "AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
]
SOCIAL_CIRCLE_COLS = [
    "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
]


def building_columns(columns) -> list[str]:
    return [c for c in columns if c.endswith(config.BUILDING_SUFFIXES)]


def redundant_building_variants(columns) -> list[str]:
    """``*_MODE`` / ``*_MEDI`` columns that have an ``*_AVG`` twin (same measurement, other statistic)."""
    cols = set(columns)
    out = []
    for c in building_columns(columns):
        for suffix in ("_MODE", "_MEDI"):
            if c.endswith(suffix) and c[: -len(suffix)] + "_AVG" in cols:
                out.append(c)
    return out


def flag_days_employed_anomaly(df: pd.DataFrame) -> pd.DataFrame:
    """DAYS_EMPLOYED == 365243 is a placeholder, not a duration: flag it, then blank it."""
    out = df.copy()
    is_anom = out["DAYS_EMPLOYED"] == config.DAYS_EMPLOYED_SENTINEL
    out["DAYS_EMPLOYED_ANOM"] = is_anom.astype(np.int8)
    out.loc[is_anom, "DAYS_EMPLOYED"] = np.nan
    return out


def convert_days(df: pd.DataFrame) -> pd.DataFrame:
    """Negative day offsets -> positive, human-scale quantities (years, or days for short spans)."""
    out = df.copy()
    for src, dst in config.DAYS_TO_YEARS.items():
        out[dst] = (-out[src] / 365.25 + 0.0).astype(np.float32)   # + 0.0 turns -0.0 into 0.0
    for src, dst in config.DAYS_TO_DAYS.items():
        out[dst] = (-out[src] + 0.0).astype(np.float32)
    return out.drop(columns=list(config.DAYS_TO_YEARS) + list(config.DAYS_TO_DAYS))


def fix_placeholder_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder levels that mean "unknown" become NaN; structural placeholders get a real name.

    * CODE_GENDER 'XNA' (4 rows) and NAME_FAMILY_STATUS 'Unknown' (2 rows) carry no
      information about the applicant -> NaN, imputed later inside the pipeline.
    * ORGANIZATION_TYPE 'XNA' coincides with the DAYS_EMPLOYED sentinel (applicants with no
      employer: pensioners/unemployed). It is a real state, so it is renamed, not blanked.
    """
    out = df.copy()
    out["CODE_GENDER"] = out["CODE_GENDER"].replace("XNA", np.nan)
    out["NAME_FAMILY_STATUS"] = out["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    out["ORGANIZATION_TYPE"] = out["ORGANIZATION_TYPE"].replace("XNA", "No employer")
    return out


def fill_structural_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """OWN_CAR_AGE is undefined for applicants without a car: encode 'no car' as age 0.

    FLAG_OWN_CAR already tells the model whether the 0 means "no car", so no
    information is lost. Car owners with a missing age stay NaN (imputed in-pipeline).
    """
    out = df.copy()
    no_car = out["FLAG_OWN_CAR"] == "N"
    out.loc[no_car & out["OWN_CAR_AGE"].isna(), "OWN_CAR_AGE"] = 0
    return out


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Binary missingness indicators, one per *missingness group* (columns that are null together).

    Built row-wise, so they are leak-free. Grouping avoids several identical flags (e.g. the six
    AMT_REQ_CREDIT_BUREAU_* columns are always missing together).
    """
    out = df.copy()
    for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        out[f"{c}_MISSING"] = out[c].isna().astype(np.int8)
    out["BUREAU_REQ_MISSING"] = out[BUREAU_REQ_COLS].isna().any(axis=1).astype(np.int8)
    out["SOCIAL_CIRCLE_MISSING"] = out[SOCIAL_CIRCLE_COLS].isna().any(axis=1).astype(np.int8)
    avg_cols = [c for c in building_columns(out.columns) if c.endswith("_AVG")]
    out["BUILDING_INFO_MISSING"] = out[avg_cols].isna().all(axis=1).astype(np.int8)
    return out


def text_columns(df: pd.DataFrame) -> list[str]:
    """Columns holding strings (``object`` in pandas 2, ``str`` in pandas 3)."""
    return [c for c in df.columns
            if not isinstance(df[c].dtype, pd.CategoricalDtype)
            and (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]))]


def to_category(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in text_columns(out):
        out[col] = out[col].astype("category")
    return out


def clean(df: pd.DataFrame, fill_structural: bool = True) -> pd.DataFrame:
    """Full stateless cleaning chain, applied identically to train and application_test.

    ``fill_structural=False`` keeps OWN_CAR_AGE's structural nulls so the missing-value
    audit can describe them before they are resolved.
    """
    out = flag_days_employed_anomaly(df)
    out = convert_days(out)
    out = fix_placeholder_categories(out)
    if fill_structural:
        out = fill_structural_nulls(out)
    out = add_missing_flags(out)
    return to_category(out)


def outlier_summary(df: pd.DataFrame, cols, iqr_k: float = 1.5) -> pd.DataFrame:
    """Percentiles plus Tukey IQR fences, with the count and share of rows beyond the upper fence."""
    rows = []
    for c in cols:
        s = df[c].dropna().astype(float)
        q1, q3 = s.quantile([0.25, 0.75])
        upper = q3 + iqr_k * (q3 - q1)
        lower = q1 - iqr_k * (q3 - q1)
        rows.append({
            "column": c,
            "min": s.min(),
            "p1": s.quantile(0.01),
            "median": s.median(),
            "p99": s.quantile(0.99),
            "p99.9": s.quantile(0.999),
            "max": s.max(),
            "max_over_p99": s.max() / s.quantile(0.99),
            "iqr_lower_fence": lower,
            "iqr_upper_fence": upper,
            "n_above_fence": int((s > upper).sum()),
            "pct_above_fence": 100 * (s > upper).mean(),
            "skew": s.skew(),
        })
    return pd.DataFrame(rows).set_index("column")
