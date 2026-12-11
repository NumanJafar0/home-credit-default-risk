"""Domain feature engineering and evidence-based column pruning.

Both transformers are *stateless*: every new feature is a row-wise formula, and the prune list is
fixed in advance from Phase 2 evidence. Nothing is learned from the rows they are applied to, so they
cannot leak. They still use the sklearn API so they sit inside the same Pipeline as the fitted steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

# name -> (formula, financial rationale)
FEATURE_SPECS = {
    "CREDIT_INCOME_RATIO": ("AMT_CREDIT / AMT_INCOME_TOTAL",
                            "Leverage: loan size in years of income. Higher = harder to repay."),
    "ANNUITY_INCOME_RATIO": ("AMT_ANNUITY / AMT_INCOME_TOTAL",
                             "Payment-to-income (debt-service ratio, DTI-like): share of income consumed by the instalment."),
    "CREDIT_TERM": ("AMT_ANNUITY / AMT_CREDIT",
                    "Repayment speed (≈ 1 / loan term). Short terms mean large instalments; long terms mean longer exposure."),
    "GOODS_CREDIT_RATIO": ("AMT_GOODS_PRICE / AMT_CREDIT",
                           "Loan-to-value proxy: < 1 means the loan finances more than the goods (fees, insurance, cash-out)."),
    "DAYS_EMPLOYED_PERCENT": ("YEARS_EMPLOYED / AGE_YEARS",
                              "Job stability relative to life stage: 5 years employed means more at 25 than at 60."),
    "INCOME_PER_PERSON": ("AMT_INCOME_TOTAL / CNT_FAM_MEMBERS",
                          "Disposable income per household member."),
    "EXT_SOURCE_MEAN": ("mean of available EXT_SOURCE_1..3",
                        "Consensus external credit score; robust to one missing score."),
    "EXT_SOURCE_GEOMEAN": ("(product of available EXT_SOURCE scores) ^ (1 / number available)",
                           "Replaces the plain product EXT_1 x EXT_2 x EXT_3, which is missing for 64 % of rows "
                           "(any score missing) and would be dropped by the 60 % rule. Same multiplicative idea: "
                           "one low score drags it down more than it drags the mean; needs only one score."),
    "EXT_SOURCE_STD": ("std of available EXT_SOURCE_1..3",
                       "Disagreement between external scores = uncertainty about the applicant."),
    "EXT_SOURCE_NAN_COUNT": ("number of missing EXT_SOURCE scores",
                             "Thin-file indicator: fewer external records."),
    "DOC_COUNT": ("sum of FLAG_DOCUMENT_*",
                  "Paperwork supplied with the application."),
    "BUREAU_REQ_TOTAL": ("sum of AMT_REQ_CREDIT_BUREAU_*",
                         "Total recent credit-bureau enquiries: credit-seeking behaviour."),
}

# Fixed from Phase 2 evidence (training split): exact or near-exact duplicates and the
# collinear goods price (replaced by GOODS_CREDIT_RATIO; AMT_CREDIT is kept).
PRUNE_COLUMNS = [
    "AMT_GOODS_PRICE",            # r = 0.987 with AMT_CREDIT, VIF ≈ 39
    "FLAG_EMP_PHONE",             # = 1 - DAYS_EMPLOYED_ANOM on all but 11 rows
    "OBS_60_CNT_SOCIAL_CIRCLE",   # r = 0.998 with OBS_30, VIF ≈ 300
    "DEF_60_CNT_SOCIAL_CIRCLE",   # r = 0.857 with DEF_30
    "REGION_RATING_CLIENT",       # r = 0.952 with REGION_RATING_CLIENT_W_CITY
]


def _safe_div(a, b):
    a, b = a.astype(float), b.astype(float)
    return np.where((b == 0) | b.isna() | a.isna(), np.nan, a / b.replace(0, np.nan))


class DomainFeatures(BaseEstimator, TransformerMixin):
    """Append the engineered features in FEATURE_SPECS (``add=False`` returns the input unchanged)."""

    def __init__(self, add: bool = True):
        self.add = add

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.add:
            return X
        out = X.copy()
        out["CREDIT_INCOME_RATIO"] = _safe_div(X["AMT_CREDIT"], X["AMT_INCOME_TOTAL"])
        out["ANNUITY_INCOME_RATIO"] = _safe_div(X["AMT_ANNUITY"], X["AMT_INCOME_TOTAL"])
        out["CREDIT_TERM"] = _safe_div(X["AMT_ANNUITY"], X["AMT_CREDIT"])
        out["GOODS_CREDIT_RATIO"] = _safe_div(X["AMT_GOODS_PRICE"], X["AMT_CREDIT"])
        out["DAYS_EMPLOYED_PERCENT"] = _safe_div(X["YEARS_EMPLOYED"], X["AGE_YEARS"])
        out["INCOME_PER_PERSON"] = _safe_div(X["AMT_INCOME_TOTAL"], X["CNT_FAM_MEMBERS"])
        ext = X[EXT].astype(float)
        out["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
        # The plain product of all three is NaN for 64 % of rows (any score missing) and would be dropped by
        # the 60 % missing rule; the geometric mean keeps the multiplicative behaviour on available scores.
        out["EXT_SOURCE_GEOMEAN"] = np.exp(np.log(ext.clip(lower=1e-6)).mean(axis=1))
        out["EXT_SOURCE_STD"] = ext.std(axis=1)          # needs >= 2 available scores
        out["EXT_SOURCE_NAN_COUNT"] = ext.isna().sum(axis=1).astype(np.int8)
        docs = [c for c in X.columns if c.startswith("FLAG_DOCUMENT_")]
        out["DOC_COUNT"] = X[docs].sum(axis=1).astype(np.int16)
        bureau = [c for c in X.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
        out["BUREAU_REQ_TOTAL"] = X[bureau].sum(axis=1, min_count=1)
        for c in FEATURE_SPECS:
            if out[c].dtype == np.float64:
                out[c] = out[c].astype(np.float32)
        return out

    def get_feature_names_out(self, input_features=None):
        base = list(self.feature_names_in_)
        return np.asarray(base + (list(FEATURE_SPECS) if self.add else []))


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop a fixed list of columns (missing ones are ignored)."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[c for c in self.columns if c in X.columns])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([c for c in self.feature_names_in_ if c not in self.columns])
