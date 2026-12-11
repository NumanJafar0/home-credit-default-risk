"""Leak-free preprocessing pipelines (Phase 3).

``build_preprocessor`` returns one sklearn Pipeline that goes from the Phase-1 cleaned frame to a model
matrix:

    DomainFeatures  ->  ColumnDropper (ID, pruned duplicates, optional CODE_GENDER)
                    ->  HighMissingDropper (> 60 % missing, re-learned per fold)
                    ->  ColumnTransformer:
         continuous money / income  : median impute -> Winsorize 1–99 % -> log1p -> RobustScaler   [linear]
         other continuous           : median impute -> Winsorize 1–99 %          -> RobustScaler   [linear]
         binary flags               : mode impute   -> variance filter (drops ~constant flags)
         low-cardinality categorical: rare levels -> 'Other' -> 'Missing' level -> one-hot
         high-cardinality categorical: 'Missing' level -> TargetEncoder (cross-fitted)  | FrequencyEncoder

For ``kind='tree'`` the continuous branches only impute: tree splits depend on order, so scaling,
winsorizing and log transforms change nothing. Column groups are chosen by *callables*, evaluated on
each fit's own rows, so cross-validation never peeks at another fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, TargetEncoder

from . import config
from .cleaning import redundant_building_variants
from .features import PRUNE_COLUMNS, ColumnDropper, DomainFeatures
from .transformers import FrequencyEncoder, HighMissingDropper, RareCategoryGrouper, Winsorizer

HIGH_CARD_MIN_LEVELS = 11            # <= 10 levels -> one-hot, otherwise target/frequency encoding
LOG_COLS = set(config.MONEY_COLS) | {"INCOME_PER_PERSON"}
NEAR_CONSTANT_VAR = 0.001 * (1 - 0.001)   # a 0/1 flag whose minority share is below 0.1 %


def _is_cat(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _numeric(X):
    return [c for c in X.columns if not _is_cat(X[c])]


def select_money(X):
    return [c for c in _numeric(X) if c in LOG_COLS]


def select_continuous(X):
    return [c for c in _numeric(X) if c not in LOG_COLS and X[c].nunique(dropna=True) > 2]


def select_binary(X):
    return [c for c in _numeric(X) if c not in LOG_COLS and X[c].nunique(dropna=True) <= 2]


def select_low_card(X):
    return [c for c in X.columns if _is_cat(X[c]) and X[c].nunique(dropna=True) < HIGH_CARD_MIN_LEVELS]


def select_high_card(X):
    return [c for c in X.columns if _is_cat(X[c]) and X[c].nunique(dropna=True) >= HIGH_CARD_MIN_LEVELS]


def _to_object(X):
    return pd.DataFrame(X).astype("object")


def build_preprocessor(kind: str = "linear", add_features: bool = True, prune: bool = True,
                       high_card: str = "target", drop_gender: bool = False,
                       seed: int = config.SEED) -> Pipeline:
    """Assemble the preprocessing pipeline.

    kind         'linear' (impute + winsorize + log + scale) or 'tree' (impute only)
    add_features include the engineered features (False = raw features, for the ablation)
    prune        drop the Phase-2 duplicates (False keeps the collinear pairs, for the L2 shrinkage demo)
    high_card    'target' (TargetEncoder, cross-fitted) or 'frequency'
    drop_gender  remove CODE_GENDER (fairness variant)
    """
    if kind not in ("linear", "tree"):
        raise ValueError("kind must be 'linear' or 'tree'")
    linear = kind == "linear"

    prune_cols = PRUNE_COLUMNS if add_features else [c for c in PRUNE_COLUMNS if c != "AMT_GOODS_PRICE"]
    # (without engineered features there is no GOODS_CREDIT_RATIO, so the raw goods price is kept)
    drop = [config.ID_COL] + (prune_cols if prune else []) + (["CODE_GENDER"] if drop_gender else [])

    def cont_branch(log: bool):
        steps = [("impute", SimpleImputer(strategy="median"))]
        if linear:
            steps.append(("winsorize", Winsorizer(config.WINSOR_LIMITS)))
            if log:
                steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
            steps.append(("scale", RobustScaler()))
        return Pipeline(steps)

    low_card = Pipeline([
        ("rare", RareCategoryGrouper(config.RARE_LEVEL_SHARE)),
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary" if not linear else "first",
                                 sparse_output=False, dtype=np.float32)),
    ])
    if high_card == "target":
        encoder = TargetEncoder(target_type="binary", smooth="auto",
                                cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    elif high_card == "frequency":
        encoder = FrequencyEncoder()
    else:
        raise ValueError("high_card must be 'target' or 'frequency'")
    high = Pipeline([
        ("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", encoder),
    ])
    binary = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("variance", VarianceThreshold(NEAR_CONSTANT_VAR)),
    ])

    columns = ColumnTransformer([
        ("money", cont_branch(log=True), select_money),
        ("continuous", cont_branch(log=False), select_continuous),
        ("binary", binary, select_binary),
        ("low_card", low_card, select_low_card),
        ("high_card", high, select_high_card),
    ], remainder="drop", verbose_feature_names_out=False)

    return Pipeline([
        ("features", DomainFeatures(add=add_features)),
        ("prune", ColumnDropper(drop)),
        ("missing_drop", HighMissingDropper(config.DROP_MISSING_THRESHOLD, exempt=config.DROP_EXEMPT,
                                            always_drop=redundant_building_variants)),
        ("columns", columns),
    ])

