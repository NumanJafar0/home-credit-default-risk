"""Custom scikit-learn transformers for every step that *learns* from data.

Because they follow the fit/transform API they can sit inside a Pipeline, so during
cross-validation each fold re-learns its own thresholds, percentiles and level lists from
that fold's training rows only. That is the mechanism that prevents leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config


class HighMissingDropper(BaseEstimator, TransformerMixin):
    """Drop columns whose missing share on the *fitting* data exceeds ``threshold``.

    ``exempt`` columns are kept regardless (structural nulls handled elsewhere);
    ``always_drop`` columns are removed regardless (e.g. redundant duplicates); it may also be a
    callable ``columns -> list`` evaluated on the fitting frame's column names.
    """

    def __init__(self, threshold=config.DROP_MISSING_THRESHOLD, exempt=(), always_drop=()):
        self.threshold = threshold
        self.exempt = exempt
        self.always_drop = always_drop

    def fit(self, X: pd.DataFrame, y=None):
        share = X.isna().mean()
        high = share[share > self.threshold].index
        always = self.always_drop(X.columns) if callable(self.always_drop) else self.always_drop
        self.drop_ = sorted((set(high) - set(self.exempt)) | (set(always) & set(X.columns)))
        self.missing_share_ = share
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.drop_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([c for c in self.feature_names_in_ if c not in self.drop_])


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to percentiles learned at fit time (default 1st / 99th)."""

    def __init__(self, limits=config.WINSOR_LIMITS):
        self.limits = limits

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(arr, self.limits[0], axis=0)
        self.upper_ = np.nanquantile(arr, self.limits[1], axis=0)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        arr = np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)
        if hasattr(X, "columns"):
            return pd.DataFrame(arr, columns=X.columns, index=X.index)
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features)
        return getattr(self, "feature_names_in_", np.asarray([f"x{i}" for i in range(self.n_features_in_)]))


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Merge levels whose share in the fitting data is below ``min_share`` into ``"Other"``.

    Levels never seen during fit (e.g. only present in validation) are also mapped to "Other".
    Missing values are left as NaN for the imputer that follows.
    """

    def __init__(self, min_share=config.RARE_LEVEL_SHARE, other="Other"):
        self.min_share = min_share
        self.other = other

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.keep_ = {}
        self.merged_ = {}
        for c in X.columns:
            share = X[c].value_counts(normalize=True, dropna=True)
            self.keep_[c] = set(share[share >= self.min_share].index)
            self.merged_[c] = sorted(share[share < self.min_share].index.astype(str))
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).astype("object")
        out = X.copy()
        for c in X.columns:
            known = X[c].isin(self.keep_[c]) | X[c].isna()
            out.loc[~known, c] = self.other
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each level by its share of the fitting rows (unseen levels -> 0).

    Unlike target encoding it never looks at TARGET, so it cannot leak the label; the price is that it
    only captures how *common* a level is, not how risky.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.freq_ = {c: X[c].astype("object").value_counts(normalize=True, dropna=False) for c in X.columns}
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in X.columns:
            out[c] = X[c].astype("object").map(self.freq_[c]).astype(float).fillna(0.0)
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
