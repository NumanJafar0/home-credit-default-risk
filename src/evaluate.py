"""Cross-validated scoring helpers (extended with test-set evaluation in Phase 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, make_scorer,
                             recall_score, precision_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from . import config

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)


def _mean_proba(y_true, y_proba):
    return float(np.mean(y_proba))


SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "neg_log_loss": "neg_log_loss",
    "neg_brier": "neg_brier_score",
    "recall@0.5": make_scorer(recall_score, zero_division=0),
    "precision@0.5": make_scorer(precision_score, zero_division=0),
    "mean_pred_proba": make_scorer(_mean_proba, response_method="predict_proba"),
}


def cv_scores(estimator, X, y, cv=CV, n_jobs=5, scoring=SCORING) -> pd.DataFrame:
    """5-fold stratified CV on the given (training) rows; one row per fold."""
    res = cross_validate(estimator, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs,
                         return_train_score=False, error_score="raise")
    out = pd.DataFrame({k.replace("test_", ""): v for k, v in res.items() if k.startswith("test_")})
    for k in ("neg_log_loss", "neg_brier"):
        if k in out:
            out[k.replace("neg_", "")] = -out.pop(k)
    out["fit_time_s"] = res["fit_time"]
    return out


def summarise_cv(folds: pd.DataFrame) -> pd.Series:
    """'mean ± std' strings for a fold table."""
    return pd.Series({c: f"{folds[c].mean():.4f} ± {folds[c].std():.4f}" for c in folds.columns})
