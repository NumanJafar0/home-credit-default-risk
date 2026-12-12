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


# ---------------------------------------------------------------------------
# Phase 5: held-out evaluation and threshold tuning
# ---------------------------------------------------------------------------

EPS = 1e-6


def prob_metrics(y, p) -> dict:
    """Ranking and calibration metrics. Scores are clipped to [EPS, 1 - EPS] for log-loss and Brier
    (this only matters for OLS, whose scores are not probabilities)."""
    pc = np.clip(p, EPS, 1 - EPS)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, pc), "brier": brier_score_loss(y, pc)}


def class1_metrics(y, p, threshold: float) -> dict:
    """Precision, recall and F1 for class 1 (default) when flagging p >= threshold."""
    y = np.asarray(y)
    flag = np.asarray(p) >= threshold
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "flagged_share": float(flag.mean())}


def threshold_curve(y, p, n: int = 400) -> pd.DataFrame:
    """Precision, recall and F1 over candidate thresholds (quantiles of the scores, so every
    candidate changes the decision for some applicants)."""
    grid = np.unique(np.quantile(p, np.linspace(0.0, 0.999, n)))
    return pd.DataFrame([{"threshold": t, **class1_metrics(y, p, t)} for t in grid])


def tune_threshold(y, p, n: int = 400) -> float:
    """Threshold that maximises class-1 F1. Call it on the validation split only."""
    curve = threshold_curve(y, p, n)
    return float(curve.loc[curve["f1"].idxmax(), "threshold"])
