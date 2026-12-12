"""Model zoo, search spaces and a fold-precomputing cross-validated search.

Why precompute folds?  A GridSearchCV over a full Pipeline refits the (identical) preprocessing for every
hyper-parameter value. Here the preprocessing is fitted **once per CV fold, on that fold's training rows
only**, and every candidate model is then fitted on the same transformed fold. The estimates are exactly
the ones GridSearchCV would produce (same folds, same leak-free fitting order), at a fraction of the cost.
"""
from __future__ import annotations

import itertools
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from . import config
from .evaluate import CV

SEED = config.SEED


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def ols():
    return LinearRegression()


def logreg(C=1.0, penalty="l2", class_weight=None):
    """Logistic regression parameterised by the classic inverse strength C.

    scikit-learn >= 1.10 replaced ``C`` by ``alpha`` (penalty multiplier) and ``penalty`` by ``l1_ratio``;
    ``alpha = 1 / C`` reproduces the classic parameterisation exactly. ``solver='auto'`` picks a
    coordinate-descent solver for L1 (~1.5 s on the training matrix vs ~2 min for saga).
    """
    if penalty not in ("l1", "l2"):
        raise ValueError("penalty must be 'l1' or 'l2'")
    return LogisticRegression(alpha=1.0 / C, l1_ratio=1.0 if penalty == "l1" else 0.0,
                              solver="auto", max_iter=5000, class_weight=class_weight)


def decision_tree(**params):
    return DecisionTreeClassifier(random_state=SEED, **params)


def random_forest(**params):
    base = dict(n_estimators=300, n_jobs=1, random_state=SEED)
    base.update(params)
    return RandomForestClassifier(**base)


def lightgbm(**params):
    base = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=SEED, n_jobs=1, verbose=-1)
    base.update(params)
    return LGBMClassifier(**base)


# ---------------------------------------------------------------------------
# Search spaces (5-fold stratified CV on the training split)
# ---------------------------------------------------------------------------

VANILLA_C = 1e6   # alpha = 1e-6: an essentially unpenalised MLE that still converges with collinear inputs
C_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0, 10.0]
L1_C_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]

DT_GRID = {
    "max_depth": [3, 4, 5, 6, 8, 10],
    "min_samples_leaf": [50, 200, 1000],
    "class_weight": [None, "balanced"],        # DecisionTreeClassifier has no 'balanced_subsample'
}

RF_SEARCH_TREES = 150   # trees per forest during the search (more trees only reduce variance)
RF_FINAL_TREES = 400    # trees in the re-scored and saved forest

RF_SPACE = {
    "n_estimators": [RF_SEARCH_TREES],
    "max_depth": [8, 12, 16, None],
    "min_samples_leaf": [20, 50, 100],
    "max_features": ["sqrt", 0.2],
    "max_samples": [0.5],
    "class_weight": [None, "balanced", "balanced_subsample"],
}

LGBM_SPACE = {
    "num_leaves": [15, 31, 63],
    "min_child_samples": [50, 100, 300],
    "colsample_bytree": [0.5, 0.8],
    "reg_lambda": [0.0, 1.0, 10.0],
    "learning_rate": [0.03, 0.05],
}


def grid(space: dict) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, vals)) for vals in itertools.product(*space.values())]


def sample_space(space: dict, n: int, seed: int = SEED) -> list[dict]:
    """n distinct random combinations from a discrete space (randomised search)."""
    combos = grid(space)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(combos), size=min(n, len(combos)), replace=False)
    return [combos[i] for i in sorted(idx)]


# ---------------------------------------------------------------------------
# Fold precomputation and search
# ---------------------------------------------------------------------------

def precompute_folds(make_preprocessor, X: pd.DataFrame, y: pd.Series, cv=CV, dtype=np.float64) -> list[dict]:
    """Fit a fresh preprocessor on each fold's training rows; transform that fold's train and held-out rows.

    Use float64 for linear models (float32 shifts where the solver stops, ~1e-4 AUC). float32 is exact
    for tree models, which convert their input to float32 internally, and halves memory.
    """
    folds = []
    for k, (tr, va) in enumerate(cv.split(X, y)):
        prep = make_preprocessor()
        Xtr = prep.fit_transform(X.iloc[tr], y.iloc[tr]).astype(dtype)
        Xva = prep.transform(X.iloc[va]).astype(dtype)
        folds.append({"fold": k, "Xtr": Xtr, "ytr": y.iloc[tr].to_numpy(), "Xva": Xva,
                      "yva": y.iloc[va].to_numpy(), "names": prep.get_feature_names_out()})
    return folds


def _scores(y, p) -> dict:
    p_clip = np.clip(p, 1e-6, 1 - 1e-6)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p_clip), "brier": brier_score_loss(y, p_clip)}


def predict_score(model, X) -> np.ndarray:
    """Probability of default for classifiers; the raw fitted value for OLS."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def _fit_one(make_model, params, fold):
    t0 = time.time()
    model = make_model(**params)
    model.fit(fold["Xtr"], fold["ytr"])
    p = predict_score(model, fold["Xva"])
    out = {"fold": fold["fold"], **_scores(fold["yva"], p), "fit_s": time.time() - t0}
    if hasattr(model, "coef_"):
        out["n_zero_coef"] = int(np.sum(np.ravel(model.coef_) == 0))
    return out


def cv_search(make_model, param_list: list[dict], folds: list[dict], n_jobs: int = 6) -> pd.DataFrame:
    """Evaluate every parameter set on every precomputed fold; one row per (params, fold)."""
    jobs = [(i, params, fold) for i, params in enumerate(param_list) for fold in folds]
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(make_model, p, f) for _, p, f in jobs)
    rows = []
    for (i, params, _), r in zip(jobs, res):
        shown = {f"param_{k}": ("None" if v is None else v) for k, v in params.items()}   # keep None visible in tables
        rows.append({"candidate": i, "params": repr(params), **shown, **r})
    return pd.DataFrame(rows)


def summarise_search(results: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """Mean ± std per candidate, best first."""
    param_cols = [c for c in results.columns if c.startswith("param_")]
    agg = results.groupby("candidate").agg(
        params=("params", "first"),
        **{c: (c, "first") for c in param_cols},
        mean_auc=("roc_auc", "mean"), std_auc=("roc_auc", "std"),
        mean_pr_auc=("pr_auc", "mean"), mean_log_loss=("log_loss", "mean"),
        mean_fit_s=("fit_s", "mean"),
    )
    if "n_zero_coef" in results:
        agg["mean_zero_coef"] = results.groupby("candidate")["n_zero_coef"].mean()
    return agg.sort_values("mean_auc", ascending=False)


def best_params(summary: pd.DataFrame, param_list: list[dict]) -> dict:
    """The original parameter dict of the best candidate (avoids dtype changes from the results table)."""
    return dict(param_list[int(summary.index[0])])


def fold_scores(results: pd.DataFrame, candidate: int) -> pd.DataFrame:
    return results[results["candidate"] == candidate].sort_values("fold")


# ---------------------------------------------------------------------------
# Per-model checkpoints: an interruption only loses the model in progress
# ---------------------------------------------------------------------------

CACHE_DIR = config.MODELS_DIR / "cache"


def cached(key: str, compute, cache_dir=None):
    """Return the saved result for ``key`` if it exists; otherwise compute, save atomically and return it.

    The checkpoint file is written last (via a temporary file and an atomic rename), so a crash while
    computing leaves no checkpoint and the step simply runs again next time.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    path = cache_dir / f"{key}.joblib"
    if path.exists():
        print(f"[checkpoint] {key}: loaded saved result, skipping computation")
        return joblib.load(path)
    out = compute()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(out, tmp)
    os.replace(tmp, path)
    print(f"[checkpoint] {key}: saved")
    return out


def cached_search(key: str, make_model, candidates: list[dict], folds, n_jobs: int = 6) -> dict:
    """5-fold CV search with a checkpoint. ``folds`` is a callable, so folds are only built when needed."""
    def compute():
        t0 = time.time()
        res = cv_search(make_model, candidates, folds(), n_jobs=n_jobs)
        summ = summarise_search(res)
        summ.to_csv(config.TABLE_DIR / f"p4_{key}_search.csv")
        return {"results": res, "summary": summ, "candidates": candidates,
                "best": best_params(summ, candidates), "chosen": int(summ.index[0]), "search_s": time.time() - t0}
    return cached(f"{key}_search", compute)


def run_model(key: str, *, name, note: str, kind: str, make_model, candidates: list[dict], folds, X, y,
              n_jobs: int = 6, fit_overrides: dict | None = None) -> dict:
    """Search -> pick best -> refit (preprocessing + model) on the full training split -> save.

    Writes ``reports/tables/p4_<key>_search.csv`` and ``p4_<key>_cv_folds.csv``, ``models/<key>.joblib`` and
    the checkpoint ``models/cache/<key>.joblib``. The search has its own checkpoint, so a crash during the
    refit does not repeat the search. ``name`` may be a callable of the best parameters.
    """
    from sklearn.pipeline import Pipeline
    from .preprocessing import build_preprocessor

    def compute():
        s = cached_search(key, make_model, candidates, folds, n_jobs)
        best = s["best"]
        label = name(best) if callable(name) else name
        cv = fold_scores(s["results"], s["chosen"]).assign(model=label, config=note)
        cv.to_csv(config.TABLE_DIR / f"p4_{key}_cv_folds.csv", index=False)
        t0 = time.time()
        pipe = Pipeline([("prep", build_preprocessor(kind)),
                         ("model", make_model(**{**best, **(fit_overrides or {})}))]).fit(X, y)
        config.MODELS_DIR.mkdir(exist_ok=True)
        file = f"{key}.joblib"
        joblib.dump(pipe, config.MODELS_DIR / file, compress=3)
        return {**s, "key": key, "name": label, "note": note, "kind": kind, "params": best, "cv": cv,
                "file": file, "refit_s": time.time() - t0}
    return cached(key, compute)
