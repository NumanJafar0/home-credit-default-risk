"""The fold-precomputing search must give the same scores as cross-validating the full Pipeline."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src import config
from src import models as M
from src.preprocessing import build_preprocessor

_CLEAN = config.INTERIM_DIR / "train_clean.parquet"


@pytest.fixture(scope="module")
def sample():
    if not _CLEAN.exists():
        pytest.skip("cleaned data not generated yet")
    df = pd.read_parquet(_CLEAN).sample(5000, random_state=1).reset_index(drop=True)
    return df.drop(columns=[config.TARGET]), df[config.TARGET]


@pytest.mark.parametrize("kind, make, params", [
    ("linear", M.logreg, {"C": 0.1, "penalty": "l2"}),
    ("tree", M.decision_tree, {"max_depth": 4, "min_samples_leaf": 50, "class_weight": "balanced"}),
])
def test_precomputed_folds_match_pipeline_cv(sample, kind, make, params):
    X, y = sample
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    dtype = np.float64 if kind == "linear" else np.float32
    folds = M.precompute_folds(lambda: build_preprocessor(kind), X, y, cv=cv, dtype=dtype)
    ours = M.cv_search(make, [params], folds, n_jobs=1).sort_values("fold")["roc_auc"].to_numpy()
    pipe = Pipeline([("prep", build_preprocessor(kind)), ("model", make(**params))])
    ref = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_best_params_returns_original_types():
    summary = pd.DataFrame({"mean_auc": [0.7, 0.8]}, index=pd.Index([0, 1], name="candidate")).sort_values("mean_auc", ascending=False)
    cands = [{"max_depth": None, "class_weight": None}, {"max_depth": 5, "class_weight": "balanced"}]
    best = M.best_params(summary, cands)
    assert best == {"max_depth": 5, "class_weight": "balanced"} and isinstance(best["max_depth"], int)


def test_cached_skips_recompute_and_ignores_partial_files(tmp_path):
    calls = []
    compute = lambda: calls.append(1) or {"auc": 0.75}
    (tmp_path / "step.joblib.tmp").write_bytes(b"partial write from a crash")
    assert M.cached("step", compute, cache_dir=tmp_path) == {"auc": 0.75}
    assert M.cached("step", compute, cache_dir=tmp_path) == {"auc": 0.75}
    assert len(calls) == 1 and not (tmp_path / "step.joblib.tmp").exists()


def test_logreg_alpha_is_inverse_c():
    m = M.logreg(C=0.25, penalty="l1")
    assert m.alpha == pytest.approx(4.0) and m.l1_ratio == 1.0
