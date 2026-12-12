"""Phase 5 helpers: class-1 metrics, threshold tuning and joint odds ratios."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from src import explain as E
from src.evaluate import class1_metrics, threshold_curve, tune_threshold


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.1).astype(int)
    p = np.clip(0.08 + 0.25 * y + rng.normal(0, 0.1, 5000), 0, 1)
    return y, p


def test_class1_metrics_match_sklearn(scored):
    y, p = scored
    for t in (0.1, 0.25, 0.5):
        m, flag = class1_metrics(y, p, t), p >= t
        assert m["precision"] == pytest.approx(precision_score(y, flag, zero_division=0))
        assert m["recall"] == pytest.approx(recall_score(y, flag))
        assert m["f1"] == pytest.approx(f1_score(y, flag))


def test_no_flags_gives_zero_not_nan(scored):
    y, p = scored
    m = class1_metrics(y, p, 2.0)
    assert m == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "flagged_share": 0.0}


def test_tuned_threshold_maximises_f1(scored):
    y, p = scored
    t = tune_threshold(y, p)
    assert class1_metrics(y, p, t)["f1"] == pytest.approx(threshold_curve(y, p)["f1"].max())
    assert class1_metrics(y, p, t)["f1"] > class1_metrics(y, p, 0.5)["f1"]


def test_joint_odds_ratio_is_exp_of_summed_log_odds_change():
    coef = np.array([0.5, -0.2, 0.0])
    delta = np.array([1.0, 2.0, 3.0])
    boot = np.c_[np.zeros(4), np.tile(coef, (4, 1))]          # column 0 = intercept
    out = E.joint_odds_ratio(delta, coef, boot)
    assert out["odds_ratio"] == pytest.approx(np.exp(0.5 - 0.4))
    assert out["ci_low"] == pytest.approx(out["odds_ratio"]) and out["ci_high"] == pytest.approx(out["odds_ratio"])


def test_sign_check_flags_collinear_sign_flip():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    Z = pd.DataFrame({"a": a, "a_twin": a + rng.normal(scale=0.05, size=2000), "noise": rng.normal(size=2000)})
    y = (a + rng.normal(size=2000) > 0).astype(int)
    out = E.sign_check(Z, y, pd.Series([1.2, -0.3, 0.0], index=Z.columns))
    assert out.loc["a_twin", "sign_conflict"] and out.loc["a_twin", "partner"] == "a"
    assert not out.loc["a", "sign_conflict"] and not out.loc["noise", "sign_conflict"]
