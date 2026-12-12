"""Odds ratios for the winning logistic regression: units, bootstrap CIs, sign checks and joint effects."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone


# ---------------------------------------------------------------------------
# What does "one unit" of each model input mean?
# ---------------------------------------------------------------------------

def feature_units(prep) -> pd.DataFrame:
    """One row per model input: its branch and a plain-language description of a one-unit change.

    Money columns are winsorized, log1p-transformed and robust-scaled: one unit is one IQR on the log
    scale, i.e. multiplying the amount by exp(IQR). Other continuous columns are robust-scaled: one unit
    is one IQR. Target-encoded columns are default probabilities; their odds ratio is reported per
    +1 percentage point (``per_unit`` = 0.01).
    """
    ct = prep.named_steps["columns"]
    rows = []
    for branch, trans, cols in ct.transformers_:
        if branch == "remainder" or trans == "drop" or len(cols) == 0:
            continue
        names = list(trans.get_feature_names_out(cols))
        if branch in ("money", "continuous"):
            iqr = trans.named_steps["scale"].scale_
            for name, s in zip(names, iqr):
                if s == 1.0:      # RobustScaler leaves a column unscaled when its IQR is 0
                    unit = "+1 raw unit (IQR = 0)" if branch == "continuous" else "+1 on log scale (IQR = 0)"
                else:
                    unit = (f"amount × {np.exp(s):.2f} (one IQR on the log scale)" if branch == "money"
                            else f"+{s:.3g} (one IQR)")
                rows.append({"feature": name, "branch": branch, "unit": unit, "per_unit": 1.0})
        elif branch == "binary":
            rows += [{"feature": n, "branch": branch, "unit": "flag 1 vs 0", "per_unit": 1.0} for n in names]
        elif branch == "low_card":
            ohe = trans.named_steps["onehot"]
            refs = {col: cats[0] for col, cats in zip(cols, ohe.categories_)}
            for n in names:
                col = max((c for c in cols if n.startswith(c + "_")), key=len)
                rows.append({"feature": n, "branch": "one-hot", "unit": f"vs reference '{refs[col]}'",
                             "per_unit": 1.0})
        elif branch == "high_card":
            rows += [{"feature": n, "branch": "target-encoded", "unit": "+1 pp of the category's default rate",
                      "per_unit": 0.01} for n in names]
    return pd.DataFrame(rows).set_index("feature")


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals that match the chosen (penalised) model
# ---------------------------------------------------------------------------

def _fit_coef(model, Z, y, idx):
    m = clone(model).fit(Z[idx], y[idx])
    return np.r_[m.intercept_, m.coef_.ravel()]


def bootstrap_coefs(model, Z, y, n_boot: int = 200, seed: int = 42, n_jobs: int = 4) -> np.ndarray:
    """Refit the *same* estimator (same penalty and C) on bootstrap resamples of the training rows.

    The preprocessing is held fixed (fitted once on the full training split), so the intervals reflect
    sampling variability of the model coefficients given that feature transformation.
    Returns an array of shape (n_boot, 1 + n_features); column 0 is the intercept.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_coef)(model, Z, y, i) for i in idx)
    return np.vstack(out)


def odds_ratio_table(coef: pd.Series, boot: np.ndarray, units: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Odds ratio per reported unit with percentile bootstrap CIs and the share of resamples where the
    coefficient is non-zero (meaningful for L1)."""
    b = pd.DataFrame(boot[:, 1:], columns=coef.index)
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    per = units.reindex(coef.index)["per_unit"].fillna(1.0)
    t = pd.DataFrame({
        "coef": coef,
        "odds_ratio": np.exp(coef * per),
        "ci_low": np.exp(b.quantile(lo_q) * per),
        "ci_high": np.exp(b.quantile(hi_q) * per),
        "nonzero_share": (b != 0).mean(),
    })
    t["ci_excludes_1"] = (t["ci_low"] > 1) | (t["ci_high"] < 1)
    return t.join(units[["branch", "unit"]])


# ---------------------------------------------------------------------------
# Sign checks and collinear partners
# ---------------------------------------------------------------------------

def sign_check(Z: pd.DataFrame, y, coef: pd.Series, sample: int = 60000, seed: int = 42) -> pd.DataFrame:
    """Compare each coefficient's sign with the feature's own univariate direction (Spearman with TARGET)
    and name its most-correlated other input (its collinear partner)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), min(sample, len(Z)), replace=False)
    Zs, ys = Z.iloc[idx], pd.Series(np.asarray(y)[idx], index=Z.index[idx])
    uni = Zs.rank().corrwith(ys.rank())
    c = Zs.corr().abs().to_numpy(copy=True)      # pandas copy-on-write: .values is read-only
    np.fill_diagonal(c, np.nan)
    c = np.nan_to_num(c, nan=-1.0)               # constant-in-sample inputs have no defined correlation
    corr = pd.DataFrame(c, index=Zs.columns, columns=Zs.columns)
    partner = corr.idxmax(axis=1).where(corr.max(axis=1) >= 0)
    out = pd.DataFrame({
        "univariate_r": uni,
        "coef_sign": np.sign(coef),
        "partner": partner,
        "partner_abs_r": corr.max(axis=1).where(lambda v: v >= 0),
    })
    out["sign_conflict"] = (out["coef_sign"] != 0) & (np.sign(out["univariate_r"]) * out["coef_sign"] < 0)
    return out


# ---------------------------------------------------------------------------
# Joint effects: move raw inputs, let the pipeline recompute every derived feature
# ---------------------------------------------------------------------------

def scenario_delta(prep, X: pd.DataFrame, change) -> np.ndarray:
    """Average change in the model inputs when ``change`` (a function on a copy of the raw rows) is applied."""
    X1 = change(X.copy())
    return (prep.transform(X1) - prep.transform(X)).mean(axis=0)


def joint_odds_ratio(delta: np.ndarray, coef: np.ndarray, boot: np.ndarray, level: float = 0.95) -> dict:
    """Odds ratio of a scenario (sum of all affected coefficients) with a bootstrap CI."""
    d = boot[:, 1:] @ delta
    lo, hi = np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"odds_ratio": float(np.exp(delta @ coef)), "ci_low": float(np.exp(lo)), "ci_high": float(np.exp(hi))}
