"""Hypothesis tests paired with effect sizes.

With ~200k rows almost every p-value is tiny, so each test also returns an effect size
(Cramér's V for categorical association, rank-biserial r for Mann-Whitney U) and decisions
are based on the effect size, not significance alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def cramers_v(x: pd.Series, y: pd.Series) -> dict:
    """Chi-square test of independence between two categorical variables + Cramér's V."""
    table = pd.crosstab(x, y)
    if min(table.shape) < 2:
        return {"chi2": np.nan, "p_value": np.nan, "dof": 0, "cramers_v": np.nan}
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"chi2": chi2, "p_value": p, "dof": dof, "cramers_v": v}


def mann_whitney(values: pd.Series, group: pd.Series) -> dict:
    """Mann-Whitney U between group==1 and group==0, with signed rank-biserial correlation.

    r > 0 means values tend to be larger in group 1.
    """
    v = pd.Series(values).astype(float)
    g = pd.Series(group).astype(bool)
    mask = v.notna()
    a, b = v[mask & g], v[mask & ~g]
    if len(a) == 0 or len(b) == 0:
        return {"U": np.nan, "p_value": np.nan, "rank_biserial": np.nan}
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2 * u / (len(a) * len(b)) - 1
    return {"U": u, "p_value": p, "rank_biserial": r}


def effect_label(size: float) -> str:
    """Cohen-style magnitude labels for |V| or |r|."""
    s = abs(size)
    if np.isnan(s):
        return "n/a"
    if s < 0.1:
        return "negligible"
    if s < 0.3:
        return "small"
    if s < 0.5:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Batch helpers used in Phase 2
# ---------------------------------------------------------------------------

def split_feature_types(df: pd.DataFrame, exclude=()) -> tuple[list[str], list[str]]:
    """Categorical = category dtype or binary (<= 2 distinct values); numeric = the rest."""
    cats, nums = [], []
    for c in df.columns:
        if c in exclude:
            continue
        if isinstance(df[c].dtype, pd.CategoricalDtype) or df[c].nunique(dropna=True) <= 2:
            cats.append(c)
        else:
            nums.append(c)
    return cats, nums


def categorical_tests(df: pd.DataFrame, cols, target: str, alpha: float = 0.05,
                      min_level_n: int = 500) -> pd.DataFrame:
    """Chi-square test of independence with TARGET for each column; Bonferroni-adjusted.

    With an 8 % base rate Cramér's V is compressed towards 0 even for useful features, so the
    spread of default rates across levels (levels with >= ``min_level_n`` rows, for stability) is
    reported as a practical effect size: ``rate_ratio`` = riskiest level / safest level.
    """
    rows = []
    for c in cols:
        x = df[c].astype("object").fillna("Missing")
        res = cramers_v(x, df[target])
        g = df.groupby(x, observed=True)[target].agg(["mean", "size"])
        g = g[g["size"] >= min_level_n]
        lo, hi = (g["mean"].min(), g["mean"].max()) if len(g) else (np.nan, np.nan)
        rows.append({"feature": c, "levels": x.nunique(), **res,
                     "min_level_default": lo, "max_level_default": hi,
                     "rate_ratio": hi / lo if lo and lo > 0 else np.nan})
    out = pd.DataFrame(rows).set_index("feature")
    out["p_bonferroni"] = np.minimum(out["p_value"] * len(out), 1.0)
    out["significant"] = out["p_bonferroni"] < alpha
    out["effect"] = out["cramers_v"].map(effect_label)
    return out.sort_values("cramers_v", ascending=False)


def numeric_tests(df: pd.DataFrame, cols, target: str, alpha: float = 0.05) -> pd.DataFrame:
    """Mann-Whitney U (primary) and Welch t-test (reference) of each feature, defaulters vs. repayers.

    ``auc_univariate`` = U / (n1 * n0): the probability that a random defaulter has a higher value than a
    random repayer. 0.5 = no signal; values below 0.5 mean "higher value, lower risk".
    """
    g = df[target].astype(bool)
    rows = []
    for c in cols:
        v = df[c].astype(float)
        mw = mann_whitney(v, g)
        a, b = v[g].dropna(), v[~g].dropna()
        t, p_t = stats.ttest_ind(a, b, equal_var=False)
        rows.append({"feature": c, "median_default": a.median(), "median_repaid": b.median(),
                     "U": mw["U"], "p_value": mw["p_value"], "rank_biserial": mw["rank_biserial"],
                     "auc_univariate": (mw["rank_biserial"] + 1) / 2, "welch_t": t, "welch_p": p_t})
    out = pd.DataFrame(rows).set_index("feature")
    out["p_bonferroni"] = np.minimum(out["p_value"] * len(out), 1.0)
    out["significant"] = out["p_bonferroni"] < alpha
    out["effect"] = out["rank_biserial"].map(effect_label)
    return out.reindex(out["rank_biserial"].abs().sort_values(ascending=False).index)


def target_correlations(df: pd.DataFrame, cols, target: str) -> pd.DataFrame:
    """Pearson (= point-biserial for a binary target) and Spearman correlation with TARGET."""
    X = df[cols].astype(float)
    y = df[target].astype(float)
    out = pd.DataFrame({
        "pearson_r": X.corrwith(y),
        "spearman_rho": X.rank().corrwith(y.rank()),
        "pct_missing": 100 * X.isna().mean(),
    })
    return out.sort_values("pearson_r", ascending=False)


def high_corr_pairs(df: pd.DataFrame, cols, threshold: float = 0.8) -> pd.DataFrame:
    corr = df[cols].astype(float).corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("pearson_r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "pearson_r"]
    pairs = pairs[pairs["pearson_r"].abs() >= threshold]
    return pairs.reindex(pairs["pearson_r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def vif_table(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Variance inflation factors after median imputation.

    VIF_j = 1 / (1 - R²_j), where R²_j comes from regressing feature j on all the others. This equals the
    j-th diagonal element of the inverse correlation matrix, which is how it is computed here
    (one matrix inversion instead of one regression per feature).
    """
    X = df[cols].astype(float)
    X = X.fillna(X.median())
    corr = np.corrcoef(X.to_numpy(), rowvar=False)
    vif = np.diag(np.linalg.pinv(corr))
    out = pd.DataFrame({"VIF": vif, "R2_on_others": 1 - 1 / vif}, index=cols)
    return out.sort_values("VIF", ascending=False)


def wilson_ci(successes, n, z: float = 1.96):
    """95 % Wilson score interval for a proportion (well-behaved for small n and rates near 0)."""
    successes, n = np.asarray(successes, float), np.asarray(n, float)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half
