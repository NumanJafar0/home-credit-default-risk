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
