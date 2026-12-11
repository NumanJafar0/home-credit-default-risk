"""Missing-value taxonomy: structural vs. MAR vs. MCAR-candidate, decided from evidence.

Method (run on the training split only)
---------------------------------------
1. Group columns whose null masks are identical (they go missing together, one mechanism).
2. **Structural**: a documented rule says the value cannot exist, and the rule explains
   >= 99 % of the nulls (e.g. OWN_CAR_AGE when FLAG_OWN_CAR == 'N').
3. Otherwise test the group's missing flag against observed variables (age, income type,
   housing type, region rating, own-realty flag, contract type). If any association reaches a
   small effect (Cramér's V or |rank-biserial| >= 0.1), missingness is predictable from observed
   data -> **MAR**.
4. If no observed feature explains it but the flag still shifts the default rate, missingness is
   not independent of the data, so MCAR is rejected ->
   **Informative missingness (not MCAR; possible MNAR)**. This is the
   pattern MNAR would produce, but MNAR (missingness driven by the unseen value itself) cannot be
   proven from observed data.
5. Otherwise -> **MCAR-candidate** ("fail to reject MCAR").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .stats_tests import cramers_v, effect_label, mann_whitney

OBSERVED_CATEGORICAL = [
    "NAME_INCOME_TYPE", "NAME_HOUSING_TYPE", "REGION_RATING_CLIENT",
    "FLAG_OWN_REALTY", "NAME_CONTRACT_TYPE", "DAYS_EMPLOYED_ANOM",
]
OBSERVED_NUMERIC = ["AGE_YEARS"]
MAR_EFFECT = 0.10
STRUCTURAL_COVERAGE = 0.99
# A missing flag whose default rate differs from the present rows by >= 10 % (relative) at p < 0.001
# cannot be MCAR: under MCAR missingness is independent of *every* variable, TARGET included.
TARGET_P, TARGET_RR = 1e-3, 1.10

# Documented "cannot exist" rules: column -> (description, row predicate).
STRUCTURAL_RULES = {
    "OWN_CAR_AGE": ("no car owned (FLAG_OWN_CAR == 'N')", lambda d: d["FLAG_OWN_CAR"] == "N"),
    "OCCUPATION_TYPE": ("no employer (DAYS_EMPLOYED sentinel)", lambda d: d["DAYS_EMPLOYED_ANOM"] == 1),
    "YEARS_EMPLOYED": ("no employer (DAYS_EMPLOYED sentinel)", lambda d: d["DAYS_EMPLOYED_ANOM"] == 1),
}


STRUCTURAL_ACTIONS = {
    "OWN_CAR_AGE": "structural fill: 0 where no car (FLAG_OWN_CAR keeps the meaning)",
    "YEARS_EMPLOYED": "median impute; DAYS_EMPLOYED_ANOM already flags these rows",
}


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    miss = df.isna().sum()
    out = pd.DataFrame({"n_missing": miss, "pct_missing": 100 * miss / n, "dtype": df.dtypes.astype(str)})
    return out[out["n_missing"] > 0].sort_values("pct_missing", ascending=False)


def missing_groups(df: pd.DataFrame, cols) -> dict[str, list[str]]:
    """Map a group label -> columns whose null masks are identical."""
    by_mask: dict[bytes, list[str]] = {}
    for c in cols:
        key = np.packbits(df[c].isna().to_numpy()).tobytes()
        by_mask.setdefault(key, []).append(c)
    groups = {}
    for members in by_mask.values():
        label = members[0] if len(members) == 1 else f"{members[0]} (+{len(members) - 1} others)"
        groups[label] = members
    return groups


def structural_check(df: pd.DataFrame, col: str) -> dict | None:
    if col not in STRUCTURAL_RULES:
        return None
    desc, rule = STRUCTURAL_RULES[col]
    is_null = df[col].isna()
    cond = rule(df)
    return {
        "rule": desc,
        "coverage": (is_null & cond).sum() / max(is_null.sum(), 1),   # share of nulls explained
        "rule_rows_null": (is_null & cond).sum() / max(cond.sum(), 1),  # share of rule rows that are null
    }


def association_evidence(df: pd.DataFrame, flag: pd.Series) -> dict:
    """Strongest association of a missing flag with observed columns, plus its link to TARGET."""
    best_name, best_size = None, 0.0
    for c in OBSERVED_CATEGORICAL:
        if c in df:
            v = cramers_v(flag, df[c].astype("object").fillna("NA"))["cramers_v"]
            if np.nan_to_num(v) > best_size:
                best_name, best_size = c, v
    for c in OBSERVED_NUMERIC:
        if c in df:
            r = abs(mann_whitney(df[c], flag)["rank_biserial"])
            if np.nan_to_num(r) > best_size:
                best_name, best_size = c, r
    tgt = cramers_v(flag, df[config.TARGET])
    rate_missing = df.loc[flag == 1, config.TARGET].mean()
    rate_present = df.loc[flag == 0, config.TARGET].mean()
    return {
        "strongest_observed_link": best_name,
        "observed_effect": best_size,
        "target_cramers_v": tgt["cramers_v"],
        "target_p_value": tgt["p_value"],
        "default_rate_if_missing": rate_missing,
        "default_rate_if_present": rate_present,
    }


def build_taxonomy(train: pd.DataFrame, drop_redundant: list[str]) -> pd.DataFrame:
    """One row per column with any nulls: % missing, group, mechanism, evidence and action."""
    table = missing_table(train.drop(columns=[config.TARGET]))
    groups = missing_groups(train, table.index)
    col_to_group = {c: g for g, members in groups.items() for c in members}

    group_evidence = {}
    for g, members in groups.items():
        flag = train[members[0]].isna().astype(int)
        group_evidence[g] = association_evidence(train, flag)

    rows = []
    for col, r in table.iterrows():
        g = col_to_group[col]
        ev = group_evidence[g]
        st = structural_check(train, col)
        if st is not None and st["coverage"] >= STRUCTURAL_COVERAGE:
            mechanism = "Structural"
            evidence = f"{st['coverage']:.1%} of nulls are '{st['rule']}'"
        elif r["n_missing"] < 30:
            mechanism = "MCAR-candidate"
            evidence = f"only {int(r['n_missing'])} rows; no pattern can be estimated"
        elif ev["observed_effect"] >= MAR_EFFECT:
            mechanism = "MAR"
            evidence = (f"missingness linked to {ev['strongest_observed_link']} "
                        f"({effect_label(ev['observed_effect'])}, {ev['observed_effect']:.2f})")
            if st is not None:
                evidence += f"; {st['coverage']:.1%} of nulls are '{st['rule']}'"
        elif (ev["target_p_value"] < TARGET_P
              and abs(np.log(ev["default_rate_if_missing"] / ev["default_rate_if_present"])) >= np.log(TARGET_RR)):
            mechanism = "Informative missingness (not MCAR; possible MNAR)"
            evidence = (f"no link to observed features (max {ev['observed_effect']:.3f}), but default rate "
                        f"{ev['default_rate_if_missing']:.1%} when missing vs {ev['default_rate_if_present']:.1%} "
                        f"when present; MCAR rejected, possible MNAR")
        else:
            mechanism = "MCAR-candidate"
            evidence = f"no observed link >= {MAR_EFFECT} (max {ev['observed_effect']:.3f}) and no TARGET link"

        is_cat = r["dtype"] in ("category", "object", "str", "string")
        if mechanism == "Structural" and col in STRUCTURAL_ACTIONS:
            action = STRUCTURAL_ACTIONS[col]
        elif col in drop_redundant:
            action = "drop: redundant _MODE/_MEDI twin of an _AVG column"
        elif r["pct_missing"] > 100 * config.DROP_MISSING_THRESHOLD and col not in config.DROP_EXEMPT:
            action = f"drop: > {config.DROP_MISSING_THRESHOLD:.0%} missing"
        elif is_cat:
            action = "impute explicit 'Missing' level"
        else:
            action = "median impute (+ group missing flag)"

        rows.append({
            "column": col, "n_missing": int(r["n_missing"]), "pct_missing": r["pct_missing"],
            "dtype": r["dtype"], "missing_group": g, "mechanism": mechanism, "evidence": evidence,
            "default_rate_if_missing": ev["default_rate_if_missing"],
            "default_rate_if_present": ev["default_rate_if_present"],
            "target_cramers_v": ev["target_cramers_v"], "action": action,
        })
    return pd.DataFrame(rows).set_index("column")
