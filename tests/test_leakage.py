"""Anti-leakage checks.

Synthetic-data tests always run; the split test runs when the real data is present in data/raw.
"""
import numpy as np
import pandas as pd
import pytest

from src import cleaning, config
from src import split as splitting
from src.transformers import HighMissingDropper, RareCategoryGrouper, Winsorizer

RNG = np.random.default_rng(0)


def _toy(n=1000):
    return pd.DataFrame({
        config.ID_COL: np.arange(n),
        config.TARGET: (RNG.random(n) < 0.08).astype(int),
        "x": RNG.lognormal(10, 1, n),
        "cat": RNG.choice(["a", "b", "c", "rare"], n, p=[0.5, 0.3, 0.198, 0.002]),
    })


def test_split_is_disjoint_complete_and_stratified():
    df = _toy(5000)
    s = splitting.make_split(df)
    summary = splitting.check_split(df, s, tol=0.01)
    assert set(s.unique()) == {"train", "val", "test"}
    assert s.index.is_unique and len(s) == len(df)
    assert abs(summary.loc["train", "share"] - config.TRAIN_SIZE) < 0.01


def test_winsorizer_uses_only_fit_data():
    train, other = _toy(), _toy()
    other["x"] *= 100  # a different distribution must not move the learned bounds
    w = Winsorizer().fit(train[["x"]])
    lower, upper = w.lower_.copy(), w.upper_.copy()
    out = w.transform(other[["x"]])
    assert np.allclose(w.lower_, lower) and np.allclose(w.upper_, upper)
    assert out["x"].max() <= upper[0] + 1e-9


def test_rare_grouper_maps_unseen_levels_to_other():
    train = pd.DataFrame({"cat": ["a"] * 990 + ["b"] * 10})
    g = RareCategoryGrouper(min_share=0.05).fit(train)
    out = g.transform(pd.DataFrame({"cat": ["a", "b", "never_seen", np.nan]}))
    assert out["cat"].tolist()[:3] == ["a", "Other", "Other"]
    assert pd.isna(out["cat"].iloc[3])


def test_dropper_learns_threshold_from_fit_data_only():
    train = pd.DataFrame({"keep": [1.0] * 10, "drop": [np.nan] * 7 + [1.0] * 3})
    other = pd.DataFrame({"keep": [np.nan] * 10, "drop": [1.0] * 10})
    d = HighMissingDropper(threshold=0.6).fit(train)
    assert d.transform(other).columns.tolist() == ["keep"]


def test_stateless_cleaning_is_row_independent():
    """Cleaning a subset must give the same rows as cleaning everything (no learned statistics)."""
    raw = pd.DataFrame({
        "DAYS_EMPLOYED": [-100, 365243, -2000], "DAYS_BIRTH": [-10000, -20000, -15000],
        "DAYS_ID_PUBLISH": [-1, -2, -3], "DAYS_REGISTRATION": [-5, -6, -7],
        "DAYS_LAST_PHONE_CHANGE": [-10, 0, -30], "CODE_GENDER": ["F", "XNA", "M"],
        "NAME_FAMILY_STATUS": ["Married", "Unknown", "Single"], "ORGANIZATION_TYPE": ["X", "XNA", "Y"],
        "FLAG_OWN_CAR": ["N", "Y", "Y"], "OWN_CAR_AGE": [np.nan, 5.0, np.nan],
        "EXT_SOURCE_1": [0.1, np.nan, 0.3], "EXT_SOURCE_2": [0.1, 0.2, 0.3], "EXT_SOURCE_3": [np.nan] * 3,
        **{c: [0.0, np.nan, 1.0] for c in cleaning.BUREAU_REQ_COLS + cleaning.SOCIAL_CIRCLE_COLS},
        "APARTMENTS_AVG": [np.nan, 0.1, np.nan],
    })
    full = cleaning.clean(raw).astype("object")
    part = cleaning.clean(raw.iloc[[1]]).astype("object")
    pd.testing.assert_frame_equal(full.iloc[[1]], part, check_dtype=False)
    assert full.loc[1, "DAYS_EMPLOYED_ANOM"] == 1 and pd.isna(full.loc[1, "YEARS_EMPLOYED"])
    assert full.loc[0, "OWN_CAR_AGE"] == 0 and pd.isna(full.loc[2, "OWN_CAR_AGE"])


@pytest.mark.skipif(not splitting.SPLIT_FILE.exists(), reason="saved split not generated yet")
def test_saved_split_matches_data():
    s = splitting.load_split()
    assert s.index.is_unique
    assert len(s) == config.EXPECTED_SHAPES[config.TRAIN_FILE][0]
    shares = s.value_counts(normalize=True)
    expected = pd.Series({"train": config.TRAIN_SIZE, "val": config.VAL_SIZE, "test": config.TEST_SIZE})
    assert np.allclose(shares.reindex(expected.index), expected, atol=0.001)


# ---------------------------------------------------------------------------
# Phase 3: engineered features and the preprocessing pipeline
# ---------------------------------------------------------------------------
_CLEAN = config.INTERIM_DIR / "train_clean.parquet"


@pytest.fixture(scope="module")
def sample():
    if not _CLEAN.exists():
        pytest.skip("cleaned data not generated yet")
    df = pd.read_parquet(_CLEAN).sample(6000, random_state=0).reset_index(drop=True)
    return df.drop(columns=[config.TARGET]), df[config.TARGET]


def test_domain_features_are_row_independent(sample):
    from src.features import DomainFeatures
    X, _ = sample
    full = DomainFeatures().fit_transform(X)
    part = DomainFeatures().fit_transform(X.iloc[[5]])
    pd.testing.assert_frame_equal(full.iloc[[5]], part)


def test_preprocessor_transform_does_not_depend_on_other_rows(sample):
    """Once fitted, a row's encoding must not change with the rows it is transformed alongside."""
    from src.preprocessing import build_preprocessor
    X, y = sample
    prep = build_preprocessor("linear").fit(X.iloc[:4000], y.iloc[:4000])
    batch = prep.transform(X.iloc[4000:])
    single = prep.transform(X.iloc[[4000]])
    np.testing.assert_allclose(batch[[0]], single, rtol=1e-6)


def test_prune_and_gender_switches(sample):
    from src.preprocessing import build_preprocessor
    X, y = sample
    pruned = build_preprocessor("tree").fit(X, y).get_feature_names_out()
    unpruned = build_preprocessor("tree", prune=False).fit(X, y).get_feature_names_out()
    no_gender = build_preprocessor("tree", drop_gender=True).fit(X, y).get_feature_names_out()
    assert "AMT_GOODS_PRICE" not in pruned and "AMT_GOODS_PRICE" in unpruned
    assert "AMT_CREDIT" in pruned and "GOODS_CREDIT_RATIO" in pruned
    assert not any(n.startswith("CODE_GENDER") for n in no_gender)
