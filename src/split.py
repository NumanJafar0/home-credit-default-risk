"""Stratified train / validation / test split, done once and persisted as row IDs."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

SPLIT_FILE = config.PROCESSED_DIR / "split_indices.parquet"


def make_split(df: pd.DataFrame, seed: int = config.SEED) -> pd.Series:
    """Return a Series (index = SK_ID_CURR) with values 'train' / 'val' / 'test'.

    Two stratified cuts: first hold out the test share, then carve validation out of the rest
    so that the final proportions are TRAIN_SIZE / VAL_SIZE / TEST_SIZE.
    """
    ids, y = df[config.ID_COL], df[config.TARGET]
    rest_ids, test_ids, rest_y, _ = train_test_split(
        ids, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed
    )
    val_share_of_rest = config.VAL_SIZE / (config.TRAIN_SIZE + config.VAL_SIZE)
    train_ids, val_ids = train_test_split(
        rest_ids, test_size=val_share_of_rest, stratify=rest_y, random_state=seed
    )
    split = pd.concat([
        pd.Series("train", index=train_ids.values),
        pd.Series("val", index=val_ids.values),
        pd.Series("test", index=test_ids.values),
    ]).rename("split")
    split.index.name = config.ID_COL
    return split.loc[ids.values]


def check_split(df: pd.DataFrame, split: pd.Series, tol: float = 0.001) -> pd.DataFrame:
    """Assert the three parts are disjoint, complete and share the same default rate."""
    assert split.index.is_unique, "an applicant appears in more than one split"
    assert len(split) == len(df), "split does not cover every row"
    y = df.set_index(config.ID_COL)[config.TARGET].loc[split.index]
    summary = (
        pd.DataFrame({"split": split.values, "y": y.values})
        .groupby("split")["y"].agg(rows="size", defaults="sum", default_rate="mean")
        .loc[["train", "val", "test"]]
    )
    summary["share"] = summary["rows"] / summary["rows"].sum()
    overall = y.mean()
    assert (summary["default_rate"] - overall).abs().max() < tol, "stratification failed"
    return summary


def save_split(split: pd.Series) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split.to_frame().to_parquet(SPLIT_FILE)


def load_split() -> pd.Series:
    return pd.read_parquet(SPLIT_FILE)["split"]
