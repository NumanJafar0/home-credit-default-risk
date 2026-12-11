"""Loading the raw CSVs with shape verification and memory-saving dtype downcasting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink numeric dtypes in place-safe fashion.

    float64 -> float32 (7 significant digits is ample for money and ratios),
    int64 -> the smallest integer type that holds the observed range.
    Object columns are left as strings here; they become ``category`` after cleaning,
    because cleaning replaces some levels.
    """
    out = df.copy()
    for col in out.select_dtypes(include="float64").columns:
        out[col] = out[col].astype(np.float32)
    for col in out.select_dtypes(include="int64").columns:
        out[col] = pd.to_numeric(out[col], downcast="integer")
    return out


def memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024**2


def load_raw(name: str, check_shape: bool = True, do_downcast: bool = True) -> pd.DataFrame:
    """Read one raw CSV from ``data/raw`` and assert it matches the assignment's stated shape."""
    path = config.RAW_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset from GCR and place the CSVs in data/raw/ "
            "(see README)."
        )
    df = pd.read_csv(path, encoding="latin-1" if name == config.DICT_FILE else None)
    if check_shape and name in config.EXPECTED_SHAPES:
        expected = config.EXPECTED_SHAPES[name]
        if df.shape != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {df.shape}")
    return downcast(df) if do_downcast else df


def load_dictionary() -> pd.DataFrame:
    """Official column descriptions, restricted to the application tables."""
    d = load_raw(config.DICT_FILE, check_shape=False, do_downcast=False)
    d = d.loc[d["Table"].str.contains("application", case=False), ["Row", "Description", "Special"]]
    return d.rename(columns={"Row": "column"}).set_index("column")
