"""Project-wide constants: paths, random seed, split ratios and column groups."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TABLE_DIR = REPORTS_DIR / "tables"

TRAIN_FILE = "application_train.csv"
TEST_FILE = "application_test.csv"
DICT_FILE = "HomeCredit_columns_description.csv"

# Shapes stated in the assignment's "Dataset Files & Scale" table.
EXPECTED_SHAPES = {
    TRAIN_FILE: (307_511, 122),
    TEST_FILE: (48_744, 121),
}

SEED = 42
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

# Stratified split proportions (train / validation / test).
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 0.70, 0.15, 0.15

# Missing-value policy.
DROP_MISSING_THRESHOLD = 0.60   # drop a column if > 60 % missing on the training split ...
DROP_EXEMPT = ["OWN_CAR_AGE"]   # ... unless its nulls are structural and handled explicitly

# Sentinel used by the data provider for "not employed" (≈ 1,000 years).
DAYS_EMPLOYED_SENTINEL = 365_243

# Raw DAYS_* columns (negative = days before the application) and their positive replacements.
DAYS_TO_YEARS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
}
DAYS_TO_DAYS = {"DAYS_LAST_PHONE_CHANGE": "DAYS_SINCE_PHONE_CHANGE"}

# Building / apartment descriptors come in three statistically redundant variants.
BUILDING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")

# Monetary columns that receive Winsorization + log1p in the linear-model pipeline.
MONEY_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
WINSOR_LIMITS = (0.01, 0.99)

# Categorical levels rarer than this share of the training split are merged into "Other".
RARE_LEVEL_SHARE = 0.005
