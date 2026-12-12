# Home Credit Default Risk: Leak-Free Credit Default Classification

Data Science course project, FAST-NUCES, Fall 2026.
**Team:** Numan Jafar · Daud Ahsan

We predict whether a loan applicant will have payment difficulties (`TARGET = 1`) or repay on time
(`TARGET = 0`), using the Home Credit `application_train.csv` table (307,511 applications × 122 columns,
8.07 % defaults). The pipeline covers six phases: cleaning, EDA and statistical testing, feature
engineering and imbalance handling, modelling, evaluation and explainability, and documentation. Every
step that learns from data is fitted on training rows only.

## Project status

| Phase | Notebook | Status |
|---|---|---|
| 1. Data cleaning | `notebooks/01_data_cleaning.ipynb` | ✅ done |
| 2. EDA & statistical testing | `notebooks/02_eda_statistical_tests.ipynb` | ✅ done |
| 3. Feature engineering & imbalance | `notebooks/03_feature_engineering_imbalance.ipynb` | ✅ done |
| 4. Modelling | `notebooks/04_modelling.ipynb` | ✅ done |
| 5. Evaluation & explainability | `notebooks/05_evaluation_explainability.ipynb` | ⏳ |
| 6. Report & slides | `reports/`, `slides/` | ⏳ |

## Leaderboard

*Filled in after Phase 5: ROC-AUC (5-fold CV mean ± std and held-out test), class-1 precision, recall
and F1 at the 0.50 and tuned thresholds, log-loss, and Brier score.*

## Setup

Requires **Python 3.12**.

```bash
git clone https://github.com/NumanJafar0/home-credit-default-risk.git
cd home-credit-default-risk
python3.12 -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name hcdr --display-name "Python 3.12 (home-credit)"
```

## Getting the data

The raw CSVs are **not** in this repository (`data/` is git-ignored).

1. Download `home-credit-default-risk.zip` from the course's Google Classroom (GCR).
2. Extract the three CSVs into `data/raw/`:
   ```
   data/raw/application_train.csv               (307,511 × 122)
   data/raw/application_test.csv                (48,744 × 121)
   data/raw/HomeCredit_columns_description.csv
   ```
   The archive also contains `__MACOSX/` and `.DS_Store` entries; they are not needed.
3. `src/data_loader.py` checks both shapes on every load and stops with an error if they differ.

## Reproducing the results

```bash
python run_all.py          # executes every notebook in order, saving outputs in place
python run_all.py 01       # just Phase 1
pytest -q                  # anti-leakage tests
```

Phase 1 writes `data/interim/train_clean.parquet`, `data/interim/application_test_clean.parquet` and
`data/processed/split_indices.parquet`; later phases read these files.

Phase 4 (modelling) takes about 75 minutes from scratch on an 8-core, 16 GB machine. It saves a
checkpoint per model in `models/cache/`, so an interrupted run resumes where it stopped and a re-run with
all checkpoints present takes a few minutes. Delete `models/cache/` to recompute every model.

## Repository layout

```
notebooks/      one notebook per phase, saved with executed outputs
src/            all reusable logic (the notebooks import from here)
  config.py         paths, seed, split ratios, column groups
  data_loader.py    loading, shape checks, dtype downcasting
  cleaning.py       stateless fixes (sentinel, day counts, placeholder levels, missing flags)
  split.py          stratified 70/15/15 train/validation/test split
  missingness.py    missing-value taxonomy (structural / MAR / informative / MCAR-candidate)
  stats_tests.py    chi-square + Cramér's V, Mann-Whitney U + rank-biserial r, correlations, VIF
  transformers.py   fitted steps: HighMissingDropper, Winsorizer, RareCategoryGrouper, FrequencyEncoder
  features.py       12 domain features (row-wise) + evidence-based pruning list
  preprocessing.py  build_preprocessor(): the full leak-free ColumnTransformer pipeline
  evaluate.py       5-fold stratified CV scoring
  models.py         model factories, search spaces, fold-precomputing CV search, per-model checkpoints
  plotting.py       shared chart style
reports/
  figures/      every chart used in the report
  tables/       CSV/JSON outputs (missing taxonomy, outlier summary, split summary, …)
slides/         viva presentation
tests/          anti-leakage tests
data/           (git-ignored) raw/, interim/, processed/
```

## Anti-leakage design

* Only **stateless** rewrites run before the split: the sentinel flag, day-to-year conversion,
  placeholder levels and row-wise missing flags. None of them learn a statistic from the data.
* The **stratified 70/15/15 split** is created once and saved, before any imputer, scaler, encoder,
  winsorizer or resampler is fitted.
* Every fitted step is a scikit-learn transformer inside a `Pipeline`, so cross-validation re-fits it on
  each fold's training rows.
* The validation split is used for threshold selection; the test split is scored once, at the end.

## Work distribution

| Phase | Numan Jafar | Daud Ahsan |
|---|---|---|
| 1. Cleaning | data loading & shape checks, missing-value taxonomy, drop/impute rules, split | sentinel & day-count fixes, rare categories, outlier analysis & Winsorizer |
| 2. EDA | statistical tests, correlations, heatmap, VIF | imbalance analysis, distributions, default-rate charts, insights |
| 3. Features | domain features & ablation evidence | ColumnTransformer, custom transformers, imbalance pipeline |
| 4. Modelling | Decision Tree, Random Forest, LightGBM, CV tuning | OLS diagnostic, Logistic Regression (vanilla / L2 / L1) |
| 5. Evaluation | leaderboard, threshold tuning, ROC/PR curves | odds ratios, error analysis |
| 6. Docs | README, requirements, run script, tests | report assembly, work-distribution page |
