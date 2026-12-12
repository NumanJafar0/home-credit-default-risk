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
| 5. Evaluation & explainability | `notebooks/05_evaluation_explainability.ipynb` | ✅ done |
| 6. Report & slides | `reports/final_report.pdf`, `slides/viva_slides.pdf` | ✅ done |

## Leaderboard

Held-out **test split** (46,127 applicants, scored once). The CV column is 5-fold stratified CV on the
training split. P / R / F1 are for class 1 (default), at the default 0.50 threshold and at the threshold
that maximises F1 on the **validation** split. Log-loss and Brier score are on the test split; for OLS they are
computed on clipped scores. Sorted by test ROC-AUC.

| Model | ROC-AUC CV (mean ± std) | ROC-AUC test | P@0.50 | R@0.50 | F1@0.50 | tuned thr | P@tuned | R@tuned | F1@tuned | Log-loss | Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (extra; leaves=31, lr=0.03, trees=797) | 0.7662 ± 0.0031 | 0.7725 | 0.5946 | 0.0295 | 0.0563 | 0.140 | 0.2409 | 0.4734 | 0.3193 | 0.2418 | 0.0670 |
| Random Forest (n=400, depth=16, leaf=20, mf=sqrt, cw=balanced) | 0.7494 ± 0.0014 | 0.7567 | 0.1813 | 0.6190 | 0.2804 | 0.611 | 0.2420 | 0.4219 | 0.3075 | 0.5337 | 0.1771 |
| Logistic Regression (L2, C=1, class_weight=balanced) | 0.7503 ± 0.0021 | 0.7554 | 0.1635 | 0.6866 | 0.2641 | 0.672 | 0.2440 | 0.4087 | 0.3056 | 0.5886 | 0.2013 |
| Logistic Regression (L1, C=1) | 0.7505 ± 0.0020 | 0.7552 | 0.5493 | 0.0105 | 0.0206 | 0.146 | 0.2390 | 0.4310 | 0.3075 | 0.2470 | 0.0680 |
| Logistic Regression (L2, C=1) | 0.7502 ± 0.0021 | 0.7552 | 0.6000 | 0.0121 | 0.0237 | 0.145 | 0.2373 | 0.4342 | 0.3069 | 0.2470 | 0.0680 |
| Logistic Regression (vanilla, C=1e6) | 0.7502 ± 0.0022 | 0.7551 | 0.5658 | 0.0115 | 0.0226 | 0.148 | 0.2405 | 0.4245 | 0.3071 | 0.2470 | 0.0680 |
| Random Forest (n=400, depth=16, leaf=20, mf=sqrt, cw=None) [comparison] | 0.7476 ± 0.0025 | 0.7529 | 0.0000 | 0.0000 | 0.0000 | 0.141 | 0.2338 | 0.4345 | 0.3040 | 0.2483 | 0.0683 |
| OLS (diagnostic) | 0.7480 ± 0.0020 | 0.7529 | 0.0000 | 0.0000 | 0.0000 | 0.150 | 0.2254 | 0.4581 | 0.3021 | 0.2672 | 0.0689 |
| Decision Tree (depth=10, leaf=1000, cw=balanced) | 0.7261 ± 0.0032 | 0.7307 | 0.1472 | 0.6842 | 0.2423 | 0.668 | 0.2147 | 0.4275 | 0.2859 | 0.5996 | 0.2074 |

* **Best model:** LightGBM (a labelled extra beyond the brief): test ROC-AUC 0.7725, the best F1 at the tuned
  threshold, and the best calibration.
* **Imbalance:** the unweighted models are trained without reweighting, and their threshold is tuned instead.
  The reweighted rows show why: their AUC is the same or only slightly higher, and their tuned F1 is no better,
  but log-loss and Brier are 2–3 times worse.
* **Unlabelled `application_test.csv`:** predictions from the saved LightGBM and L1 pipelines (probability and
  decision at the tuned threshold, per `SK_ID_CURR`) are in `reports/tables/application_test_predictions.csv`.
* **Odds ratios** come from the L1 logistic regression with 200-resample bootstrap CIs. They are in
  `notebooks/05_evaluation_explainability.ipynb` and `reports/tables/p5_*`.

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
pytest -q                  # 19 tests: anti-leakage, CV equivalence, metrics
python reports/build_report.py   # rebuild reports/final_report.pdf (needs Edge or Chrome)
python slides/build_slides.py    # rebuild slides/viva_slides.pdf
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
  evaluate.py       5-fold stratified CV scoring; test metrics and threshold tuning
  models.py         model factories, search spaces, fold-precomputing CV search, per-model checkpoints
  explain.py        odds-ratio units, bootstrap CIs, sign checks, joint effects of collinear families
  plotting.py       shared chart style
reports/
  final_report.pdf  consolidated report (Work Distribution page first)
  build_report.py   rebuilds the report from tables/ and figures/
  figures/      every chart used in the report
  tables/       CSV/JSON outputs (missing taxonomy, outlier summary, split summary, leaderboard, odds ratios, …)
slides/
  viva_slides.pdf   viva presentation (16:9)
  build_slides.py   rebuilds the slides
tests/          anti-leakage, CV-equivalence and metric tests
run_all.py      re-executes every notebook in order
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
| 6. Docs | README, requirements, run script, tests, slides | report assembly, work-distribution page |
