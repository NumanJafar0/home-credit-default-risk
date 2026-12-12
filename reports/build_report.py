"""Build the consolidated PDF report from the saved tables and figures.

Usage:  python reports/build_report.py
Writes reports/final_report.pdf (via headless Microsoft Edge or Chrome). Every number in the
tables below is read from reports/tables/, produced by the phase notebooks.
"""
import html
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
REPO_URL = "https://github.com/NumanJafar0/home-credit-default-risk"

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm;
        @bottom-center { content: "Page " counter(page) " of " counter(pages); font: 8pt 'Segoe UI', Arial, sans-serif; color: #777; } }
* { box-sizing: border-box; }
body { font: 9.6pt/1.42 'Segoe UI', Arial, sans-serif; color: #1d1d1f; margin: 0; }
h1 { font-size: 19pt; margin: 0 0 4pt; }
h2 { font-size: 13.5pt; margin: 14pt 0 5pt; padding-bottom: 3pt; border-bottom: 1.5px solid #2a6fdb; break-after: avoid; }
h3 { font-size: 10.8pt; margin: 10pt 0 3pt; break-after: avoid; }
p { margin: 3pt 0 6pt; }
ul { margin: 2pt 0 6pt; padding-left: 16pt; } li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 8pt; font-size: 8.4pt; break-inside: avoid; }
th, td { border: 1px solid #c9ccd1; padding: 3pt 4pt; vertical-align: top; text-align: left; }
th { background: #eef2f8; font-weight: 600; }
td.n, th.n { text-align: right; white-space: nowrap; }
table.lb { font-size: 7.3pt; } table.lb td, table.lb th { padding: 2.5pt 3pt; }
tr.best td { background: #f3f8ee; font-weight: 600; }
figure { margin: 6pt 0 10pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 105mm; }
figure.tall img { max-height: 150mm; }
figcaption { font-size: 8.2pt; color: #555; margin-top: 2pt; text-align: left; }
.page { break-before: page; }
.title-band { border-bottom: 3px solid #2a6fdb; padding-bottom: 8pt; margin-bottom: 10pt; }
.meta { color: #444; font-size: 9.4pt; }
.note { background: #f6f7f9; border-left: 3px solid #2a6fdb; padding: 5pt 8pt; margin: 6pt 0 8pt; }
.toc li { margin: 1.5pt 0; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f3f5; padding: 0 2pt; }
"""


def esc(x):
    return html.escape(str(x))


def table(df, num_cols=(), cls="", best_first=False):
    head = "".join(f'<th class="{"n" if c in num_cols else ""}">{esc(c)}</th>' for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        tds = "".join(f'<td class="{"n" if c in num_cols else ""}">{esc(r[c])}</td>' for c in df.columns)
        rows.append(f'<tr class="{"best" if best_first and i == 0 else ""}">{tds}</tr>')
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def fig(name, caption, cls=""):
    return f'<figure class="{cls}"><img src="figures/{name}.png"><figcaption>{caption}</figcaption></figure>'


def leaderboard():
    lb = pd.read_csv(TABLES / "p5_leaderboard.csv")
    f4 = lambda v: f"{v:.4f}"
    out = pd.DataFrame({
        "Model (algorithm; imbalance / regularisation)": lb["Model"],
        "ROC-AUC CV (mean ± std)": lb["ROC-AUC CV (mean ± std)"],
        "ROC-AUC test": lb["ROC-AUC test"].map(f4),
        "P @0.50": lb["P@0.50"].map(f4), "R @0.50": lb["R@0.50"].map(f4), "F1 @0.50": lb["F1@0.50"].map(f4),
        "Tuned thr.": lb["tuned thr"].map(lambda v: f"{v:.3f}"),
        "P @tuned": lb["P@tuned"].map(f4), "R @tuned": lb["R@tuned"].map(f4), "F1 @tuned": lb["F1@tuned"].map(f4),
        "Log-loss": lb["Log-loss"].map(f4), "Brier": lb["Brier"].map(f4),
    })
    return table(out, num_cols=list(out.columns[1:]), cls="lb", best_first=True)


def work_distribution():
    rows = [
        ("1. Data cleaning",
         "Data loading and shape checks; missing-value taxonomy (MCAR / MAR / structural); drop-vs-impute rules and missing flags; stratified 70/15/15 split",
         "DAYS_EMPLOYED sentinel flag and day-count conversion; placeholder and rare categories; income/credit outlier analysis and Winsorizer"),
        ("2. EDA & statistical testing",
         "Chi-square + Cramér's V and Mann-Whitney U + effect sizes; correlation ranking and heatmap; VIF audit",
         "Target imbalance and accuracy-paradox analysis; KDE distributions; default-rate charts with counts; written insights"),
        ("3. Feature engineering & imbalance",
         "12 domain features, univariate evidence and CV ablation; feature table",
         "ColumnTransformer and custom transformers (winsorize, rare grouping, target encoding); imbalance strategy comparison"),
        ("4. Modelling",
         "Decision Tree (depth-3 rules), Random Forest, LightGBM; fold-precomputing CV tuning with per-model checkpoints",
         "OLS diagnostic (out-of-range, heteroscedasticity, outlier sensitivity); Logistic Regression vanilla / L2 (shrinkage) / L1 (sparsity) / class-weighted"),
        ("5. Evaluation & explainability",
         "Leaderboard, validation threshold tuning, combined ROC / PR curves, calibration",
         "Odds ratios with bootstrap CIs and sign checks, joint effects, error analysis and risk deciles"),
        ("6. Documentation",
         "README, pinned requirements, run_all.py, tests, slides",
         "Report assembly and this Work Distribution page"),
    ]
    df = pd.DataFrame(rows, columns=["Phase", "Numan Jafar", "Daud Ahsan"])
    return table(df)


def app_test_section():
    pr = pd.read_csv(TABLES / "application_test_predictions.csv")
    dr = pd.read_csv(TABLES / "application_test_drift.csv", index_col=0)
    lb = pd.read_csv(TABLES / "p5_leaderboard.csv").set_index("key")
    n = len(pr)
    cuts = [0, 0.05, 0.10, lb.loc["lgbm", "tuned thr"], 0.20, 0.30, 1.0001]
    names = ["< 5 %", "5–10 %", f"10 % – {cuts[3]:.1%} (below threshold)", f"{cuts[3]:.1%} – 20 %", "20–30 %", "≥ 30 %"]
    band = pd.cut(pr["p_default_lgbm"], cuts, right=False, labels=names).value_counts().reindex(names)
    flag = {k: (int(pr[f"flag_{k}"].sum()), pr[f"flag_{k}"].mean()) for k in ("lgbm", "lr_l1")}
    t = pd.DataFrame({"LightGBM predicted P(default)": names, "Applicants": band.map("{:,}".format).to_numpy(),
                      "Share": (band / n * 100).map(lambda v: f"{v:.1f} %").to_numpy(),
                      "Decision": ["approve"] * 3 + ["flag for review"] * 3})
    agree = (pr.flag_lgbm == pr.flag_lr_l1).mean()
    ct = dr.loc["NAME_CONTRACT_TYPE (revolving share)"]
    e1 = dr.loc["EXT_SOURCE_1"]
    return f"""
<h3>8.1 Scoring the unlabelled <code>application_test.csv</code></h3>
<p>The saved LightGBM and L1 pipelines scored all {n:,} applicants in the unlabelled file. Nothing was refitted on
this file, and each model used its own threshold tuned on validation.</p>
<ul>
<li><b>LightGBM</b> flags <b>{flag['lgbm'][0]:,} applicants ({flag['lgbm'][1]:.1%})</b> at {lb.loc['lgbm', 'tuned thr']:.3f}.</li>
<li><b>L1 logistic regression</b> flags {flag['lr_l1'][0]:,} ({flag['lr_l1'][1]:.1%}) at {lb.loc['lr_l1', 'tuned thr']:.3f}.</li>
<li>The two models agree on {agree:.1%} of decisions.</li>
<li>Mean predicted risk is {pr.p_default_lgbm.mean():.1%}, against 8.07 % in the labelled data.</li>
</ul>
<p><b>Drift check.</b> The score distribution is stable: the population stability index (PSI) against the held-out
test split's risk deciles is {dr.loc['LightGBM score (risk deciles)', 'PSI']:.3f}. As a guide, a PSI below 0.10 is stable,
0.10–0.25 a moderate shift and above 0.25 a large shift. On the inputs:</p>
<ul>
<li>the external scores, amounts, age and employment length all stay below 0.10;</li>
<li>the one clear shift is the loan mix: revolving loans are {ct['median (train)']:.1%} of training applications but only
{ct['median (application_test)']:.1%} of this file (PSI {ct['PSI']:.2f});</li>
<li><code>EXT_SOURCE_1</code> is missing less often ({e1['missing (application_test)']:.0%} vs {e1['missing (train)']:.0%}).</li>
</ul>
<p>Predictions are in <code>reports/tables/application_test_predictions.csv</code>: <code>SK_ID_CURR</code>, then each model's
probability and decision.</p>
{table(t, num_cols=["Applicants", "Share"])}
"""


def body():
    lb = pd.read_csv(TABLES / "p5_leaderboard.csv").set_index("key")
    rules = pd.read_csv(TABLES / "p4_dt_depth3_rules.csv")
    rules_t = pd.DataFrame({"Rule (depth-3 tree)": rules["rule"],
                            "Share of applicants": (rules["share"] * 100).map(lambda v: f"{v:.1f} %"),
                            "Default rate": (rules["default rate"] * 100).map(lambda v: f"{v:.1f} %")})
    joint = pd.read_csv(TABLES / "p5_joint_odds_ratios.csv", index_col=0)
    joint_t = pd.DataFrame({"Scenario (raw inputs changed, all derived features recomputed)": joint.index,
                            "Odds ratio": joint["odds_ratio"].map(lambda v: f"{v:.3f}"),
                            "95 % bootstrap CI": [f"{a:.3f} – {b:.3f}" for a, b in zip(joint.ci_low, joint.ci_high)]})
    ors = pd.read_csv(TABLES / "p5_odds_ratios_interpretable.csv", index_col=0).sort_values("odds_ratio")
    ors_t = pd.DataFrame({"Input": ors.index, "Unit of change": ors["unit"],
                          "Odds ratio": ors["odds_ratio"].map(lambda v: f"{v:.3f}"),
                          "95 % CI": [f"{a:.2f} – {b:.2f}" for a, b in zip(ors.ci_low, ors.ci_high)]})
    dec = pd.read_csv(TABLES / "p5_risk_deciles.csv", index_col=0)
    dec_t = pd.DataFrame({"Decile": dec.index, "Applicants": dec["applicants"].map("{:,}".format),
                          "Mean predicted": (dec["mean_predicted"] * 100).map(lambda v: f"{v:.1f} %"),
                          "Observed default": (dec["observed"] * 100).map(lambda v: f"{v:.1f} %"),
                          "Flagged at 0.140": (dec["flagged"] * 100).map(lambda v: f"{v:.0f} %"),
                          "Share of all defaulters": (dec["share of all defaulters"] * 100).map(lambda v: f"{v:.1f} %")})
    g = lb.loc["lgbm"]
    return f"""
<div class="title-band">
  <h1>Home Credit Default Risk: a Leak-Free Credit Default Classifier</h1>
  <div class="meta">Data Science course project · FAST-NUCES, Department of Software Engineering · Fall 2026<br>
  Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud · Team: <b>Numan Jafar</b>, <b>Daud Ahsan</b><br>
  Repository: {REPO_URL}</div>
</div>

<h2>Work Distribution</h2>
<p>Each phase was split between the two members as below. Both members reviewed every phase, and both can
explain the whole pipeline for the viva.</p>
{work_distribution()}
<div class="note"><b>Final result.</b> Best model: LightGBM (labelled extra), test ROC-AUC <b>{g['ROC-AUC test']:.4f}</b>
(5-fold CV {g['ROC-AUC CV (mean ± std)']}). Best required model on the test split: Random Forest (balanced), {lb.loc['rf','ROC-AUC test']:.4f};
the L1 logistic regression scores {lb.loc['lr_l1','ROC-AUC test']:.4f} with well-calibrated probabilities.
At the threshold tuned on validation (0.140) LightGBM catches 47 % of defaulters while flagging 13 % of good customers.</div>

<h3>Contents</h3>
<ol class="toc">
<li>Problem, data and leak-free design</li><li>Phase 1: Data cleaning</li><li>Phase 2: EDA and statistical testing</li>
<li>Phase 3: Feature engineering, encoding and class imbalance</li><li>Phase 4: Classification modelling</li>
<li>Phase 5: Evaluation and threshold optimisation (model comparison table)</li><li>Phase 5: Explainability (odds ratios)</li>
<li>Phase 5: Error analysis</li><li>Phase 6: Repository and reproducibility</li><li>Conclusions and limitations</li>
</ol>

<h2 class="page">1. Problem, data and leak-free design</h2>
<p>The task is binary classification: predict whether a loan applicant will have payment difficulties
(<code>TARGET = 1</code>) or repay on time (<code>TARGET = 0</code>). Approving a defaulter causes a loss; rejecting
a reliable borrower loses business and denies credit. The model therefore has to rank applicants by risk and
support a transparent accept/review decision.</p>
<table><tr><th>File (from GCR)</th><th class="n">Rows</th><th class="n">Columns</th><th>Use</th></tr>
<tr><td><code>application_train.csv</code></td><td class="n">307,511</td><td class="n">122</td><td>training, CV and test (has TARGET; 8.07 % defaults)</td></tr>
<tr><td><code>application_test.csv</code></td><td class="n">48,744</td><td class="n">121</td><td>unlabelled; cleaned with the same stateless rules</td></tr>
<tr><td><code>HomeCredit_columns_description.csv</code></td><td class="n">219</td><td class="n">5</td><td>data dictionary</td></tr></table>
<p>Both shapes are asserted on every load. <b>Leak-free design:</b></p>
<ul>
<li>Only <i>stateless</i>, row-wise rewrites run before the split (sentinel flag, day-count conversion, placeholder levels, missing flags).</li>
<li>A <b>stratified 70/15/15 split</b> (215,257 / 46,127 / 46,127 rows, default rate 8.07 % in each) is created once and saved before any imputer, scaler, encoder or resampler is fitted.</li>
<li>Every fitted step lives inside a scikit-learn <code>Pipeline</code>, so cross-validation re-fits it on each fold's training rows. All tuning uses 5-fold stratified CV on the training split.</li>
<li>The <b>validation</b> split is used only to choose decision thresholds; the <b>test</b> split is scored once, at the end.</li>
</ul>

<h2>2. Phase 1: Data cleaning</h2>
<table><tr><th>Issue found</th><th>Evidence (training split)</th><th>Resolution</th></tr>
<tr><td><code>DAYS_EMPLOYED = 365243</code> sentinel</td><td>55,374 rows (18.0 %), all pensioners/unemployed; identical to <code>ORGANIZATION_TYPE = 'XNA'</code>; default 5.4 % vs 8.7 %</td><td><code>DAYS_EMPLOYED_ANOM</code> flag, sentinel → NaN; 'XNA' employer → 'No employer'</td></tr>
<tr><td>Negative day counts</td><td>all <code>DAYS_*</code> ≤ 0</td><td>converted to positive years (<code>AGE_YEARS</code>, <code>YEARS_EMPLOYED</code>, …)</td></tr>
<tr><td>Placeholder levels</td><td><code>CODE_GENDER 'XNA'</code> 4 rows, <code>NAME_FAMILY_STATUS 'Unknown'</code> 2 rows</td><td>→ NaN, imputed in-pipeline</td></tr>
<tr><td>Missing values</td><td>70 columns; 17 above 60 %. Taxonomy: 2 structural, 55 MAR, 7 informative (not MCAR), 6 MCAR-candidates</td><td>structural nulls filled with their meaning (no car → car age 0); missing-indicator flags; median/mode imputation in-pipeline</td></tr>
<tr><td>Redundant building columns</td><td>28 <code>_MODE</code>/<code>_MEDI</code> twins, r ≥ 0.96 with the <code>_AVG</code> column</td><td>dropped</td></tr>
<tr><td>Extreme missingness</td><td>6 more building columns above 60 % missing</td><td>dropped by a 60 % rule fitted inside the pipeline</td></tr>
<tr><td>Informative missingness</td><td>group missing flags move the default rate from 4.0 % to 10.4 %</td><td>6 group flags kept as features</td></tr>
<tr><td>Income / credit outliers</td><td>income max 117 M = 248 × p99, skew 360</td><td>Winsorize at 1–99 % (fitted on train) + log1p for linear models; raw values for trees</td></tr>
<tr><td>Rare categories</td><td>29 of 58 <code>ORGANIZATION_TYPE</code> levels below 0.5 %</td><td>merged into 'Other' (fitted on train)</td></tr></table>
<p><b>Why 60 %:</b> above that, more than half of every column is invented by imputation, while the
building-information block is already represented by its <code>_AVG</code> columns and a missing flag.</p>
{fig("p1_missing_by_column", "Figure 1. Missing share per column, coloured by mechanism; the dashed line is the 60 % drop rule.", "tall")}
{fig("p1_days_employed_sentinel", "Figure 2. The DAYS_EMPLOYED sentinel: 18 % of applicants, all pensioners or unemployed, with a lower default rate.")}
{fig("p1_outliers_income_credit", "Figure 3. Income and credit outliers before and after winsorizing and log1p.")}

<h2 class="page">3. Phase 2: EDA and statistical testing</h2>
<h3>3.1 Target imbalance: why accuracy is invalid</h3>
<p>With a default rate π = 0.0807, the trivial "approve everyone" classifier has accuracy
(TP + TN) / N = (0 + (1 − π)N) / N = 1 − π = <b>91.9 %</b> and recall 0 for defaulters. A useful model that
catches half of the defaulters at a 10 % false-positive rate scores <i>lower</i> accuracy (86.7 %). Accuracy
rewards ignoring the minority class, so the primary metric is <b>ROC-AUC</b>, supported by PR-AUC, class-1
precision / recall / F1, log-loss and Brier score.</p>
{fig("p2_target_imbalance", "Figure 4. Class split: 91.9 % repaid, 8.1 % defaulted.")}
<h3>3.2 Risk drivers</h3>
<table><tr><th>Finding</th><th>Evidence (training split)</th><th>Carried into</th></tr>
<tr><td>External scores dominate</td><td><code>EXT_SOURCE_1–3</code> are the strongest correlates (r = −0.15 to −0.18); default falls from 22.8 % in the worst decile to 2.1 % in the best</td><td>mean / geometric mean / std features</td></tr>
<tr><td>Age and job stability</td><td>default 12.2 % (≤ 25 years) → 4.9 % (60+); &lt; 2 years employed ≈ 11 % vs 4.3 % (20+ years)</td><td>kept continuous; employment/age ratio</td></tr>
<tr><td>Raw amounts are weak</td><td>income, credit and annuity distributions overlap (annuity Mann-Whitney p = 0.78)</td><td>affordability ratios</td></tr>
<tr><td>Occupation / employer</td><td>3.4× and 3.6× spread in default rate; 58 employer levels</td><td>smoothed, cross-fitted target encoding</td></tr>
<tr><td>Significance ≠ importance</td><td>65 of 92 tests significant after Bonferroni, only 8 with at least a small effect size</td><td>effect sizes, not p-values, drive decisions</td></tr>
<tr><td>Multicollinearity</td><td>VIF ≈ 300 (social-circle counts), ≈ 39 (credit vs goods price), ≈ 11 (region ratings); <code>FLAG_EMP_PHONE</code> ≡ 1 − <code>DAYS_EMPLOYED_ANOM</code></td><td>pruning, ratios, L2 shrinkage demo</td></tr>
<tr><td>No leakage signal</td><td>max |r| with TARGET = 0.18</td><td>—</td></tr></table>
{fig("p2_target_correlations", "Figure 5. Top positive and negative correlations with TARGET.")}
{fig("p2_correlation_heatmap", "Figure 6. Correlation heatmap of the main numeric features.", "tall")}
{fig("p2_kde_continuous", "Figure 7. Distributions of key continuous features by class.")}
{fig("p2_default_rate_categorical", "Figure 8. Default rate by category, with sample counts.")}
{fig("p2_effect_sizes", "Figure 9. Effect sizes (Cramér's V, rank-biserial r) of the statistical tests.")}

<h2 class="page">4. Phase 3: Feature engineering, encoding and class imbalance</h2>
<h3>4.1 Domain features (12)</h3>
<table><tr><th>Feature</th><th>Formula</th><th>Rationale</th></tr>
<tr><td><code>CREDIT_INCOME_RATIO</code></td><td>credit / income</td><td>leverage: loan size in years of income</td></tr>
<tr><td><code>ANNUITY_INCOME_RATIO</code></td><td>annuity / income</td><td>payment-to-income (debt-service) ratio</td></tr>
<tr><td><code>CREDIT_TERM</code></td><td>annuity / credit</td><td>repayment speed (≈ 1 / term)</td></tr>
<tr><td><code>GOODS_CREDIT_RATIO</code></td><td>goods price / credit</td><td>loan-to-value proxy; &lt; 1 = financing beyond the purchase</td></tr>
<tr><td><code>DAYS_EMPLOYED_PERCENT</code></td><td>years employed / age</td><td>job stability relative to life stage</td></tr>
<tr><td><code>INCOME_PER_PERSON</code></td><td>income / family members</td><td>disposable income per household member</td></tr>
<tr><td><code>EXT_SOURCE_MEAN</code>, <code>_GEOMEAN</code>, <code>_STD</code>, <code>_NAN_COUNT</code></td><td>over available external scores</td><td>consensus, multiplicative score, disagreement, thin file. The geometric mean replaces the plain product, which is missing for 64 % of rows</td></tr>
<tr><td><code>DOC_COUNT</code></td><td>sum of document flags</td><td>paperwork supplied</td></tr>
<tr><td><code>BUREAU_REQ_TOTAL</code></td><td>sum of bureau enquiries</td><td>credit-seeking behaviour</td></tr></table>
<p>The strongest new feature, <code>EXT_SOURCE_MEAN</code>, reaches a univariate AUC of 0.715 against 0.680 for the
best single score. A 5-fold CV ablation on the training split shows the features help both model families in
5/5 folds: logistic regression +0.0026 AUC, LightGBM +0.0072. <code>CREDIT_INCOME_RATIO</code> has a univariate AUC
of 0.500 but an inverted-U default curve (6.8 % → 9.2 % → 7.2 % across deciles); AUC only measures monotonic
ranking, so it was kept for the tree models.</p>
{fig("p3_ablation", "Figure 10. Paired 5-fold CV ablation: with vs without the engineered features.")}
{fig("p3_credit_income_deciles", "Figure 11. Default rate by CREDIT_INCOME_RATIO decile: non-monotonic.")}
<h3>4.2 Encoding and scaling pipeline</h3>
<p><code>DomainFeatures → pruning → 60 % missing rule → ColumnTransformer</code>:</p>
<ul>
<li><b>money columns:</b> median impute → winsorize → log1p → <code>RobustScaler</code>;</li>
<li><b>other continuous:</b> median impute → winsorize → <code>RobustScaler</code>;</li>
<li><b>binary flags:</b> impute → near-zero-variance filter (10 flags dropped);</li>
<li><b>low-cardinality categoricals</b> (13 columns): rare grouping → 'Missing' level → <b>one-hot</b> (47 columns);</li>
<li><b>high-cardinality</b> <code>ORGANIZATION_TYPE</code>, <code>OCCUPATION_TYPE</code>: in-fold, cross-fitted <b>target encoding</b>, which beat frequency encoding by +0.0004 AUC in 5/5 folds.</li>
</ul>
<p>Output: 124 features for linear models, 133 for trees (no dummy dropped).</p>
<h3>4.3 Class imbalance</h3>
<p>Four strategies were compared by 5-fold CV with logistic regression: none, <code>class_weight='balanced'</code>,
SMOTE and random undersampling (both in-fold). None improved ROC-AUC (0.7443–0.7500); they only shifted the
predicted probabilities, and they made log-loss and Brier score 1.6–2.4× worse.</p>
<div class="note"><b>Adopted approach.</b> Imbalance affects the <i>decision threshold</i>, not the <i>ranking</i>:
a model that ranks defaulters above good customers does so whatever the class weights. Reweighting moves every
probability upwards, which destroys calibration (a "40 %" no longer means 40 %). The main models are therefore
trained without reweighting, and the threshold is tuned on the validation split. Class-weighted logistic
regression and Random Forest are kept as comparison rows; SMOTE is documented but not carried forward.</div>
{fig("p3_imbalance_strategies", "Figure 12. Imbalance strategies: identical ranking, very different calibration.")}

<h2 class="page">5. Phase 4: Classification modelling</h2>
<h3>5.1 Diagnostic: why linear regression fails</h3>
<p>Ordinary least squares fitted on TARGET:</p>
<ul>
<li><b>Out-of-range predictions:</b> 25,426 training predictions (11.8 %) are below 0, which is impossible for a probability.</li>
<li><b>Heteroscedastic residuals:</b> a Breusch-Pagan test on the fitted values gives LM = 14,074 (p ≈ 0), because a 0/1 target has variance p(1 − p).</li>
<li><b>Outlier sensitivity:</b> removing the 10 most extreme incomes flips the sign of the OLS income coefficient.</li>
</ul>
<p>Its scores still rank reasonably well (CV AUC 0.748), but they are not probabilities. This motivates logistic
regression.</p>
{fig("p4_ols_diagnostics", "Figure 13. OLS diagnostics: out-of-range predictions and heteroscedastic residuals.")}
<h3>5.2 Logistic regression suite</h3>
<p>The regularisation strength C was tuned by 5-fold CV over 10⁻⁵ … 10.</p>
<ul>
<li><b>Vanilla</b> (C = 10⁶, effectively unpenalised MLE): 0.7502 ± 0.0022.</li>
<li><b>L2 (ridge)</b>, C = 1: 0.7502 ± 0.0021. The shrinkage path shows correlated pairs, such as the two social-circle counts and credit vs goods price, pulled towards each other as C falls.</li>
<li><b>L1 (lasso)</b>, C = 1: 0.7505 ± 0.0020. It zeroes 13 of 124 predictors, for example <code>AMT_REQ_CREDIT_BUREAU_HOUR/DAY</code>, <code>ELEVATORS_AVG</code>, <code>LANDAREA_AVG</code> and <code>EXT_SOURCE_NAN_COUNT</code>. 13 predictors zeroed at C=1; at stronger penalties L1 keeps as few as 43 features for only 0.006 AUC loss (C = 0.01: 0.7449 vs 0.7505).</li>
</ul>
<p>With 215k training rows, regularisation barely changes AUC; it matters for coefficient stability and sparsity.</p>
{fig("p4_l2_shrinkage_path", "Figure 14. L2 coefficient shrinkage under multicollinearity.")}
{fig("p4_l1_sparsity", "Figure 15. L1 sparsity against C. Labels are the mean number of non-zero coefficients over the 5 CV fold fits; at the chosen C = 1 the label is the final model refitted on the whole training split (111 of 124 kept, 13 zeroed), the model used for the odds ratios.")}
<h3>5.3 Tree-based models</h3>
<p><b>Decision Tree:</b> depth-limited CART. The grid covered depth, minimum leaf size and <code>class_weight</code>;
CV picked depth 10, leaf 1000, balanced (0.7261 ± 0.0032). A <b>depth-3 tree</b> gives readable rules:</p>
{table(rules_t, num_cols=["Share of applicants", "Default rate"])}
<p>In plain language:</p>
<ul>
<li><b>Riskiest group:</b> weak external scores plus a loan more than about 16 % above the goods price. 31 % of these applicants default.</li>
<li><b>Safest group:</b> consistently good external scores. This covers a third of applicants, and only 2.9 % default.</li>
<li><b>Middle group:</b> split by the same question, financing beyond the purchase price (11.0 % vs 7.4 %).</li>
</ul>
<p><b>Random Forest:</b> bagging ensemble. A randomised search covered depth, leaf size, <code>max_features</code> and
<code>class_weight</code>, and CV picked balanced (0.7494 ± 0.0014, +0.0019 over unweighted in 5/5 folds); the
winner was refitted with 400 trees. <b>LightGBM</b> (a labelled extra) was tuned by random search, with early
stopping on a slice of the <i>training</i> data (797 trees). It scores 0.7662 ± 0.0031, +0.0158 over the best
logistic regression in 5/5 folds.</p>
{fig("p4_cv_leaderboard", "Figure 16. 5-fold CV ROC-AUC (mean ± std) of all models.")}

<h2 class="page">6. Phase 5: Evaluation and threshold optimisation</h2>
<h3>6.1 Model comparison table (held-out test split, scored once)</h3>
<p>ROC-AUC CV = 5-fold stratified CV on the training split. P / R / F1 are for class 1 (default), at the default
0.50 threshold and at the threshold that maximises F1 on the <b>validation</b> split, which is then applied
unchanged to test. Log-loss and Brier are on the test split (OLS scores clipped to [10⁻⁶, 1 − 10⁻⁶]). Rows are
sorted by test ROC-AUC.</p>
{leaderboard()}
<ul>
<li><b>Ranking holds on unseen data.</b> LightGBM leads on every metric. Every model scores 0.005–0.007 higher on test than in CV; the gap is uniform across the nine models, so the test split is slightly easier, not exploited by one model.</li>
<li><b>The 0.50 threshold fails under imbalance.</b> Unweighted models catch 1–3 % of defaulters at 0.50, and the unweighted forest and OLS catch none. The tuned thresholds (≈ 0.14) catch 42–47 % at ≈ 24 % precision, three times the 8 % base rate.</li>
<li><b>Reweighting buys nothing once the threshold is tuned.</b> Class-weighted LR has tuned F1 0.306 vs 0.307 for L1, but log-loss and Brier are 2–3 times worse.</li>
</ul>
{fig("p5_threshold_tuning", "Figure 17. Precision, recall and F1 against the threshold on the validation split.")}
<h3>6.2 Combined ROC and precision-recall curves</h3>
{fig("p5_roc_pr_curves", "Figure 18. Logistic regression vs tree ensembles on the test split; dots mark the tuned operating points.")}
{fig("p5_calibration", "Figure 19. Calibration on the test split: unweighted models lie on the diagonal; class-weighted models overstate risk.", "tall")}

<h2 class="page">7. Phase 5: Explainability: odds ratios from the winning logistic regression</h2>
<p><b>Method.</b> The odds ratios come from the L1 model (C = 1), the best logistic regression in CV.</p>
<ul>
<li><b>Units:</b> each odds ratio is exp(β) for a stated, meaningful change: one IQR for continuous inputs, flag 1 vs 0, or category vs reference.</li>
<li><b>Confidence intervals:</b> a penalised model has no classical Wald intervals, so 95 % intervals come from 200 bootstrap refits of the same estimator on the exact training design.</li>
<li><b>Sign check:</b> every coefficient's sign is compared with the input's own (univariate) relationship with default, and its most correlated partner is recorded.</li>
</ul>
<p>Of 111 non-zero coefficients:</p>
<ul>
<li>29 pass every check and are read individually;</li>
<li>21 are collinear but sign-consistent;</li>
<li>26 are not significant;</li>
<li>35 have a reversed sign: 15 because of a collinear partner (|r| ≥ 0.7), 20 as genuine conditional effects.</li>
</ul>
{table(ors_t, num_cols=["Odds ratio", "95 % CI"])}
{fig("p5_odds_ratios", "Figure 20. Interpretable odds ratios with 95 % bootstrap CIs (log scale).")}
<p><b>Reading.</b> Odds ratios below 1 lower the odds of default:</p>
<ul>
<li>external score 3 gives 0.61× per IQR (+0.22);</li>
<li>a loan close to the goods price gives 0.74× per IQR of <code>GOODS_CREDIT_RATIO</code>;</li>
<li>owning a car gives 0.75×.</li>
</ul>
<p>Odds ratios above 1 raise the odds:</p>
<ul>
<li>secondary education gives 1.27× and lower-secondary 1.38× (vs higher education);</li>
<li>a work phone gives 1.23×;</li>
<li>each acquaintance who defaulted in the last 30 days gives 1.20×;</li>
<li>male gender gives 1.32×. This is reported as a model effect only, with no causal claim.</li>
</ul>
<p>Document flags 3 and 5 (≈ 1.6×) stand in for the loan or process type rather than applicant traits.
<code>EXT_SOURCE_1</code> is shown per raw unit (its IQR is 0 after median imputation of the 56 % missing values);
per observed IQR its joint-scenario effect is 0.85×.</p>
<div class="note"><b>Counter-intuitive sign: <code>EXT_SOURCE_MEAN</code>.</b> Every individual external score and the
geometric mean have the expected negative sign, but <code>EXT_SOURCE_MEAN</code> is positive (OR 1.25 per IQR,
CI 1.03–1.49). It correlates r = 0.98 with <code>EXT_SOURCE_GEOMEAN</code>. Holding the geometric mean fixed, a higher
arithmetic mean can only come from <i>more uneven</i> scores, so the coefficient measures disagreement between
the bureaus, not a better score. It is not interpreted on its own. Similarly, <code>DAYS_EMPLOYED_ANOM</code>
(OR 4.0) is r = 0.999 with the pensioner income type, and the two only make sense as a pair. The collinear
families are therefore read <b>jointly</b>: raw inputs are changed and every derived feature is recomputed
through the full pipeline.</div>
{table(joint_t, num_cols=["Odds ratio", "95 % bootstrap CI"])}
<p>Raising every external score by its IQR cuts the odds of default to <b>0.35×</b>, the strongest lever in the
model. The model prices <b>payment pressure</b>, not loan size:</p>
<ul>
<li>a 25 % higher payment on the same loan raises the odds (1.09×);</li>
<li>a 25 % larger loan at the same payment slightly lowers them (0.94×);</li>
<li>declared income adds almost nothing once these are known (0.99×, CI includes 1).</li>
</ul>

<h2 class="page">8. Phase 5: Error analysis (LightGBM at the tuned threshold 0.140, test split)</h2>
<p><b>The credit decision in numbers.</b> Per 10,000 applicants, the model flags 1,586 for review or decline:</p>
<ul>
<li>it catches 382 of 807 defaulters (recall 47 %) and misses 425;</li>
<li>it wrongly flags 1,204 of 9,193 good customers (13 %);</li>
<li>precision is 24 %.</li>
</ul>
{table(dec_t, num_cols=list(dec_t.columns[1:]))}
<p>Observed default rises monotonically from 1.0 % to 28.9 % across the deciles, and each decile's mean
prediction is within about half a point of its observed rate. The riskiest 10 % of applicants hold 36 % of all
defaulters, and the riskiest 20 % hold 54 %.</p>
{fig("p5_risk_deciles", "Figure 21. Observed default rate by predicted-risk decile; diamonds are the mean prediction.")}
<p><b>Who is missed.</b> Missed defaulters look like good customers. Compared with caught defaulters they have:</p>
<ul>
<li>better external scores (median 0.49 vs 0.30);</li>
<li>a higher age (43 vs 36);</li>
<li>three times the share of pensioners or unemployed (18 % vs 6 %).</li>
</ul>
<p>Their profile is almost identical to approved good customers. Wrongly flagged good customers look like caught
defaulters. The errors are applicants whose recorded data points the wrong way; separating them needs more
information (for example bureau history), not a different threshold.</p>
<p><b>By segment:</b></p>
<ul>
<li>recall is weakest for pensioners (23 %), applicants aged 60+ (18 %), revolving loans (24 %) and holders of higher education (32 %), all low-default groups;</li>
<li>false positives concentrate in applicants under 30 (24 % of good customers flagged) and those with two missing external scores (18 %);</li>
<li>segment-specific thresholds, chosen on validation, would be the next step if these groups matter to the lender.</li>
</ul>
{fig("p5_error_segments", "Figure 22. Recall and false-positive rate by segment; dashed lines are the overall rates.")}
{app_test_section()}

<h2 class="page">9. Phase 6: Repository and reproducibility</h2>
<ul>
<li><b>Repository:</b> {REPO_URL}. Folders: <code>notebooks/</code> (one per phase, saved with executed outputs),
<code>src/</code> (all reusable logic), <code>reports/</code> (figures, tables, this report), <code>slides/</code> (viva
presentation) and <code>tests/</code>.</li>
<li><b>Environment:</b> Python 3.12; <code>requirements.txt</code> pins every package version.</li>
<li><b>Data:</b> the raw CSVs are not committed (<code>data/</code> is git-ignored). The README gives the download step from GCR and the expected shapes.</li>
<li><b>One command reruns everything:</b> <code>python run_all.py</code> executes the notebooks in order. Phase 4 saves a checkpoint per model, so an interrupted run resumes.</li>
<li><b>Tests:</b> <code>pytest</code> runs 19 tests. Examples:
  <ul>
  <li>fitted steps learn only from training rows;</li>
  <li>the fast fold-precomputing CV equals <code>cross_val_score</code> on the full pipeline;</li>
  <li>metrics match scikit-learn.</li>
  </ul></li>
<li><b>Report:</b> this report is rebuilt from the saved tables by <code>python reports/build_report.py</code>.</li>
</ul>

<h2>10. Conclusions and limitations</h2>
<ul>
<li><b>Best model:</b> LightGBM, test ROC-AUC 0.7725, the best tuned F1 (0.319) and the best calibration. Among the required models the L1 logistic regression (0.7552) is the practical choice: almost the same ranking as the forest, well-calibrated probabilities and interpretable odds ratios.</li>
<li><b>Risk drivers:</b> the external scores, payment pressure relative to the loan, financing beyond the goods price, employment stability, education and social-circle defaults.</li>
<li><b>Decisions:</b> the threshold, not reweighting, is what turns scores into decisions. At 0.14 the model catches about half of the defaulters while flagging about one good customer in eight.</li>
<li><b>Limitations:</b>
  <ul>
  <li>only the application table is used (no bureau or previous-application history);</li>
  <li>odds ratios are associations, not causal effects;</li>
  <li>the threshold maximises F1, but a lender would set it from the actual cost of a default against a lost customer;</li>
  <li>gender is used as a feature without a fairness audit, which was out of scope.</li>
  </ul></li>
</ul>
"""


def find_browser():
    for b in BROWSERS:
        p = shutil.which(b) or (b if os.path.exists(b) else None)
        if p:
            return p
    sys.exit("No Edge/Chrome found: open reports/final_report.html in a browser and print it to PDF.")


def main():
    html_path = REPORTS / "final_report.html"
    pdf_path = REPORTS / "final_report.pdf"
    doc = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Home Credit Default Risk: Final Report</title><style>{CSS}</style></head><body>{body()}</body></html>'
    html_path.write_text(doc, encoding="utf-8")
    subprocess.run([find_browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True, timeout=180)
    html_path.unlink()
    print(f"wrote {pdf_path.relative_to(ROOT)} ({pdf_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
