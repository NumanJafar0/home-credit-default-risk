"""Build the viva slide deck (16:9 PDF) from the saved tables and figures.

Usage:  python slides/build_slides.py      ->  slides/viva_slides.pdf
"""
import html
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reports"))
from build_report import find_browser  # noqa: E402

SLIDES = ROOT / "slides"
FIG = "../reports/figures"
TABLES = ROOT / "reports" / "tables"

CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #1d1d1f; }
.s { width: 13.333in; height: 7.5in; padding: 0.42in 0.6in 0.3in; position: relative; break-after: page; overflow: hidden; }
.s:last-child { break-after: auto; }
h1 { font-size: 34pt; margin: 1.3in 0 0.15in; }
h2 { font-size: 24pt; margin: 0 0 0.16in; padding-bottom: 6pt; border-bottom: 3px solid #2a6fdb; }
.sub { font-size: 15pt; color: #444; line-height: 1.5; }
ul { font-size: 14.5pt; line-height: 1.45; margin: 0; padding-left: 0.3in; } li { margin: 0 0 6pt; }
.cols { display: flex; gap: 0.35in; align-items: flex-start; } .cols > div { flex: 1; }
img { max-width: 100%; display: block; margin: 0 auto; }
.big { font-size: 30pt; white-space: nowrap; font-weight: 700; color: #2a6fdb; line-height: 1.1; }
.kpis { display: flex; gap: 0.3in; margin: 0.1in 0 0.2in; } .kpi { flex: 1; background: #f3f6fb; border-radius: 8px; padding: 12pt 14pt; }
.kpi .lab { font-size: 12pt; color: #555; }
table { border-collapse: collapse; width: 100%; font-size: 10.5pt; }
th, td { border-bottom: 1px solid #d3d6db; padding: 4pt 5pt; text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; white-space: normal; }
th { background: #eef2f8; } tr.best td { background: #f3f8ee; font-weight: 600; }
.foot { position: absolute; bottom: 0.18in; right: 0.6in; font-size: 10pt; color: #888; }
.note { background: #f6f7f9; border-left: 4px solid #2a6fdb; padding: 8pt 12pt; font-size: 13pt; margin-top: 10pt; }
code { font-family: Consolas, monospace; font-size: 0.9em; background: #f2f3f5; padding: 0 3pt; }
"""


def lb_table():
    lb = pd.read_csv(TABLES / "p5_leaderboard.csv")
    short = {"lgbm": "LightGBM (extra)", "rf": "Random Forest, balanced", "lr_l2_balanced": "LR L2, class-weighted",
             "lr_l1": "LR L1 (C = 1)", "lr_l2": "LR L2 (C = 1)", "lr_vanilla": "LR vanilla (C = 10⁶)",
             "rf_comparison": "Random Forest, unweighted", "ols": "OLS (diagnostic)", "dt": "Decision Tree (depth 10)"}
    cols = ["Model", "CV AUC (mean ± std)", "Test AUC", "P / R / F1 @ 0.50", "Thr.", "P / R / F1 @ tuned", "Log-loss", "Brier"]
    rows = []
    for i, r in lb.iterrows():
        cells = [short[r.key], r["ROC-AUC CV (mean ± std)"], f"{r['ROC-AUC test']:.4f}",
                 f"{r['P@0.50']:.2f} / {r['R@0.50']:.3f} / {r['F1@0.50']:.3f}", f"{r['tuned thr']:.3f}",
                 f"{r['P@tuned']:.3f} / {r['R@tuned']:.3f} / {r['F1@tuned']:.3f}", f"{r['Log-loss']:.4f}", f"{r['Brier']:.4f}"]
        rows.append(f'<tr class="{"best" if i == 0 else ""}">' + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>")
    return "<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" + "".join(rows) + "</table>"


def slide(title, inner):
    return f'<section class="s"><h2>{title}</h2>{inner}<div class="foot">Home Credit Default Risk · Numan Jafar &amp; Daud Ahsan</div></section>'


def img(name, h):
    return f'<img src="{FIG}/{name}.png" style="max-height:{h}in">'


def deck():
    s = ['''<section class="s"><h1>Home Credit Default Risk</h1>
<div class="sub">A leak-free pipeline to predict loan payment difficulties<br>
Data Science course project · FAST-NUCES · Fall 2026<br>
Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud<br><br>
<b>Numan Jafar</b> · <b>Daud Ahsan</b></div></section>''']
    s.append(slide("Problem and data", f'''<div class="cols"><div><ul>
<li>Predict <code>TARGET = 1</code> (payment difficulties) vs 0 (repaid on time).</li>
<li><code>application_train.csv</code>: 307,511 × 122, <b>8.07 % defaults</b>; test file 48,744 × 121. Shapes asserted on every load.</li>
<li>Accuracy is invalid: "approve everyone" scores <b>91.9 %</b> (= 1 − π) with zero recall.</li>
<li>Primary metric <b>ROC-AUC</b>, plus PR-AUC, class-1 P / R / F1, log-loss and Brier.</li></ul></div>
<div>{img("p2_target_imbalance", 4.6)}</div></div>'''))
    s.append(slide("Leak-free design", '''<ul>
<li>Before the split, only <b>stateless row-wise</b> fixes: sentinel flag, day counts → years, placeholder levels, missing flags.</li>
<li><b>Stratified 70 / 15 / 15</b> split, saved once: train 215,257 · validation 46,127 · test 46,127 (8.07 % each).</li>
<li>Every fitted step (imputer, winsorizer, rare grouping, encoders, scaler, 60 % drop rule) is inside a scikit-learn <code>Pipeline</code>, so it is <b>re-fitted inside every CV fold</b>.</li>
<li>Tuning: 5-fold stratified CV on train only. <b>Validation</b> is used only for thresholds. <b>Test</b> is scored once.</li>
<li>Tests verify it: fitted steps learn only from training rows, and the fast CV equals <code>cross_val_score</code> on the full pipeline.</li></ul>
<div class="note">Sanity check: test AUC is 0.005–0.007 above CV for <i>all nine</i> models alike, with no model-specific optimism.</div>'''))
    s.append(slide("Phase 1: key cleaning discoveries", f'''<div class="cols"><div><ul>
<li><code>DAYS_EMPLOYED = 365243</code>: 55,374 rows (18 %), all pensioners/unemployed → <code>DAYS_EMPLOYED_ANOM</code> + NaN.</li>
<li>70 columns missing: 2 structural, 55 MAR, 7 informative, 6 MCAR-candidates. 28 redundant building twins dropped, plus a 60 % rule.</li>
<li>Missing flags move default from <b>4.0 % to 10.4 %</b>, so they are kept.</li>
<li>Income max 117 M = 248 × p99 → winsorize 1–99 % + log1p (linear models).</li>
<li><code>XNA</code> gender (4 rows) → NaN; 29 rare employer levels → 'Other'.</li></ul></div>
<div>{img("p1_days_employed_sentinel", 2.6)}<br>{img("p1_outliers_income_credit", 2.6)}</div></div>'''))
    s.append(slide("Phase 2: EDA statistics", f'''<div class="cols"><div><ul>
<li>External scores dominate: r = −0.15 to −0.18; default 22.8 % → 2.1 % across deciles.</li>
<li>Age: 12.2 % default (≤ 25) → 4.9 % (60+).</li>
<li>Occupation and employer: 3.4× and 3.6× spread in default rate.</li>
<li>65 of 92 tests significant, only 8 with ≥ small effect: <b>effect sizes drive decisions</b>.</li>
<li>VIF ≈ 300 (social circle), ≈ 39 (credit vs goods price).</li></ul></div>
<div>{img("p2_target_correlations", 5.3)}</div></div>'''))
    s.append(slide("Phase 3: features, encoding, imbalance", f'''<div class="cols"><div><ul>
<li><b>12 domain features</b>: credit/income, annuity/income, credit term, goods/credit, employment/age, income per person, external-score mean / geometric mean / std / missing count, document count, bureau enquiries.</li>
<li>Ablation: +0.0026 AUC (LR), +0.0072 (LightGBM), 5/5 folds.</li>
<li>ColumnTransformer: one-hot (low cardinality), in-fold target encoding (<code>ORGANIZATION_TYPE</code>, <code>OCCUPATION_TYPE</code>), <code>RobustScaler</code> → 124 features.</li>
<li><b>Imbalance:</b> weights, SMOTE and undersampling leave AUC unchanged but wreck calibration → no reweighting; <b>tune the threshold</b>.</li></ul></div>
<div>{img("p3_imbalance_strategies", 5.0)}</div></div>'''))
    s.append(slide("Phase 4: OLS diagnostic and logistic regression suite", f'''<div class="cols"><div><ul>
<li><b>OLS fails:</b> 11.8 % of predictions &lt; 0; Breusch-Pagan LM = 14,074; removing 10 extreme incomes flips the income sign.</li>
<li><b>Vanilla LR</b> (C = 10⁶): 0.7502 ± 0.0022.</li>
<li><b>L2</b>, C = 1: 0.7502 ± 0.0021. It shrinks collinear pairs towards each other.</li>
<li><b>L1</b>, C = 1: 0.7505 ± 0.0020. It zeroes 13 of 124 predictors.</li>
<li>With 215k rows, regularisation barely moves AUC; it stabilises the coefficients.</li></ul></div>
<div>{img("p4_ols_diagnostics", 2.7)}<br>{img("p4_l2_shrinkage_path", 2.6)}</div></div>'''))
    s.append(slide("Phase 4: trees and ensembles", f'''<div class="cols"><div><ul>
<li><b>Decision Tree</b> (depth 10, leaf 1000, balanced): 0.7261 ± 0.0032.</li>
<li>Depth-3 rules:
  <ul>
  <li>weak scores + loan more than about 16 % above the goods price → <b>31 %</b> default;</li>
  <li>consistently good scores (32 % of applicants) → <b>2.9 %</b> default.</li>
  </ul></li>
<li><b>Random Forest</b>: CV picked class_weight = balanced, 0.7494 ± 0.0014.</li>
<li><b>LightGBM</b> (extra): 797 trees, early stopping on a training slice, <b>0.7662 ± 0.0031</b>, +0.0158 over LR in 5/5 folds.</li></ul></div>
<div>{img("p4_cv_leaderboard", 5.0)}</div></div>'''))
    s.append(slide("Phase 5: model comparison (held-out test, scored once)", lb_table() +
                   '<div class="note">The 0.50 threshold catches 1–3 % of defaulters for unweighted models. The F1-optimal threshold, tuned on validation (≈ 0.14), catches 42–47 % at ≈ 24 % precision. Reweighting does not improve tuned F1, but it makes log-loss and Brier 2–3 times worse.</div>'))
    s.append(slide("Combined ROC and precision-recall curves", f'{img("p5_roc_pr_curves", 5.9)}'))
    s.append(slide("Odds ratios: L1 logistic regression (C = 1)", f'''<div class="cols"><div style="flex:2.3">{img("p5_odds_ratios", 6.0)}</div><div><ul style="font-size:12pt">
<li>200 bootstrap refits → 95 % CIs; every sign checked against the univariate direction.</li>
<li>29 inputs read individually: external score 3 0.61×/IQR, car owner 0.75×, secondary education 1.27×, defaulted acquaintances 1.20× each.</li>
<li><code>EXT_SOURCE_MEAN</code> is <b>positive</b> (1.25×): r = 0.98 with the geometric mean, so it measures score <i>disagreement</i>. It is read jointly instead.</li>
<li>All external scores up by one IQR: <b>0.35×</b>. Payment +25 % on the same loan: 1.09×. Income +25 %: not significant.</li></ul></div></div>'''))
    s.append(slide("Error analysis: LightGBM at threshold 0.140", f'''<div class="cols"><div>
<div class="kpis"><div class="kpi"><div class="big">47 %</div><div class="lab">of defaulters caught</div></div>
<div class="kpi"><div class="big">13 %</div><div class="lab">of good customers flagged</div></div>
<div class="kpi"><div class="big">24 %</div><div class="lab">precision (3 × base rate)</div></div></div>
<ul style="font-size:13pt"><li>Deciles are monotone and calibrated: 1.0 % → 28.9 %. The top 10 % hold 36 % of defaulters.</li>
<li>Missed defaulters look like good customers: better scores (0.49 vs 0.30), older, 3× more often pensioners.</li>
<li>Recall is weakest for pensioners (23 %) and applicants aged 60+ (18 %); false positives concentrate under 30 (24 %).</li></ul></div>
<div style="flex:1.3">{img("p5_risk_deciles", 3.0)}<br>{img("p5_error_segments", 2.6)}</div></div>'''))
    s.append(slide("Conclusions", '''<ul>
<li><b>Best model:</b> LightGBM, test ROC-AUC <b>0.7725</b>, tuned F1 0.319, the best calibration.</li>
<li><b>Best interpretable model:</b> L1 logistic regression, 0.7552, well calibrated, with explainable odds ratios.</li>
<li>Risk is driven by the external scores, payment pressure, financing beyond the goods price, employment stability, education and the social circle.</li>
<li>The <b>threshold, not reweighting</b>, turns scores into credit decisions.</li>
<li><b>Limitations:</b> application table only; odds ratios are associations; the threshold should come from the real cost of a default; no fairness audit (out of scope).</li>
<li>Reproduce: <code>pip install -r requirements.txt</code> → <code>python run_all.py</code> → <code>pytest</code>.</li></ul>'''))
    return "".join(s)


def main():
    html_path, pdf_path = SLIDES / "viva_slides.html", SLIDES / "viva_slides.pdf"
    html_path.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Home Credit Default Risk: Viva</title><style>{CSS}</style></head><body>{deck()}</body></html>', encoding="utf-8")
    subprocess.run([find_browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True, timeout=180)
    html_path.unlink()
    print(f"wrote {pdf_path.relative_to(ROOT)} ({pdf_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
