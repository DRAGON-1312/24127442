# Phase 4B.2 - Section 4.7 full scientific closeout

**Saved-evidence verification and scientific closeout: PASS.** Selected selector:
**RFE-50** under frozen V3.6. Pending ChatGPT assessment and independent Phase 4B
review; no new student acceptance or independent-review verdict is claimed.
This is a section-specific closeout, not the final Phase 4B consolidated report.

All 122 units were inspected: 20 scoring, 80 selection CV, 15 PCA comparison,
five PCA 100% diagnostics and two descriptive units. All 100 CV outcomes are valid;
none of the 16 selectors is excluded. All 122 full units were cold cache misses.
The independent audit reconstructs selection, stability, feature mappings, mask
counts, categorical Chi-square statistics and expected-frequency diagnostics,
checks prediction alignment/F1, matches accepted F1-E1 traces exactly, and verifies
all official/unit/figure hashes and progress START/DONE records. No refitting occurs.

## Complete 16-candidate comparison

All candidates are eligible (five valid folds). Scores below are rounded for display;
selection uses saved unrounded float64 values. ?Within 0.005? is qualification for
simplicity-based selection, distinct from five-fold eligibility.

| Candidate | Mean macro-F1 | Sample SD | Mean input columns | Valid / eligible | Within 0.005 | Simplicity rank |
| --- | --- | --- | --- | --- | --- | --- |
| No Selection | 0.801349596798 | 0.006400519836 | 51 | 5/5; yes | yes | 16 |
| anova_chi2-25 | 0.730031534839 | 0.012610943819 | 33 | 5/5; yes | no | 6 |
| anova_chi2-50 | 0.786627420156 | 0.010678609572 | 40 | 5/5; yes | no | 11 |
| anova_chi2-75 | 0.798993476210 | 0.006517186397 | 48 | 5/5; yes | yes | 15 |
| mi-25 | 0.731657657724 | 0.031803309828 | 28.2 | 5/5; yes | no | 4 |
| mi-50 | 0.791866630574 | 0.011493686917 | 39 | 5/5; yes | no | 8 |
| mi-75 | 0.798218925382 | 0.006061849852 | 46 | 5/5; yes | yes | 13 |
| rf-25 | 0.696081218719 | 0.015085587007 | 3 | 5/5; yes | no | 1 |
| rf-50 | 0.791995421517 | 0.009702460831 | 34.2 | 5/5; yes | no | 7 |
| rf-75 | 0.797480614831 | 0.004982253259 | 43 | 5/5; yes | yes | 12 |
| gb-25 | 0.787100501385 | 0.010755684327 | 30 | 5/5; yes | no | 5 |
| gb-50 | 0.791866630574 | 0.011493686917 | 39 | 5/5; yes | no | 9 |
| gb-75 | 0.798579123875 | 0.008818541146 | 47 | 5/5; yes | yes | 14 |
| rfe-25 | 0.708496755284 | 0.061612667014 | 13 | 5/5; yes | no | 2 |
| rfe-50 | 0.796864565444 | 0.008873546302 | 26 | 5/5; yes | yes | 3 |
| rfe-75 | 0.799596000684 | 0.008994674689 | 39 | 5/5; yes | yes | 10 |

The maximum mean is **0.8013495967976905**, attained by No Selection. The displayed
cutoff is **0.7963495967976905**, using the exact inclusive rule
`maximum - candidate_mean <= 0.005`. RFE-50 has **0.7968645654436495**, with computed
gap **0.004485031354040991** and cutoff margin **0.000514968645959013**.
No candidate lies exactly on the boundary.

The qualifying candidates in dynamic simplicity order are RFE-50 (26 columns),
RFE-75 (39), RF-75 (43), MI-75 (46), GB-75 (47), ANOVA/Chi-square-75 (48),
and No Selection (51). RFE-50 is selected because **26 is the smallest qualifying
mean actual dimension**. RF-25 (3) and RFE-25 (13) are smaller but fail the F1
cutoff. At the exact 39-column tie, method precedence orders MI-50, GB-50, RFE-75;
the first two fail qualification. No Selection's tie priority does not override
a smaller qualifying dimension.

This removes **25 columns, or 49.01960784313725%**, for a loss of
**0.4485031354040991 F1 percentage points**. Selected sample SD is
0.00887354630198676 versus baseline 0.0064005198364391015. This implements the
approved trade-off; it does not show improved F1 or statistical equivalence.
The notebook's executed tables retain actual dimensions and represented original
attributes for every fold. For example, MI-25 produces (27,27,27,33,27) columns,
and RF-50 produces (39,33,33,33,33); nominal attribute retention is not encoded size.

## Feature selection and stability findings

All folds have 12 original attributes after CorrelationFilter and 51 baseline
encoded columns. Attribute selectors retain 3/6/9 original attributes; RFE retains
13/26/39 encoded columns. ANOVA/Chi-square's top three are interaction, grade and
loan-percent-income in every fold. MI ranks income first and interaction second.
RF's top three are loan-percent-income, income and interest rate; GB's are
loan-percent-income, home ownership and interaction. ANOVA and GB attribute subsets
are stable at every ratio; MI and RF exchange some boundary-ranked attributes.

RFE-50 selects 26 columns per fold, representing 6,5,5,5,6 original attributes.
**19 encoded identities appear in all folds; 31 appear at least once; 20 never
appear.** Loan-percent-income is the only consistently retained numeric column;
loan amount appears in folds 1 and 5. Income and interest rate are absent despite
high marginal/tree rankings; this does not prove they are uninformative or establish
a cause for their elimination. RFE is conditional, regularized and scale-dependent.

The interaction contributes **12,13,12,15,12 retained columns**, with nine always
retained: DEBTCONSOLIDATION_A/B/C, EDUCATION_B, MEDICAL_A/B/C, PERSONAL_B and the
pooled infrequent column. Sixteen interaction identities are selected at least once.
Other always-retained identities are loan-percent-income, home OWN/RENT, intent
DEBTCONSOLIDATION/EDUCATION/MEDICAL and grade A/B/D/G. Grade contributes 4,5,5,5,4
columns and intent contributes 5,4,5,3,5. Raw parents remain construction dependencies
for interaction values even when parent dummy blocks are partially removed.
All exact masks, identities and fold frequencies are retained in supplementary CSVs.

ANOVA/Chi-square's unpooled 42-category interaction has 11,11,9,12,9 expected cells
below five; original categorical attributes have zero. This limits asymptotic
Chi-square interpretation and is not a significance test for choosing the selector.
Derived features can score highly while repeating parent information. MI uses
different discrete/continuous estimators and is seed-dependent; MDI favors
continuous/high-cardinality attributes and depends on encoder/pooling. Tree rankings
need not yield the best Logistic Regression subset. Support masks reveal neither
coefficient signs nor causal relevance. Full mathematical explanations and measured
interpretation are included in Notebook 02.

## PCA comparison and consistency diagnostics

| PCA retention | Columns | Mean macro-F1 | Sample SD | Role |
| --- | --- | --- | --- | --- |
| pca-25 | 13 | 0.755756170852 | 0.010594012341 | comparison only |
| pca-50 | 26 | 0.772147280742 | 0.009154176173 | comparison only |
| pca-75 | 39 | 0.799232132964 | 0.005789323346 | comparison only |
| pca-100 | 51 | 0.801237808306 | 0.006122666247 | comparison only |

PCA reaches 90.87299752417682% variance at 15 components and 95.2517659685083%
at 20. The first two components contain 35.685524854494927%, so the 2D view omits
most variance. At 26 dimensions, PCA-50's mean 0.7721472807420648 is below
RFE-50's 0.7968645654436495: variance preservation is not predictive utility.
PCA remains comparison only at every ratio.

| Fold | PCA100 − baseline F1 (exact float64 difference) | Disagreements | Convergence warnings (baseline / PCA) |
| --- | --- | --- | --- |
| 1 | 6.69048448806997e-05 | 3 | 0 / 0 |
| 2 | -0.0006249354172145338 | 2 | 0 / 0 |
| 3 | 0.0001602356398531235 | 2 | 0 / 0 |
| 4 | -0.0003998556565849576 | 1 | 0 / 0 |
| 5 | 0.00023870813280812975 | 5 | 0 / 0 |

PCA 100% has **13 disagreements**, six corrections and seven newly incorrect
predictions. Its mean is 0.8012378083064391. The saved per-fold maximum absolute
probability differences are 0.03970918980968613, 0.04448351600610306,
0.006028906802927336, 0.01286170161120398 and 0.026166520210317734.
Changed-row baseline distances from 0.5 range from 0.00025089608628070525 to
0.030082904317291215. In fold 1, row 1638 changes from 0.5300829043172912 to
0.49334385996739905. These are not adequately described as machine-epsilon flips.

The all-component orthogonal rotation theoretically preserves the unwhitened
L2-regularized linear decision problem after adjusting the intercept. Finite
optimization or numerical representation could contribute to fitted nonidentity,
but **no particular root cause is established**. There are zero saved convergence
warnings, and no saved coefficients, iteration counts, objectives or solver traces
with which to diagnose one. No post-hoc tolerance is introduced; the differences
are review diagnostics, neither automatic failure nor a selection criterion.
Original predictions/probabilities and results are preserved without refitting.

All six original figures were visually inspected. PCA status colors overlap heavily.
t-SNE shows stronger grade-associated islands but mixed default-status regions.
Grade and the grade-based interaction are inputs, so grade-colored structure is not
independent validation of risk groups. The exact 5,000 persisted visualization IDs
are reused, with 50 PCA inputs to t-SNE, perplexity 30 and seed 42. These are
full-development descriptive views, not held-out classification evidence. UMAP
remains excluded by the approved library restriction.

## Runtime, numerical profile and remaining limitations

**Saved CV compute-time sum: 19.866022299887845 seconds**, across 100 CV units.
It excludes 20 attribute-scoring fits, descriptive PCA/t-SNE, plots, persistence
and overhead. **Total wall-clock runtime was not measured**, as confirmed by the
student, and cannot be reconstructed from the untimestamped log or completion
manifest. No estimate is substituted and no timing-only rerun was performed.
Subsequent sections must record total wall-clock runtime in the completion manifest
using the approved `seconds` timing field; this closeout does not alter frozen
source or old evidence to retrofit a measurement.

The requested core is Cooperlake. Actual NumPy OpenBLAS 0.3.23.dev and SciPy
OpenBLAS 0.3.27 both report Cooperlake and one thread; their library hashes match
the accepted profile. All six thread controls equal 1. The baseline's five F1s are
0.7926583362748558, 0.8103321008753734, 0.8018642986438766, 0.8028245931783932,
0.7990686550159536. Every baseline prediction and probability matches accepted
Section 4.6 F1-E1 exactly, not merely its mean.

Sequential upstream decisions and winner selection on the same folds produce
optimism; sample SD is not a confidence interval or a correction for selection.
There is no holdout-performance or causal/significance claim. Numeric ANOVA's
imputed scoring inputs, MI internals, individual encoded MDI importances and fitted
PCA/LR objects were not saved. Their learned internals cannot be replayed from the
saved packets alone; the audit checks their frozen source/contracts and prior tests,
and independently reconstructs what the persisted evidence supports. Missing total
runtime and unexplained PCA fitted nonidentity remain explicit review limitations.

## Final verification and preservation

- PASS: `SELECTION_VERIFY_PASS mode=full units=122 no_refits=True`.
- PASS: independent read-only audit, 122 packet inventories, selection calculation,
  categorical scoring checks, names/mappings, stability and diagnostic reconstruction.
- PASS: original 51 notebook cells exactly preserved; nine current Section 4.7
  cells contain measured Markdown and synchronized executed reporting outputs.
- PASS: all 3,125 snapshotted full Phase 4 and result files remain byte-identical,
  including accepted Phase 4A/4.6, full Section 4.7 units, logs, figures and CSVs.
- PASS: warnings-as-errors Jupyter Book build and `git diff --check`.
- Prior implementation evidence retained: 12 targeted/smoke tests; cold/warm cache
  and selective corruption recovery. Those experiments were not rerun for closeout.

Evidence: `results/phase4b2_evidence/selection_closeout/` contains independent
comparison tables, all 13 probability-disagreement rows, rank/stability/mask tables,
baseline correspondence and verification JSON. The reproducible read-only audit is
`tests/verify_selection_closeout.py`. Original complete packets remain under
`data/processed/full/phase4/selection/`; local build/notebook/audit logs and the
3,125-file preservation snapshot are under
`data/processed/fast/phase4/selection_closeout/`.

Changed in this closeout: Notebook 02, README, this existing section report,
`tests/verify_selection_closeout.py`, and supplementary section evidence. Frozen
`src/tabular.py`, `src/config.py`, all five official scientific CSVs and all original
full evidence are unchanged. No commit, push, final Phase 4B consolidated report,
full experiment rerun or Section 4.8 work was performed.

**Stop for ChatGPT assessment and independent review.**
