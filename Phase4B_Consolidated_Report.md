# Phase 4B Consolidated Report

## Status and evidence scope

**Final independent verdict: ACCEPT, recorded on the student's authority in the consolidation request.** No standalone final-review transcript was supplied in the consulted records. This student-reported verdict is distinct from Codex's documented saved-evidence checks and does not mean that Codex performed the independent review.

Phase 4B completes Sections 4.6 and 4.7 under frozen V3.6, selecting **F1-E1** and **RFE-50**. This report reuses existing evidence without new experiments.

## Methods and results

All classification comparisons use 25,931 development observations, the fixed five-fold manifest and seed 42. The holdout is excluded. Accepted upstream choices remain MICE, Keep and StandardScaler. Learned transformations fit only training folds. Logistic Regression retains its frozen parameters, including `max_iter=2000` and `random_state=42`. Results are macro-F1 means and sample standard deviations across five folds; displayed rounding does not affect selection.

### Section 4.6: categorical encoding

Seven configurations compare original attributes (F0) with F1, which adds the target-free `intent_grade` interaction. The approved encoding branches include One-Hot, Ordinal, Frequency, Binary and cross-fitted Target encoding. Interaction One-Hot pools infrequent training categories at 1%.

| Configuration | Encoding | Mean macro-F1 | Sample SD | Classifier columns |
| --- | --- | ---: | ---: | ---: |
| F0-E1 | Original One-Hot | 0.781834620128 | 0.007997349164 | 26 |
| F0-E2 | Original Ordinal | 0.735026822586 | 0.012591254032 | 11 |
| **F1-E1** | **One-Hot with interaction** | **0.801349596798** | **0.006400519836** | **51** |
| F1-E2 | Ordinal with interaction | 0.735201292309 | 0.012594840774 | 12 |
| F1-E5 | Frequency interaction | 0.781742820049 | 0.007228942682 | 27 |
| F1-E4 | Binary interaction | 0.789280561324 | 0.009924046273 | 32 |
| F1-E3 | Target interaction | 0.801792095704 | 0.010076633981 | 27 |

Target encoding has the highest mean, **0.8017920957038523**. F1-E1's exact mean, **0.8013495967976905**, is within the inclusive absolute 0.005 gap. It precedes Target encoding in the approved fixed encoding simplicity order; neither F0 configuration qualifies. Therefore F1-E1 is selected. This rule differs from Section 4.7's dimension-based ordering. Adding the One-Hot interaction improves the mean over F0-E1 by approximately **0.019515**.

All 35 CV and eight descriptive units completed: **43 units**. VIF diagnoses redundancy rather than choosing an encoder. Its auxiliary-regression `R? = 1 - 1/VIF` differs from PCA explained variance. Parent/interaction dependencies indicate redundancy, not target leakage.

### Section 4.7: feature selection and dimensionality reduction

The 16 selectors comprise No Selection; ANOVA/Chi-square, MI, RF and GB attribute selectors at 25%, 50% and 75%; and encoded-column RFE at those ratios. Attribute scores are computed once per method/fold, with ceil-based retention. RFE uses the frozen Logistic Regression estimator and `step=0.1` after preprocessing.

All **122 units** completed: 20 scoring, 80 selector CV, 15 PCA comparison, five PCA-100% diagnostics and two descriptive units. PCA and t-SNE cannot be selected.

| Configuration | Mean macro-F1 | Sample SD | Mean input columns |
| --- | ---: | ---: | ---: |
| No Selection | 0.801349596798 | 0.006400519836 | 51 |
| **RFE-50** | **0.796864565444** | **0.008873546302** | **26** |
| RFE-75 | 0.799596000684 | 0.008994674689 | 39 |
| PCA-50% | 0.772147280742 | 0.009154176173 | 26 |
| PCA-75% | 0.799232132964 | 0.005789323346 | 39 |
| PCA-100% | 0.801237808306 | 0.006122666247 | 51 |

The maximum selector mean is No Selection's **0.8013495967976905**; the displayed cutoff is **0.7963495967976905**. RFE-50 scores **0.7968645654436495**, giving the computed gap **0.004485031354040991**. It removes 25 of 51 columns (**49.0196%**) for a decrease of **0.448503 F1 percentage points**.

Seven candidates qualify. In increasing mean input dimension they are RFE-50 (26), RFE-75 (39), RF-75 (43), MI-75 (46), GB-75 (47), ANOVA/Chi-square-75 (48) and No Selection (51). RFE-50 is therefore the simplest qualifying candidate. Exact dimension ties follow No Selection, ANOVA/Chi-square, MI, RF, GB and RFE, then smaller retention ratios. No Selection exactly reproduces accepted F1-E1 fold scores, predictions and probabilities. The [section closeout](Phase4B2_Implementation_Report.md) retains the complete 16-candidate comparison.

## Scientific findings and limitations

RFE-50 retains 19 encoded identities in every fold and 31 at least once. Its interaction block retains 12, 13, 12, 15 and 12 columns; no universal 26-column subset is established. Raw parent attributes remain construction dependencies. Univariate scores can favor redundant interactions; sparse categorical expectations limit Chi-square interpretation. MI is estimator/seed-dependent, MDI favors continuous/high-cardinality attributes and depends on encoding, and RFE depends on scale, regularization and the frozen classifier. Selection does not establish causal relevance.

PCA reaches 90%/95% variance at 15/20 components; its first two explain about 35.69%. PCA-50% performs worse than RFE-50 at 26 dimensions, illustrating that variance preservation is not predictive utility. PCA/t-SNE reuse 5,000 persisted visualization IDs; t-SNE uses perplexity 30, seed 42 and 50 PCA inputs. Apparent grade-associated islands are descriptive, not held-out classification evidence. UMAP is outside the approved library scope.

PCA-100% retains **13 prediction disagreements** (3, 2, 2, 1, 5) without convergence warnings. Probability differences reach about 0.04448; these are not merely machine-epsilon flips. **Reviewer-reported diagnostics**, not independently repeated by Codex, found rank 42 with 51 unwhitened components, very small orthogonality/reconstruction errors, saved-probability agreement under default refits, 12 disagreements after centering alone, and zero with tight-tolerance LBFGS or Newton-Cholesky. This supports finite optimization and intercept reparameterization as explanations. Official solver settings remain unchanged; no post-hoc tolerance or diagnostic solver enters selection.

Sequential selection on reused CV folds creates winner-selection optimism. Sample SD is not a confidence interval or equivalence test. Holdout performance remains unmeasured.

## Review corrections and reproducibility

The initial independent **REJECT** concerned reproducibility; mathematical correctness, leakage prevention, scientific selection and library compliance passed. Subsequent corrections addressed:

| Finding | Completed correction |
| --- | --- |
| B-1 | Schema-aware CSV comparison, including mixed fold identifiers, while retaining numeric precision and separate byte checks. |
| B-2 | Section-scoped dependency identities, shared/configuration dependencies and verified actual BLAS profiles; requested-core metadata retained separately. |
| B-3 | Current-evidence validation replaces the hard-coded historical commit gate; mode-aware prerequisite recovery supports missing caches and smoke isolation. |
| N-1–N-8 | Repaired mathematics and wording, numerical statistical reporting, VIF interpretation, labeled plots, isolated tests, required-result registration and unchanged selection rules. |
| D-1 / D-3 | Notebook 02 included in the built book; genuine sequential execution and measured regeneration `seconds` recorded. |

Recorded checks include four correction tests, 12 selector tests, cold regeneration and read-only verification of **43 + 122 units**, plus isolated full execution with counts **1?23**. The **24 canonical Phase 4A/4.6/4.7 CSVs** remained byte-identical. Regenerated science matched accepted evidence, excluding only `compute_seconds` and `seconds`; supplementary statistics were separately checked. The reference profile is single-thread Cooperlake OpenBLAS with verified libraries, binaries and thread controls.

Final N-3 verification confirmed all **35 ANOVA F and 25 Chi-square records** in an untruncated numeric table, exactly matching saved values. Guarded cache-only execution preserved 5,611 protected files. Earlier archival checks verified 757 original scientific/provenance files, excluding operational locks. Recorded warnings-as-errors builds included Notebook 02; whitespace checks passed.

### Runtime provenance

| Measurement | Encoding seconds | Selection seconds |
| --- | ---: | ---: |
| Original experiments | 10.844545500003733 | Not measured |
| Student main cold regeneration | 11.945749600010458 | 134.34995439997874 |
| Isolated full regeneration | 11.791456200007815 | 141.68779480000376 |

These are section-invocation measurements, not total notebook runtime. The original selection CV compute-time sum, **19.866022299887845 seconds**, excludes scoring, descriptive analysis and overhead; it does not recover the missing original wall-clock duration.

## English standardization and remaining scope

English is the reporting standard, with consistent terms for macro-F1, sample SD, original attributes and encoded columns. Current public README/index text is in English. Historical development records and inherited labels retain their provenance; this consolidation rewrites no scientific artifact for language.

**Latest-refresh boundary:** the current Notebook 02 differs from the last verified N-3 copy, SHA-256 `6180beb85d7dd6fe96a3e4421a1c1b1a7aec29bc164f35ef8d2ce3831f30f44c`. N-3 PASS and recorded execution counts apply to that verified copy. Subsequent student language edits or notebook refresh are not independently reverified here. Neither prior verification nor the student-reported ACCEPT should be presented as a new Codex check of those edits.

Phase 7 retains D-2/D-4 and applicable inherited deferrals, including **Thebe JavaScript/browser-console diagnostics**: static build success does not establish interactive execution. Other retained work concerns native Linux/alternate-backend numerical portability, whole-project runtime, row-order sensitivity, broader helper/error-handling audits, bibliography, and final publication/language QA after remaining chapters.

## Evidence record

- [Section 4.7 scientific closeout](Phase4B2_Implementation_Report.md) and [correction/verification history](Phase4B_Reproducibility_Corrections.md).
- Canonical results: `results/tabular_encoding_*.csv`, `results/tabular_selection_*.csv` and `results/tabular_pca_variance.csv`.
- Main completions: `data/processed/full/phase4/{encoding,selection}/completion.json`.
- Original archive: `data/processed/evidence_archive/student_reproduction_1796438570817957300/`.
- Isolated full execution: `data/processed/isolated_reproduction/1796438765275634700/execution.json`.
- Detailed full verification and N-3 records: `data/processed/fast/phase4/review_corrections/post_correction/verification.json` and `n3_presentation/verification.json`, including hashes and preserved executed copies.

All historical reports and experiment evidence are retained. This consolidation changes only this new report; it does not authorize or begin Phase 4C.
