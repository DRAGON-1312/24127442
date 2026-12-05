# Phase 4C Consolidated Report

Sections 4.8–4.10 of the tabular chapter, under Design V3.6. Detailed analysis is in [Notebook 02](book/02_preprocessing_tabular.ipynb).

## Status

The full development experiments, the first preregistered holdout evaluation and the verification are complete. Saved results pass the checks listed below. When this report was written, the Notebook 02 outputs for Sections 4.8–4.10 had not yet been refreshed.

## Frozen procedure

MICE → Keep → StandardScaler → F1-E1 (One-Hot with `intent_grade`) → RFE-50 (26 of 51 columns) → no rebalancing → LogisticRegression(`max_iter=2000, random_state=42`), preceded by the correlation filter. Configuration: `results/tabular_final_config.csv`, SHA-256 `d5a36a077456ee78f166c0131f2fa6d9abc855a5a1450429a2b2b0e380acbeec` (file with LF line endings, as written; a CRLF checkout changes the byte hash but not the content checks).

## 4.8 Class imbalance (5-fold development CV)

| Variant | Macro-F1 | ROC-AUC | P1 | R1 | Invalid-category rows |
| --- | --- | --- | --- | --- | --- |
| **None** | **0.7969 ± 0.0089** | 0.8681 | 0.825 | 0.562 | — |
| class_weight | 0.7585 ± 0.0075 | 0.8692 | 0.554 | 0.767 | — |
| RUS | 0.7572 ± 0.0087 | 0.8685 | 0.551 | 0.768 | — |
| SMOTE | 0.7577 ± 0.0075 | 0.8688 | 0.553 | 0.765 | 4.8% |
| ADASYN | 0.6904 ± 0.0151 | 0.8624 | 0.443 | 0.817 | 7.3% |

None has the highest mean, every alternative is lower in all five folds, and none is within the 0.005 tolerance. Rebalancing trades precision of the default class for recall at threshold 0.5; except for ADASYN it barely changes ranking quality, and it removes calibration to the original prior.

## 4.9 Final pipeline

- The pipeline rebuilt from the configuration file reproduces the 4.8 winner exactly on all five folds (mean 0.7968645654436495).
- Eight leakage and inference checks pass (fit scope, target exclusion, single-row consistency, unseen categories, missing values, unchanged input).
- Refit on 25,931 rows: no column removed by the correlation filter; 18 rare `intent_grade` levels pooled; 19 of the 26 kept columns were kept in all five folds.

## 4.10 Ablation (development folds; Δ = final − replacement)

| Row | Change | ΔF1 | ΔROC-AUC |
| --- | --- | --- | --- |
| A1 | median imputation | 0 | 0 |
| A2, A3, A4, A7 | — | same as final | same as final |
| A5 | no `intent_grade` | +0.0179 | −0.0003 |
| A6 | no feature selection | −0.0045 | −0.0095 |
| AB | all baselines | +0.0152 | −0.0013 |

Sum of A1–A7: ΔF1 0.0134 (residual −0.0018), ΔAUC −0.0098 (residual −0.0085). Effects are not additive.

## 4.10 Holdout (6,483 rows; 95% paired bootstrap, B = 2000, seed 42)

| Model | Macro-F1 | ROC-AUC | F1 difference from final | AUC difference from final |
| --- | --- | --- | --- | --- |
| **Final (primary)** | **0.7929** [0.7799, 0.8065] | **0.8615** [0.8482, 0.8739] | — | — |
| Dummy | 0.4386 | 0.5000 | −0.3543 [−0.3680, −0.3408] | −0.3615 [−0.3739, −0.3482] |
| Random Forest | 0.8288 | 0.8508 | +0.0359 [+0.0262, +0.0452] | −0.0107 [−0.0217, +0.0005] |
| class_weight | 0.7557 | 0.8623 | −0.0373 [−0.0505, −0.0241] | +0.0007 [−0.0004, +0.0018] |
| RUS | 0.7556 | 0.8621 | −0.0373 [−0.0503, −0.0241] | +0.0005 [−0.0007, +0.0017] |
| SMOTE | 0.7553 | 0.8619 | −0.0376 [−0.0509, −0.0245] | +0.0003 [−0.0007, +0.0012] |
| ADASYN | 0.6674 | 0.8537 | −0.1256 [−0.1405, −0.1105] | −0.0079 [−0.0125, −0.0036] |
| AB | 0.7801 | 0.8694 | −0.0128 [−0.0246, −0.0013] | +0.0079 [+0.0026, +0.0129] |

Primary model: precision 0.827 and recall 0.551 for defaults (781 found, 637 missed, 163 false alarms). Development CV was 0.7969 macro-F1 and 0.8681 ROC-AUC; both lie inside the holdout intervals.

**Against AB**, the selected preprocessing gains macro-F1 (+0.0128) and loses ROC-AUC (−0.0079), mainly through fewer false alarms (163 against 249) with slightly fewer defaults found (781 against 791). The intervals describe resampling of one holdout split, are not adjusted for multiple comparisons and are not significance tests; the F1 gain's lower end is only 0.0013. Random Forest and all other secondary models do not replace the primary model, and nothing was changed after the holdout was seen.

## Limitations

- Sequential selection on reused folds makes development scores and ablation differences optimistic; it does not search jointly.
- RFE-50 was accepted on macro-F1 only; removing it would raise development ROC-AUC by 0.0095.
- Imputation does not affect the final classifier: RFE drops both columns that have missing values (`person_emp_length`, `loan_int_rate`), so A1 is identical to the final pipeline.
- The frozen MICE setting stops after one round (`n_iter = 1`) in the classification pipeline, because scikit-learn's tolerance scales with the largest unscaled value (income). It was not changed.
- No misclassification costs, threshold tuning or calibration analysis.
- One holdout split from data of unknown origin, without a temporal split.

## Measured runtime (single-thread Cooperlake OpenBLAS)

| Stage | Wall-clock seconds | Model fit and predict seconds |
| --- | ---: | ---: |
| 4.8 imbalance (25 units) | 49.6 | 26.9 |
| 4.9 final (6 units) | 4.7 | 2.1 |
| 4.10 ablation (20 units) | 9.6 | 5.0 |
| Development total | 64.0 | 34.0 |
| 4.10 holdout (8 models and bootstrap) | 30.1 | 18.2 |

Stage times exclude interpreter start-up and upstream evidence checks. Source: stage `completion.json` and `progress.log` under `data/processed/full/phase4/`.

## Verification

- `scripts/phase4c.py verify` passes for all four stages without refitting.
- All eight result files match their schemas.
- Holdout ledger: one entry, "first preregistered evaluation", started 2026-12-05T04:21:30Z, predictions saved; no re-evaluation. Its identity matches the prediction metadata, which matches the frozen configuration; the prediction and holdout file checksums match.
- All six holdout metrics of all eight models, recomputed from saved predictions with scikit-learn, equal the saved values. The paired bootstrap of AB minus final (F1 and ROC-AUC), recomputed independently, matches to within 2 × 10⁻¹⁶.
- The 64 result files that existed before Phase 4C are byte-identical; Sections 4.6 and 4.7 verify.

The ledger and predictions are local files under `data/`, which Git does not track.

## Implementation notes

- `bootstrap_holdout` is in `src/tabular.py`, not in `src/stats_utils.py` as the design places it. Moving it would invalidate the accepted 4.6/4.7 cache identities.
- Eight new files are registered as required results for the final publication stage.
- Sections 4.3–4.5 cache identities hash all of `src/tabular.py`; they are recomputed, and checked against the accepted values, when Chapter 2 is next executed.

## Deferred to Phase 7

- Inherited Phase 3 items F4, N1 and N2.
- Native Linux and other BLAS backends; cross-platform numerical tolerance; the unexplained KNN differences; row-order sensitivity.
- Whole-project runtime measurement and README entry.
- Review of broad `ValueError` handling and of fingerprint coverage of scaling helpers.
- Items D-2 and D-4, retained by the [Phase 4B report](Phase4B_Consolidated_Report.md).
- Cleanup of recovery staging and isolated verification folders without touching accepted artifacts; line-ending-only changes.
- Interactive (Thebe) diagnostics, bibliography checks and final publication and language review after the remaining chapters.
