# Phase 4A Consolidated Implementation and Verification Report

**Final status: OFFICIALLY ACCEPTED within the student-approved profile-specific scientific scope.**

The student has confirmed Claude Code's final independent **ACCEPT** recommendation and officially accepted Phase 4A. No standalone final-review transcript was supplied locally; this records the student's explicit notice, not a claim that the assistant performed or reran that independent review. Acceptance does not certify comprehensive cross-hardware numerical equivalence or authorize Phase 4B.

Evidence labels: **measured** values come from accepted CSVs, executed notebooks or saved run records; **verified** conclusions come from saved integrity/arithmetic/decision checks; **review-reported** identifies results in supplied reviews; **hypothesis** and **limitation** identify mechanisms or guarantees not established by saved evidence. No experiments were rerun for closeout.

## 1. Scope and checkpoint history

Workspace: repository root, resolved with `git rev-parse --show-toplevel`. Design V3.5 and the approved implementation specification govern Sections 4.3-4.5. Preparation remains full (`FAST=False`) with V3.2 provenance; the separate Phase 4 experiment flag controls full/smoke execution. Source versions, G2 decisions, retained values, split/fold manifests and Phase 1-3 artifacts remain preserved. This is the Phase 4A closeout report, not the final whole-assignment `book/report.md`.

| Milestone | Commit | Meaning |
| --- | --- | --- |
| Phase 3 | `938d79c3bee118d59ce3921187c85fd5b1bda99e` | Accepted tabular EDA |
| 4A.1 | `6d3e3b86157c5b75bc5f2698f0e0b088480eca77` | Infrastructure and imputation |
| 4A.2 | `038d144089ac643f03e03c616dd7eccf37209244` | Outlier detection and treatment |
| 4A.3 / requested baseline | `2f456a3e2f350bd70b501e51b19077b001ff805b` | Scaling and accepted scientific CSVs |
| Accepted review fixes | Uncommitted working tree over `2f456a3` | No new commit identifier is invented; Git action awaits student approval |

Saved numerical environment: Python 3.11.9, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, SciPy 1.13.1, statsmodels 0.14.4 and imbalanced-learn 0.12.4. Six thread controls are set to one before numerical imports. Runtime queries verified both NumPy and SciPy OpenBLAS cores: Cooperlake in the default profile, Haswell in the forced profile. Library binaries match across profiles and both use one active thread. These facts establish a pinned Windows comparison, not validation of other hardware or operating systems.

## 2. Checkpoint 4A.1: reconstruction-selected imputation

**Methods and parameters.** All 25,931 development rows and seven configured numeric features are used; target and row ID are not predictors. CorrelationFilter is absent from reconstruction. A dedicated `default_rng(42)` hides `floor(0.10 * observed_count)` cells per feature: 17,832 cells in one shared mask. Real missing values are not scored. Configured feature order/canonical observed-ID order control mask generation; the five existing manifest folds are retained.

Candidates in exact tie order: mean, median, most_frequent, KNN-3, KNN-5, KNN-10, MICE. KNN uses all training-fold donors, uniform weights, the pinned missing-value distance implementation, train-fitted StandardScaler and inverse transformation. MICE uses IterativeImputer(max_iter=10, random_state=42), approved defaults and no posterior sampling. Posterior-avg averages five posterior draws with seeds 0-4 and remains illustrative/ineligible. No donor subsampling or parameter tuning was introduced.

Saved effective MICE parameters also record tol=0.001, initial_strategy='mean', imputation_order='ascending', n_nearest_features=None, skip_complete=False and unconstrained min/max bounds. Full effective defaults/overrides are preserved in cache identities; no diagnostic clipping is introduced.

For each feature/fold, compute artificially hidden validation-cell RMSE and divide by observed masked-training sample SD (`ddof=1`) for NRMSE. Macro-average eligible features within folds, then equally average five folds. Zero-SD exclusions retain explained diagnostics/raw RMSE; insufficient/all-missing training data, invalid scoring cells or nonfinite required scores stop selection. Select the minimum unrounded eligible mean, without tolerance or downstream F1 reselection.

**Measured canonical results:**

| Imputer | Mean NRMSE | Fold sample SD | Eligible |
| --- | --- | --- | --- |
| mean | 0.956872760632 | 0.022197077651 | True |
| median | 0.988420520921 | 0.024068116193 | True |
| most_frequent | 1.203471995096 | 0.035293168988 | True |
| knn3 | 0.961880089174 | 0.029304152143 | True |
| knn5 | 0.897126125727 | 0.024489490786 | True |
| knn10 | 0.844311068917 | 0.025344032019 | True |
| mice | 0.718302528861 | 0.035781322543 | True |
| posterior_avg | 0.804909660665 | 0.034168517662 | False |


**Verified conclusion:** MICE is selected, mean NRMSE 0.7183025288611946, with a 0.12600854005557283 gap to the next eligible method, KNN-10. Variance shrinkage, negative/out-of-range predictions and convergence limitations remain disclosed. Zero warnings do not prove convergence or posterior-chain mixing. MICE stopped after 5,5,4,4,6 iterations; each posterior draw used 10 iterations. Artificial missingness reconstruction does not establish performance on truly missing entries.

## 3. Checkpoint 4A.2: detection and treatment

**Descriptive branch.** Refit MICE and StandardScaler on seven numeric development features, separately from treatment CV. IQR uses linear quartiles and 1.5-IQR fences; Z-score uses threshold 3 and population SD. IsolationForest uses contamination 0.01, 0.05 and 0.1, random_state=42 and pinned defaults. LOF uses 10,20,50 neighbours and `contamination='auto'` (offset -1.5). DBSCAN uses min_samples=14 and the linear 0.99 quantile of explicitly queried `kneighbors(C)` 14th distances, including self, for eps. Nonpositive eps stops execution.

| Detector | Measured flagged rows |
| --- | ---: |
| IQR | 4,505 |
| Z-score | 1,426 |
| IF-0.01 / IF-0.05 / IF-0.1 | 260 / 1,297 / 2,593 |
| LOF-10 / LOF-20 / LOF-50 | 37 / 49 / 81 |
| DBSCAN | 118 |

Canonical DBSCAN eps is 2.0375440089963037; noise rate is 0.455054%. Common space has 416 duplicate rows beyond the first, 832 participating rows and 25,515 unique points. All nine flag sets match between tested profiles.

**Diagnostics.** Jaccard includes its set-size upper bound. All 63 planned KS tests are defined; one BH family yields 22 significant tests: IF-0.1 7, IQR 6, IF-0.05 5, Z-score 4; other configurations have none. Largest IQR shifts are age (D=0.069973568), credit history (0.063087666), loan amount (0.061255205), income (0.055486251). LOF-10/20 has the strongest distinct-pair Jaccard, 0.535714286; IQR/LOF-10 is lowest, 0.007765698, near its size ceiling 0.008213097. Retained samples are nested, giving D <= removal proportion; KS p-values are descriptive and BH does not repair independence. No anomaly ground truth supports accuracy rankings.

**Treatment CV.** Physical order: CorrelationFilter -> fold-fitted MICE -> treatment -> StandardScaler + One-Hot -> LogisticRegression(max_iter=2000, random_state=42). CorrelationFilter uses original training Pearson/Spearman matrices, the approved 0.9 threshold and deterministic feature-order tie rules. Remove uses IF(contamination=0.01, random_state=42) on imputed training numeric data through FunctionSampler(validate=False), supplemented by schema/finite/alignment checks; all validation rows remain. Capping learns training IQR thresholds and transforms both partitions; Keep retains all values/rows.

| Treatment | Mean F1-macro | Fold sample SD | Gap to maximum |
| --- | --- | --- | --- |
| Keep | 0.781834620128 | 0.007997349164 | 0.002253089787 |
| Capping | 0.784087709915 | 0.007669032810 | 0.000000000000 |
| Remove | 0.781050315340 | 0.009454461443 | 0.003037394575 |


**Verified conclusion:** Keep is the simplest candidate within 0.005 of maximum unrounded mean F1. Its gap is 0.0022530897873666023, leaving 0.002746910212633398 inside the boundary. All three treatments qualify. No correlation columns were dropped; folds use seven numeric/four categorical predictors. Each treatment predicts every development row once across CV. Remove deletes 208 training rows per fold, retaining class-0 counts 16069,16068,16087,16076,16073 and class-1 counts 4467,4469,4450,4461,4464. Capping changes training cells 4685,4782,4761,4782,4677 and validation cells 1202,1160,1186,1160,1220. Full CV warnings are zero.

**Mandatory limitation:** Remove uses Isolation Forest while Capping uses IQR; comparison mixes detector and treatment effects. These experiments do not isolate removing versus capping, quantify imputation uncertainty, establish causality or validate extreme observations as errors. All accepted fits retain the prepared-development row order.

## 4. Checkpoint 4A.3: scaling

Candidates in simplicity order: Standard, MinMax, Robust, Quantile-uniform, Quantile-normal, Rule. Each uses fold-local MICE/Keep, original F0 predictors, OneHotEncoder(handle_unknown='ignore') and LogisticRegression(max_iter=2000, random_state=42). All Quantile branches use n_quantiles=1000, subsample=None, random_state=42. No tuning occurred.

The saved classifier identity fixes solver='lbfgs', penalty='l2', C=1.0, tol=0.0001, class_weight=None and fit_intercept=True, in addition to the explicit iteration limit/seed. These pinned settings are shared by treatment/scaler CV; no parallelism parameter is explicitly configured.

RuleScaler uses post-treatment training diagnostics: BH-adjusted normality p >= 0.05 -> Standard; otherwise IQR outlier fraction > 0.05 -> Robust; otherwise absolute skewness > 1 -> Quantile-normal; otherwise MinMax. Normality uses Shapiro for n <= 5000 and D'Agostino-Pearson otherwise, with per-fit feature BH families. Descriptive/five-fold choices agree: loan_amnt -> Robust, loan_int_rate -> MinMax, five other features -> Quantile-normal. All 42 diagnostic rows reject normality; reported zero p-values can reflect underflow.

| Scaler | Mean F1-macro | Fold sample SD | Gap to maximum |
| --- | --- | --- | --- |
| Standard | 0.781834620128 | 0.007997349164 | 0.000000000000 |
| MinMax | 0.780452933233 | 0.007512461738 | 0.001381686894 |
| Robust | 0.781659628568 | 0.008147115038 | 0.000174991559 |
| Quantile-uniform | 0.750585842752 | 0.010145933555 | 0.031248777376 |
| Quantile-normal | 0.768376724839 | 0.009260786616 | 0.013457895289 |
| Rule | 0.772607597858 | 0.008942865034 | 0.009227022270 |


**Verified conclusion:** Standard is selected. Its maximum unrounded mean is 0.7818346201275137, threshold 0.7768346201275137; Standard, MinMax and Robust qualify. Standard reproduces Keep fold scores exactly. All 30 CV scores are valid; no candidate is excluded in measured full runs.

The separate post-Keep descriptive population has 25,931 rows, class counts 20,261/5,670. BH covers 42 median-centred Levene tests; 34 adjusted p-values are below 0.05. Affine transformations preserve per-feature Levene p-values/effect ratios mathematically; significance does not establish predictive superiority. Seven violin figures share one persisted 5,000-ID rendering sample; fitting/tests/CV use all applicable rows. MinMax maps 25,901 incomes (99.884308%) below 0.1. Quantile-normal maps 483 interest-rate values below -5, minimum -5.199337582605575. Shape changes are descriptive, not selection criteria.

## 5. Measured runtimes and actual cache statistics

| Record | 4.3 seconds | 4.4 seconds | 4.5 seconds |
| --- | ---: | ---: | ---: |
| Historical accepted checkpoint documentation | 42.577 | 20.864 | 10.407396399998106 |
| Default/Cooperlake cold notebook | 47.04981590001262 | 19.48009609998553 | 11.154429799993522 |
| Haswell cold notebook | 39.45147790000192 | 18.601796800008742 | 10.69169099998544 |

Historical values are accepted README/notebook records; 4A.3 also has `scaling/user_full_run.json`. A separate uncached 4A.1 review rerun measured 54.56317670000135 seconds in `full/phase4/review_fixes/full_rerun.json`, with zero hits. These are distinct invocations. Later 4.4/4.5 durations include validated cached upstream work. Cached per-fold compute times are not new wall-clock times; no sum here establishes whole-book runtime or the 90-minute target.

Both profiles started without `data/processed/full/phase4/` and executed 16 code cells sequentially:

| Stage | Newly computed entries | Valid upstream hits |
| --- | ---: | ---: |
| First 4.3 | 40/40 method-folds | 0 |
| First 4.4 | 24/24: nine detectors + 15 treatment folds | 40 imputation |
| 4.5 | 36/36: six descriptions + 30 scaler folds | 40 imputation + 24 outlier |

Common spaces, masks and visualization IDs are additional artifacts, not part of these entry counts. Notebook streams, not hard-coded claims, establish hits/misses. Strict inspection validated 104 completed cache payloads. Main Notebook 02 copies all 16 outputs/counts/execution-metadata sets from `b2_full_default`, including three Active OpenBLAS lines and one zero-difference NUMERICAL_REPORT. Sources/runtime fingerprints match; synchronization required no new experiment.

## 6. Independent findings and resolutions

| Finding | Resolution and evidence |
| --- | --- |
| F1: fresh-clone independence | Approved upstream runners validate/reuse/regenerate prerequisites; missing masks/artifacts no longer prevent execution. Both full cold profiles complete. Phase 2 recovery remains staged/selective. |
| F2: false cache/dependency claims | Real runners replace load-only prerequisites; actual decisions are reported; code/data/environment/selection identities, schemas and checksums govern reuse. Corruption fixtures show reconstruction hits 0/40/39, outlier 0/24/23, scaling 36/35. |
| F3: failure classification | Fatal SafetyContractViolation separates leakage/alignment/integrity/infrastructure errors from eligible estimator-local CandidateFailure; injected fatal/default failures stop and candidate exclusions are recorded. Remaining full-mode treatment schema conflict is explicitly OPEN_PRE_PHASE4B. |
| F4: encoding | Mathematical minus/inequality/arrow/multiplication symbols restored. |
| F5: violin analysis | Measured affine-shape, income-compression, quantile-tail and Rule interpretation added, with sampling/predictive limitations. |
| F6: KS/BH/Jaccard analysis | Added detector-specific significance counts, largest shifts, overlap extremes, size bounds and nested-sample limitations. |
| F7: README | Corrected V3.5/implemented status; current README records final acceptance. |
| B1: stale outputs/lost analysis | Restored baseline cell 29 science/table without obsolete reproduction subsection; matched current default outputs and execution metadata; audited 23 Markdown cells/105 scientific paragraphs or segments; both warnings-as-errors builds passed. |
| B2: cross-kernel exact-comparison failure | Immutable canonical references, separate regenerated outputs, dedicated exact checking and per-field reports separate integrity, execution, conclusion stability and numerical equivalence. Actual BLAS core identities enter caches; clone verification reconstructs all 15 tables from regenerated payload/trace/mask/manifest evidence. |

Targeted tests reject altered/missing regenerated tables, corrupt caches and incorrect active cores. Safety/default failures and MemoryError/OSError/RuntimeError/interrupts remain fatal. Exact verification rejects scientific drift; normal execution reports it without rewriting references. Smoke remains provisional/isolated. Same-profile repeated scientific comparisons pass. Historical verifier rows remain append-only evidence, not relabelled as new executions.

## 7. All 536 numerical differences

Tracked full ledger: `results/phase4a_evidence/comparison/differences.csv` (110,081 bytes), byte-identical to the original `data/processed/fast/phase4/review_fixes/b2_full_comparison/differences.csv`. SHA-256 `4071af329e09b1494b899607f02bae38051d33d2f3e34a6d8f9ade5dea5ec505`.

| Changed scientific table | Fields | Maximum absolute delta | Maximum relative delta |
| --- | --- | --- | --- |
| tabular_imputation_diagnostics.csv | 355 | 58.88667 | 0.004932828089 |
| tabular_imputation_folds.csv | 17 | 0.0003304084456 | 0.0003793663159 |
| tabular_imputation_selection.csv | 1 | 3.330669074e-16 | 4.636861128e-16 |
| tabular_imputation_summary.csv | 55 | 12.52987536 | 0.02577153879 |
| tabular_outlier_diagnostics.csv | 15 | Not applicable | Not applicable |
| tabular_outlier_rates.csv | 1 | 7.105427358e-15 | 3.487250988e-15 |
| tabular_scaling_choices.csv | 29 | 8.753886505e-12 | 4.398226012e-12 |
| tabular_scaling_levene.csv | 63 | 2.302158464e-12 | 3.310749054e-14 |


Relative delta is abs(Haswell-Cooperlake)/abs(Cooperlake). Maxima have different units and are not a tolerance. There are 521 numerical fields and 15 nonnumeric prediction-file checksums. Scientific-origin grouping: KNN-5 40; KNN-10 36; MICE 156 (including its selected mean); Posterior-avg 196; downstream eps/Rule/Levene 93; hash propagation 15.

KNN contributes 45 feature-diagnostic fields, seven fold scores and 24 summaries. KNN-5 affects folds 2-5; KNN-10 folds 3-5. Mean, median, most_frequent and KNN-3 are exact. Largest income RMSE change: 58.88667000440182 (KNN-5/fold 2); largest feature-NRMSE change: 0.002305849613730482. Mean NRMSE increases by 0.0001179649977063324 for KNN-5 and 0.00009181239219602233 for KNN-10. Largest relative field change: 2.5771538786%, KNN-5 loan-amount RMSE fold-SD. These are genuine metric changes, not all last-bit rounding.

MICE/Posterior-avg changes are small and roundoff-compatible, not certified by a global error bound. All 15 outlier JSON differences are prediction SHA changes alone; train/retained/validation ID hashes match. Probabilities vary while all 45 validation class-prediction arrays match. Largest supplementary probability change: 3.070942781735475e-7 (Quantile-normal/fold 5), below minimum observed classification-boundary distance 3.864178927615036e-6. Trace probabilities are supplementary evidence, not additional entries in the 536-field ledger.

**Hypotheses/limitations:** boundary-donor changes are plausible for KNN's `argpartition`/distance arithmetic, but donor IDs/boundary distances were not saved, so that mechanism is unverified. Optimization sensitivity may amplify tiny inputs, but fitted coefficients/histories are unavailable. No instruction-level cause is claimed for every field; no tolerance was fitted to Haswell maxima. Comprehensive error analysis is incomplete.

Seven tables are exact excluding approved timing fields: outlier CV, Jaccard, Jaccard bounds, KS, selection; scaling CV and selection. All nine detector flag sets match. Significance decisions remain KS/BH 22/63 and Levene/BH 34/42; all 42 Rule normality decisions/choices match. Eligibility, primary rankings, per-fold imputer rankings and feature-RMSE rankings are unchanged. Tiny raw Levene-statistic ordering changes occur within affine-equivalent ties for employment length/interest rate, without changing significance or predictive selection.

Margins are disclosed, not assumed equal: MICE-to-KNN-10 changes from 0.12600854005557283 to 0.12610035244776918. Treatment/scaler margins and all 45 F1 fold scores are exact. This establishes tested conclusion stability, not comprehensive metric equivalence.

## 8. Binding student-approved acceptance policy

1. Cooperlake is the canonical reference; exact science excludes only `compute_seconds` and `seconds`.
2. Execution portability and verified scientific-conclusion stability are accepted for these two pinned Windows Cooperlake/Haswell profiles.
3. Comprehensive cross-hardware numerical equivalence remains **NOT_CERTIFIED**. Preserve all 536 differences, especially 76 KNN fields; original Haswell/pair numerical reports remain **REVIEW_REQUIRED**.
4. Strict artifact integrity, invariants, independent selections and immutable accepted results remain mandatory.
5. No arbitrary tolerance is introduced and not every difference is claimed to be roundoff.
6. The unresolved KNN mechanism and comprehensive numerical analysis are documented Phase 7 limitations if needed.
7. No observed-stability claim extends to untested hardware, BLAS builds or operating systems.

Separate statuses: execution **PASS**; conclusion stability **APPROVED_PROFILE_SPECIFIC**; comprehensive equivalence **NOT_CERTIFIED**. Final independent **ACCEPT**, communicated by the student, applies within this scope. Numerical reports and the future Phase 4B gate remain intact.

## 9. Mandatory pre-Phase-4B work

**OPEN_PRE_PHASE4B: Section 4.4 full-mode candidate-exclusion/schema conflict.** Candidate failures can add status/reason fields in treatment CV and eligibility/exclusion fields in selection, while full-mode regenerated-result validation expects successful-run schemas. Reconcile them and verify legitimate non-default exclusions before Phase 4B. Preserve fatal safety/infrastructure checks, required terminal folds/default-candidate stop rules, strict cache integrity, immutable CSVs, approved parameters and unrounded selection rules.

This remains documented but deliberately unfixed. Accepted full runs contain no exclusions. F3 passes within its independently accepted tested scope: fatal safety/infrastructure injections stop execution and targeted eligible-failure fixtures pass. This does not prove full-mode completion after an eligible non-default treatment fails: failure-aware tables can conflict with the regenerated-result validator's successful-run schema. Verify that branch end to end in an isolated full-mode exclusion fixture before closing OPEN_PRE_PHASE4B. Preserve terminal-fold accounting and fatal contracts; do not discard failed folds, weaken validation or overwrite canonical results. This gate is not a Phase 7 deferral and does not imply readiness to implement Phase 4B. No Phase 4B work is authorized by closeout.

## 10. Consolidated Phase 7 register

Sources: V3.5 section 12, supplied independent Phase 4A review, checkpoint records and subsequent student-approved limitations. Historical resolved F1-F7/B1-B2 blockers are not reopened.

| Item | Deferred work and evidence boundary |
| --- | --- |
| Phase 3 F4/N1/N2 | Preserve the exact inherited labels carried by V3.5 section 12. Their detailed original review wording is absent from supplied local evidence; retrieve that review before defining/closing them. No descriptions are invented. |
| Native Linux numerics | Full native numerical verification/recovery remains unverified. Linux text checks and LF/CRLF simulations do not establish numerical portability. |
| Future cross-OS policy | Define/approve any Windows/Linux policy from justified analysis and require applicable selections to agree. Present Windows profile approval supplies no generic tolerance or cross-OS guarantee. |
| KNN mechanism | Investigate boundary/tie sensitivity if needed; the explanation is unverified. Preserve the 76-field subset. |
| Comprehensive error analysis | If needed, derive method/conditioning-aware bounds and assess propagated probability/statistical changes; never infer arbitrary bounds from Haswell maxima. |
| Row-order sensitivity | Independent-review-reported sorting changes Remove mean F1 from 0.781050 to 0.780474 and some Jaccards by up to 0.047; Keep stays selected. Retain accepted prepared order. These alternatives were not rerun at closeout. |
| Scaling helper coverage | Audit omitted cache-fingerprinted helpers, including `scaling_choices`, as flagged in the review. Strict payload integrity remains required. No change is made here. |
| Staging cleanup | Clean validated recovery staging under an approved plan without altering accepted artifacts. Closeout deletes nothing. |
| Newline-only tracked churn | Verify canonical text hashes; avoid commits solely due to LF/CRLF changes. Retain byte-strict raw identities/corruption rejection. |
| Whole-project runtime | Measure complete clean full execution against the 90-minute target. Individual Phase 4A invocations do not prove feasibility. |
| Publication wording/language | Audit whole-book process wording and Notebook 01 Vietnamese versus 4.3-4.5 English. Current Notebook 02 science is restored. The Phase 1 index still has historical Hotel Booking/setup text; reconcile it with accepted Credit data before publication, without editing it here. |
| Bibliographic verification | Inspect original books identified in V3.5 before final-report citations: Hastie et al., Agresti, Cover & Thomas, Belsley et al., Efron & Tibshirani. Label Opitz & Burst (2019) a preprint. No unread source is claimed verified. |
| Environment/publication record | Retain pinned versions/applicable CPU-GPU last-digit limitations and complete final book/TOC/report publication checks after remaining phases. CPU evidence does not validate future GPU experiments. |
| Non-OpenBLAS environment compatibility | Audit untested MKL, Accelerate, BLIS and other backends; active-runtime identification currently expects pinned NumPy/SciPy OpenBLAS. No alternate-backend execution or numerical equivalence is certified. Do not bypass strict profile identification. |
| Overly broad ValueError handling | Audit generic ValueError catches that may classify failures as eligible estimator failures or cache misses. Narrow boundaries while retaining fatal leakage/alignment/schema/integrity/infrastructure contracts. This broader audit does not replace the OPEN_PRE_PHASE4B treatment-schema gate. |
| Duplicate verification check names | Audit repeated identifiers in append-only verification records; add distinct invocation/context identifiers to future generators. Retain historical rows unchanged rather than rewriting evidence for uniqueness. |
| Manual verification records without executable generators | Identify manually authored inspection/approval records; provide read-only executable generators where feasible. Preserve provenance and distinguish manual student/reviewer verdicts from automated tests. Existing manual rows do not prove a generator exists. |
| Hard-coded review helpers and baseline commit references | Parameterize future helper clone/profile/fixture paths and baseline inputs; record resolved immutable commit IDs. Preserve historical 2f456a3 provenance. Documentation parameterization does not change existing runtime helpers or accepted history. |
| Publication procedure and immutable accepted results | Validate regeneration in isolated clones/fixtures; retain accepted main CSVs and saved outputs unchanged. Keep canonical exact verification excluding only approved timing fields and separate cross-profile reports. Any future result promotion requires explicit review/approval; publication must not silently regenerate the baseline. |
| Supplementary probability differences | Preserve probability traces separately from the 536-field ledger: maximum measured difference 3.070942781735475e-7 (Quantile-normal/fold 5), minimum observed classification-boundary distance 3.864178927615036e-6, and all 45 tested class-prediction arrays equal. These are observations, not a tolerance or comprehensive-equivalence proof; investigate propagation/error mechanisms if needed. |

**Text Pipeline research status:** all **87 research decisions are approved**, as explicitly confirmed by the student. This supersedes wording that leaves research-level choices or simplicity orders pending. Conditional implementation and resource-verification gates remain pending: applicable instructor/library permissions (including tokenizers/sentence-transformers where required), runtime/memory/CPU-GPU feasibility and implementation prerequisites must be satisfied before the relevant later-phase execution. Research approval neither proves those gates were tested nor authorizes starting later phases. Historical pre-4A.1 documentation-pending statements are superseded by completed fixes/final acceptance.

## 11. Lessons and contracts for V3.6

- Make prerequisite recovery/runners, dependency validation, selective promotion and actual cache decisions executable contracts; saved-file existence is insufficient.
- Separate artifact integrity, conclusion acceptance and numerical equivalence; name timing exclusions explicitly.
- Freeze canonical science and save profile-specific regenerated evidence separately; compare actual payloads, not baseline copies.
- Capture actual NumPy/SciPy BLAS cores/binaries/threads/software. A requested core is not proof of activation. Keep input provenance separate from design-document version.
- Preserve dedicated exact checking while allowing portability execution/reporting. Profile-specific approval must never become a universal tolerance.
- Require every method/fold outcome or eligible exclusion; distinguish candidate failure from fatal safety/infrastructure failure and align optional failure schemas before Phase 4B.
- Preserve named DataFrames, X/y alignment, original folds, row-ID exclusion and original correlation-matrix decisions. Avoid surviving-fold averages/rounded selection.
- Expose discontinuities/tie sensitivity. Stable selections do not explain or certify every probability, diagnostic or donor choice.
- Synchronize output/count/metadata sets only after source/fingerprint matching. Protect analytical Markdown against accidental deletion during documentation edits.
- Keep append-only evidence and distinguish measured values, verified implications, review-reported alternatives, hypotheses and limitations.
- Preserve a durable difference ledger, small summaries and hashes; archive full traces/payloads separately from Git, with explicit restoration/input requirements.

These are proposed V3.6 contracts, not new scientific methods or a second new design document.

## 12. Essential local evidence and preservation

| Group | Essential artifacts |
| --- | --- |
| Canonical science/history | Fifteen accepted imputation/outlier/scaling CSVs; append-only verification CSV; checkpoint Git objects; pinned source/configuration/dependency files |
| Current notebook/docs | Main Notebook 02 with all 16 default output/count/metadata sets; README and this report |
| Two full profiles | Both b2_full_default/b2_full_haswell: setup/evidence JSON, source snapshots, executed notebook, three run.json files, generated results/numerical reports, masks/sample/population IDs, cache sidecars/payloads and prediction traces |
| Complete numerical ledger | b2_full_comparison/differences.csv, summary.json, evidence.json; preserve REVIEW_REQUIRED |
| Original checkpoints | Full reconstruction/outlier/scaling caches/traces; review_fixes/full_rerun.json and accepted-science snapshots; recovery/acquisition/text logs; scaling/user_full_run.json, full-verification/preservation records |
| Targeted/smoke evidence | smoke_review_evidence.json, failure/corruption logs, current_smoke_notebook_evidence.json, b2_targeted_policy_evidence.json, smoke notebooks/traces/evidence, cold_full_acceptance_inspection.json and preservation snapshots |
| Final documentation checks | final_doc_fix_book_existing.log/checkpoint.log, approved-policy build logs, temporary checkpoint TOC, 23-cell/105-paragraph regression and exact-output correspondence records |
| Authority/review inputs | Supplied V3.5 design, approved specification, original independent review and student approval/final ACCEPT notice. No nonexistent standalone final-Claude transcript is asserted. |

The curated archive excludes raw datasets, environments, duplicated prepared corpora and generated HTML. It includes the approved credit development input and split/fold manifests once; complete source recovery still needs the retained dataset backup or approved pinned acquisition. Original evidence remains in place.

Current accepted source fingerprints:

- src/config.py: `96f2f797e090dddcc3b61d1eec61209e19dae4d642819b2968b7c7f52db40e6d`
- src/tabular.py: `035eb64b9b9e92b04b7946f8d9516a96eeef0863760eaf96a170064bfe29f058`
- Full difference ledger: `4071af329e09b1494b899607f02bae38051d33d2f3e34a6d8f9ade5dea5ec505`

Canonical scientific content identities below use the runtime's canonical CSV semantics, excluding only the two named timing fields. Raw artifact byte checks remain separate.

| Canonical scientific table | Scientific SHA-256 excluding timing fields |
| --- | --- |
| tabular_imputation_diagnostics.csv | `729700fe7a5cf9ee5dead0ebde8eb906808102e28794c92f209b5ec7be3f6d83` |
| tabular_imputation_folds.csv | `a4445db916704d0cbf386ff86400844a893cf7cc0fb3639dcb1397fc8f707ec6` |
| tabular_imputation_selection.csv | `21313cd2d09e272de5e5866a9214012e8c5cd6934824ae74652b8f58acda97aa` |
| tabular_imputation_summary.csv | `d9676a8567f153709cf15c3fb0cbe0ac0cf90a631ddff07d9e9b6eb792018e3c` |
| tabular_outlier_cv.csv | `9afb9778407bd546f70931b6b7a06ee5a862ac97e54c695797d58128dcb5f8f2` |
| tabular_outlier_diagnostics.csv | `1ecc318143813ff78f82c74199d65caca1ad2136f39081729b4fe5dec92ef25b` |
| tabular_outlier_jaccard.csv | `35f21ec3b0bf474fc66948a89badcded90c0665ce079ec156b1c9a2265e7d771` |
| tabular_outlier_jaccard_bounds.csv | `a64eb09d6a97d39e01d1713cda91b80a16a1a193bf20f35654fd05867ae71cfc` |
| tabular_outlier_ks.csv | `8b649e2165e81368196f0a07c1c2347c7fca08b1f9da7ddafc209accf1f63536` |
| tabular_outlier_rates.csv | `0bc490ee8a591edc704c3b8382ed88823e2d4cd5c58a5d09eba4d836bd6d0c23` |
| tabular_outlier_selection.csv | `bc3444fde1d475bb7295bec669fe6aaf8ff23fa7531743475b9da27d44d29a9f` |
| tabular_scaling_choices.csv | `8d305a568b3d9187ac0a6603320b73ad085751b61b129b1e9ce18b8f20b8d1d8` |
| tabular_scaling_cv.csv | `5651b8432c5015ebb249881a3636b9e1f10410b76aed58b9470202af546e7fb6` |
| tabular_scaling_levene.csv | `f5550788c9f5b8fe88a54ad5611f84044b02832ab69803766b10f984aa851edc` |
| tabular_scaling_selection.csv | `86bcedb87bde5726f2b130ae3b534a422b19e9e8279f1918c7e00a11dedbfdb9` |


### Student-approved small evidence publication

The student authorized tracked publication copies under `results/phase4a_evidence/` after accepting closeout. The original local profile/setup/ledger artifacts remain byte-for-byte and mtime unchanged. Seven source files are preserved in publication copies plus one provenance manifest and one directory-local LF preservation rule; total publication size is 140,230 bytes, with no raw datasets, large caches, model objects or backup ZIPs.

| Publication file | Treatment |
| --- | --- |
| `results/phase4a_evidence/cooperlake/review_clone_setup.json` | Only `/runtime_python` sanitized |
| `results/phase4a_evidence/cooperlake/review_clone_evidence.json` | Byte-identical copy |
| `results/phase4a_evidence/haswell/review_clone_setup.json` | Only `/runtime_python` sanitized |
| `results/phase4a_evidence/haswell/review_clone_evidence.json` | Byte-identical copy |
| `results/phase4a_evidence/comparison/differences.csv` | Byte-identical copy |
| `results/phase4a_evidence/comparison/summary.json` | Byte-identical copy |
| `results/phase4a_evidence/comparison/evidence.json` | Byte-identical copy |
| `results/phase4a_evidence/manifest.json` | Original/copied SHA-256, byte counts and explicit sanitization provenance |
| `results/phase4a_evidence/.gitattributes` | LF checkout rules confined to these JSON/CSV records |

**Disclosed sanitization:** the two original setup files contain an absolute local interpreter location. Only JSON pointer `/runtime_python` is replaced in each publication copy with `<repo>/.venv/Scripts/python.exe`. The substitution preserves all other original bytes and every other decoded field; the other five payload files are byte-identical. No scientific result, fingerprint, checksum reference, numerical verdict, parameter, timing exclusion or selection is altered. Originals keep their actual executable paths. Sanitized setup copies are publication records, not executable replacements for the original setup artifacts.

Structured/text checks found no credentials or other local user/host paths in the selected publication records. SHA-256 values and aggregate diagnostics are expected scientific/provenance content, not credentials. The manifest records repository-relative source/tracked paths, original/copied byte counts and SHA-256 values, and each explicit field substitution without publishing the removed absolute value.

Publication manifest SHA-256: `14e55055beb37e7ff09f7c1318bd5a5d8407221dde5f0a4efa1a8bac112392ba`.

The evidence directory has `*.json text eol=lf` and `*.csv text eol=lf` rules because the repository uses `core.autocrlf=true`. Every payload already uses LF; no evidence bytes are converted. These folder-local rules keep publication checksums stable across future checkouts without changing runtime or repository-wide settings.

Use tracked copies for long-term review references and original ignored directories for runtime/cache inspection. Pair/Haswell reports remain `REVIEW_REQUIRED`; scientific-conclusion approval and numerical-equivalence status remain separate. The exact backup script below already traverses `results/`, so it automatically includes these new small files alongside the unchanged original evidence. Its local workspace paths are intentional command arguments, not fields in the sanitized publication evidence.

## 13. Exact non-destructive PowerShell evidence backup

Run only when the student chooses to archive. This creates a uniquely named ignored destination, copies evidence without moving/deleting sources, writes a checksum manifest, captures tracked Git history/uncommitted patch, creates a ZIP with explicit forward-slash names and verifies the complete entry set, staged bytes, lengths and every SHA-256 from ZIP streams, including the embedded manifest. It runs no notebook/model, stages nothing and performs no commit/push. Staging copies and ZIP remain. Save the printed ZIP hash and copy the verified archive to independent storage for an off-device backup.

The already verified backup procedure is retained. Run inside the repository. Optional source-document locations use environment variables `PHASE4A_IMPLEMENTATION_SPEC`, `PHASE4A_DESIGN_V35` and `PHASE4A_ORIGINAL_REVIEW`; unset/unavailable references remain explicitly warned about. Only repository/reference path inputs are parameterized here; ZIP creation, entry matching and SHA-256 verification are unchanged.

```powershell
$repo = (git rev-parse --show-toplevel).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Run from inside the repository' }
Set-Location -LiteralPath $repo
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
function ConvertTo-ArchivePath([string]$Name) {
    $name = $Name.Replace('\', '/')
    if ([string]::IsNullOrEmpty($name) -or $name.StartsWith('/') -or
        $name.Contains(':') -or $name -match '(^|/)(\.|\.\.|)(/|$)') {
        throw "Unsafe or empty archive path: $Name"
    }
    return $name
}
function Get-StreamSHA256($Stream) {
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($algorithm.ComputeHash($Stream)).Replace('-', '').ToLowerInvariant() }
    finally { $algorithm.Dispose() }
}
function Test-EvidenceArchive([string]$Stage, [string]$Archive) {
    $manifestPath = Join-Path $Stage 'SHA256SUMS.csv'
    $records = @(Import-Csv -LiteralPath $manifestPath)
    if ($records.Count -eq 0) { throw 'Empty checksum manifest' }
    $expected = [System.Collections.Generic.Dictionary[string,object]]::new([StringComparer]::Ordinal)
    foreach ($record in $records) {
        $name = ConvertTo-ArchivePath $record.Path
        if ($name -eq 'SHA256SUMS.csv' -or $expected.ContainsKey($name) -or
            $record.SHA256 -notmatch '^[0-9a-f]{64}$') { throw "Invalid/duplicate manifest record: $name" }
        $expected.Add($name, $record)
    }
    $expected.Add('SHA256SUMS.csv', [pscustomobject]@{
        Bytes = (Get-Item -LiteralPath $manifestPath).Length
        SHA256 = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    })
    $stagedFiles = @(Get-ChildItem -LiteralPath $Stage -Recurse -Force -File)
    if ($stagedFiles.Count -ne $expected.Count) { throw 'Staging/manifest file-count mismatch' }
    foreach ($file in $stagedFiles) {
        $name = ConvertTo-ArchivePath $file.FullName.Substring($Stage.Length + 1)
        if (-not $expected.ContainsKey($name)) { throw "Unmanifested staged file: $name" }
        $record = $expected[$name]
        if ($file.Length -ne [long]$record.Bytes -or
            (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant() -ne $record.SHA256) {
            throw "Staging checksum/length mismatch: $name"
        }
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($Archive)
    try {
        $entries = [System.Collections.Generic.Dictionary[string,object]]::new([StringComparer]::Ordinal)
        foreach ($entry in $zip.Entries) {
            $name = ConvertTo-ArchivePath $entry.FullName
            if ($entries.ContainsKey($name)) { throw "Duplicate normalized ZIP entry: $name" }
            $entries.Add($name, $entry)
            if (-not $expected.ContainsKey($name)) { throw "Unexpected ZIP entry: $name" }
        }
        if ($entries.Count -ne $expected.Count) { throw 'ZIP/manifest entry-count mismatch' }
        foreach ($name in $expected.Keys) {
            if (-not $entries.ContainsKey($name)) { throw "Missing archive entry: $name" }
            $entry = $entries[$name]; $record = $expected[$name]
            if ($entry.Length -ne [long]$record.Bytes) { throw "Archive length mismatch: $name" }
            $stream = $entry.Open()
            try { $actual = Get-StreamSHA256 $stream } finally { $stream.Dispose() }
            if ($actual -ne $record.SHA256) { throw "Archive checksum mismatch: $name" }
        }
    } finally { $zip.Dispose() }
    Write-Output "ARCHIVE_VERIFIED: $Archive; payloads=$($records.Count); entries=$($expected.Count)"
}
$tag = [guid]::NewGuid().ToString('N').Substring(0, 8)
$backupRoot = Join-Path $repo "data\processed\a_$tag"
if (Test-Path -LiteralPath $backupRoot) { throw 'Backup destination must be new' }
$stage = Join-Path $backupRoot 'e'
New-Item -ItemType Directory -Path $stage | Out-Null
$files = @()
$required = @('README.md', 'Phase4A_Consolidated_Implementation_and_Verification_Report.md',
    'requirements.txt', 'constraints.txt', 'results\phase4a_evidence\.gitattributes', 'book\_config.yml', 'book\_toc.yml',
    'book\index.md', 'book\01_EDA_tabular.ipynb', 'book\02_preprocessing_tabular.ipynb',
    'data\processed\full\credit_development.csv',
    'data\processed\full\credit_development.csv.meta.json')
foreach ($relative in $required) {
    $files += Get-Item -LiteralPath (Join-Path $repo $relative)
}
$files += Get-ChildItem -LiteralPath (Join-Path $repo 'src') -File -Filter '*.py'
$trees = @('results', 'data\processed\full\phase4\reconstruction',
    'data\processed\fast\phase4\review_fixes\b2_full_comparison')
foreach ($profile in @('b2_full_default', 'b2_full_haswell')) {
    $prefix = "data\processed\fast\phase4\review_fixes\$profile"
    foreach ($relative in @('README.md', 'review_clone_setup.json', 'review_clone_evidence.json',
        'book\02_preprocessing_tabular.ipynb')) {
        $files += Get-Item -LiteralPath (Join-Path $repo "$prefix\$relative")
    }
    $trees += "$prefix\data\processed\full\phase4"
    $trees += "$prefix\results"
    $files += Get-ChildItem -LiteralPath (Join-Path $repo "$prefix\src") -File -Filter '*.py'
}
foreach ($section in @('outlier', 'scaling')) {
    foreach ($branch in @('common', 'descriptive', 'cv', 'predictions', 'population')) {
        $relative = "data\processed\full\phase4\$section\$branch"
        if (Test-Path -LiteralPath (Join-Path $repo $relative)) { $trees += $relative }
    }
}
foreach ($relative in $trees) {
    $files += Get-ChildItem -LiteralPath (Join-Path $repo $relative) -Recurse -File
}
$topFolders = @('data\processed', 'data\processed\full\phase4',
    'data\processed\full\phase4\review_fixes', 'data\processed\full\phase4\outlier',
    'data\processed\full\phase4\scaling', 'data\processed\fast\phase4',
    'data\processed\fast\phase4\outlier', 'data\processed\fast\phase4\scaling',
    'data\processed\fast\phase4\review_fixes')
foreach ($relative in $topFolders) {
    $files += Get-ChildItem -LiteralPath (Join-Path $repo $relative) -File
}
foreach ($profile in @('user_cold_clone', 'b2_smoke_default', 'b2_smoke_haswell')) {
    $prefix = "data\processed\fast\phase4\review_fixes\$profile"
    $folder = Join-Path $repo $prefix
    if (Test-Path -LiteralPath $folder) {
        $files += Get-ChildItem -LiteralPath $folder -File |
            Where-Object { $_.Extension -in @('.json', '.log') }
        $files += Get-ChildItem -LiteralPath (Join-Path $folder 'src') -File -Filter '*.py'
        $files += Get-ChildItem -LiteralPath (Join-Path $folder 'results') -File -Filter '*.csv'
        $files += Get-Item -LiteralPath (Join-Path $folder 'book\02_preprocessing_tabular.ipynb')
        foreach ($mode in @('full', 'fast')) {
            $phase = Join-Path $folder "data\processed\$mode\phase4"
            if (Test-Path -LiteralPath $phase) {
                $files += Get-ChildItem -LiteralPath $phase -Recurse -File
            }
        }
    }
}
foreach ($file in ($files | Sort-Object -Property FullName -Unique)) {
    $relative = $file.FullName.Substring($repo.Length + 1)
    $target = Join-Path $stage $relative
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -LiteralPath $file.FullName -Destination $target
}
$references = @{
    'Phase4A_Implementation_Specification.md' = $env:PHASE4A_IMPLEMENTATION_SPEC
    'Data_Preprocessing_Pipeline_Design_V3.5.pdf' = $env:PHASE4A_DESIGN_V35
    'Phase4A_original_independent_review.txt' = $env:PHASE4A_ORIGINAL_REVIEW
}
$referenceRoot = Join-Path $stage 'review_inputs'
New-Item -ItemType Directory -Path $referenceRoot | Out-Null
foreach ($reference in $references.GetEnumerator()) {
    if (-not [string]::IsNullOrWhiteSpace($reference.Value) -and
        (Test-Path -LiteralPath $reference.Value -PathType Leaf)) {
        Copy-Item -LiteralPath $reference.Value -Destination (Join-Path $referenceRoot $reference.Key)
    } else { Write-Warning "Retain separately; source document unavailable: $($reference.Value)" }
}
$patch = Join-Path $stage 'accepted-working-tree.patch'
git diff --binary "--output=$patch"
if ($LASTEXITCODE -ne 0) { throw 'Working-tree patch capture failed' }
git bundle create (Join-Path $stage 'tracked-history.bundle') HEAD
if ($LASTEXITCODE -ne 0) { throw 'Tracked-history backup failed' }
$manifest = @(Get-ChildItem -LiteralPath $stage -Recurse -Force -File | Sort-Object FullName | ForEach-Object {
    [pscustomobject]@{
        Path = ConvertTo-ArchivePath $_.FullName.Substring($stage.Length + 1)
        Bytes = $_.Length
        LastWriteTimeUtc = $_.LastWriteTimeUtc.ToString('o')
        SHA256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
})
$manifest | Export-Csv -LiteralPath (Join-Path $stage 'SHA256SUMS.csv') -NoTypeInformation -Encoding UTF8
$archive = Join-Path $backupRoot 'Phase4A_evidence.zip'
$zip = [System.IO.Compression.ZipFile]::Open($archive, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($file in (Get-ChildItem -LiteralPath $stage -Recurse -Force -File | Sort-Object FullName)) {
        $name = ConvertTo-ArchivePath $file.FullName.Substring($stage.Length + 1)
        $null = [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $zip, $file.FullName, $name, [System.IO.Compression.CompressionLevel]::Optimal)
    }
} finally { $zip.Dispose() }
Test-EvidenceArchive -Stage $stage -Archive $archive
Get-FileHash -LiteralPath $archive -Algorithm SHA256
```

Destination: `data/processed/a_<8-hex-GUID>/`, covered by the existing processed-data ignore rule. The short staging prefix keeps the deepest currently selected cache path at 250 characters, below the legacy Windows path limit; a collision stops instead of overwriting anything. This is not a recommendation to commit caches. Available supplied design/specification/original-review files are copied into `review_inputs`; retain an exported final-review/approval conversation beside the archive if available, without inventing a missing final-review file.

Backup correction: the preserved failed archive `data/processed/a_ba7ae671/Phase4A_evidence.zip` contains Windows backslash entry names; its manifest uses forward slashes. The old exact-name lookup falsely reported `book/01_EDA_tabular.ipynb` missing. Separator normalization is used only to identify entries; no content is rewritten, and unsafe paths, normalized duplicates, unexpected/missing entries, size mismatches and checksum mismatches are fatal. New archives explicitly use forward slashes. The checksum manifest lists every payload; its own archived bytes are checked against the staged manifest SHA-256 rather than attempting a self-referential checksum. The failed ZIP, its staging files and all original evidence are retained unchanged.

Verified correction evidence: read-only verification of the preserved failed ZIP passed for all **3,023 payloads plus the embedded manifest (3,024 entries)**, with staged and ZIP-stream SHA-256 and byte lengths matching. Its SHA-256 remains `be7ad665df2c5884a4e86c45b607e7e7ea18db1074fbf9f1daebd72119478c16`. Targeted fixtures in ignored `data/processed/backup_procedure_test_754e912c/` passed forward-slash and backslash cases and rejected missing, corrupted, duplicate-normalized and unexpected entries. The complete backup block passed PowerShell syntax parsing; no new full evidence backup or experiment was executed by the assistant. Only this report's Section 13 is changed for the correction; existing failed staging/ZIP, runtime, notebooks, scientific results and experiment evidence are untouched.

**Corrected full backup completed:** the student reports `ARCHIVE_VERIFIED`, **3,023 payloads and 3,024 ZIP entries**. The completed archive is `data/processed/a_566534c0/Phase4A_evidence.zip`. Read-only local verification independently confirmed all 3,023 payload SHA-256 values/lengths and the embedded manifest, with exactly 3,024 ZIP entries. The verified archive SHA-256 is `c3f646ffa7f80e76d3901f037155a9a058e437cbb6c6f60490a6ab4c93c210d0`. The original failed archive remains preserved separately. These documentation corrections require no new full backup or experiment.

**Final independent transcript:** no standalone final ACCEPT transcript was located among supplied Phase 4A attachments or local project evidence. Preserve the student's explicit final-ACCEPT confirmation; do not fabricate a transcript or relabel the original REJECT review as the final review. If an actual transcript is supplied later, preserve exact bytes, provenance and SHA-256 in a separate documentation addendum beside the verified archive. The lightweight closeout addendum command supports an optional transcript without modifying existing evidence.

## 14. Git traceability and closeout checks

Recommended staging after student review: the five existing accepted implementation/notebook/documentation files, this report and the nine explicitly listed small publication/control files:

```powershell
git add -- src/config.py src/tabular.py book/02_preprocessing_tabular.ipynb README.md results/tabular_phase4_verification.csv Phase4A_Consolidated_Implementation_and_Verification_Report.md
git add -- results/phase4a_evidence/.gitattributes results/phase4a_evidence/cooperlake/review_clone_setup.json results/phase4a_evidence/cooperlake/review_clone_evidence.json results/phase4a_evidence/haswell/review_clone_setup.json results/phase4a_evidence/haswell/review_clone_evidence.json results/phase4a_evidence/comparison/differences.csv results/phase4a_evidence/comparison/summary.json results/phase4a_evidence/comparison/evidence.json results/phase4a_evidence/manifest.json
git diff --cached --stat
git diff --cached --check
```

These commands are recommendations, not executed actions. Runtime source and Notebook 02 are untouched during closeout; their existing accepted working-tree changes belong in the eventual full Phase 4A commit. Do not use `git add .`, force-add processed directories or stage unchanged scientific CSVs merely to record acceptance.

The approved publication copies above are now present for long-term small-file traceability. The full raw local evidence remains authoritative and is retained by the ZIP backup; scientific metadata/checksum references are unchanged. Never commit raw datasets, full caches, copied clone repositories, environments or build trees. No further promotion of large or unrelated evidence is authorized.

Proposed commit message: `fix: finalize accepted Phase 4A review and verification`.

The original closeout authored only README, verification CSV and this one Markdown report. The subsequently approved evidence-publication pass adds only the nine small files listed above and updates their README/report/verification references. Runtime source, configurations, Notebook 02 code/Markdown/outputs, scientific CSVs and existing full-run evidence remain unchanged. Prior verification bytes are preserved. Final integrity/scope/diff checks are recorded in closeout rows. Book inputs are unchanged and this report is outside both TOCs; prior final-documentation warnings-as-errors builds remain applicable, so a redundant build is not repeated.

**Final disposition:** Phase 4A officially accepted; schema task **OPEN_PRE_PHASE4B**; approved Phase 7 limitations retained. No experiment rerun, Phase 4B implementation, commit or push. Stop for student approval of closeout and subsequent Git action.
