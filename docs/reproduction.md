# Numerical reproduction reference

These commands document the implemented experiment workflow. They are **not final submission checks**. Executing notebooks or `run` commands may refit methods, rewrite saved CSVs, or reevaluate a holdout if deliberately overridden. Publication requires only the read-only validator and the static build in the [README](../README.md). Keep existing caches; never delete them to prepare publication.

Use the pinned environment, `PYTHONHASHSEED=0` and the documented numerical profile. Exact clean-machine and cross-hardware equivalence are not certified. Editing `src/config.py` to register final results changes a source fingerprint used by some Tabular caches; no numerical runner was invoked after that registry change. Text caches also omit some source/runtime identities, so cache reuse alone is not proof of fresh recomputation.

## Run the notebooks

Each command starts a fresh kernel. Prepared data and experiment caches are reused when their identities match; otherwise they are recomputed. Section 4.3–4.5 cache identities include the whole of `src/tabular.py`, so a change to that file recomputes those experiments.

```powershell
# Chapter 1 (in place)
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\01_EDA_tabular.ipynb --ExecutePreprocessor.timeout=1800

# Chapter 2: execute in an isolated copy, check the results, then copy the notebook back
& .\.venv\Scripts\python.exe -B -X utf8 scripts\phase4b_reproduce.py notebook-copy

# Verify the saved Section 4.6 and 4.7 results without refitting
& .\.venv\Scripts\python.exe -B -X utf8 scripts\phase4b_reproduce.py verify
```

Set `PHASE4_FAST=1` before starting a kernel for a 2,000-row smoke run of Chapter 2; smoke results are provisional and stored separately. Without existing caches, Chapter 2 refits all experiments.

## Sections 4.8–4.10

Run in this order, before executing Chapter 2 in full mode. Each stage requires the previous one; rerunning a command resumes from the saved units.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -u -X utf8 scripts\phase4c.py smoke      # 2,000-row check; never reads the holdout
& $py -B -u -X utf8 scripts\phase4c.py run        # 4.8, 4.9 and ablation on development folds
& $py -B -u -X utf8 scripts\phase4c.py holdout    # one preregistered holdout evaluation
& $py -B -u -X utf8 scripts\phase4c.py verify     # recheck saved results without refitting
```

The holdout is evaluated once. Later runs reuse the saved predictions. If they are lost or no longer match the evidence, the command stops; refitting requires `--reevaluate-holdout "REASON"`, which is recorded.

## Text EDA (Section 5.1)

The first run downloads the NLTK `punkt_tab` and `stopwords` data from a pinned `nltk_data` commit into `data/raw/nltk_data/` and checks their SHA-256 values. The checksums were recorded from the first download and are not independently confirmed.

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\03_EDA_text.ipynb --ExecutePreprocessor.timeout=1800
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_eda
```

Set `$env:DM_TEXT_MODE = 'smoke'` for a 2,000-review check, whose output goes to `data/processed/fast/phase5/`; remove the variable before a full run.

## Text preprocessing (Sections 5.2–5.3)

Chapter 4 normalises the reviews and compares word, sentence, character and BPE tokenisation. All vocabularies and the BPE model are fitted on the development set; the holdout is read once, without labels, to measure out-of-vocabulary rates. BPE uses Hugging Face `tokenizers` 0.21.0, as specified in the assignment. The normalization rules, including the rating pattern, are defined in `NORM_RULES`.

```powershell
Remove-Item Env:DM_TEXT_MODE -ErrorAction SilentlyContinue
$env:PYTHONHASHSEED = '0'
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\04_preprocessing_text.ipynb --ExecutePreprocessor.timeout=3600
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.2-5.3
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_pipeline
```

Executing the notebook saves `results/text_norm_steps.csv`, `results/text_norm_diagnostics.csv` and `results/text_tokenization.csv`. Verification recomputes the development results and does not open the holdout.

## Stop words and lexical processing (Sections 5.4–5.5)

These sections also need the NLTK `wordnet` and `averaged_perceptron_tagger_eng` data, downloaded on first use from the same pinned `nltk_data` commit and checked by SHA-256. The checksum-origin limitation above applies to these resources as well. The stop-word lists account for the contraction pieces produced by the tokenizer and distinguish variants that retain or remove negators.

The two sections are in Chapter 4, so the execution command above runs them too (with POS tagging and cross-validation it takes longer; use `--ExecutePreprocessor.timeout=7200`). Then run:

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.4-5.5
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_lexical
```

Results are saved as `results/text_stopwords_*.csv` and `results/text_lexical_*.csv`. This verification recomputes the stop-word vocabulary and mutual-information tables and checks the cross-validation tables and selections; it does not refit the classifiers or open the holdout.

## Vectorisation and sentence embeddings (Sections 5.6–5.7)

The implementation uses the following fixed resources and settings:

- **Library:** `sentence-transformers` 3.3.1 is explicitly authorized by the assignment.
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0). The files are stored in `data/raw/models/`, downloaded there on first use if absent, and checked by SHA-256. The weights hash equals the published value; the small files were first checked against the published Git SHA-1.
- **Word2Vec profile:** CPU only (the pinned PyTorch is the CPU build). Thread counts 1, 8 and 16 were benchmarked; the fastest profile with bit-identical repeat runs is frozen in `results/text_benchmark.csv`.
- **Word2Vec streams:** a separate seeded random stream per purpose and a 2^20-pair shuffle buffer. One model is trained, on the development set.

Run the saved stages first, then refresh the notebook, which reuses them:

```powershell
Remove-Item Env:DM_TEXT_MODE -ErrorAction SilentlyContinue
$env:PYTHONHASHSEED = '0'
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text run --section all
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\04_preprocessing_text.ipynb --ExecutePreprocessor.timeout=7200
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.6-5.7
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_vectors
```

On the reference machine (CPU, 8 threads) the saved stages took 16 minutes and the notebook execution that reused them about 5 minutes.

To follow progress from a second terminal: `Get-Content data\processed\full\phase5\progress.log -Wait -Tail 20`. To resume after an interruption, run the same `run` command again: finished stages are reused, Word2Vec continues from the last completed epoch and sentence encoding from the last saved block of 1,024 reviews.

`python -m src.text bench` repeats the benchmark and rewrites the frozen profile; it is not needed for a normal run. Checkpoints and embeddings are kept in `data/processed/full/phase5/` and are not committed.


## Chapter 1 safeguards

- Preparation records the run mode, seed, source identity, parameters and checksums in processed-file metadata. It rebuilds from the original data and validates cached artifacts before reuse; missing or invalid artifacts are reconstructed with the same cleaning rules and seed.
- Row counts and aggregate class distributions of all five prepared datasets are checked even when caches are valid. Only labels are read, and unexpected counts stop execution.
- Exploratory analysis reads values only from `data/processed/full/credit_development.csv`, after metadata, checksum and split-ID verification. Network and DNS access and other `read_csv` calls are blocked; other sources, prepared files and manifests are read only as bytes for integrity checks.
- Checks preserve source data, prepared values and split identities, and verify the BH adjustment, effect-size bounds, correlation matrices and simulation cases. A separate fresh offline execution reproduced the EDA CSVs.
- The EM non-convergence guard was tested with a mocked result (`n_iter=200`), not an observed failure on the data.

## Chapter 2 safeguards and caches (Sections 4.3–4.7)

**Modes and inputs.** `FAST=False` identifies the full benchmark. The `PHASE4_FAST=1` smoke run uses a deterministic 2,000-row fold/class sample with the same restricted fold assignments, writes to `data/processed/fast/phase4/` and cannot replace full results. Some rule-based scaler choices differ in smoke mode because of sample size and the normality-test branch. Source checksums, preparation metadata, row counts and split identities are validated; missing or invalid prepared artifacts are reconstructed in an isolated subprocess, and only verified files are restored. Credit bytes and the IMDb revision, schema, row counts and export checksums stay pinned (generated-text hashes normalize CRLF to LF). Source discrepancies stop execution. During development comparisons, holdout access is limited to aggregate-label and ID integrity checks. Six thread controls are set to one before scientific imports, so execution needs a fresh kernel.

**Imputation (4.3).** Fold-score caches validate inputs, sample, mask and fold identities, parameters, code, environment and payload integrity, with atomic completion and separate full and smoke namespaces. Incomplete or corrupt entries are recomputed. Tests cover train-only fitting, deterministic masking, missing-data scoring, ties, failures, recovery and cache corruption. Two uncached smoke runs agreed exactly, and a cached run reused all 40 entries. Evidence: `results/tabular_phase4_verification.csv`.

**Outliers (4.4).** The treatment pipeline checks finite values, schema and X/y alignment; empty numeric or categorical branches are skipped, and an empty classifier input invalidates a candidate. Saved flags and prediction traces allow F1, KS/BH and Jaccard values to be reconstructed without refitting a detector.

**Scaling (4.5).** Chosen rule-based scalers and their diagnostics are saved for the descriptive fit and each fold. Method-specific fit or predict exceptions, nonfinite scores and empty inputs invalidate a candidate; leakage, misalignment, integrity or infrastructure failures stop selection.

**Encoding (4.6).** Controlled synthetic tests cover the unknown-value fallbacks (including declared grades A–G), the difference between cross-fitted and full-mapping target values, new-data mapping and repeatability. Every candidate and fold has a recorded outcome. Diagnostics include category counts, infrequent combinations, unseen validation rows, smallest Target categories, Frequency collision groups and encoded dimensions. `tabular_encoding_vif.csv` is the source of truth for VIF (one row per variant and column, 172 rows); the summary counts are derived from it and checked by the verifier.

**Feature selection (4.7).** The run consists of 122 units: 20 scoring, 80 selector cross-validation, 15 PCA comparison, 5 full-PCA consistency and 2 descriptive units. Verification covers all units, prediction alignment, five result schemas and checksums, feature identities, support counts, rankings, retention, stability, visualization IDs and six figures. Internals that were not saved are supported only by the executed configuration, source identity and targeted tests.

## Chapter 2 numerical profiles

The reference Cooperlake reconstruction started without caches (0/40 imputation hits; 24 outlier and 36 scaling entries computed) and matched all 15 reference tables after excluding only `compute_seconds` and `seconds`. `results/` keeps the reference CSVs; reruns save profile-specific tables under `data/processed/full/phase4/generated_results/`.

| Comparison | Cooperlake | Haswell |
| --- | --- | --- |
| Execution integrity | Checks passed | Checks passed |
| Selected methods | MICE / Keep / Standard | MICE / Keep / Standard |
| Numerical differences from reference | 0 | 536 |
| Cross-hardware numerical equivalence | Not certified | Not certified |

The 536 differences are listed locally in `data/processed/fast/phase4/review_fixes/b2_full_comparison/differences.csv`. They include 76 k-NN fields (40 KNN-5, 36 KNN-10), with reconstruction differences that cannot all be called round-off; a donor-boundary explanation is a hypothesis, and the numerical error analysis is incomplete. Detector flags, 45 validation class-prediction arrays, eligibility and predictive rankings match. KS/BH stays 22/63, Levene/BH 34/42 and all 42 rule choices agree. The MICE to KNN-10 NRMSE gap changes from 0.126009 to 0.126100; treatment and scaler F1 margins are exact. Small ordering changes among affine-equivalent Levene statistics do not alter significance or selection.

`verify_exact_scientific_results()` excludes only the two timing fields. `verify_review_clone()` rebuilds the 15 tables from saved payloads, predictions, masks and manifests and recomputes the selections. No numerical tolerance is added afterwards. Other hardware, BLAS builds and operating systems, including native Linux, were not tested.

## Recorded runtimes (Sections 4.3–4.7)

Reference CPU, single-thread Cooperlake OpenBLAS, first computation. Cached runs measure different work.

| Section | Recorded time | Scope |
| --- | ---: | --- |
| 4.3 imputation | 42.577 s | First uncached invocation; summed method compute time 40.667 s |
| 4.4 outliers | 20.864 s | Input validation, common-space fit, detection, KS and 15 CV fits |
| 4.5 scaling | 10.4074 s | 6 descriptive and 30 CV entries |
| 4.6 encoding | 10.8445 s | Invocation; summed CV compute time 5.8505 s |
| 4.7 selection | 19.8660 s | Sum of 100 saved CV compute times only; excludes 20 scoring fits, PCA/t-SNE, plots, saving and overhead |

The total wall-clock time of Section 4.7 and of the whole project was not measured.
