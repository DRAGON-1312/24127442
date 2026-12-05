# Data Preprocessing — Data Mining

**Student:** Cao Hoàng Long · **Student ID:** 24127442

- Repository: <https://github.com/DRAGON-1312/24127442>
- GitHub Pages: <https://dragon-1312.github.io/24127442/>

The project studies statistics, preprocessing pipelines and their measured effect on tabular and text data. The method specification is **Design V3.6** (frozen). The tabular exploratory analysis and the tabular preprocessing experiments (Sections 4.3–4.10) are complete. The text exploratory analysis (Section 5.1, Chapter 3) is also complete, on the development set only. Text preprocessing (Sections 5.2–5.7, Chapter 4) is complete: normalisation, tokenisation, stop words, stemming and lemmatisation, vectorisation and sentence embeddings. The final report is not completed yet.

## Data

| Part | Dataset | Source | Pinned version |
| --- | --- | --- | --- |
| Tabular | Credit Risk Dataset; target `loan_status`; 7 numeric and 4 categorical features | [Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/versions/1) | `laotse/credit-risk-dataset/versions/1`; CSV SHA-256 `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8` |
| Text | IMDb; two sentiment labels; original train/test split | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb) | Revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` |

The Credit Risk source gives no origin, collection method or citation, so conclusions apply only to this dataset. The lender assigns `loan_grade` and `loan_int_rate`, which may reflect the lender's own risk model.

Preparation removes exact duplicate rows and rows where employment length exceeds age, then makes a stratified 80/20 holdout split and 5 stratified folds with seed 42. The holdout is not used for analysis or model selection. The G2 data decisions are recorded in `src/config.py`.

| Prepared dataset | Rows | Class 0 | Class 1 |
| --- | ---: | ---: | ---: |
| Credit clean | 32,414 | 25,326 | 7,088 |
| Credit development | 25,931 | 20,261 | 5,670 |
| Credit holdout | 6,483 | 5,065 | 1,418 |
| IMDb development | 24,904 | 12,432 | 12,472 |
| IMDb holdout | 24,877 | 12,405 | 12,472 |

Prepared data keep provenance version V3.2.

## Layout

| Path | Content |
| --- | --- |
| `book/01_EDA_tabular.ipynb` | Data audit, preparation, distributions, correlation, missing values |
| `book/02_preprocessing_tabular.ipynb` | Sections 4.3–4.10: imputation, outliers, scaling, encoding, feature selection, class imbalance, final pipeline, ablation and holdout |
| `book/03_EDA_text.ipynb` | Section 5.1: text exploratory analysis on the IMDb development set |
| `book/04_preprocessing_text.ipynb` | Sections 5.2–5.7: normalisation, tokenisation, stop words, stemming and lemmatisation, vectorisation and sentence embeddings |
| `src/text.py` | Section 5.1–5.7 helpers, including `draw_wordcloud` (own implementation) and verification |
| `src/config.py` | Parameters, sources and result schemas |
| `src/data.py` | Acquisition, qualification and preparation |
| `src/stats_utils.py` | `little_mcar_test`, `vif_table` (own implementations) |
| `src/tabular.py` | Preprocessing experiments, including `BinaryEncoder`, `FrequencyEncoder`, `AttributeSelector`, `invalid_category_rate`, `bootstrap_holdout` |
| `results/` | Saved result tables |
| `scripts/`, `tests/` | Reproduction commands and checks |
| `data/` | Raw data and caches (not in Git) |

## Main tabular results

The values in this table are development cross-validation results.

| Section | Choice | Criterion value |
| --- | --- | --- |
| 4.3 Imputation | MICE | Mean NRMSE 0.718302529 |
| 4.4 Outlier treatment | Keep | Macro-F1 0.781834620128 |
| 4.5 Scaling | StandardScaler | Macro-F1 0.781834620128 |
| 4.6 Encoding | F1-E1 (One-Hot with `intent_grade`) | Macro-F1 0.8013495967976905 |
| 4.7 Feature selection | RFE-50 (26 of 51 columns) | Macro-F1 0.7968645654436495 |
| 4.8 Class imbalance | None (no rebalancing) | Macro-F1 0.7968645654436495 |

Holdout (6,483 rows, evaluated once; 95% bootstrap intervals):

| Model | Macro-F1 | ROC-AUC |
| --- | --- | --- |
| Final pipeline + LogisticRegression | 0.7929 [0.7799, 0.8065] | 0.8615 [0.8482, 0.8739] |
| All-baseline pipeline (AB) | 0.7801 [0.7667, 0.7939] | 0.8694 [0.8578, 0.8806] |

The final pipeline has higher macro-F1 and lower ROC-AUC than AB. See [the Phase 4C report](Phase4C_Consolidated_Report.md).

Rules prefer a simpler candidate within a fixed tolerance of the best score; they are not significance tests. See the notebooks for diagnostics and limitations.

## Setup (Windows PowerShell)

Use 64-bit Python 3.11 (reference: 3.11.9). Run all commands from the repository root.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
```

Direct dependencies are pinned in `requirements.txt`; `constraints.txt` pins `pyarrow==18.1.0` for compatibility with NumPy 1.26.4.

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

The first run downloads the NLTK `punkt_tab` and `stopwords` data from a pinned `nltk_data` commit into `data/raw/nltk_data/` and checks their SHA-256 values. The pinned commit and checksums were approved on 2026-12-05 (gate G-04). The checksums were recorded from the first download and are not independently confirmed.

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\03_EDA_text.ipynb --ExecutePreprocessor.timeout=1800
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_eda
```

Set `$env:DM_TEXT_MODE = 'smoke'` for a 2,000-review check, whose output goes to `data/processed/fast/phase5/`; remove the variable before a full run.

## Text preprocessing (Sections 5.2–5.3)

Chapter 4 normalises the reviews and compares word, sentence, character and BPE tokenisation. All vocabularies and the BPE model are fitted on the development set; the holdout is read once, without labels, to measure out-of-vocabulary rates. Two decisions were approved by the student on 2026-12-05: HuggingFace `tokenizers` 0.21.0 for BPE (gate G-02; the assignment names this library, and no instructor confirmation is recorded) and the rating pattern in `NORM_RULES` (gate G-09).

```powershell
Remove-Item Env:DM_TEXT_MODE -ErrorAction SilentlyContinue
$env:PYTHONHASHSEED = '0'
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\04_preprocessing_text.ipynb --ExecutePreprocessor.timeout=3600
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.2-5.3
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_pipeline
```

Executing the notebook saves `results/text_norm_steps.csv`, `results/text_norm_diagnostics.csv` and `results/text_tokenization.csv`. Verification recomputes the development results and does not open the holdout.

## Stop words and lexical processing (Sections 5.4–5.5)

These sections also need the NLTK `wordnet` and `averaged_perceptron_tagger_eng` data, downloaded on first use from the same pinned `nltk_data` commit and checked by SHA-256. This download was approved on 2026-12-05 (gate G-04), with the same limitation as above. The handling of negators in the contraction pieces follows Design V3.6 and was confirmed on the same date.

The two sections are in Chapter 4, so the execution command above runs them too (with POS tagging and cross-validation it takes longer; use `--ExecutePreprocessor.timeout=7200`). Then run:

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.4-5.5
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_lexical
```

Results are saved as `results/text_stopwords_*.csv` and `results/text_lexical_*.csv`. This verification recomputes the stop-word vocabulary and mutual-information tables and checks the cross-validation tables and selections; it does not refit the classifiers or open the holdout.

## Vectorisation and sentence embeddings (Sections 5.6–5.7)

Decisions approved by the student on 2026-12-05:

- **Library (G-03):** `sentence-transformers` 3.3.1, because the assignment names it. No instructor confirmation is recorded.
- **Model (G-05):** `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0). The files are stored in `data/raw/models/`, downloaded there on first use if absent, and checked by SHA-256. The weights hash equals the published value; the small files were first checked against the published Git SHA-1.
- **Word2Vec profile (G-07):** CPU only (the pinned PyTorch is the CPU build). Thread counts 1, 8 and 16 were benchmarked; the fastest profile with bit-identical repeat runs is frozen in `results/text_benchmark.csv`.
- **Word2Vec streams (G-11):** a separate seeded random stream per purpose and a 2^20-pair shuffle buffer. One model is trained, on the development set.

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

## Build and publish the book

The book is built from saved notebook outputs (`execute_notebooks: 'off'`).

```powershell
& .\.venv\Scripts\jupyter-book.exe build book --all --warningiserror --keep-going
```

A normal push runs the `development` workflow, which builds a preview without publishing. Publication is a manual run of **Actions → Build and deploy Jupyter Book** with `publication_stage=final`. The final stage requires all four notebooks and the report, `FAST=False`, sequential execution counts, no error outputs and all required result files.

## Reproducibility and limitations

- The reference numerical profile is single-thread Cooperlake OpenBLAS. Sections 4.6 and 4.7 require it.
- For Sections 4.3–4.5, the tested Cooperlake and Haswell profiles give the same selections and conclusions, but 536 fields differ numerically (76 KNN-related). Cross-hardware numerical equivalence is not certified.
- Total wall-clock runtime of the original Section 4.7 run was not measured.
- Native Linux numerical execution was not tested.
- Two saved Phase 3 tables keep a few labels in Vietnamese (`tabular_eda_little.csv`, `tabular_eda_vif_validation.csv`), as do the warning messages and the infinity label in `src/stats_utils.py`. They are kept to preserve result files and cache identities; the notebooks display English text.

## Historical records

- [Phase 4C consolidated report](Phase4C_Consolidated_Report.md)
- [Phase 4B consolidated report](Phase4B_Consolidated_Report.md)
- [Phase 4B.2 implementation report](Phase4B2_Implementation_Report.md)
- [Phase 4B reproducibility corrections](Phase4B_Reproducibility_Corrections.md)
- [Development log](docs/development_log.md): earlier checkpoint notes, partly in Vietnamese; statements about status there are historical
- [Phase 4A consolidated report](Phase4A_Consolidated_Implementation_and_Verification_Report.md)
