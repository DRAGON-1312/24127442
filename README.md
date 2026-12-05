# Data Preprocessing — Data Mining

**Student:** Cao Hoàng Long · **Student ID:** 24127442

- Repository: <https://github.com/DRAGON-1312/24127442>
- GitHub Pages: <https://dragon-1312.github.io/24127442/>

The project studies statistics, preprocessing pipelines and their measured effect on tabular and text data. The method specification is **Design V3.6** (frozen). The completed chapters are the tabular exploratory analysis and the tabular preprocessing experiments. The text chapters and the final report are not completed yet.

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
| `book/02_preprocessing_tabular.ipynb` | Sections 4.3–4.7: imputation, outliers, scaling, encoding, feature selection |
| `src/config.py` | Parameters, sources and result schemas |
| `src/data.py` | Acquisition, qualification and preparation |
| `src/stats_utils.py` | `little_mcar_test`, `vif_table` (own implementations) |
| `src/tabular.py` | Preprocessing experiments, including `BinaryEncoder`, `FrequencyEncoder`, `AttributeSelector` |
| `results/` | Saved result tables |
| `scripts/`, `tests/` | Reproduction commands and checks |
| `data/` | Raw data and caches (not in Git) |

## Main tabular results

All values are development cross-validation results, not holdout performance.

| Section | Choice | Criterion value |
| --- | --- | --- |
| 4.3 Imputation | MICE | Mean NRMSE 0.718302529 |
| 4.4 Outlier treatment | Keep | Macro-F1 0.781834620128 |
| 4.5 Scaling | StandardScaler | Macro-F1 0.781834620128 |
| 4.6 Encoding | F1-E1 (One-Hot with `intent_grade`) | Macro-F1 0.8013495967976905 |
| 4.7 Feature selection | RFE-50 (26 of 51 columns) | Macro-F1 0.7968645654436495 |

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

- [Phase 4B.2 implementation report](Phase4B2_Implementation_Report.md)
- [Phase 4B reproducibility corrections](Phase4B_Reproducibility_Corrections.md)
- [Development log](docs/development_log.md): earlier checkpoint notes, partly in Vietnamese; statements about status there are historical
- [Phase 4A consolidated report](Phase4A_Consolidated_Implementation_and_Verification_Report.md)
