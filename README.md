# Data Preprocessing - Data Mining

**Student:** Cao Hoàng Long - **Student ID:** 24127442

- Repository: <https://github.com/DRAGON-1312/24127442>
- Submission URL: <https://dragon-1312.github.io/24127442/>
- [Comparative report](book/report.md) - [Book contents](book/_toc.yml)

The completed book covers the mandatory and advanced Tabular and Text requirements. Four executed notebooks present the analyses, followed by a comparative report. The analyses cover Tabular Sections 4.3–4.10 and Text Sections 5.1–5.7. No final Text classifier is selected or evaluated on the holdout. The URL above is the publication destination; the final workflow and public checks below must succeed before submitting it on Moodle.

## Data and evidence

| Dataset | Source and pinned version | Prepared development / holdout |
| --- | --- | ---: |
| Credit Risk; `loan_status`, 7 numeric and 4 categorical attributes | [Kaggle version 1](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/versions/1), `laotse/credit-risk-dataset/versions/1`; raw CSV SHA-256 `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8` | 25,931 / 6,483 |
| IMDb; negative/positive sentiment | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb/tree/e6281661ce1c48d982bc483cf8a173c1bbeb5d31), revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` | 24,904 / 24,877 |

Raw data and model weights are downloaded by notebook-imported preparation helpers and are excluded from Git. No new data hosting is required. Credit preparation removes exact duplicates and employment lengths exceeding age, then uses a stratified 80/20 split. IMDb retains the original split, deduplicates development and removes train/test text overlap; internal holdout duplicates remain. Five stratified development folds use seed 42. Source checksums, row identifiers and split manifests document data provenance.

| Path | Purpose |
| --- | --- |
| `book/01_EDA_tabular.ipynb` | Source audit, distributions, correlations and missingness |
| `book/02_preprocessing_tabular.ipynb` | Tabular comparisons, selection, ablation and frozen holdout evaluation |
| `book/03_EDA_text.ipynb` | Length, vocabulary and Zipf analysis |
| `book/04_preprocessing_text.ipynb` | Normalization, tokenization, stop words, lexical methods and embeddings |
| `book/report.md` | Comparative findings, trade-offs, limitations and primary references |
| `src/` | Data preparation and analysis implementations |
| `results/` | Scientific result CSVs, including all 30 Text tables |
| `scripts/validate_submission.py` | Standard-library validation of saved evidence and rendered pages |
| `docs/submission_evidence.json` | Checksums protecting accepted CSVs, notebook outputs and scientific helpers |
| `docs/tested_environment.json` | Tested Python and package versions |
| `docs/reproduction.md` | Numerical reproduction commands; not required for publication |

## Principal findings

| Comparison | Measured result | Interpretation |
| --- | --- | --- |
| Imputation | MICE NRMSE 0.7183; mean 0.9569 | Better artificial-MCAR reconstruction; final RFE excludes the missing-value attributes |
| Tabular selection | MICE, Keep, StandardScaler, One-Hot with `intent_grade`, RFE-50 (26/51 columns), no rebalancing | Fixed sequential macro-F1 selection with a 0.005 simplicity tolerance |
| Credit holdout | Selected LR macro-F1 0.7929; baseline 0.7801; ROC-AUC 0.8615 versus 0.8694 | Higher F1 and lower ranking quality; no post-holdout change |
| Text stop words / lexical processing | Selected `none` / `none`; LR macro-F1 0.8888 | Small LR gains did not exceed the predefined simplicity tolerance |
| Advanced Text comparison | Linear SVM TF-IDF 0.9077 ± 0.0035; Sentence Transformer 0.8195 ± 0.0062 | Better embedding clustering did not imply better sentiment classification |

See the report for uncertainty, stage-specific comparisons and qualifications. Development CV means are not unbiased final generalization estimates.

## Tested environment and installation

Use 64-bit Python **3.11.9**. Run PowerShell from the repository root.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
```

Do not reinstall or upgrade the tested environment merely to build the book. Direct packages are pinned in `requirements.txt`. `constraints.txt` records the tested transitive runtime, including **transformers 4.55.4**, huggingface-hub 0.36.2, safetensors 0.8.0 and pyarrow 18.1.0. The inspected build stack uses Jupyter Book 1.0.4.post1 and sphinx-book-theme 1.3.0. This is a targeted set of tested pins, not a complete lock of every transitive dependency.

`tokenizers==0.21.0` and `sentence-transformers==3.3.1` are authorized by their explicit inclusion in the assignment. Word2Vec and word clouds are implemented using permitted PyTorch and matplotlib rather than additional analysis packages.

## Final checks and static build

These commands do not execute notebooks, retrain models or reevaluate holdouts. Executed outputs are already saved in the four notebooks.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -X utf8 -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
& $py -B -X utf8 scripts\validate_submission.py
if ($LASTEXITCODE -ne 0) { throw 'Saved submission validation failed' }
& .\.venv\Scripts\jupyter-book.exe build book --all --warningiserror --keep-going
if ($LASTEXITCODE -ne 0) { throw 'Strict book build failed' }
& $py -B -X utf8 scripts\validate_submission.py --html
if ($LASTEXITCODE -ne 0) { throw 'Rendered submission validation failed' }
git diff --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace check failed' }
git status --short
```

The validator checks all registered results, the 30-file Text registry, scientific-artifact and notebook-execution checksums, full-mode outputs, sequential counts, saved execution timestamps, absence of notebook errors, report/TOC inclusion and rendered local links and figures. File checksums normalize LF/CRLF only. Original notebook file hashes are retained, while separate execution-content hashes protect code, outputs, counts and metadata during documented Markdown-only edits. Counts and timestamps are evidence of saved execution, not a claim that a fresh numerical run was performed during finalization.

`execute_notebooks: 'off'` preserves saved outputs during publication. Thebe/Binder execution is disabled, and the unused Thebe extension is omitted to avoid duplicate JavaScript declarations. Source notebook download and repository links remain available. Build products under `book/_build/`, environments, datasets and model caches remain untracked.

## Publication

A push to `main` runs the **development** checks and strict build without publishing. After reviewing and committing the finalization changes, push the reviewed commit. Then:

1. In repository **Settings - Pages**, choose **GitHub Actions** as the build/deployment source if not already selected.
2. Open **Actions - Build and deploy Jupyter Book - Run workflow**.
3. Select branch **main** and `publication_stage` **final**, then run the workflow.
4. Confirm both **build** and **deploy** succeed for the intended commit. The final validation checks saved evidence and all required results, then validates the rendered book before uploading it.
5. Open the Pages URL in a private browser window. Check all four notebooks and the comparative report, sidebar/previous/next links, equations, tables, figures, source references and search. No sign-in or live kernel should be required.
6. Submit **only the working GitHub Pages URL** on Moodle. Keep the public repository and site available through grading.

Publication does not install or execute the numerical analysis stack; it installs the constrained book builder and renders saved outputs. A green development build alone does not prove the final site was deployed.

## Reproducibility and resource provenance

- The reference Tabular numerical profile is single-thread Cooperlake OpenBLAS. Tested Cooperlake/Haswell runs retained the conclusions but differed in 536 scientific fields, including 76 KNN-related fields. Cross-hardware numerical equivalence is not certified.
- The current environment passes dependency consistency checks. Exact clean-machine numerical reproduction and native Linux numerical execution were not tested. Linux Actions performs a static build only.
- Final result registration changes `src/config.py`, which some Tabular cache identities include. No numerical runner was invoked after that registration change. Do not execute notebooks or delete caches as a publication step. Text cache keys also omit some source/runtime identity, so valid cache reuse alone does not certify fresh numerical reproduction.
- Original Section 4.7 total runtime and whole-project runtime were not measured. Saved Text vector/embedding stages took about 16.2 minutes on the reference CPU profile; refreshing Chapter 4 with those stages cached took about 5 minutes. These are not whole-project runtime measurements.
- Credit Risk has no documented original collection process. Lender-assigned grade/rate may reflect an existing risk model. Reported performance is specific to this dataset and split.
- Pinned NLTK resources (`punkt_tab`, `stopwords`, `wordnet`, `averaged_perceptron_tagger_eng`) are downloaded from commit `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a` and checked by SHA-256. Their checksums were first recorded from downloaded files, so they establish subsequent integrity rather than independent source authentication.
- The [all-MiniLM-L6-v2 model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, is Apache-2.0, downloaded into `data/raw/models/` and checked file by file. It is frozen and not fine-tuned. Its 256-word-piece limit truncates 41.2% of development reviews; pretraining overlap is unknown.
- A few saved Tabular CSV labels remain in Vietnamese; notebooks display their English equivalents. CSV bytes and scientific helpers are preserved rather than edited for presentation.

The [numerical reproduction reference](docs/reproduction.md) documents longer-running commands, implementation safeguards, numerical-profile comparisons and recorded runtimes, separately from the safe publication checks above.
