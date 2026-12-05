# Data Preprocessing

**Cao Hoàng Long — Student ID 24127442**

This project examines how preprocessing changes the statistical properties and predictive usefulness of tabular and text data. It combines exploratory analysis, controlled comparisons and explicit checks against data leakage.

## Data

- **Credit Risk Dataset** (tabular): predict `loan_status`. Source: [Kaggle — laotse/credit-risk-dataset, version 1](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/versions/1).
- **IMDb** (text): movie reviews with two sentiment labels. The original train split is used for development and the test split as holdout. Source: [Hugging Face — stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb), revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`.

Source checksums, versions, deduplication and splits are documented in the first chapter.

## Chapters

1. **Tabular EDA**: data audit and preparation, distributions, correlation and missing values.
2. **Tabular preprocessing**: imputation, outlier treatment, scaling, categorical encoding, feature selection and dimensionality reduction, class imbalance, the final pipeline, ablation and one holdout evaluation.

3. **Text EDA**: review length, frequent words, vocabulary richness and Zipf's law on the IMDb development set.
4. **Text preprocessing**: the normalisation pipeline, a comparison of word, sentence, character and BPE tokenisation, stop-word removal, stemming against lemmatisation, and vector representations from bag of words to pretrained sentence embeddings.

5. **Comparative report**: measured effectiveness, selected methods, trade-offs, uncertainty and limitations, with primary-source references.

All four analytical chapters and the comparative report are complete. Start with the [report](report.md) for the main findings, or follow the chapters for code and detailed evidence.

## Reading the results

The reported experiments use the full data (`FAST=False`) and seed 42. Scores are development cross-validation results, except the tabular holdout evaluation in Section 4.10. The text exploratory analysis is descriptive and uses only the IMDb development set. In Chapter 4, tokenisers are fitted on development data; the IMDb holdout is used only to report out-of-vocabulary rates and sequence lengths. The book shows saved notebook outputs and does not run code during the build.

## Scope and reproducibility

The Text analysis covers Sections 5.1–5.7; final Text pipeline selection and Text holdout classification are outside scope. Mandatory and advanced requirements for the selected Tabular and Text tracks are covered. Live browser execution is disabled; all code outputs and figures are saved. The [repository README](https://github.com/DRAGON-1312/24127442#readme) gives installation and static-build commands. Clean-machine and cross-hardware numerical equivalence are not certified; the report explains the tested profiles, data limitations and resource provenance.

## AI assistance

AI tools assisted code development and language editing. Verification of the implementation and interpretation of the results remain the student’s responsibility.
