# Data Preprocessing

**Cao Hoàng Long — Student ID 24127442**

This Data Mining project studies statistics, preprocessing pipelines and their measured effect on tabular and text data, following the frozen Design V3.6.

## Data

- **Credit Risk Dataset** (tabular): predict `loan_status`. Source: [Kaggle — laotse/credit-risk-dataset, version 1](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/versions/1).
- **IMDb** (text): movie reviews with two sentiment labels. The original train split is used for development and the test split as holdout. Source: [Hugging Face — stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb), revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`.

Source checksums, versions, deduplication and splits are documented in the first chapter.

## Chapters

1. **Tabular EDA**: data audit and preparation, distributions, correlation and missing values.
2. **Tabular preprocessing**: imputation, outlier treatment, scaling, categorical encoding, feature selection and dimensionality reduction, class imbalance, the final pipeline, ablation and one holdout evaluation.

3. **Text EDA**: review length, frequent words, vocabulary richness and Zipf's law on the IMDb development set.
4. **Text preprocessing**: the normalisation pipeline, a comparison of word, sentence, character and BPE tokenisation, stop-word removal, and stemming against lemmatisation.

Chapters 1–3 and Sections 5.2–5.5 of Chapter 4 are complete. The remaining text preprocessing sections and the final report are not completed yet.

## Reading the results

The reported experiments use the full data (`FAST=False`) and seed 42. Scores are development cross-validation results, except the tabular holdout evaluation in Section 4.10. The text exploratory analysis is descriptive and uses only the IMDb development set. In Chapter 4, tokenisers are fitted on development data; the IMDb holdout is used only to report out-of-vocabulary rates and sequence lengths. The book shows saved notebook outputs and does not run code during the build.
