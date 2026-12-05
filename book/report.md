# Comparative report: what preprocessing changed

**Cao Hoàng Long — Student ID 24127442**

Preprocessing was useful when it matched the prediction task, but a more elaborate method was not consistently better. On Credit Risk, the selected pipeline improved holdout macro-F1 over a simple baseline while reducing ROC-AUC. On IMDb, removing stop words helped Naive Bayes much more than Logistic Regression, and compact sentence embeddings clustered more clearly but classified sentiment less accurately than TF-IDF. These findings show why reconstruction error, geometric separation and predictive performance must be evaluated separately.

This report synthesizes the experiments in [Tabular EDA](01_EDA_tabular.ipynb), [Tabular preprocessing](02_preprocessing_tabular.ipynb), [Text EDA](03_EDA_text.ipynb) and [Text preprocessing](04_preprocessing_text.ipynb). The notebooks contain the formulas, code, figures and detailed diagnostics. Numbers below are rounded from the saved [result tables](https://github.com/DRAGON-1312/24127442/tree/main/results); no experiment was repeated to prepare this report.

## Evidence and comparison protocol

| Dataset | Development | Holdout | Interpretation boundary |
| --- | ---: | ---: | --- |
| Credit Risk | 25,931 rows; 5,670 defaults | 6,483 rows; 1,418 defaults | One stratified split of a dataset whose original collection process is undocumented |
| IMDb | 24,904 reviews; 12,432 negative and 12,472 positive | 24,877 reviews | Official train/test separation; holdout text used only for descriptive tokenization OOV |

Preparation removed duplicate Credit rows and employment lengths exceeding age. IMDb development duplicates and train/test text overlap were removed; internal holdout duplicates were retained under the stated preparation policy. Data originate from [Kaggle Credit Risk, version 1](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/versions/1) and [IMDb at the pinned revision](https://huggingface.co/datasets/stanfordnlp/imdb/tree/e6281661ce1c48d982bc483cf8a173c1bbeb5d31). The [original IMDb paper](https://aclanthology.org/P11-1015/) describes the sentiment dataset.

All predictive development comparisons reuse five stratified folds with seed 42 and report macro-F1 as mean ± sample SD. Learned preprocessing is fitted on each training fold. Fixed stop lists, stemmers, pretrained POS tagging and frozen sentence embeddings do not learn from the evaluation rows. MI and representation geometry use development data descriptively and do not provide held-out performance estimates.

Except for imputation, selection prefers the simplest eligible method within an absolute 0.005 macro-F1 of the highest mean. This is a practical decision rule, not a significance test. The same folds are reused during sequential selection, so selected development scores may be optimistic. The procedure does not search for a globally optimal combination. The Credit holdout was evaluated once after the procedure was frozen; it was not used to change the selected methods.

## Tabular data: retain useful structure without assuming normality

All seven numerical attributes rejected normality after BH correction. Nevertheless, forcing marginal distributions toward normality did not improve classification. Age and credit-history length were strongly associated (Pearson 0.853; Spearman 0.805), but no pair exceeded the predefined absolute 0.9 removal threshold. Little's test rejected MCAR on both the original data ($p=6.92\times10^{-70}$) and a normal-score sensitivity analysis ($p=1.54\times10^{-108}$). This challenges an MCAR explanation; it does not distinguish MAR from MNAR or establish the true missingness mechanism.

### Reconstruction accuracy and classification answer different questions

The artificial-missingness benchmark masked 10% of observed numerical values under MCAR and evaluated imputation on validation folds. NRMSE normalizes each attribute's RMSE by its training standard deviation, allowing attributes with different units to contribute comparably. The chained-equation approach follows the methodology discussed by [van Buuren and Groothuis-Oudshoorn (2011)](https://www.jstatsoft.org/article/view/v045i03); the implementation here is scikit-learn's iterative imputer, not the R package or a pooled multiple-imputation inference procedure.

| Imputation method | Mean NRMSE ± SD; lower is better |
| --- | ---: |
| Mean | 0.9569 ± 0.0222 |
| Median | 0.9884 ± 0.0241 |
| Mode | 1.2035 ± 0.0353 |
| k-NN, k=3 | 0.9619 ± 0.0293 |
| k-NN, k=5 | 0.8971 ± 0.0245 |
| k-NN, k=10 | 0.8443 ± 0.0253 |
| **Iterative imputation (MICE setting)** | **0.7183 ± 0.0358** |

Source: `tabular_imputation_summary.csv`. The posterior-averaging diagnostic scored 0.8049 but was not an eligible selection candidate.

MICE reduced NRMSE by about 25% relative to mean imputation and 15% relative to k-NN with k=10. This supports its reconstruction quality under the artificial masking protocol. It does not establish the same accuracy for naturally missing values, because their missingness is inconsistent with MCAR.

The final classification ablation gives an important qualification: replacing MICE with median imputation changed neither macro-F1 nor ROC-AUC. RFE removed both attributes containing missing values, `person_emp_length` and `loan_int_rate`, from the final classifier. Moreover, the frozen classification imputer stopped after one iteration because its convergence tolerance was dominated by the large income scale. The reconstruction result therefore cannot be presented as the cause of the final classifier's improvement.

### Selection favored simple transformations

| Decision | Measured comparison | Selected interpretation |
| --- | --- | --- |
| Outlier treatment | Keep 0.7818; capping 0.7841; removal 0.7810 macro-F1 | Keep: capping's 0.0023 advantage is within the tolerance |
| Scaling | Standard 0.7818; Min-Max 0.7805; Robust 0.7817; Quantile-uniform 0.7506; Quantile-normal 0.7684; rule-based 0.7726 | StandardScaler: non-normal inputs did not justify a nonlinear transform |
| Encoding and interaction | Original One-Hot 0.7818; One-Hot with `intent_grade` 0.8013; target encoding with the interaction 0.8018 | One-Hot with the interaction: near-best score and simpler encoding |
| Feature selection | No selection: 51 columns, 0.8013 ± 0.0064; RFE-50: 26 columns, 0.7969 ± 0.0089 | RFE-50: roughly half the columns, with a 0.0045 macro-F1 cost |

Sources: `tabular_outlier_selection.csv`, `tabular_scaling_selection.csv`, `tabular_encoding_selection.csv` and `tabular_selection_selection.csv`. Each row compares candidates at its own sequential stage; scores across stages are not isolated causal effects.

Outlier detection was highly method-dependent: IQR flagged 17.37% of development rows, Z-score 5.50%, LOF variants 0.14–0.31%, and DBSCAN 0.46%. Isolation Forest rates largely followed the specified contamination. An outlier flag was therefore not sufficient reason to remove a borrower. Keeping rows also avoided deleting potentially informative minority observations.

The `intent_grade` interaction contributed more clearly than most transformations. In the final-pipeline ablation, removing it reduced mean macro-F1 from 0.7969 to 0.7790. In contrast, removing feature selection raised macro-F1 to 0.8013 and ROC-AUC from 0.8681 to 0.8775. RFE was selected for the predefined dimension-versus-F1 trade-off, not because it improved every metric. The interaction also combines lender-derived information; its usefulness does not establish that these fields are available before a real lending decision.

### Rebalancing exchanged precision for recall

| Training treatment | CV macro-F1 ± SD | Holdout default precision | Holdout default recall |
| --- | ---: | ---: | ---: |
| **No rebalancing** | **0.7969 ± 0.0089** | **0.8273** | **0.5508** |
| Class weights | 0.7585 ± 0.0075 | 0.5460 | 0.7750 |
| Random under-sampling | 0.7572 ± 0.0087 | 0.5484 | 0.7666 |
| SMOTE | 0.7577 ± 0.0075 | 0.5458 | 0.7736 |
| ADASYN | 0.6904 ± 0.0151 | 0.4151 | 0.8195 |

Sources: `tabular_imbalance_selection.csv` and `tabular_holdout.csv`. Selection used development CV only; holdout columns describe the frozen secondary comparisons.

Every rebalancing alternative lowered macro-F1 on all five development folds. SMOTE, introduced by [Chawla et al. (2002)](https://www.jair.org/index.php/jair/article/view/10302), interpolates minority examples, but interpolation after categorical encoding can produce combinations without a valid category interpretation. The saved diagnostics found invalid-category rows among synthetic examples at about 4.8% for SMOTE and 7.3% for ADASYN. This limits their suitability in this representation.

Higher recall could matter if missed defaults were much more costly than false alarms. Those costs were not specified or optimized, so the selected choice remains no rebalancing under macro-F1. These results do not show that rebalancing is always ineffective.

### Final performance and the cost of the chosen objective

The selected procedure is MICE → keep rows → StandardScaler → One-Hot with `intent_grade` → RFE-50 → no rebalancing → Logistic Regression, preceded by the correlation filter, which removed no attributes. The all-baseline comparison uses median imputation, original features, One-Hot, StandardScaler and no feature selection or rebalancing.

| Frozen holdout model | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| Majority-class dummy | 0.4386 | 0.5000 |
| All-baseline Logistic Regression | 0.7801 [0.7667, 0.7939] | 0.8694 [0.8578, 0.8806] |
| **Selected Logistic Regression** | **0.7929 [0.7799, 0.8065]** | **0.8615 [0.8482, 0.8739]** |
| Secondary Random Forest | 0.8288 [0.8166, 0.8408] | 0.8508 [0.8372, 0.8647] |

Sources: `tabular_holdout.csv` and `tabular_holdout_bootstrap.csv`. Brackets are 95% percentile bootstrap intervals, using 2,000 paired resamples of the same holdout rows.

Against the baseline, the selected model gains 0.0128 macro-F1 while losing 0.0079 ROC-AUC. Paired intervals for selected minus baseline are [0.0013, 0.0246] and [−0.0129, −0.0026], respectively. The selected classifier finds 781 defaults with 163 false alarms, compared with 791 defaults and 249 false alarms for the baseline. Thus, its F1 advantage mainly reflects fewer false alarms, not more defaults detected. Bootstrap intervals describe uncertainty within this holdout split; they exclude model-selection uncertainty and are not adjusted for multiple comparisons.

Random Forest has the highest observed holdout macro-F1, but it was a prespecified secondary comparison and did not replace the primary model after the holdout was seen. Ablation effects are also conditional rather than additive: the full development gain over all baselines is 0.0152, while the sum of individual replacements is 0.0134.

## Text data: preserve task information and distinguish geometry from prediction

### EDA informed the questions, not the answers

Neither raw word length nor character length showed a detected tendency for positive reviews to be longer (both BH-adjusted $p=0.832$; rank-biserial effects −0.0030 and +0.0015). Positive reviews had greater fixed-size vocabulary richness: TTR 0.1129 versus 0.1064 at 100,000 tokens, despite almost identical whole-class TTR. This illustrates why vocabulary richness must be compared at equal text sizes.

The rank-frequency curve was approximately Zipfian over ranks 1–1000 (slope −1.0596; $R^2=0.9969$), with departures in the head and tail. As emphasized by [Clauset, Shalizi and Newman (2009)](https://doi.org/10.1137/070710111), a straight-looking log-log curve does not establish a power-law distribution. Here the fit is descriptive. Frequent domain words dominated both classes, and 40 words were shared by the top-50 lists; frequency alone did not identify discriminative features.

### Normalization and tokenization reduced surface variation

The six normalization steps reduced the whitespace-piece vocabulary from 280,617 to 90,697 (67.7%), while mean pieces per review fell by only about 0.6%. Conditional special-character and number handling made the largest vocabulary change. This mainly merged surface forms; no classification improvement is attributed to normalization alone. Ratings were retained as explicit tokens under the stated normalization rule. They occur in a small share of reviews and may provide a shortcut because sentiment labels originate from ratings; their label agreement was not measured.

| Tokenization strategy | Development vocabulary | Holdout token OOV | Mean units per review, development |
| --- | ---: | ---: | ---: |
| Word, all types | 74,094 | 0.90% | 238.7 |
| Word, document frequency ≥5 | 27,025 | 2.11% | 238.7 |
| Sentence | 305,736 | 96.91% | 12.6 |
| Character | 41 | 0% | 1,267.3 |
| BPE | 8,000 | 0% | 272.2 |

Source: `text_tokenization.csv`. Tokenizers and vocabularies were fixed on development before the holdout text was read; labels were not loaded for this benchmark.

BPE encoded the holdout without unknown symbols using a much smaller vocabulary, at the cost of fragmentation: 1.124 pieces per pre-token and 8.97% of pre-tokens split. Characters similarly avoid OOV but require sequences more than five times as long as word tokens. Sentence OOV is high because entire sentences rarely repeat. These are unit-dependent trade-offs, so zero OOV does not establish superior meaning representation. The benchmark did not choose a tokenizer from holdout results.

### Stop words and stemming had model-dependent value

| Processing choice | Naive Bayes macro-F1 | Logistic Regression macro-F1 |
| --- | ---: | ---: |
| No stop-word removal | 0.8406 ± 0.0038 | 0.8888 ± 0.0035 |
| Remove stop words, retain negators | 0.8592 ± 0.0029 | 0.8906 ± 0.0046 |
| Remove adapted NLTK stop words | 0.8600 ± 0.0016 | 0.8903 ± 0.0040 |
| Porter, with no stop-word removal | — | 0.8890 ± 0.0021 |
| Snowball, with no stop-word removal | — | 0.8883 ± 0.0019 |
| POS-aware WordNet, with no stop-word removal | — | 0.8868 ± 0.0017 |

Sources: `text_stopwords_cv.csv` and `text_lexical_cv.csv`. All scores use the same five development folds.

Removing stop words discarded almost half the token occurrences but only about 0.5% of frequent word types. Mean word-label MI decreased by 3.1–3.8%; removed words were not uniformly uninformative. Nevertheless, Naive Bayes improved by about 0.019 macro-F1, while Logistic Regression changed by less than 0.002. Removing correlated or frequent evidence may help Naive Bayes, whereas TF-IDF and learned coefficients may already reduce its influence. These are plausible explanations, not separately tested mechanisms.

Porter and Snowball reduced CV feature counts by about 31–32%, while WordNet reduced them by 19%. Their collision shares were 52.6%, 53.8% and 38.8%, respectively. Some merges were inappropriate: shared word stems do not always mean shared meaning. Prediction changed little, so the predefined LR rule selected **no stop-word removal and no lexical transformation**. This conclusion concerns the tested model and features; it does not negate the clear Naive Bayes benefit.

### Compact geometry did not guarantee higher sentiment accuracy

| Representation | Dimensions | Sparsity | True-label cosine silhouette |
| --- | ---: | ---: | ---: |
| BoW | 27,025 | 99.49% | 0.0081 |
| TF-IDF, unigrams | 27,025 | 99.49% | 0.0032 |
| TF-IDF, unigrams + bigrams | 156,759 | 99.81% | 0.0015 |
| TF-IDF, unigrams + bigrams + trigrams | 268,973 | 99.86% | 0.0012 |
| Mean Word2Vec | 100 | 0% | 0.0647 |

Source: `text_repr_describe.csv`. Silhouettes use the same 3,000 development reviews in the original representation spaces, not the t-SNE projections.

The custom Word2Vec implementation follows skip-gram negative sampling from [Mikolov et al. (2013)](https://papers.nips.cc/paper_files/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html). It learned 28,798 word vectors, and mean training loss decreased from 2.551 to 2.473 over three epochs. Useful neighbors emerged, but opposing sentiment words could also be close because they occur in similar contexts. Mean document vectors were highly similar across both classes (same-class cosine 0.9351; different-class 0.9305). Their compactness and higher silhouette therefore do not establish classification superiority. Word2Vec was trained on development for descriptive analysis only; no classifier CV was performed with that model.

The advanced comparison used a frozen 384-dimensional Sentence Transformer, following the sentence-embedding approach of [Reimers and Gurevych (2019)](https://aclanthology.org/D19-1410/). The exact [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) documents the model and its limits.

| Measure | TF-IDF, unigrams + bigrams | Sentence Transformer |
| --- | ---: | ---: |
| Dimensions, full development | 156,759 | 384 |
| K-Means cluster silhouette, 3,000 reviews | 0.0011 | 0.0502 |
| True-label silhouette, same sample | 0.0015 | 0.0161 |
| Best cluster-to-sentiment matching | 54.0% | 59.8% |
| Linear SVM macro-F1, five development folds | **0.9077 ± 0.0035** | 0.8195 ± 0.0062 |

Sources: `text_st_cluster.csv`, `text_st_contingency.csv` and `text_st_cv.csv`.

TF-IDF outperformed the sentence embeddings on every fold, by 0.080–0.101 macro-F1, despite weaker cluster geometry. A linear classifier can weight a few discriminative directions that an overall distance does not emphasize. Sentence embeddings recognized differently worded paraphrases, but the illustrated “good”/“not good” pair still had cosine 0.80: semantic or topical similarity is not sentiment agreement.

The comparison is between two complete pipelines. TF-IDF reads the normalized full review; the sentence model reads HTML-cleaned text and truncates beyond 256 word pieces. This affected 41.2% of reviews and removed 31.7% of counted word pieces. The model card reports training with sequences limited to 128 tokens. Truncation, external pretraining and the absence of sentiment fine-tuning may contribute to the gap, but their individual effects were not measured. The result does not establish that TF-IDF outperforms transformers generally.

## What can be concluded, and what cannot

Across both datasets, additional complexity was valuable only under a stated objective. MICE improved reconstruction without affecting the selected classifier; RFE reduced dimensionality while sacrificing some F1 and AUC; resampling raised minority recall while reducing precision; and dense embeddings compressed text while losing task-specific predictive detail. A preprocessing decision should therefore state which quantity improved and which cost was accepted.

The strongest limits are the undocumented Credit data origin, lender-derived attributes, one holdout split, reused development folds, artificial MCAR masking, and unknown overlap between external pretraining and review text. Film-related dependence can also make review-level uncertainty optimistic. No cost-sensitive threshold, calibration analysis or causal claim is supported. The Text analysis covers Sections 5.1–5.7: it does not select one final Text pipeline or evaluate a Text classifier on the holdout.

The four notebooks contain saved full-mode executions with sequential counts and no error outputs. Publication builds from these outputs without executing code. Scientific result files and notebook execution content are protected by a checksum inventory; presentation-only Markdown changes are recorded separately. The tested runtime uses Python 3.11.9, scikit-learn 1.5.2, PyTorch 2.5.1, tokenizers 0.21.0, sentence-transformers 3.3.1 and transformers 4.55.4. The assignment explicitly authorizes tokenizers and sentence-transformers.

Exact clean-machine or cross-hardware numerical reproducibility is not certified. The Tabular numerical comparisons found 536 scientific-field differences between tested BLAS profiles, including 76 KNN-related differences, despite stable choices. Native Linux numerical execution was not tested. Text resource files and model revisions are pinned and checksum-checked; NLTK checksums were first recorded from downloaded files and do not independently authenticate their origin. Text cache identities do not capture every source/runtime change. The original Section 4.7 total runtime and whole-project runtime were not measured. These limitations qualify reproducibility claims without changing the accepted scientific results.

## References

Primary sources cited above support the methods, not the empirical claims, which come from this repository's saved results.

1. Maas, A. L., et al. (2011). [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). ACL.
2. Little, R. J. A. (1988). [A Test of Missing Completely at Random for Multivariate Data with Missing Values](https://doi.org/10.1080/01621459.1988.10478722). *Journal of the American Statistical Association*, 83, 1198–1202.
3. van Buuren, S., and Groothuis-Oudshoorn, K. (2011). [mice: Multivariate Imputation by Chained Equations in R](https://doi.org/10.18637/jss.v045.i03). *Journal of Statistical Software*, 45(3).
4. Chawla, N. V., et al. (2002). [SMOTE: Synthetic Minority Over-sampling Technique](https://doi.org/10.1613/jair.953). *Journal of Artificial Intelligence Research*, 16, 321–357.
5. Clauset, A., Shalizi, C. R., and Newman, M. E. J. (2009). [Power-Law Distributions in Empirical Data](https://doi.org/10.1137/070710111). *SIAM Review*, 51, 661–703.
6. Mikolov, T., et al. (2013). [Distributed Representations of Words and Phrases and their Compositionality](https://papers.nips.cc/paper_files/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html). NeurIPS 26.
7. Reimers, N., and Gurevych, I. (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). EMNLP-IJCNLP.
8. Sentence Transformers. [all-MiniLM-L6-v2 model card, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md).
