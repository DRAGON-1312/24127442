"""Pinned sources and approved Phase 2B decisions, Design V3.2.

The user's approved G2 decisions supersede the document's pending G2 labels.
No Phase 3 statistical analysis or preprocessing is enabled here.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
PROCESSED_DIR = ROOT / "data" / "processed"
DESIGN_VERSION = "V3.2"
SEED = 42
FAST: bool = False  # Qualification always inspects the complete original data.

CREDIT_HANDLE = "laotse/credit-risk-dataset/versions/1"
CREDIT_FILENAME = "credit_risk_dataset.csv"
CREDIT_SHA256 = "ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8"
CREDIT_TARGET = "loan_status"
CREDIT_NUMERIC = (
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
)
CREDIT_CATEGORICAL = (
    "person_home_ownership", "loan_intent", "loan_grade",
    "cb_person_default_on_file",
)

IMDB_DATASET = "stanfordnlp/imdb"
IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
# User approved streaming labeled files after ExpectedMoreSplitsError, 2026-12-02.
# Exhaust both iterators and verify full source sizes; do not skip verification.
IMDB_LOADING_MODE = "streaming_fullscan"
IMDB_DATA_FILES = {
    "train": "plain_text/train-00000-of-00001.parquet",
    "test": "plain_text/test-00000-of-00001.parquet",
}

G2_DECISIONS = {
    "G2-2": "a_remove_exact_duplicates_keep_first_then_stratified_split",
    "G2-3": "remove_person_emp_length_gt_person_age_only_preserve_other_values",
    "G2-4": "approve_intent_grade_experiment_4_6_only",
    "G2-5": "diagnose_on_development_only_no_automatic_feature_removal",
}
CREDIT_CLEANING_RULE = "person_emp_length > person_age"
HOLDOUT_SIZE = 0.20
CV_N_SPLITS = 5
CV_SHUFFLE = True
INTENT_GRADE_EXPERIMENT_ONLY = True
INTENT_GRADE_SCOPE = "4.6"
LEAKAGE_AUC_WARNING_THRESHOLD = 0.95
# OOF category rates are unsmoothed; unseen values use that train fold's mean.
CATEGORY_UNSEEN_POLICY = "training_fold_target_mean"
G2_5_STATUS = "approved_development_only"

DATA_AUDIT_RESULTS = [
    "results/data_audit_credit_eligibility.csv",
    "results/data_audit_credit_schema.csv",
    "results/data_audit_credit_duplicates.csv",
    "results/data_audit_credit_conflicting_groups.csv",
    "results/data_audit_credit_class_distribution.csv",
    "results/data_audit_credit_numeric.csv",
    "results/data_audit_credit_top_values.csv",
    "results/data_audit_credit_logic_checks.csv",
    "results/data_audit_credit_logic_rows.csv",
    "results/data_audit_credit_intent_grade.csv",
    "results/data_audit_credit_gates.csv",
    "results/data_audit_imdb_summary.csv",
    "results/data_audit_imdb_schema.csv",
    "results/data_audit_imdb_duplicates.csv",
    "results/data_audit_imdb_class_distribution.csv",
    "results/data_audit_imdb_status.csv",
    "results/data_audit_provenance.csv",
]

PHASE2B_RESULTS = [
    "results/data_audit_phase2b_cleaning.csv",
    "results/data_audit_phase2b_eligibility.csv",
    "results/data_audit_phase2b_schema.csv",
    "results/data_audit_phase2b_class_distribution.csv",
    "results/data_audit_phase2b_isolation.csv",
    "results/data_audit_phase2b_leakage.csv",
    "results/data_audit_phase2b_retained_values.csv",
    "results/data_audit_phase2b_raw_integrity.csv",
    "results/data_audit_phase2b_decisions.csv",
]
OFFLINE_VERIFICATION_RESULT = "results/data_audit_phase2b_offline_reproducibility.csv"
PHASE3_RESULTS = [
    "results/tabular_eda_normality.csv",
    "results/tabular_eda_pearson.csv",
    "results/tabular_eda_spearman.csv",
    "results/tabular_eda_correlation_pairs.csv",
    "results/tabular_eda_proposed_drops.csv",
    "results/tabular_eda_missing_summary.csv",
    "results/tabular_eda_little.csv",
    "results/tabular_eda_missing_indicators.csv",
    "results/tabular_eda_little_validation.csv",
    "results/tabular_eda_mcar_seeds.csv",
    "results/tabular_eda_vif_validation.csv",
    "results/tabular_eda_verification.csv",
]
REQUIRED_RESULTS = DATA_AUDIT_RESULTS + PHASE2B_RESULTS + [OFFLINE_VERIFICATION_RESULT] + PHASE3_RESULTS

# Experiment mode is independent of the immutable Phase 2 FAST=False contract.
PHASE4_FAST = False
PHASE4_OUTLIER_DESIGN = "V3.5"
PHASE4_OUTLIER_METHODS = ("IQR", "Z-score", "IF-0.01", "IF-0.05", "IF-0.1",
                          "LOF-10", "LOF-20", "LOF-50", "DBSCAN")
PHASE4_TREATMENTS = ("Keep", "Capping", "Remove")
PHASE4_ENCODING_CANDIDATES = ("F0-E1", "F0-E2", "F1-E1", "F1-E2", "F1-E5", "F1-E4", "F1-E3")
PHASE4_ENCODING_SCHEMAS = {
    "cv": ["candidate", "feature_set", "encoder", "simplicity_rank", "fold", "f1_macro", "n_cols_classifier", "convergence_warnings", "compute_seconds", "status", "reason"],
    "vif": ["variant", "column", "vif", "r2", "vif_label", "n_rows"],
    "diagnostics": ["fold", "candidate", "diagnostic", "attribute", "value"],
    "selection": ["candidate", "simplicity_rank", "mean_f1", "std_f1", "accepted", "selected", "reason"],
}
PHASE4_ENCODING_RESULTS = [f"results/tabular_encoding_{name}.csv" for name in PHASE4_ENCODING_SCHEMAS]
PHASE4_OUTLIER_RESULTS = [f"results/tabular_outlier_{name}.csv" for name in
                         ("rates", "jaccard", "jaccard_bounds", "ks", "cv", "diagnostics", "selection")]
REQUIRED_RESULTS += PHASE4_OUTLIER_RESULTS
PHASE4_SCALERS = ("Standard", "MinMax", "Robust", "Quantile-uniform", "Quantile-normal", "Rule")
PHASE4_SCALING_RESULTS = [f"results/tabular_scaling_{name}.csv" for name in
                         ("levene", "cv", "choices", "selection")]
REQUIRED_RESULTS += PHASE4_SCALING_RESULTS
REQUIRED_RESULTS += PHASE4_ENCODING_RESULTS
# Accepted scientific content at 2f456a3; cache payload hashes remain byte-strict.
PHASE4_SCALING_UPSTREAM = {"imputer": "mice", "treatment": "Keep"}
PHASE4_TIMING_FIELDS = ("compute_seconds", "seconds")
# Execution reports every scientific difference without granting numerical
# acceptance. No cross-hardware tolerance has been approved. Exact verification
# remains an explicit operation; accepted results/ CSVs are immutable references.
PHASE4_NUMERICAL_POLICY = "report_only_no_tolerance"
PHASE4_GENERATED_RESULTS = "generated_results"
PHASE4_SCIENTIFIC_RESULTS = {'tabular_imputation_diagnostics.csv': {'columns': ['feature',
                                                    'n_scored',
                                                    'train_sd',
                                                    'rmse',
                                                    'nrmse',
                                                    'nrmse_reason',
                                                    'variance_ratio',
                                                    'variance_reason',
                                                    'posterior_sd_mean',
                                                    'n_imputed_validation',
                                                    'negative_imputations',
                                                    'minimum_imputation',
                                                    'outside_train_range',
                                                    'method',
                                                    'fold'],
                                        'sha256': '729700fe7a5cf9ee5dead0ebde8eb906808102e28794c92f209b5ec7be3f6d83'},
 'tabular_imputation_folds.csv': {'columns': ['method',
                                              'fold',
                                              'nrmse',
                                              'train_rows',
                                              'validation_rows',
                                              'warning_count',
                                              'iterations',
                                              'convergence_warnings'],
                                  'sha256': 'a4445db916704d0cbf386ff86400844a893cf7cc0fb3639dcb1397fc8f707ec6'},
 'tabular_imputation_selection.csv': {'columns': ['selected_imputer',
                                                  'mean_nrmse',
                                                  'FAST',
                                                  'accepted_full',
                                                  'rule'],
                                      'sha256': '21313cd2d09e272de5e5866a9214012e8c5cd6934824ae74652b8f58acda97aa'},
 'tabular_imputation_summary.csv': {'columns': ['method',
                                                'mean_nrmse',
                                                'std_nrmse',
                                                'n_folds',
                                                'warnings',
                                                'convergence_warnings',
                                                'rmse_person_age_mean',
                                                'rmse_person_age_std',
                                                'rmse_person_income_mean',
                                                'rmse_person_income_std',
                                                'rmse_person_emp_length_mean',
                                                'rmse_person_emp_length_std',
                                                'rmse_loan_amnt_mean',
                                                'rmse_loan_amnt_std',
                                                'rmse_loan_int_rate_mean',
                                                'rmse_loan_int_rate_std',
                                                'rmse_loan_percent_income_mean',
                                                'rmse_loan_percent_income_std',
                                                'rmse_cb_person_cred_hist_length_mean',
                                                'rmse_cb_person_cred_hist_length_std',
                                                'eligible'],
                                    'sha256': 'd9676a8567f153709cf15c3fb0cbe0ac0cf90a631ddff07d9e9b6eb792018e3c'},
 'tabular_outlier_cv.csv': {'columns': ['treatment',
                                        'fold',
                                        'f1_macro',
                                        'train_rows',
                                        'validation_rows',
                                        'predicted_rows',
                                        'removed_rows',
                                        'remaining_class_0',
                                        'remaining_class_1',
                                        'capped_train_cells',
                                        'capped_validation_cells',
                                        'numeric_columns',
                                        'categorical_columns',
                                        'dropped_columns',
                                        'warning_count',
                                        'warnings'],
                            'sha256': '9afb9778407bd546f70931b6b7a06ee5a862ac97e54c695797d58128dcb5f8f2'},
 'tabular_outlier_diagnostics.csv': {'columns': ['branch', 'item', 'warnings', 'details'],
                                     'sha256': '1ecc318143813ff78f82c74199d65caca1ad2136f39081729b4fe5dec92ef25b'},
 'tabular_outlier_jaccard.csv': {'columns': ['detector',
                                             'IQR',
                                             'Z-score',
                                             'IF-0.01',
                                             'IF-0.05',
                                             'IF-0.1',
                                             'LOF-10',
                                             'LOF-20',
                                             'LOF-50',
                                             'DBSCAN'],
                                 'sha256': '35f21ec3b0bf474fc66948a89badcded90c0665ce079ec156b1c9a2265e7d771'},
 'tabular_outlier_jaccard_bounds.csv': {'columns': ['detector',
                                                    'IQR',
                                                    'Z-score',
                                                    'IF-0.01',
                                                    'IF-0.05',
                                                    'IF-0.1',
                                                    'LOF-10',
                                                    'LOF-20',
                                                    'LOF-50',
                                                    'DBSCAN'],
                                        'sha256': 'a64eb09d6a97d39e01d1713cda91b80a16a1a193bf20f35654fd05867ae71cfc'},
 'tabular_outlier_ks.csv': {'columns': ['detector',
                                        'feature',
                                        'D',
                                        'p_value',
                                        'pi',
                                        'D_over_pi',
                                        'before_rows',
                                        'after_rows',
                                        'undefined_reason',
                                        'p_bh_63',
                                        'planned_family_size'],
                            'sha256': '8b649e2165e81368196f0a07c1c2347c7fca08b1f9da7ddafc209accf1f63536'},
 'tabular_outlier_rates.csv': {'columns': ['detector', 'rows', 'outliers', 'rate', 'warning_count', 'eps'],
                               'sha256': '0bc490ee8a591edc704c3b8382ed88823e2d4cd5c58a5d09eba4d836bd6d0c23'},
 'tabular_outlier_selection.csv': {'columns': ['treatment',
                                               'mean_f1_macro',
                                               'std_f1_macro',
                                               'maximum_mean',
                                               'gap_to_maximum',
                                               'tolerance',
                                               'within_tolerance',
                                               'selected',
                                               'provisional_choice',
                                               'accepted_full',
                                               'FAST',
                                               'rule'],
                                   'sha256': 'bc3444fde1d475bb7295bec669fe6aaf8ff23fa7531743475b9da27d44d29a9f'},
 'tabular_scaling_choices.csv': {'columns': ['feature',
                                             'n',
                                             'normality_test',
                                             'statistic',
                                             'p_value',
                                             'skewness',
                                             'iqr_outlier_rate',
                                             'undefined_reason',
                                             'p_bh',
                                             'chosen',
                                             'branch',
                                             'fold',
                                             'fit_ids_hash'],
                                 'sha256': '8d305a568b3d9187ac0a6603320b73ad085751b61b129b1e9ce18b8f20b8d1d8'},
 'tabular_scaling_cv.csv': {'columns': ['scaler',
                                        'fold',
                                        'status',
                                        'reason',
                                        'f1_macro',
                                        'train_rows',
                                        'validation_rows',
                                        'predicted_rows',
                                        'removed_rows',
                                        'numeric_columns',
                                        'categorical_columns',
                                        'dropped_columns',
                                        'warning_count',
                                        'warnings'],
                            'sha256': '5651b8432c5015ebb249881a3636b9e1f10410b76aed58b9470202af546e7fb6'},
 'tabular_scaling_levene.csv': {'columns': ['feature',
                                            'statistic',
                                            'p_value',
                                            'effect_ratio_1_over_0',
                                            'mean_abs_dev_0',
                                            'mean_abs_dev_1',
                                            'class_0_rows',
                                            'class_1_rows',
                                            'undefined_reason',
                                            'effect_reason',
                                            'scaler',
                                            'baseline_statistic',
                                            'baseline_p_value',
                                            'baseline_effect_ratio_1_over_0',
                                            'warnings',
                                            'p_bh_42',
                                            'planned_family_size'],
                                'sha256': 'f5550788c9f5b8fe88a54ad5611f84044b02832ab69803766b10f984aa851edc'},
 'tabular_scaling_selection.csv': {'columns': ['scaler',
                                               'eligible',
                                               'exclusion_reason',
                                               'mean_f1_macro',
                                               'std_f1_macro',
                                               'n_folds',
                                               'valid_folds',
                                               'maximum_mean',
                                               'gap_to_maximum',
                                               'tolerance',
                                               'within_tolerance',
                                               'provisional_choice',
                                               'selected',
                                               'FAST',
                                               'accepted_full',
                                               'rule'],
                                   'sha256': '86bcedb87bde5726f2b130ae3b534a422b19e9e8279f1918c7e00a11dedbfdb9'}}
PHASE4_DESIGN = "V3.4"
PHASE4_CLARIFICATION = "4A.1-review-2"
PHASE4_CANDIDATES = ("mean", "median", "most_frequent", "knn3", "knn5", "knn10", "mice")
PHASE4_METHODS = PHASE4_CANDIDATES + ("posterior_avg",)
PHASE4_RESULTS = [f"results/tabular_imputation_{name}.csv" for name in
                  ("folds", "summary", "diagnostics", "selection")]
REQUIRED_RESULTS += PHASE4_RESULTS + ["results/tabular_phase4_verification.csv"]

# Accepted Phase 2 byte contracts: validation/recovery only; provenance stays V3.2.
PHASE4_PHASE2_HASHES = {'data/processed/full/credit_clean.csv': '09f1274fea6ff5993489b62d7dc51b98e39f92aa06349ce9b1393fb9f457a975',
 'data/processed/full/credit_clean.csv.meta.json': '3e27f43339c221d1a65225fdbd1bb6fa7f26797aa76af8689029bf1ced9e57fa',
 'data/processed/full/credit_development.csv': '6e70a369dcfb411db4d5b208bbd331f1fa48430050e1cddfdcb506f44ca2cbfe',
 'data/processed/full/credit_development.csv.meta.json': '393917433efee1a2bf86bad88fa1182f30cc395fe582e6b139909655186ab052',
 'data/processed/full/credit_holdout.csv': 'ff38b1418ea348d694d53b27571f1d33c18fba6f5c3cab4d3e11b51484be2158',
 'data/processed/full/credit_holdout.csv.meta.json': '89be30bf15cee92de3c7cb22b633ce57432cab2453a8fd61d2eec19eb31e9133',
 'data/processed/full/imdb_development.csv': '64975a347dbcc5c0fb79363ee66d4fc2b59183652f5cd06d85118639f9f10b0e',
 'data/processed/full/imdb_development.csv.meta.json': '9fb5c557f783bd43b468426fd7c9c4265afb25ed918f445d73aafbd506f01769',
 'data/processed/full/imdb_holdout.csv': 'b051f3efceeae32b24548d71215dc1c17f4286d6b93ce0260442bec54aa17a59',
 'data/processed/full/imdb_holdout.csv.meta.json': '96f548ccb4c8b81cbe4187c0d172f119a250a8c3e1664f9f7b67c8d510686cea',
 'data/processed/credit_split.csv': 'd9f3f79882ffc9d7972b4b604740609952f425c29a6cd673e392ae53138294ac',
 'data/processed/credit_split.csv.meta.json': '631948e262a4007fc879ef3b6ff85029d903428a68a1d195b8cb584ce41ccfb0',
 'data/processed/credit_cv_folds.csv': '21aee44b65302f951ce980ae59a0d1f40b8069f4164458f09f5bc619e0334b44',
 'data/processed/credit_cv_folds.csv.meta.json': 'fdaddb6bee95d9fda898da68f023e912b7ab3c5090713b137fc8301e374e08a7',
 'data/processed/imdb_split.csv': 'd2d7677d58b85b63bbbaff927040734512e6546a8d340dce6bcea536742315cb',
 'data/processed/imdb_split.csv.meta.json': '5818ea382ea54d480cc8127d091471e08dbcdc35c582d376ef1411217991dbac',
 'data/processed/imdb_cv_folds.csv': 'dc7b51e2d89538c9879fa21af9f4db9befde328ab046a37eaba70811f25c7546',
 'data/processed/imdb_cv_folds.csv.meta.json': '44ff1a0cbd100dbc5337e647627dd37edc543ede2dc17c53062791b729510dff',
 'results/data_audit_credit_eligibility.csv': 'c7aec26b6a01a48751ff0a19220d5494f7bb9c4c2ac3c098e4f734d57ef1231d',
 'results/data_audit_credit_schema.csv': 'e8187356b07c9df6b0f0d17628e7c90b24b5b292edee152b14d3c393c48c5d11',
 'results/data_audit_credit_duplicates.csv': 'b44720c697a7f042093a1658ce00da78f34037afba622e7902809cc9906c171e',
 'results/data_audit_credit_conflicting_groups.csv': '65be4775f7ca74ec1f0722a491a90f8588ba1169960ff2219986bbfa67f38aff',
 'results/data_audit_credit_class_distribution.csv': 'a40b25729d63768011b9a6a6ed4669d20b012f2ac78a8d1e08eb2fec959d1acd',
 'results/data_audit_credit_numeric.csv': 'ad42afa1c98c59546e0cfee5d693ac56594feaf7498782cc4833cfc40a24c322',
 'results/data_audit_credit_top_values.csv': '2a847dd97f8de672c16cf146e76df82a888f58cfa474cad9f5350c86fffda56f',
 'results/data_audit_credit_logic_checks.csv': '2be1226c954e978ff3e793942f94a4ac83bfcd2a50ce6c10c780b29d1411a096',
 'results/data_audit_credit_logic_rows.csv': 'ef5ffc60926ca383d19dca16a30b1d4b69926103a5ac99b6f42811c33b82ea08',
 'results/data_audit_credit_intent_grade.csv': '8e494d5599e9a4e403c3db46083a416444c13d56795b69aabaa769b489729ee0',
 'results/data_audit_credit_gates.csv': '5e91d4241f06b690a32a65f71de5bb0d0e66983fb856592052de69332e157193',
 'results/data_audit_imdb_summary.csv': '73176fcdb48f11af065a64247cd205818c6d2a9eeadc205035a0c20d68b171f7',
 'results/data_audit_imdb_schema.csv': '84a47ed9624dbf4ed3a5b13d1fdd3ee71d9986197033970a93ffc2614cacdaae',
 'results/data_audit_imdb_duplicates.csv': 'c8d58c5be4fc7c25c5df88eef7e8f080b184802822e13e8c91af1a67d1af040d',
 'results/data_audit_imdb_class_distribution.csv': '4b245e2968e2c14878dd9fe064615c9b8e963a20f07fc791a2ec893b017b5a12',
 'results/data_audit_imdb_status.csv': 'd8126d68e1e239facd3d8770e75c48d47d0d6ea845a6fc27d70ba702c76ce965',
 'results/data_audit_provenance.csv': '9edd026cdc4f7a5a9b0f6ab9a431723a6ddde9114b1e3e151c0ace36772afac6',
 'results/data_audit_phase2b_cleaning.csv': 'd3b3dedd3e5a4262a8817497ffea6bd664467b7a451df3ddebde773030b0a7bf',
 'results/data_audit_phase2b_eligibility.csv': 'a931517a33b2723672aebcff6acf224ce19fdd4c97fd917844152cee8ee6435f',
 'results/data_audit_phase2b_schema.csv': '2a5309aeb08ce06668c11aba7a83be147d362863540fe11253bf28627a92bd7a',
 'results/data_audit_phase2b_class_distribution.csv': '1ed53d4656b1758fb281b7ba3d4061fb43283edd8fe8feae7c5a71545d01f78d',
 'results/data_audit_phase2b_isolation.csv': '6b21b633b802bdc017cd356852cf310e51f9dcb1f2333a0d74e752f1547cc9da',
 'results/data_audit_phase2b_leakage.csv': '02f0e7e709dcc31542350c9cbd1d39357d84319239da9d91c133c1f932d5d5f4',
 'results/data_audit_phase2b_retained_values.csv': '5f0b97dd81c76f9c49d00c9ef6219e0a35ccddb9dabbc2f14d08114ca5acc68f',
 'results/data_audit_phase2b_raw_integrity.csv': '562ac86120453a9e2ed3b45281799139c04aacf2318b35bf6256a415cee5fe63',
 'results/data_audit_phase2b_decisions.csv': 'f258d5182c128f74dad3b147eb2230955cab5877e7951dc18bf742116be219a5'}

# Canonical LF generated-text contracts; raw Credit CSV remains byte-strict.
PHASE4_PHASE2_CANONICAL_HASHES = {'data/processed/full/credit_clean.csv': '09f1274fea6ff5993489b62d7dc51b98e39f92aa06349ce9b1393fb9f457a975',
 'data/processed/full/credit_development.csv': '6e70a369dcfb411db4d5b208bbd331f1fa48430050e1cddfdcb506f44ca2cbfe',
 'data/processed/full/credit_holdout.csv': 'ff38b1418ea348d694d53b27571f1d33c18fba6f5c3cab4d3e11b51484be2158',
 'data/processed/full/imdb_development.csv': '64975a347dbcc5c0fb79363ee66d4fc2b59183652f5cd06d85118639f9f10b0e',
 'data/processed/full/imdb_holdout.csv': 'b051f3efceeae32b24548d71215dc1c17f4286d6b93ce0260442bec54aa17a59',
 'data/processed/credit_split.csv': 'd9f3f79882ffc9d7972b4b604740609952f425c29a6cd673e392ae53138294ac',
 'data/processed/credit_cv_folds.csv': '21aee44b65302f951ce980ae59a0d1f40b8069f4164458f09f5bc619e0334b44',
 'data/processed/imdb_split.csv': 'd2d7677d58b85b63bbbaff927040734512e6546a8d340dce6bcea536742315cb',
 'data/processed/imdb_cv_folds.csv': 'dc7b51e2d89538c9879fa21af9f4db9befde328ab046a37eaba70811f25c7546',
 'results/data_audit_credit_eligibility.csv': '4a67d5c647688ea9aa7c7bdb5f013c7d5438f5677ba05276092ad40c86c3a287',
 'results/data_audit_credit_schema.csv': '351ffdef514ef73c6d76ee23f281c4aaf92ae0fa66ffbc11e09b79584be09012',
 'results/data_audit_credit_duplicates.csv': 'be812460d2b6f83cdedfc22dc0b80a78e0d5ed51d0c4510b061633e284214050',
 'results/data_audit_credit_conflicting_groups.csv': 'ed6934f4f49e38c8be76850fc5f4758003a69b61d2e87523685b697378f6d449',
 'results/data_audit_credit_class_distribution.csv': '4d14ed6bd6f17c57f2db9db0260ed11c14251f7db798ee2e2d15b38d5487ef29',
 'results/data_audit_credit_numeric.csv': '55f869ab2395468f99a6e5a87d29d57064ed72a25f98a452a1d36a645a887334',
 'results/data_audit_credit_top_values.csv': '0f38a7c8d507aab8fa0f760580ee4ef73cc1835ca46799fbacbff00e6460d17b',
 'results/data_audit_credit_logic_checks.csv': 'c143a1d5ceec115264a856e533cb406fa67945786e11d766bef1d272cece3ac8',
 'results/data_audit_credit_logic_rows.csv': '87800a29dbe607c7e347bb6c42eeb2acd250ab9138e2d14d5834a92cc9ec4f11',
 'results/data_audit_credit_intent_grade.csv': '5f80034dbd2951fba1d13a6eaeea64925a1535a3ba74ba6c47aba46575b544fb',
 'results/data_audit_credit_gates.csv': 'b521f84341d422ebd2b2814bf394a74104eb620053c8b319f986e358f33cd746',
 'results/data_audit_imdb_summary.csv': 'ab4a9a9dd46a47864244f0d3105b51e0cc2f54a7676be7c88759403edf410948',
 'results/data_audit_imdb_schema.csv': '9aefa3294c89c92ebb89a823fd7838c31a113baccaf23fca8c742cb5a4c5ac0b',
 'results/data_audit_imdb_duplicates.csv': '98973ec5bfa2aa06e431ba6a9aa1a5af61d2ca4bcbe232b490d8b24524bdbf50',
 'results/data_audit_imdb_class_distribution.csv': 'd08ae5189bb8368cd9ea4ed04a8467823f921226d4a8c1525de2ca1b1d34a83e',
 'results/data_audit_imdb_status.csv': '49658afa575c0ed6cc4e00047759d0eb4704d8e826841e05ccb0ccd042d9bd02',
 'results/data_audit_provenance.csv': '9ce537b110d02144325446177a5e5ab144d9af08a040ed2b96c0d30b34220154',
 'results/data_audit_phase2b_cleaning.csv': 'd3b3dedd3e5a4262a8817497ffea6bd664467b7a451df3ddebde773030b0a7bf',
 'results/data_audit_phase2b_eligibility.csv': 'a931517a33b2723672aebcff6acf224ce19fdd4c97fd917844152cee8ee6435f',
 'results/data_audit_phase2b_schema.csv': '2a5309aeb08ce06668c11aba7a83be147d362863540fe11253bf28627a92bd7a',
 'results/data_audit_phase2b_class_distribution.csv': '1ed53d4656b1758fb281b7ba3d4061fb43283edd8fe8feae7c5a71545d01f78d',
 'results/data_audit_phase2b_isolation.csv': '6b21b633b802bdc017cd356852cf310e51f9dcb1f2333a0d74e752f1547cc9da',
 'results/data_audit_phase2b_leakage.csv': '02f0e7e709dcc31542350c9cbd1d39357d84319239da9d91c133c1f932d5d5f4',
 'results/data_audit_phase2b_retained_values.csv': '5f0b97dd81c76f9c49d00c9ef6219e0a35ccddb9dabbc2f14d08114ca5acc68f',
 'results/data_audit_phase2b_raw_integrity.csv': '562ac86120453a9e2ed3b45281799139c04aacf2318b35bf6256a415cee5fe63',
 'results/data_audit_phase2b_decisions.csv': 'f258d5182c128f74dad3b147eb2230955cab5877e7951dc18bf742116be219a5'}

# Exact approved IMDb CSV exports for LF/CRLF serializers at the pinned revision.
PHASE4_IMDB_EXPORT_HASHES = {'train': {'lf': '0ee7df69245ca053db679b6c092801cc46d87ba4406798c9c7e09f3f292c6fa7',
           'crlf': 'a39c9a27aced37ca770d3372c1544bb3619aa433506014d45239841123a3f47c'},
 'test': {'lf': 'b0dc66ba545c6c48b55b138f96dfb2beccbcc0bb99abd24fd2ec83110badb08a',
          'crlf': '12d6ffac0520c9a58b0461ce3b36e551335d8bc178d0815d52910a0c9f7c835b'}}

PHASE4_IMDB_MANIFEST_HASHES = ('71666d154ee71fd14239ef5c85d03925c93f6eb65a0df9c7d1a323473a22b83a', '557197a6da0ed2f21c94ed6905d208153f8c92f3a8426f7cab43a591bb0f3e38')

# Accepted 4A.1 science, independent of runtime and added review diagnostics.
PHASE4_ACCEPTED_SCIENCE = {'summary': {'columns': ['method',
                         'mean_nrmse',
                         'std_nrmse',
                         'n_folds',
                         'warnings',
                         'convergence_warnings',
                         'rmse_person_age_mean',
                         'rmse_person_age_std',
                         'rmse_person_income_mean',
                         'rmse_person_income_std',
                         'rmse_person_emp_length_mean',
                         'rmse_person_emp_length_std',
                         'rmse_loan_amnt_mean',
                         'rmse_loan_amnt_std',
                         'rmse_loan_int_rate_mean',
                         'rmse_loan_int_rate_std',
                         'rmse_loan_percent_income_mean',
                         'rmse_loan_percent_income_std',
                         'rmse_cb_person_cred_hist_length_mean',
                         'rmse_cb_person_cred_hist_length_std',
                         'eligible'],
             'sha256_rounded12': 'ff8c2994817a5394f2f593e5e230a28c00c2a4cef49846158c489c97ed2d76fd'},
 'folds': {'columns': ['method',
                       'fold',
                       'nrmse',
                       'train_rows',
                       'validation_rows',
                       'warning_count',
                       'convergence_warnings'],
           'sha256_rounded12': 'f23fc7ca6f77cd70fa2bdb25171650b855b9db95c891e8767f34901343839e54'},
 'diagnostics': {'columns': ['feature',
                             'n_scored',
                             'train_sd',
                             'rmse',
                             'nrmse',
                             'nrmse_reason',
                             'variance_ratio',
                             'variance_reason',
                             'posterior_sd_mean',
                             'n_imputed_validation',
                             'outside_train_range',
                             'method',
                             'fold'],
                 'sha256_rounded12': 'f9c380883d55750c909073d10edf13e7891191e0a0607d8c39a680f8b7de18e4'},
 'mask_sha256': '39bbeba4418541dee74a76b336f94ebf4f82db56e14bcb1535e7934d33a6553c',
 'manifest_sha256': '21aee44b65302f951ce980ae59a0d1f40b8069f4164458f09f5bc619e0334b44',
 'sample_sha256': '21aee44b65302f951ce980ae59a0d1f40b8069f4164458f09f5bc619e0334b44',
 'scores': {'mean': 0.9568727606321417,
            'median': 0.9884205209206138,
            'most_frequent': 1.2034719950960997,
            'knn3': 0.9618800891736552,
            'knn5': 0.8971261257273158,
            'knn10': 0.8443110689167674,
            'mice': 0.7183025288611946,
            'posterior_avg': 0.804909660664625}}

# Required at the completed tabular publication stage (not Phase 2 preparation).
PHASE4_SELECTION_RESULTS = ['results/tabular_selection_'+n+'.csv' for n in ('scores','cv','stability','selection')] + ['results/tabular_pca_variance.csv']
REQUIRED_RESULTS += PHASE4_SELECTION_RESULTS

# Presentation only: two fixed Phase 3 result files store a few labels in Vietnamese.
# The stored bytes stay unchanged; notebooks print the English text.
LITTLE_STORED = {'unreliable': 'không tin cậy; không kết luận MCAR',
                 'rejected': 'không phù hợp với MCAR theo Little',
                 'not_rejected': 'chưa đủ bằng chứng bác bỏ MCAR'}
LITTLE_WARNING_MARKER = 'không tin cậy'
EDA_DISPLAY_LABELS = {
    LITTLE_STORED['unreliable']: 'unreliable; no MCAR conclusion',
    LITTLE_STORED['rejected']: "inconsistent with MCAR (Little's test)",
    LITTLE_STORED['not_rejected']: 'insufficient evidence to reject MCAR',
    'inf (đa cộng tuyến hoàn hảo)': 'inf (perfect multicollinearity)',
}


# Phase 4C: Sections 4.8-4.10 (Design V3.6).
PHASE4C_DESIGN = "V3.6"
PHASE4C_UPSTREAM = {'imputer': 'mice', 'outlier': 'Keep', 'scaler': 'Standard',
                    'encoding': 'F1-E1', 'selector': 'rfe-50'}
PHASE4C_FINAL_SPEC = {'feature_set': 'F1', 'imputer': 'mice', 'outlier': 'Keep', 'scaler': 'Standard',
                      'encoder': 'E1', 'selector': 'rfe', 'k': 0.5}
PHASE4C_VARIANTS = ('None', 'class_weight', 'RUS', 'SMOTE', 'ADASYN')  # fixed simplicity order
PHASE4C_TOLERANCE = 0.005
PHASE4C_SAMPLERS = {'RUS': {'sampling_strategy': 'auto', 'replacement': False, 'random_state': 42},
                    'SMOTE': {'sampling_strategy': 'auto', 'k_neighbors': 5, 'random_state': 42},
                    'ADASYN': {'sampling_strategy': 'auto', 'n_neighbors': 5, 'random_state': 42}}
PHASE4C_BOOTSTRAP_B = 2000
PHASE4C_FOREST_TREES = 200
PHASE4C_HOLDOUT_COUNTS = (5065, 1418)
PHASE4C_METRICS = ('p_macro', 'r_macro', 'f1_macro', 'roc_auc', 'p1', 'r1')
# (row, replaced step, baseline label, replacement). A0 is the final pipeline.
PHASE4C_ABLATION = (
    ('A1', 'imputer', 'SimpleImputer(median)', {'imputer': 'median'}),
    ('A2', 'outlier', 'Keep', {'outlier': 'Keep'}),
    ('A3', 'scaler', 'StandardScaler', {'scaler': 'Standard'}),
    ('A4', 'encoder', 'One-Hot', {'encoder': 'E1'}),
    ('A5', 'feature_set', 'F0', {'feature_set': 'F0'}),
    ('A6', 'selector', 'No Selection', {'selector': 'none'}),
    ('A7', 'imbalance', 'None', {'variant': 'None'}),
    ('AB', 'all', 'all baselines', {'imputer': 'median', 'outlier': 'Keep', 'scaler': 'Standard',
                                    'encoder': 'E1', 'feature_set': 'F0', 'selector': 'none', 'variant': 'None'}))
PHASE4C_UPSTREAM_FILES = ('tabular_imputation_summary.csv', 'tabular_imputation_selection.csv',
                          'tabular_outlier_selection.csv', 'tabular_scaling_selection.csv',
                          'tabular_encoding_selection.csv', 'tabular_selection_selection.csv',
                          'tabular_selection_cv.csv', 'tabular_selection_stability.csv')
PHASE4C_SCHEMAS = {
    'tabular_imbalance_cv.csv': ['variant', 'fold', 'p_macro', 'r_macro', 'f1_macro', 'roc_auc', 'p1', 'r1',
                                 'n0_train', 'n1_train', 'n0_after_sampler', 'n1_after_sampler', 'n_synthetic',
                                 'mean_proba_val', 'pi1_train', 'convergence_warnings', 'compute_seconds',
                                 'status', 'reason'],
    'tabular_imbalance_diagnostics.csv': ['variant', 'fold', 'scope', 'attribute', 'encoder', 'n_cols_retained',
                                          'rate_single', 'rate_block', 'rate_any'],
    'tabular_imbalance_selection.csv': ['candidate', 'simplicity_rank', 'mean_f1', 'std_f1', 'accepted',
                                        'selected', 'reason'],
    'tabular_final_config.csv': ['section', 'step', 'option', 'parameters', 'criterion', 'cv_mean', 'cv_std',
                                 'n_candidates', 'tie_rule_applied', 'decision_ids', 'design_version',
                                 'sklearn_version', 'imblearn_version', 'seed'],
    'tabular_final_learned_state.csv': ['step', 'item', 'state', 'value'],
    'tabular_ablation_cv.csv': ['row', 'replaced_step', 'baseline', 'fold', 'f1_macro', 'roc_auc',
                                'delta_f1_vs_a0', 'delta_auc_vs_a0', 'same_as_a0'],
    'tabular_holdout.csv': ['role', 'model', 'p_macro', 'r_macro', 'f1_macro', 'roc_auc', 'p1', 'r1', 'n'],
    'tabular_holdout_bootstrap.csv': ['target', 'metric', 'estimate', 'ci_low', 'ci_high', 'B', 'n_undefined']}
PHASE4C_STAGE_RESULTS = {
    'imbalance': ('tabular_imbalance_cv.csv', 'tabular_imbalance_diagnostics.csv', 'tabular_imbalance_selection.csv'),
    'final': ('tabular_final_config.csv', 'tabular_final_learned_state.csv'),
    'ablation': ('tabular_ablation_cv.csv',),
    'holdout': ('tabular_holdout.csv', 'tabular_holdout_bootstrap.csv')}
PHASE4C_RESULTS = ['results/' + n for n in PHASE4C_SCHEMAS]
REQUIRED_RESULTS += PHASE4C_RESULTS

# Phase 7 publication registry only; accepted Text algorithms and caches are unchanged.
TEXT_RESULTS = [
    "results/text_benchmark.csv",
    "results/text_eda_length.csv",
    "results/text_eda_length_tests.csv",
    "results/text_eda_top50.csv",
    "results/text_eda_ttr.csv",
    "results/text_eda_zipf.csv",
    "results/text_lexical_collision.csv",
    "results/text_lexical_cv.csv",
    "results/text_lexical_groups.csv",
    "results/text_lexical_selection.csv",
    "results/text_norm_diagnostics.csv",
    "results/text_norm_steps.csv",
    "results/text_repr_cosines.csv",
    "results/text_repr_describe.csv",
    "results/text_repr_sample.csv",
    "results/text_repr_tsne.csv",
    "results/text_runtime_estimate.csv",
    "results/text_stopwords_cv.csv",
    "results/text_stopwords_mi.csv",
    "results/text_stopwords_mi_words.csv",
    "results/text_stopwords_selection.csv",
    "results/text_stopwords_vocab.csv",
    "results/text_st_cluster.csv",
    "results/text_st_contingency.csv",
    "results/text_st_cv.csv",
    "results/text_st_encoding.csv",
    "results/text_st_examples.csv",
    "results/text_tokenization.csv",
    "results/text_w2v_neighbours.csv",
    "results/text_w2v_training.csv",
]
REQUIRED_RESULTS += TEXT_RESULTS


def required_results_for_phase(phase):
    later = [] if phase >= 4 else PHASE4_SELECTION_RESULTS + PHASE4C_RESULTS
    return [p for p in REQUIRED_RESULTS if p not in later]
