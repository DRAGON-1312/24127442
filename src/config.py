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
