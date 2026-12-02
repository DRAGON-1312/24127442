"""Data acquisition, raw audits and approved Phase 2B preparation, Design V3.2.

Raw audits remain distinct from approved cleaning/splitting. No Phase 3 EDA,
imputation, scaling, model selection or automatic feature removal is performed.
"""

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import pandas as pd

from src import config


def sha256_file(path: Path) -> str:
    """Hash file bytes without interpreting or modifying the data."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configure_cache() -> None:
    """Keep all acquisition caches inside the authorized repository."""
    cache = config.RAW_DIR / ".cache"
    locations = {
        "KAGGLEHUB_CACHE": cache / "kagglehub",
        "KAGGLE_CONFIG_DIR": cache / "kaggle-config",
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HF_DATASETS_CACHE": cache / "huggingface" / "datasets",
        "XDG_CACHE_HOME": cache / "xdg",
    }
    for name, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)


def acquire_credit_risk(*, redownload: bool = False) -> tuple[pd.DataFrame, Path]:
    """Get version 1 via kagglehub; reject any checksum change, including cache.

    Existing raw bytes are never overwritten, even when redownload is requested.
    """
    _configure_cache()
    target = config.RAW_DIR / "credit_risk" / "v1" / config.CREDIT_FILENAME
    if target.exists():
        assert sha256_file(target) == config.CREDIT_SHA256, "Credit raw checksum mismatch; stop"
    if not target.exists() or redownload:
        import kagglehub

        source = Path(kagglehub.dataset_download(
            config.CREDIT_HANDLE, path=config.CREDIT_FILENAME,
            force_download=redownload,
        ))
        assert source.resolve().is_relative_to(config.RAW_DIR.resolve()), "Kaggle cache outside repo"
        # The Kaggle API can return a ZIP payload under a .csv filename.
        # Decode only the exact member; preserve the source bytes in its cache.
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as archive:
                assert archive.namelist() == [config.CREDIT_FILENAME], "Unexpected archive contents; stop"
                csv_bytes = archive.read(config.CREDIT_FILENAME)
        else:
            csv_bytes = source.read_bytes()
        assert hashlib.sha256(csv_bytes).hexdigest() == config.CREDIT_SHA256, "Downloaded Credit CSV checksum mismatch; stop"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(csv_bytes)
    assert sha256_file(target) == config.CREDIT_SHA256
    return pd.read_csv(target), target


def acquire_imdb() -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Load only upstream train/test at the pinned revision and verify raw CSVs.

    User-approved streaming avoids metadata requiring the unused unsupervised
    split. Both iterators are exhausted and all rows are explicitly verified.
    Upstream Parquet is read internally by datasets, never imported
    directly or used as this project's output/cache format. No new split is made.
    """
    _configure_cache()
    directory = config.RAW_DIR / "imdb" / config.IMDB_REVISION
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["dataset"] == config.IMDB_DATASET
        assert manifest["revision"] == config.IMDB_REVISION
        assert manifest["loading_mode"] == config.IMDB_LOADING_MODE
        assert set(manifest["files"]) == {"train", "test"}
        frames = {}
        for split, entry in manifest["files"].items():
            path = directory / f"{split}.csv"
            assert sha256_file(path) == entry["sha256"], f"IMDb {split} checksum mismatch; stop"
            frames[split] = pd.read_csv(path, keep_default_na=False, dtype={"text": str, "label": "int64"})
            assert len(frames[split]) == entry["rows"]
    else:
        from datasets import load_dataset

        dataset = load_dataset(
            config.IMDB_DATASET, revision=config.IMDB_REVISION,
            data_files=config.IMDB_DATA_FILES,
            cache_dir=str(config.RAW_DIR / ".cache" / "huggingface" / "datasets"),
            token=False, streaming=True,
        )
        assert set(dataset) == {"train", "test"}, "Unexpected IMDb split"
        frames = {
            split: pd.DataFrame.from_records(iter(dataset[split]))
            for split in ("train", "test")
        }
        for split, frame in frames.items():
            assert list(frame.columns) == ["text", "label"], f"IMDb {split} schema mismatch"
            assert not frame.isna().any().any(), f"IMDb {split} missing data; stop"
            assert len(frame) == 25000, f"IMDb {split}: incomplete source scan; stop"
            assert set(frame["label"].unique()) == {0, 1}, f"IMDb {split}: unexpected labels"
            assert not frame["text"].str.strip().eq("").any(), f"IMDb {split}: empty text; stop"
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dataset": config.IMDB_DATASET, "revision": config.IMDB_REVISION,
            "loading_mode": config.IMDB_LOADING_MODE, "files": {},
        }
        for split, frame in frames.items():
            path = directory / f"{split}.csv"
            assert not path.exists(), f"Unverified partial raw export exists: {path}; stop"
            frame.to_csv(path, index=False)
            manifest["files"][split] = {
                "sha256": sha256_file(path), "rows": len(frame),
                "source_file": config.IMDB_DATA_FILES[split],
            }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    provenance = [{
        "dataset": "imdb", "source": config.IMDB_DATASET,
        "version_or_revision": config.IMDB_REVISION, "source_split": split,
        "raw_path": (directory / f"{split}.csv").relative_to(config.ROOT).as_posix(),
        "sha256": entry["sha256"], "rows": entry["rows"],
    } for split, entry in manifest["files"].items()]
    return frames, provenance


def _schema(frame: pd.DataFrame, categorical: tuple[str, ...] = (), target: str = config.CREDIT_TARGET) -> pd.DataFrame:
    return pd.DataFrame([{
        "column": column, "dtype": str(frame[column].dtype),
        "role": "target" if column == target else (
            "categorical" if column in categorical else "numeric" if pd.api.types.is_numeric_dtype(frame[column]) else "text"
        ),
        "missing_count": int(frame[column].isna().sum()),
        "missing_percent": 100 * frame[column].isna().mean(),
        "unique_nonmissing": int(frame[column].nunique(dropna=True)),
    } for column in frame])


def _class_distribution(labels: pd.Series, dataset: str, stage: str) -> list[dict]:
    return [{"dataset": dataset, "stage": stage, "label": label,
             "count": int(count), "percent": 100 * count / len(labels)}
            for label, count in labels.value_counts(dropna=False).sort_index().items()]


def audit_credit_risk(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Measure G2 on original rows. Hypothetical dedupe is statistics only."""
    expected = set(config.CREDIT_NUMERIC + config.CREDIT_CATEGORICAL + (config.CREDIT_TARGET,))
    schema_matches = set(frame.columns) == expected and len(frame.columns) == len(expected)
    schema = _schema(frame, config.CREDIT_CATEGORICAL)
    feature_columns = [column for column in frame if column != config.CREDIT_TARGET]
    labels = frame[config.CREDIT_TARGET] if config.CREDIT_TARGET in frame else pd.Series(dtype="float64")
    checks = [
        ("rows_at_least_10000", len(frame), len(frame) >= 10000),
        ("features_at_least_10", len(feature_columns), len(feature_columns) >= 10),
        ("numeric_and_categorical", ",".join(sorted(set(schema["dtype"]))),
         any(pd.api.types.is_numeric_dtype(frame[c]) for c in feature_columns)
         and any(not pd.api.types.is_numeric_dtype(frame[c]) for c in feature_columns)),
        ("feature_missing_at_least_5_percent", 100 * frame[feature_columns].isna().mean().max(),
         frame[feature_columns].isna().mean().max() >= 0.05),
        ("exact_V3_2_schema", ",".join(frame.columns), schema_matches),
        ("numeric_types_match", ",".join(config.CREDIT_NUMERIC),
         schema_matches and all(pd.api.types.is_numeric_dtype(frame[c]) for c in config.CREDIT_NUMERIC)),
        ("categorical_types_match", ",".join(config.CREDIT_CATEGORICAL),
         schema_matches and all(not pd.api.types.is_numeric_dtype(frame[c]) for c in config.CREDIT_CATEGORICAL)),
        ("target_binary_without_missing", ",".join(map(str, sorted(labels.dropna().unique()))),
         set(labels.unique()) == {0, 1}),
    ]
    tables = {
        "credit_schema": schema,
        "credit_eligibility": pd.DataFrame(checks, columns=["check", "measured", "passed"]),
    }
    if not all(bool(passed) for _, _, passed in checks):
        return tables  # Save evidence first; caller then stops on failed eligibility.

    target = config.CREDIT_TARGET
    hypothetical = frame.drop_duplicates(keep="first")
    group_summary = frame.groupby(feature_columns, dropna=False, observed=True)[target].agg(
        rows="size", distinct_labels="nunique", defaults="sum",
    ).reset_index()
    conflicts = group_summary.loc[group_summary["distinct_labels"] > 1].copy()
    duplicates = {
        "raw_rows": len(frame),
        "duplicate_rows_excluding_first": int(frame.duplicated().sum()),
        "rows_in_exact_duplicate_groups": int(frame.duplicated(keep=False).sum()),
        "hypothetical_rows_after_exact_dedup": len(hypothetical),
        "conflicting_feature_groups": len(conflicts),
        "rows_in_conflicting_feature_groups": int(conflicts["rows"].sum()),
        "default_percent_raw": 100 * frame[target].mean(),
        "default_percent_hypothetical_exact_dedup": 100 * hypothetical[target].mean(),
    }
    tables["credit_duplicates"] = pd.DataFrame(duplicates.items(), columns=["metric", "value"])
    tables["credit_conflicting_groups"] = conflicts
    tables["credit_class_distribution"] = pd.DataFrame(
        _class_distribution(frame[target], "credit", "raw")
        + _class_distribution(hypothetical[target], "credit", "hypothetical_exact_dedup_only")
    )
    numeric, top_values = [], []
    for column in config.CREDIT_NUMERIC:
        values = frame[column]
        quantiles = values.quantile([0.001, 0.01, 0.99, 0.999])
        numeric.append({
            "column": column, "nonmissing": int(values.notna().sum()),
            "missing": int(values.isna().sum()), "min": values.min(), "max": values.max(),
            **{f"q_{q * 100:g}_percent": quantiles[q] for q in quantiles.index},
        })
        for rank, (value, count) in enumerate(values.value_counts().sort_index(ascending=False).head(10).items(), 1):
            top_values.append({"column": column, "rank_desc": rank, "value": value, "count": int(count)})
    tables["credit_numeric"] = pd.DataFrame(numeric)
    tables["credit_top_values"] = pd.DataFrame(top_values)
    calculated_ratio = frame["loan_amnt"] / frame["person_income"].where(frame["person_income"] != 0)
    rules = {
        "person_emp_length > person_age": (
            frame["person_emp_length"] > frame["person_age"],
            frame[["person_emp_length", "person_age"]].notna().all(axis=1)),
        "person_income <= 0": (frame["person_income"] <= 0, frame["person_income"].notna()),
        "abs(loan_percent_income - loan_amnt/person_income) > 0.01": (
            (frame["loan_percent_income"] - calculated_ratio).abs() > 0.01,
            calculated_ratio.notna() & frame["loan_percent_income"].notna()),
    }
    logic_checks, logic_rows = [], []
    for rule, (mask, evaluable) in rules.items():
        logic_checks.append({
            "rule": rule, "violating_rows": int(mask.sum()), "percent_all_rows": 100 * mask.mean(),
            "evaluable_rows": int(evaluable.sum()), "not_evaluable_rows": int((~evaluable).sum()),
        })
        for row_id in frame.index[mask]:
            logic_rows.append({"rule": rule, "row_id": int(row_id), **frame.loc[row_id, list(config.CREDIT_NUMERIC)].to_dict()})
    tables["credit_logic_checks"] = pd.DataFrame(logic_checks)
    tables["credit_logic_rows"] = pd.DataFrame(logic_rows, columns=["rule", "row_id", *config.CREDIT_NUMERIC])
    # Diagnostic series only: never insert intent_grade into the raw frame.
    combinations = frame.groupby(["loan_intent", "loan_grade"], dropna=False, observed=True).size().reset_index(name="rows")
    combinations["intent_grade"] = combinations["loan_intent"] + "_" + combinations["loan_grade"]
    tables["credit_intent_grade"] = combinations
    tables["credit_gates"] = pd.DataFrame([
        {"gate": "G2-1", "status": "passed", "evidence": "See eligibility and schema CSVs"},
        {"gate": "G2-2", "status": "approved", "evidence": config.G2_DECISIONS["G2-2"]},
        {"gate": "G2-3", "status": "approved", "evidence": config.G2_DECISIONS["G2-3"]},
        {"gate": "G2-4", "status": "approved_experiment_only", "evidence": f"Observed combinations={len(combinations)}; greater_than_20={len(combinations) > 20}; not added to base data"},
        {"gate": "G2-5", "status": config.G2_5_STATUS, "evidence": "Computed separately on prepared development only in Phase 2B"},
        {"gate": "G2-6", "status": "measured", "evidence": "See raw class distribution; no resampling"},
    ])
    return tables


def audit_imdb(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Audit official train/test and deduplicate only as prescribed in section 3.2.

    Return the deduplicated views in memory; do not save processed/final splits.
    Test-internal repeats are reported and retained (section 3.2 does not remove them).
    """
    assert set(frames) == {"train", "test"}
    summaries, schemas, distribution = [], [], []
    for split, frame in frames.items():
        blank = frame["text"].isna() | frame["text"].fillna("").str.strip().eq("")
        summaries.append({
            "source_split": split, "rows": len(frame), "labels": frame["label"].nunique(),
            "empty_or_null_texts": int(blank.sum()), "missing_labels": int(frame["label"].isna().sum()),
            "eligible": len(frame) >= 10000 and frame["label"].nunique() >= 2 and not blank.any() and not frame["label"].isna().any(),
        })
        schema = _schema(frame, target="label")
        schema["source_split"] = split
        schemas.append(schema)
        distribution.extend(_class_distribution(frame["label"], "imdb", f"raw_{split}"))
    train, test = frames["train"], frames["test"]
    dedup_train = train.drop_duplicates(subset="text", keep="first").copy()
    overlap = test["text"].isin(dedup_train["text"])
    dedup_test = test.loc[~overlap].copy()
    duplicates = {
        "train_exact_text_duplicates_excluding_first": int(train["text"].duplicated().sum()),
        "test_exact_text_duplicates_excluding_first_report_only": int(test["text"].duplicated().sum()),
        "test_rows_also_in_train": int(overlap.sum()),
        "distinct_shared_texts": int(test.loc[overlap, "text"].nunique()),
        "train_text_groups_with_conflicting_labels": int((train.groupby("text")["label"].nunique() > 1).sum()),
        "test_text_groups_with_conflicting_labels": int((test.groupby("text")["label"].nunique() > 1).sum()),
        "train_rows_after_prescribed_dedup_in_memory": len(dedup_train),
        "test_rows_after_prescribed_overlap_removal_in_memory": len(dedup_test),
    }
    for split, frame in {"train": dedup_train, "test": dedup_test}.items():
        distribution.extend(_class_distribution(frame["label"], "imdb", f"prescribed_dedup_{split}_in_memory"))
    return {
        "imdb_summary": pd.DataFrame(summaries),
        "imdb_schema": pd.concat(schemas, ignore_index=True),
        "imdb_duplicates": pd.DataFrame(duplicates.items(), columns=["metric", "value"]),
        "imdb_class_distribution": pd.DataFrame(distribution),
    }, {"train": dedup_train, "test": dedup_test}


def run_acquisition_and_audit() -> dict[str, pd.DataFrame]:
    """Reproduce raw audits; approved cleaning is a separate Phase 2B entry point."""
    started = time.perf_counter()
    assert config.FAST is False, "G2 requires full original data"
    credit, path = acquire_credit_risk()
    original_hash = sha256_file(path)
    credit_tables = audit_credit_risk(credit)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in credit_tables.items():
        table.to_csv(config.RESULTS_DIR / f"data_audit_{name}.csv", index=False)
    assert credit_tables["credit_eligibility"]["passed"].all(), "G2-1 failed; see saved evidence; stop tabular project"
    imdb, provenance = acquire_imdb()
    imdb_tables, _ = audit_imdb(imdb)
    tables = {**credit_tables, **imdb_tables}
    tables["imdb_status"] = pd.DataFrame([{
        "dataset": config.IMDB_DATASET, "revision": config.IMDB_REVISION,
        "status": "completed", "loading_mode": config.IMDB_LOADING_MODE,
        "qualification_measured": True,
        "approval": "User approved full streaming scan of train/test only on 2026-12-02",
        "resolved_error": "ExpectedMoreSplitsError: unsupervised (non-streaming metadata)",
    }])
    tables["provenance"] = pd.DataFrame([{
        "dataset": "credit", "source": config.CREDIT_HANDLE,
        "version_or_revision": "1", "source_split": "original_unsplit",
        "raw_path": path.relative_to(config.ROOT).as_posix(),
        "sha256": original_hash, "rows": len(credit),
    }, *provenance])
    for name, table in tables.items():
        table.to_csv(config.RESULTS_DIR / f"data_audit_{name}.csv", index=False)
    assert tables["imdb_summary"]["eligible"].all(), "IMDb eligibility failed; see audit CSVs"
    assert all(len(imdb[split]) == 25000 for split in ("train", "test")), "IMDb source split size differs from design"
    assert all(set(frame["label"].unique()) == {0, 1} for frame in imdb.values()), "Unexpected IMDb labels"
    assert sha256_file(path) == original_hash == config.CREDIT_SHA256, "Credit raw bytes changed"
    assert set(f"results/data_audit_{name}.csv" for name in tables) == set(config.DATA_AUDIT_RESULTS)
    print(f"Phase 2A acquisition/audit seconds: {time.perf_counter() - started:.3f}")
    print("Raw audit complete. Approved cleaning, splits and G2-5 are recorded separately by run_phase2b().")
    return tables


def clean_credit_risk(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply only approved G2-2/G2-3, preserving original positional row IDs."""
    assert config.G2_DECISIONS["G2-2"] == "a_remove_exact_duplicates_keep_first_then_stratified_split"
    assert config.CREDIT_CLEANING_RULE == "person_emp_length > person_age"
    assert config.G2_DECISIONS["G2-3"] == "remove_person_emp_length_gt_person_age_only_preserve_other_values"
    assert frame.index.is_unique
    duplicate_mask = frame.duplicated(keep="first")
    dedup = frame.loc[~duplicate_mask].copy()
    invalid = dedup["person_emp_length"] > dedup["person_age"]
    cleaned = dedup.loc[~invalid].copy()
    # This verifies all retained cells, including NaN and outliers, are untouched.
    pd.testing.assert_frame_equal(cleaned, frame.loc[cleaned.index], check_exact=True)
    log = pd.DataFrame([
        {"step": "raw", "rows_before": len(frame), "rows_removed": 0, "rows_after": len(frame), "cells_changed": 0},
        {"step": "exact_duplicates_keep_first", "rows_before": len(frame), "rows_removed": int(duplicate_mask.sum()), "rows_after": len(dedup), "cells_changed": 0},
        {"step": config.CREDIT_CLEANING_RULE, "rows_before": len(dedup), "rows_removed": int(invalid.sum()), "rows_after": len(cleaned), "cells_changed": 0},
    ])
    for entry in log.to_dict("records"):
        print(f"Credit {entry['step']}: removed={entry['rows_removed']}, remaining={entry['rows_after']}, cells_changed=0")
    return cleaned, log


def _cv_assignments(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, list]:
    """Each development row is validation exactly once; no holdout argument."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    cv = StratifiedKFold(n_splits=config.CV_N_SPLITS, shuffle=config.CV_SHUFFLE, random_state=config.SEED)
    folds = list(cv.split(frame, frame[target]))
    assignment = np.zeros(len(frame), dtype=int)
    for number, (train, validation) in enumerate(folds, 1):
        assert not np.intersect1d(train, validation).size
        assert (assignment[validation] == 0).all()
        assignment[validation] = number
    assert (assignment > 0).all()
    return pd.DataFrame({"row_id": frame.index, "validation_fold": assignment}), folds


def leakage_diagnostics(development: pd.DataFrame) -> pd.DataFrame:
    """G2-5 on original development features only; never receives holdout.

    Store raw numeric AUC on nonmissing rows and use max(AUC, 1-AUC) for warnings
    in either direction (review fix R2). Categorical rates are fit inside each train
    fold. Unknown categories use that train fold's mean, never validation labels.
    intent_grade is reserved for 4.6 and is deliberately excluded here.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    target = config.CREDIT_TARGET
    _, folds = _cv_assignments(development, target)
    labels = development[target]
    rows = []
    for column in config.CREDIT_NUMERIC:
        present = development[column].notna()
        values = development.loc[present, column]
        y = labels.loc[present]
        assert set(y.unique()) == {0, 1}
        auc = float(roc_auc_score(y, values))
        warning_auc = max(auc, 1.0 - auc)
        rows.append({"feature": column, "kind": "numeric", "method": "raw_increasing_nonmissing",
                     "rows_used": int(present.sum()), "missing_excluded": int((~present).sum()),
                     "unseen_category_rows": 0, "roc_auc": auc, "warning_auc": warning_auc,
                     "warning_auc_gt_0_95": warning_auc > config.LEAKAGE_AUC_WARNING_THRESHOLD})
    for column in config.CREDIT_CATEGORICAL:
        scores = np.full(len(development), np.nan)
        covered = np.zeros(len(development), dtype=int)
        unseen = 0
        for train, validation in folds:
            train_frame = development.iloc[train]
            rates = train_frame.groupby(column, dropna=False, observed=True)[target].mean()
            prediction = development.iloc[validation][column].map(rates)
            unseen += int(prediction.isna().sum())
            scores[validation] = prediction.fillna(train_frame[target].mean()).to_numpy()
            covered[validation] += 1
        assert (covered == 1).all() and np.isfinite(scores).all()
        auc = float(roc_auc_score(labels, scores))
        warning_auc = max(auc, 1.0 - auc)
        rows.append({"feature": column, "kind": "categorical", "method": "out_of_fold_5fold_unsmoothed_category_rate",
                     "rows_used": len(development), "missing_excluded": 0,
                     "unseen_category_rows": unseen, "roc_auc": auc, "warning_auc": warning_auc,
                     "warning_auc_gt_0_95": warning_auc > config.LEAKAGE_AUC_WARNING_THRESHOLD})
    result = pd.DataFrame(rows)
    result.insert(0, "scope", "development_only")
    return result


def _raw_snapshot() -> dict[str, str]:
    return {path.relative_to(config.ROOT).as_posix(): sha256_file(path)
            for path in sorted(config.RAW_DIR.rglob("*")) if path.is_file()}


def _save_prepared(path: Path, frame: pd.DataFrame, *, index_label: str | None, metadata: dict) -> None:
    """Deterministically regenerate derived data; never reuse unchecked caches."""
    assert path.resolve().is_relative_to(config.ROOT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index_label is not None, index_label=index_label, lineterminator="\n")
    sidecar = {**metadata, "data_sha256": sha256_file(path)}
    path.with_name(path.name + ".meta.json").write_text(
        json.dumps(sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8",
    )


def run_phase2b() -> dict:
    """Rebuild approved clean data, manifests, CV and diagnostics from raw files.

    No fitted EDA/preprocessing, model selection or holdout scoring is performed.
    All artifacts are regenerated from raw inputs and deterministic decisions.
    """
    import numpy as np
    from sklearn.model_selection import train_test_split

    started = time.perf_counter()
    assert config.FAST is False, "Phase 2B requires full data"
    assert config.G2_DECISIONS["G2-4"] == "approve_intent_grade_experiment_4_6_only"
    assert config.G2_DECISIONS["G2-5"] == "diagnose_on_development_only_no_automatic_feature_removal"
    raw_before = _raw_snapshot()
    credit_raw, _ = acquire_credit_risk()
    imdb_raw, _ = acquire_imdb()
    cleaned, cleaning_log = clean_credit_risk(credit_raw)
    dev_ids, holdout_ids = train_test_split(
        cleaned.index.to_numpy(), test_size=config.HOLDOUT_SIZE,
        stratify=cleaned[config.CREDIT_TARGET], random_state=config.SEED,
    )
    development = cleaned.loc[dev_ids].copy()
    holdout = cleaned.loc[holdout_ids].copy()
    credit_cv, credit_folds = _cv_assignments(development, config.CREDIT_TARGET)
    _, imdb = audit_imdb(imdb_raw)
    imdb_development, imdb_holdout = imdb["train"], imdb["test"]
    imdb_cv, imdb_folds = _cv_assignments(imdb_development, "label")

    schemas, eligibility, distribution, isolation = [], [], [], []
    for dataset, stage, frame, target in [
        ("credit", "cleaned_full", cleaned, config.CREDIT_TARGET),
        ("imdb", "development", imdb_development, "label"),
        ("imdb", "holdout", imdb_holdout, "label"),
    ]:
        schema = _schema(frame, config.CREDIT_CATEGORICAL if dataset == "credit" else (), target)
        schema.insert(0, "dataset", dataset)
        schema.insert(1, "stage", stage)
        schemas.append(schema)
        if dataset == "credit":
            features = frame.drop(columns=target)
            passed = (len(frame) >= 10000 and len(features.columns) >= 10
                      and all(pd.api.types.is_numeric_dtype(frame[c]) for c in config.CREDIT_NUMERIC)
                      and all(not pd.api.types.is_numeric_dtype(frame[c]) for c in config.CREDIT_CATEGORICAL)
                      and features.isna().mean().max() >= 0.05
                      and set(frame[target].unique()) == {0, 1})
        else:
            passed = (len(frame) >= 10000 and set(frame[target].unique()) == {0, 1}
                      and not frame["text"].isna().any() and not frame["text"].str.strip().eq("").any())
        eligibility.append({"dataset": dataset, "stage": stage, "rows": len(frame),
                            "features": len(frame.columns) - 1, "labels": frame[target].nunique(),
                            "max_feature_missing_percent": 100 * frame.drop(columns=target).isna().mean().max(),
                            "passed": bool(passed)})
        assert passed, f"Prepared {dataset}/{stage} no longer meets assignment requirements"

    def check(dataset, name, observed, expected=0):
        passed = bool(observed == expected)
        isolation.append({"dataset": dataset, "check": name, "observed": observed, "expected": expected, "passed": passed})
        assert passed, f"Isolation failed: {dataset}/{name}: {observed}"

    features = list(config.CREDIT_NUMERIC + config.CREDIT_CATEGORICAL)
    check("credit", "overlapping_row_ids", len(set(development.index) & set(holdout.index)))
    check("credit", "split_coverage_matches_cleaned", set(development.index) | set(holdout.index) == set(cleaned.index), True)
    dev_hash = pd.util.hash_pandas_object(development[features], index=False)
    holdout_hash = pd.util.hash_pandas_object(holdout[features], index=False)
    check("credit", "shared_original_feature_vectors", int(dev_hash.isin(holdout_hash).sum()))
    check("credit", "remaining_exact_duplicates", int(cleaned.duplicated().sum()))
    check("credit", "remaining_employment_gt_age", int((cleaned["person_emp_length"] > cleaned["person_age"]).sum()))
    check("credit", "intent_grade_absent_from_base", "intent_grade" not in cleaned, True)
    check("credit", "all_retained_cells_unchanged", cleaned.equals(credit_raw.loc[cleaned.index]), True)
    for label in (0, 1):
        error = abs(holdout[config.CREDIT_TARGET].eq(label).mean() - cleaned[config.CREDIT_TARGET].eq(label).mean())
        check("credit", f"stratification_rounding_bound_label_{label}", error <= 1 / len(holdout), True)
    check("imdb", "shared_exact_texts_between_development_holdout", int(imdb_holdout["text"].isin(imdb_development["text"]).sum()))
    check("imdb", "duplicate_development_texts", int(imdb_development["text"].duplicated().sum()))
    pd.testing.assert_frame_equal(imdb_development, imdb_raw["train"].loc[imdb_development.index], check_exact=True)
    pd.testing.assert_frame_equal(imdb_holdout, imdb_raw["test"].loc[imdb_holdout.index], check_exact=True)
    check("imdb", "retained_source_cells_unchanged", True, True)

    for dataset, stages, target, cv_map, folds in [
        ("credit", {"cleaned_full": cleaned, "development": development, "holdout": holdout}, config.CREDIT_TARGET, credit_cv, credit_folds),
        ("imdb", {"development": imdb_development, "holdout": imdb_holdout}, "label", imdb_cv, imdb_folds),
    ]:
        for stage, frame in stages.items():
            distribution.extend(_class_distribution(frame[target], dataset, stage))
        dev_frame = stages["development"]
        check(dataset, "cv_validation_ids_cover_development_once", cv_map["row_id"].is_unique and set(cv_map["row_id"]) == set(dev_frame.index), True)
        for number, (train, validation) in enumerate(folds, 1):
            check(dataset, f"cv_fold_{number}_train_validation_overlap", len(np.intersect1d(train, validation)))
            distribution.extend(_class_distribution(dev_frame.iloc[validation][target], dataset, f"cv_validation_{number}"))
        for label in (0, 1):
            counts = [int(dev_frame.iloc[validation][target].eq(label).sum()) for _, validation in folds]
            check(dataset, f"cv_stratification_rounding_bound_label_{label}", max(counts) - min(counts) <= 1, True)

    leakage = leakage_diagnostics(development)
    check("credit", "leakage_diagnostics_original_features_only", set(leakage["feature"]) == set(features), True)
    check("credit", "leakage_diagnostics_use_only_development_rows", bool(leakage["rows_used"].le(len(development)).all()), True)
    ratio_mismatch = (cleaned["loan_percent_income"] - cleaned["loan_amnt"] / cleaned["person_income"]).abs() > 0.01
    retained = pd.DataFrame([
        {"metric": "maximum_person_age", "value": cleaned["person_age"].max()},
        {"metric": "maximum_person_emp_length", "value": cleaned["person_emp_length"].max()},
        {"metric": "ratio_inconsistency_rows_preserved", "value": int(ratio_mismatch.sum())},
        {"metric": "intent_grade_cardinality_cleaned", "value": cleaned.groupby(["loan_intent", "loan_grade"]).ngroups},
        {"metric": "imdb_test_internal_duplicate_texts_retained", "value": int(imdb_holdout["text"].duplicated().sum())},
    ])
    assert int(retained.loc[retained["metric"].eq("intent_grade_cardinality_cleaned"), "value"].iloc[0]) > 20
    raw_after = _raw_snapshot()
    assert raw_before == raw_after, "Raw files changed during preparation; stop"
    integrity = pd.DataFrame([{"raw_path": name, "sha256_before": digest, "sha256_after": raw_after[name], "unchanged": True}
                              for name, digest in raw_before.items()])
    decisions = pd.DataFrame([{"gate": gate, "decision": value, "design": config.DESIGN_VERSION, "approval": "explicit_user_request"}
                              for gate, value in config.G2_DECISIONS.items()])
    reports = {
        "cleaning": cleaning_log, "eligibility": pd.DataFrame(eligibility),
        "schema": pd.concat(schemas, ignore_index=True), "class_distribution": pd.DataFrame(distribution),
        "isolation": pd.DataFrame(isolation), "leakage": leakage,
        "retained_values": retained, "raw_integrity": integrity, "decisions": decisions,
    }
    mode = "fast" if config.FAST else "full"
    split_map = pd.DataFrame({"row_id": cleaned.index, "split": np.where(cleaned.index.isin(dev_ids), "development", "holdout")})
    imdb_split = pd.concat([
        pd.DataFrame({"source_split": source, "source_row_id": frame.index, "split": stage})
        for source, frame, stage in [("train", imdb_development, "development"), ("test", imdb_holdout, "holdout")]
    ], ignore_index=True)
    artifacts = {
        f"{mode}/credit_clean.csv": (cleaned, "row_id", "credit", "approved_cleaning"),
        f"{mode}/credit_development.csv": (development, "row_id", "credit", "development_split"),
        f"{mode}/credit_holdout.csv": (holdout, "row_id", "credit", "holdout_split"),
        "credit_split.csv": (split_map, None, "credit", "split_manifest"),
        "credit_cv_folds.csv": (credit_cv, None, "credit", "development_cv"),
        f"{mode}/imdb_development.csv": (imdb_development, "source_row_id", "imdb", "prescribed_train_dedup"),
        f"{mode}/imdb_holdout.csv": (imdb_holdout, "source_row_id", "imdb", "prescribed_test_overlap_removal"),
        "imdb_split.csv": (imdb_split, None, "imdb", "source_split_manifest"),
        "imdb_cv_folds.csv": (imdb_cv.rename(columns={"row_id": "source_row_id"}), None, "imdb", "development_cv"),
    }
    source = {"credit_sha256": config.CREDIT_SHA256, "credit_handle": config.CREDIT_HANDLE,
              "imdb_revision": config.IMDB_REVISION,
              "imdb_csv_sha256": {entry["raw_path"]: entry["sha256"] for entry in acquire_imdb()[1]}}
    parameters = {"G2": config.G2_DECISIONS, "holdout_size": config.HOLDOUT_SIZE,
                  "cv_n_splits": config.CV_N_SPLITS, "cv_shuffle": config.CV_SHUFFLE,
                  "intent_grade_scope": config.INTENT_GRADE_SCOPE}
    for name, (frame, index_label, dataset, step) in artifacts.items():
        _save_prepared(config.PROCESSED_DIR / name, frame, index_label=index_label, metadata={
            "FAST": config.FAST, "SEED": config.SEED, "design": config.DESIGN_VERSION,
            "dataset": dataset, "source": source, "step": step, "parameters": parameters,
        })
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in reports.items():
        table.to_csv(config.RESULTS_DIR / f"data_audit_phase2b_{name}.csv", index=False, lineterminator="\n")
    assert set(f"results/data_audit_phase2b_{name}.csv" for name in reports) == set(config.PHASE2B_RESULTS)
    assert _raw_snapshot() == raw_before, "Raw files changed while saving artifacts"
    print(f"Phase 2B preparation seconds: {time.perf_counter() - started:.3f}")
    return {"credit_clean": cleaned, "credit_development": development, "credit_holdout": holdout,
            "imdb_development": imdb_development, "imdb_holdout": imdb_holdout,
            "reports": reports, "artifact_names": list(artifacts)}
