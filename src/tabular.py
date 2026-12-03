"""Checkpoint 4A.1: independent preparation validation and paired imputation.

Only approved analysis libraries and Python's standard library are imported.
No outlier/scaling experiment or classifier selection is implemented here.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import warnings

# Force the reference thread configuration before importing numerical libraries.
# Notebook 02 does the same before any NumPy import; child processes inherit it.
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for _thread_variable in THREAD_ENV:
    os.environ[_thread_variable] = "1"

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from src import config
from src.data import sha256_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def parameter_metadata(value):
    """JSON-safe explicit estimator defaults, including NaN and infinite bounds."""
    if isinstance(value, dict):
        return {key: parameter_metadata(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [parameter_metadata(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, frame):
    atomic_bytes(path, frame.to_csv(index=False, lineterminator="\n").encode())


def canonical_text_sha256(path):
    """Normalize only CRLF to LF. Never use this for the downloaded Credit CSV."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _hash_alias(digest):
    for hashes in config.PHASE4_IMDB_EXPORT_HASHES.values():
        if digest in hashes.values():
            return hashes["crlf"]
    return digest


def _canonical_source(source):
    result = json.loads(json.dumps(source))
    result["imdb_csv_sha256"] = {key: _hash_alias(value)
                                  for key, value in result["imdb_csv_sha256"].items()}
    return result


def _phase2_subprocess(root, stage, mode):
    """Call approved functions unchanged; all cache/destination overrides are child-local."""
    script = (
        "import sys; from pathlib import Path; from src import config,data; "
        "root=Path(sys.argv[1]); stage=Path(sys.argv[2]); "
        "config.ROOT=Path('.') if sys.argv[3]=='acquire' else root; "
        "config.RAW_DIR=config.ROOT/'data/raw'; "
        "config.PROCESSED_DIR=stage/'processed'; config.RESULTS_DIR=stage/'results'; "
        "config.FAST=False; "
        "data.acquire_credit_risk() if sys.argv[3]=='acquire' else None; "
        "data.acquire_imdb() if sys.argv[3]=='acquire' else None; "
        "data.run_acquisition_and_audit() if sys.argv[3]=='audits' else None; "
        "data.run_phase2b() if sys.argv[3]!='acquire' else None")
    env = dict(os.environ, **{name: "1" for name in THREAD_ENV}, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(config.ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # Relative cache paths in the acquisition child's isolated cwd avoid datasets'
    # long absolute-path-derived lock names on Windows. Source parameters are unchanged.
    run = subprocess.run([sys.executable, "-B", "-c", script, str(root), str(stage), mode],
                         cwd=root if mode == "acquire" else config.ROOT,
                         env=env, capture_output=True, text=True)
    write_json(stage / "process.json", {"returncode": run.returncode, "mode": mode,
               "stdout": run.stdout, "stderr": run.stderr})
    require(run.returncode == 0, "Approved Phase 2 subprocess failed:\n" + run.stdout + run.stderr)


def ensure_raw_sources(root):
    """Acquire missing sources in isolation; reject corruption, preserve existing files."""
    import shutil
    root = Path(root)
    raw = root / "data/raw"
    credit = raw / "credit_risk/v1" / config.CREDIT_FILENAME
    if credit.exists():
        require(sha256_file(credit) == config.CREDIT_SHA256, "Credit raw checksum mismatch")
    directory = raw / "imdb" / config.IMDB_REVISION
    manifest_path = directory / "manifest.json"
    for split, hashes in config.PHASE4_IMDB_EXPORT_HASHES.items():
        path = directory / f"{split}.csv"
        if path.exists():
            require(sha256_file(path) in hashes.values(), f"Unexpected/corrupt IMDb {split} source")
    manifest = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            require(type(manifest) is dict and set(manifest) == {"dataset", "revision", "loading_mode", "files"}, "IMDb manifest shape")
            require((manifest["dataset"], manifest["revision"], manifest["loading_mode"]) ==
                    (config.IMDB_DATASET, config.IMDB_REVISION, config.IMDB_LOADING_MODE), "IMDb identity mismatch")
            require(type(manifest["files"]) is dict and set(manifest["files"]) == {"train", "test"}, "IMDb splits mismatch")
            for split, entry in manifest["files"].items():
                require(type(entry) is dict and set(entry) == {"rows", "sha256", "source_file"}, "IMDb entry shape")
                require(type(entry["rows"]) is int and entry["rows"] == 25000 and
                        entry["source_file"] == config.IMDB_DATA_FILES[split] and
                        entry["sha256"] in config.PHASE4_IMDB_EXPORT_HASHES[split].values(), "IMDb entry mismatch")
                path = directory / f"{split}.csv"
                if path.exists():
                    require(sha256_file(path) == entry["sha256"], "IMDb byte checksum mismatch")
        except (TypeError, KeyError) as error:
            raise ValueError("Malformed IMDb source manifest") from error
    required = [credit, manifest_path, directory / "train.csv", directory / "test.csv"]
    missing = [path for path in required if not path.exists()]
    if not missing:
        return []
    # Retain logs/evidence even when network acquisition fails.
    # Keep Windows Hub cache paths below MAX_PATH even for nested test fixtures.
    parent = config.PROCESSED_DIR / "full/phase4/r"
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=parent))
    if credit.exists():
        destination = stage / credit.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(credit, destination)
    if manifest is not None and all((directory / f"{split}.csv").exists() for split in ("train", "test")):
        shutil.copytree(directory, stage / directory.relative_to(root))
    _phase2_subprocess(stage, stage / "outputs", "acquire")
    # The approved acquisition must itself pass the same pinned-source checks.
    acquired = source_contract(stage)
    for path in missing:
        if path == manifest_path:
            continue
        payload = (stage / path.relative_to(root)).read_bytes()
        if path != credit and manifest is not None:
            # Existing manifest remains byte-strict; match its LF/CRLF export exactly.
            expected = manifest["files"][path.stem]["sha256"]
            if hashlib.sha256(payload).hexdigest() != expected:
                lf = payload.replace(b"\r\n", b"\n")
                payload = lf if hashlib.sha256(lf).hexdigest() == expected else lf.replace(b"\n", b"\r\n")
            require(hashlib.sha256(payload).hexdigest() == expected, "Acquired export checksum mismatch")
        atomic_bytes(path, payload)
    if manifest_path in missing:
        new_manifest = json.loads((stage / manifest_path.relative_to(root)).read_text(encoding="utf-8"))
        for split in ("train", "test"):
            new_manifest["files"][split]["sha256"] = sha256_file(directory / f"{split}.csv")
        # Preserve the approved train/test insertion order used by Phase 2 audits.
        atomic_bytes(manifest_path, (json.dumps(new_manifest, indent=2) + "\n").encode())
    source_contract(root)
    write_json(stage / "recovery.json", {"acquired_source": acquired,
               "promoted": [path.relative_to(root).as_posix() for path in missing]})
    return [path.relative_to(root).as_posix() for path in missing]


ARTIFACTS = {
    "full/credit_clean.csv": ("credit", "approved_cleaning", "loan_status", (32414, 25326, 7088)),
    "full/credit_development.csv": ("credit", "development_split", "loan_status", (25931, 20261, 5670)),
    "full/credit_holdout.csv": ("credit", "holdout_split", "loan_status", (6483, 5065, 1418)),
    "full/imdb_development.csv": ("imdb", "prescribed_train_dedup", "label", (24904, 12432, 12472)),
    "full/imdb_holdout.csv": ("imdb", "prescribed_test_overlap_removal", "label", (24877, 12405, 12472)),
    "credit_split.csv": ("credit", "split_manifest", None, None),
    "credit_cv_folds.csv": ("credit", "development_cv", None, None),
    "imdb_split.csv": ("imdb", "source_split_manifest", None, None),
    "imdb_cv_folds.csv": ("imdb", "development_cv", None, None),
}


def source_contract(root):
    root = Path(root)
    raw = root / "data/raw"
    credit = raw / "credit_risk/v1" / config.CREDIT_FILENAME
    require(sha256_file(credit) == config.CREDIT_SHA256, "Credit raw checksum mismatch")
    directory = raw / "imdb" / config.IMDB_REVISION
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    require((manifest["dataset"], manifest["revision"], manifest["loading_mode"]) ==
            (config.IMDB_DATASET, config.IMDB_REVISION, config.IMDB_LOADING_MODE), "IMDb identity mismatch")
    require(set(manifest["files"]) == {"train", "test"}, "IMDb source splits mismatch")
    imdb_hashes = {}
    for split, entry in manifest["files"].items():
        path = directory / f"{split}.csv"
        require(type(entry["rows"]) is int and entry["rows"] == 25000 and
                entry["source_file"] == config.IMDB_DATA_FILES[split] and
                sha256_file(path) == entry["sha256"] and
                entry["sha256"] in config.PHASE4_IMDB_EXPORT_HASHES[split].values(),
                "IMDb raw checksum/count mismatch")
        imdb_hashes[path.relative_to(root).as_posix()] = entry["sha256"]
    return {"credit_handle": config.CREDIT_HANDLE, "credit_sha256": config.CREDIT_SHA256,
            "imdb_revision": config.IMDB_REVISION, "imdb_csv_sha256": imdb_hashes}


def preparation_parameters():
    return {"G2": config.G2_DECISIONS, "holdout_size": config.HOLDOUT_SIZE,
            "cv_n_splits": config.CV_N_SPLITS, "cv_shuffle": config.CV_SHUFFLE,
            "intent_grade_scope": config.INTENT_GRADE_SCOPE}


def inspect_preparation(root, source, processed=None):
    """Read only; return invalid paths and validated tables. Never trust a sidecar alone."""
    processed = Path(processed or Path(root) / "data/processed")
    invalid, tables = {}, {}
    for name, (dataset, step, target, counts) in ARTIFACTS.items():
        try:
            path = processed / name
            require(canonical_text_sha256(path) ==
                    config.PHASE4_PHASE2_CANONICAL_HASHES["data/processed/" + name],
                    f"Accepted Phase 2 content differs: {name}")
            meta = json.loads(path.with_name(path.name + ".meta.json").read_text(encoding="utf-8"))
            require(type(meta) is dict, "Prepared metadata must be an object")
            lf = path.read_bytes().replace(b"\r\n", b"\n")
            allowed = {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
            require(type(meta.get("data_sha256")) is str and meta["data_sha256"] in allowed,
                    "Prepared checksum is not an exact LF/CRLF representation of approved content")
            normalized = dict(meta, source=_canonical_source(meta["source"]),
                              data_sha256=canonical_text_sha256(path))
            expected = {"FAST": False, "SEED": 42, "design": "V3.2", "dataset": dataset,
                        "source": _canonical_source(source), "step": step, "parameters": preparation_parameters(),
                        "data_sha256": canonical_text_sha256(path)}
            require(fingerprint(normalized) == fingerprint(expected), f"metadata/checksum mismatch: {name}")
            # Holdout is read only for aggregate labels and traceability IDs.
            usecols = (["row_id" if dataset == "credit" else "source_row_id", target]
                       if target else None)
            frame = pd.read_csv(path, usecols=usecols, float_precision="round_trip")
            if target:
                labels = frame[target]
                require((len(frame), int(labels.eq(0).sum()), int(labels.eq(1).sum())) == counts
                        and labels.isin([0, 1]).all(), f"D2 integrity failure: {name}")
            id_col = "row_id" if dataset == "credit" else "source_row_id"
            keys = ["source_split", id_col] if name == "imdb_split.csv" else [id_col]
            require(not frame.duplicated(keys).any(), f"duplicate IDs: {name}")
            tables[name] = frame
        except (OSError, ValueError, KeyError, TypeError, AttributeError, pd.errors.ParserError) as error:
            invalid[name] = str(error)
    for dataset in ("credit", "imdb"):
        names = [f"full/{dataset}_development.csv", f"full/{dataset}_holdout.csv",
                 f"{dataset}_split.csv", f"{dataset}_cv_folds.csv"]
        if any(name not in tables for name in names):
            continue
        try:
            dev, hold, split, folds = [tables[name] for name in names]
            key = "row_id" if dataset == "credit" else "source_row_id"
            require(set(folds.columns) == {key, "validation_fold"}, "fold schema")
            require(set(split.columns) == ({key, "split"} if dataset == "credit" else
                                           {key, "split", "source_split"}), "split schema")
            require(set(split["split"]) == {"development", "holdout"}, "split labels")
            require(set(folds[key]) == set(dev[key]), "fold coverage")
            for stage, frame in (("development", dev), ("holdout", hold)):
                part = split.loc[split["split"].eq(stage)]
                require(set(part[key]) == set(frame[key]) and len(part) == len(frame), "split coverage")
                if dataset == "imdb":
                    require(part["source_split"].eq("train" if stage == "development" else "test").all(), "IMDb source split")
            if dataset == "credit":
                require(set(dev[key]).isdisjoint(hold[key]), "holdout overlap")
                clean = tables.get("full/credit_clean.csv")
                if clean is not None:
                    require(set(clean[key]) == set(dev[key]) | set(hold[key]), "clean split coverage")
            target = "loan_status" if dataset == "credit" else "label"
            expected = pd.Series(index=dev[key].to_numpy(), dtype="int64")
            # Integrity comparison only: experiment CV always consumes the stored manifest.
            cv = StratifiedKFold(5, shuffle=True, random_state=42)
            for number, (_, val) in enumerate(cv.split(dev, dev[target]), 1):
                expected.loc[dev.iloc[val][key]] = number
            require(folds.set_index(key)["validation_fold"].reindex(expected.index).eq(expected).all(), "fold assignments differ")
        except (ValueError, KeyError) as error:
            for name in names:
                invalid[name] = str(error)
    return invalid, tables


def _audit_valid(root, name, path=None):
    """Generated audit content is newline-independent; source checks remain byte-strict."""
    root, path = Path(root), Path(path or Path(root) / name)
    try:
        if name.endswith("phase2b_raw_integrity.csv"):
            table = pd.read_csv(path)
            require(table.columns.tolist() == ["raw_path", "sha256_before", "sha256_after", "unchanged"], "Raw audit schema")
            require(table.raw_path.is_unique and table.unchanged.eq(True).all() and
                    table.sha256_before.eq(table.sha256_after).all(), "Raw audit integrity flags")
            mandatory = {"data/raw/credit_risk/v1/" + config.CREDIT_FILENAME,
                         "data/raw/imdb/" + config.IMDB_REVISION + "/manifest.json",
                         *["data/raw/imdb/" + config.IMDB_REVISION + f"/{s}.csv" for s in ("train", "test")]}
            require(mandatory <= set(table.raw_path), "Missing source integrity rows")
            for row in table.itertuples():
                source_path = root / row.raw_path
                require(source_path.resolve().is_relative_to((root / "data/raw").resolve()), "Raw path escape")
                actual = sha256_file(source_path)
                allowed = {actual}
                if source_path.name in ("train.csv", "test.csv") and source_path.parent.name == config.IMDB_REVISION:
                    allowed.update(config.PHASE4_IMDB_EXPORT_HASHES[source_path.stem].values())
                if source_path.name == "manifest.json" and source_path.parent.name == config.IMDB_REVISION:
                    allowed.update(config.PHASE4_IMDB_MANIFEST_HASHES)
                require(row.sha256_before in allowed, "Raw audit checksum mismatch")
                require(row.raw_path in mandatory or row.raw_path.startswith("data/raw/.cache/"), "Unexpected raw audit path")
            return True
        payload = path.read_bytes().replace(b"\r\n", b"\n")
        if name.endswith("data_audit_provenance.csv"):
            for hashes in config.PHASE4_IMDB_EXPORT_HASHES.values():
                payload = payload.replace(hashes["lf"].encode(), hashes["crlf"].encode())
        return hashlib.sha256(payload).hexdigest() == config.PHASE4_PHASE2_CANONICAL_HASHES[name]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def validate_phase2_inputs(root=None):
    """Recover through unchanged src.data in a subprocess; selectively promote invalid files."""
    root = Path(root or config.ROOT).resolve()
    require(config.FAST is False and config.DESIGN_VERSION == "V3.2", "Phase 2 contract changed")
    acquired = ensure_raw_sources(root)
    source = source_contract(root)
    invalid, _ = inspect_preparation(root, source)
    audits = config.DATA_AUDIT_RESULTS + config.PHASE2B_RESULTS
    invalid_audits = [name for name in audits if not _audit_valid(root, name)]
    recovered = []
    if invalid or invalid_audits:
        before = {name: (sha256_file(root / "data/processed" / name),
                         (root / "data/processed" / name).stat().st_mtime_ns)
                  for name in ARTIFACTS if name not in invalid}
        staging_parent = root / "data/processed/full/phase4/recovery"
        staging_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=staging_parent) as temporary:
            stage = Path(temporary)
            _phase2_subprocess(root, stage, "audits" if
                               any(name in config.DATA_AUDIT_RESULTS for name in invalid_audits) else "prepare")
            staged = stage / "processed"
            errors, _ = inspect_preparation(root, source, staged)
            require(not errors, f"Staged validation failed: {errors}")
            for name in invalid_audits:
                require(_audit_valid(root, name, stage / name),
                        f"Regenerated audit differs from accepted bytes: {name}")
            for name, (digest, _) in before.items():
                require(canonical_text_sha256(staged / name) ==
                        canonical_text_sha256(root / "data/processed" / name),
                        f"Regeneration differs from valid artifact: {name}")
            for name in invalid:
                for suffix in ("", ".meta.json"):
                    destination = root / "data/processed" / (name + suffix)
                    replacement = staged / (name + suffix)
                    if suffix and destination.exists() and name not in inspect_preparation(root, source)[0]:
                        # A missing data file does not invalidate its otherwise
                        # compatible V3.2 sidecar, including its original formatting.
                        continue
                    if not destination.exists() or sha256_file(destination) != sha256_file(replacement):
                        atomic_bytes(destination, replacement.read_bytes())
                recovered.append(name)
            for name in invalid_audits:
                atomic_bytes(root / name, (stage / name).read_bytes())
                recovered.append(name)
            for name, (digest, mtime) in before.items():
                path = root / "data/processed" / name
                require((sha256_file(path), path.stat().st_mtime_ns) == (digest, mtime), "Valid artifact rewritten")
    errors, tables = inspect_preparation(root, source)
    require(not errors, f"Post-recovery integrity failure: {errors}")
    require(all(_audit_valid(root, name) for name in audits),
            "Post-recovery audit integrity failure")
    print("Phase 2 validated: V3.2, FAST=False; recovered:", recovered)
    return {"source": source, "recovered": recovered, "acquired": acquired, "counts": {
        name: len(tables[name]) for name, info in ARTIFACTS.items() if info[2]}}


def load_development(root=None):
    root = Path(root or config.ROOT)
    frame = pd.read_csv(root / "data/processed/full/credit_development.csv", index_col="row_id",
                        float_precision="round_trip")
    require(frame.index.is_unique and set(frame.columns) == set(config.CREDIT_NUMERIC +
            config.CREDIT_CATEGORICAL + (config.CREDIT_TARGET,)), "Development schema mismatch")
    folds = pd.read_csv(root / "data/processed/credit_cv_folds.csv").set_index("row_id")["validation_fold"]
    require(set(frame.index) == set(folds.index), "Manifest IDs mismatch")
    return frame, folds.reindex(frame.index)


def make_sample_ids(frame, folds, size=2000):
    require(frame.index.equals(folds.index) and frame.index.is_unique, "Sample alignment")
    require(0 < size <= len(frame), "Sample size")
    groups = [(fold, label, sorted(frame.index[(folds == fold) & (frame[config.CREDIT_TARGET] == label)]))
              for fold in range(1, 6) for label in (0, 1)]
    quotas = np.array([len(ids) * size / len(frame) for _, _, ids in groups])
    counts = np.floor(quotas).astype(int)
    order = sorted(range(len(groups)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for i in order[:size - int(counts.sum())]:
        counts[i] += 1
    rng = np.random.default_rng(42)
    selected = []
    for (_, _, ids), count in zip(groups, counts):
        require(count > 0 and len(ids) >= count, "Empty smoke fold/class stratum")
        selected.extend(rng.choice(ids, count, replace=False).tolist())
    return pd.Index(sorted(selected), name="row_id")


def make_missingness_mask(X):
    require(X.index.is_unique and list(X.columns) == list(config.CREDIT_NUMERIC), "Mask schema")
    rng = np.random.default_rng(42)
    records = []
    for column in X.columns:
        observed = np.array(sorted(X.index[X[column].notna()]))
        chosen = rng.choice(observed, int(np.floor(.1 * len(observed))), replace=False)
        records.extend({"row_id": int(i), "feature": column, "truth": float(X.at[i, column])} for i in sorted(chosen))
    return pd.DataFrame(records, columns=["row_id", "feature", "truth"])


def apply_mask(X, mask):
    require(not mask.duplicated(["row_id", "feature"]).any(), "Duplicate mask cell")
    result = X.copy()
    for feature, part in mask.groupby("feature", sort=False):
        require(feature in X and set(part.row_id) <= set(X.index), "Mask outside population")
        require(X.loc[part.row_id, feature].notna().all(), "Actual missing value in score mask")
        require(np.array_equal(X.loc[part.row_id, feature].to_numpy(), part.truth.to_numpy()), "Mask truth mismatch")
        result.loc[part.row_id, feature] = np.nan
    return result


def iter_manifest_folds(X, folds):
    require(X.index.equals(folds.index) and set(folds) == set(range(1, 6)), "Five-fold alignment")
    for fold in range(1, 6):
        train, val = X.loc[folds.ne(fold)], X.loc[folds.eq(fold)]
        require(len(train) > 0 and len(val) > 0 and set(train.index).isdisjoint(val.index), "Fold overlap/empty")
        yield fold, train, val


def make_imputer(method, seed=42):
    if method in ("mean", "median", "most_frequent"):
        return SimpleImputer(strategy=method)
    if method.startswith("knn"):
        return KNNImputer(n_neighbors=int(method[3:]))
    require(method in ("mice", "posterior_avg"), "Unknown imputer")
    return IterativeImputer(max_iter=10, random_state=seed,
                            sample_posterior=method == "posterior_avg")


def fit_predict(method, train, validation):
    """Only masked train enters fit. Return validation reconstruction, not fitted objects."""
    require(list(train.columns) == list(validation.columns), "Prediction schema mismatch")
    require(train.notna().sum().ge(2).all(), "Insufficient/all-missing training column")
    caught = []
    draws = []
    iterations = []
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as collected:
        warnings.simplefilter("always")
        for seed in (range(5) if method == "posterior_avg" else [42]):
            estimator = make_imputer(method, seed)
            if method.startswith("knn"):
                scaler = StandardScaler().fit(train)
                estimator.fit(scaler.transform(train))
                prediction = scaler.inverse_transform(estimator.transform(scaler.transform(validation)))
            else:
                estimator.fit(train)
                prediction = estimator.transform(validation)
            require(prediction.shape == validation.shape and np.isfinite(prediction).all(), "Invalid reconstruction")
            draws.append(prediction)
            iterations.append({"seed": seed, "n_iter": int(estimator.n_iter_) if hasattr(estimator, "n_iter_") else None,
                               "early_stopping_applies": method == "mice"})
        caught = [{"category": w.category.__name__, "message": str(w.message)} for w in collected]
    for warning in caught:
        print(f"{method}: {warning['category']}: {warning['message']}")
    stack = np.stack(draws)
    return pd.DataFrame(stack.mean(axis=0), index=validation.index, columns=validation.columns), (
        pd.DataFrame(stack.std(axis=0, ddof=1), index=validation.index, columns=validation.columns)
        if len(draws) > 1 else None), caught, time.perf_counter() - started, iterations


def score_reconstruction(train, validation, prediction, mask, posterior_sd=None):
    require(prediction.index.equals(validation.index) and prediction.columns.equals(validation.columns), "Score alignment")
    require(train.notna().sum().ge(2).all(), "Insufficient training observations")
    require(np.isfinite(prediction.to_numpy()).all(), "Nonfinite prediction")
    rows = []
    for column in train:
        part = mask.loc[mask.feature.eq(column) & mask.row_id.isin(validation.index)]
        require(len(part) > 0, "No masked validation targets")
        require(validation.loc[part.row_id, column].isna().all(), "Unmasked scoring target")
        scale = float(train[column].std(ddof=1))
        require(np.isfinite(scale), "Nonfinite normalization SD")
        truth = part.truth.to_numpy()
        estimate = prediction.loc[part.row_id, column].to_numpy()
        rmse = float(np.sqrt(np.mean((estimate - truth) ** 2)))
        variance = float(np.var(truth, ddof=1)) if len(truth) > 1 else 0.
        missing = validation[column].isna()
        values = prediction.loc[missing, column]
        rows.append({"feature": column, "n_scored": len(part), "train_sd": scale,
                     "rmse": rmse, "nrmse": rmse / scale if scale > 0 else np.nan,
                     "nrmse_reason": "" if scale > 0 else "zero training SD",
                     "variance_ratio": float(np.var(estimate, ddof=1) / variance) if variance > 0 else np.nan,
                     "variance_reason": "" if variance > 0 else "zero/undefined truth variance",
                     "posterior_sd_mean": float(posterior_sd.loc[part.row_id, column].mean()) if posterior_sd is not None else np.nan,
                     "n_imputed_validation": int(missing.sum()),
                     "negative_imputations": int(values.lt(0).sum()),
                     "minimum_imputation": float(values.min()) if len(values) else np.nan,
                     "outside_train_range": int(((values < train[column].min()) | (values > train[column].max())).sum())})
    table = pd.DataFrame(rows)
    require(table.nrmse.notna().any(), "No eligible NRMSE columns")
    return table, float(table.nrmse.mean())


def cache_read(directory, identity):
    key = fingerprint(identity)
    path = Path(directory) / f"{key}.csv"
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        require(type(meta) is dict, "Cache metadata must be an object")
        require(type(meta.get("identity")) is dict and fingerprint(meta["identity"]) == fingerprint(identity)
                and meta.get("status") == "complete", "Cache identity/status mismatch")
        require(type(meta.get("sha256")) is str and len(meta["sha256"]) == 64 and
                meta["sha256"] == sha256_file(path), "Cache checksum mismatch")
        require(type(meta.get("rows")) is int and meta["rows"] == 7 and
                type(meta.get("columns")) is list and len(meta["columns"]) == len(set(meta["columns"])) and
                all(type(column) is str for column in meta["columns"]), "Cache schema metadata types")
        for name in ("score", "compute_seconds"):
            require(type(meta.get(name)) in (int, float) and np.isfinite(meta[name]) and meta[name] >= 0,
                    f"Cache {name} type/value")
        require(type(meta.get("warnings")) is list, "Cache warnings must be a list")
        for item in meta["warnings"]:
            require(type(item) is dict and set(item) == {"category", "message"} and
                    all(type(value) is str for value in item.values()), "Cache warning structure")
        require(type(meta.get("iterations")) is list and len(meta["iterations"]) ==
                (5 if identity["method"] == "posterior_avg" else 1), "Cache fit details")
        for item in meta["iterations"]:
            require(type(item) is dict and set(item) == {"seed", "n_iter", "early_stopping_applies"} and
                    type(item["seed"]) is int and type(item["early_stopping_applies"]) is bool and
                    (item["n_iter"] is None or type(item["n_iter"]) is int and 0 <= item["n_iter"] <= 10),
                    "Cache iteration types")
        frame = pd.read_csv(path, float_precision="round_trip")
        require(frame.columns.tolist() == meta["columns"] and len(frame) == meta["rows"], "Cache schema mismatch")
        expected = ["feature", "n_scored", "train_sd", "rmse", "nrmse", "nrmse_reason", "variance_ratio",
                    "variance_reason", "posterior_sd_mean", "n_imputed_validation", "negative_imputations",
                    "minimum_imputation", "outside_train_range"]
        require(frame.columns.tolist() == expected and frame.feature.tolist() == identity["features"], "Cache score schema")
        for name in ("n_scored", "train_sd", "rmse", "n_imputed_validation", "negative_imputations", "outside_train_range"):
            values = pd.to_numeric(frame[name], errors="raise")
            require(np.isfinite(values).all() and values.ge(0).all(), "Invalid cached numeric diagnostic")
        require(frame.n_scored.gt(0).all() and frame.nrmse.notna().any() and
                np.isfinite(frame.nrmse.dropna()).all() and frame.nrmse.dropna().ge(0).all(), "Invalid cached NRMSE")
        require(float(frame.nrmse.mean()) == meta["score"], "Cached aggregate mismatch")
        return frame, meta
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


def cache_write(directory, identity, frame, details):
    path = Path(directory) / f"{fingerprint(identity)}.csv"
    write_csv(path, frame)
    write_json(path.with_suffix(".meta.json"), {"identity": identity, "status": "complete",
               "sha256": sha256_file(path), "columns": frame.columns.tolist(), "rows": len(frame), **details})


def select_imputer(summary):
    eligible = summary.loc[summary.method.isin(config.PHASE4_CANDIDATES)]
    require(set(eligible.method) == set(config.PHASE4_CANDIDATES) and len(eligible) == 7,
            "Incomplete eligible candidates")
    require(eligible.mean_nrmse.map(np.isfinite).all() and eligible.n_folds.eq(5).all(), "Failed/incomplete candidate")
    scores = eligible.set_index("method").mean_nrmse.to_dict()
    return min(config.PHASE4_CANDIDATES, key=lambda method: scores[method])


def run_imputation_review(fast=None, root=None, use_cache=True):
    started = time.perf_counter()
    fast = config.PHASE4_FAST if fast is None else fast
    require(type(fast) is bool, "FAST must be bool")
    root = Path(root or config.ROOT).resolve()
    preparation = validate_phase2_inputs(root)
    frame, folds = load_development(root)
    if fast:
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
    X = frame.loc[:, config.CREDIT_NUMERIC].copy()
    mask = make_missingness_mask(X)
    masked = apply_mask(X, mask)
    base = root / "data/processed" / ("fast" if fast else "full") / "phase4"
    base.mkdir(parents=True, exist_ok=True)
    write_csv(base / "sample_ids.csv", pd.DataFrame({"row_id": X.index, "validation_fold": folds.to_numpy()}))
    write_csv(base / "mask.csv", mask)
    environment = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")}
    dependencies = {name: canonical_text_sha256(root / "data/processed" / name) for name in
                    ("full/credit_development.csv", "credit_split.csv", "credit_cv_folds.csv")}
    dependencies.update({name + ".meta.json": canonical_text_sha256(root / "data/processed" / (name + ".meta.json"))
                         for name in list(dependencies)})
    identity = {"FAST": fast, "preparation_FAST": False, "input_design": "V3.2", "design": "V3.4",
                "clarification": config.PHASE4_CLARIFICATION, "source": preparation["source"],
                "dependencies": dependencies, "sample": sha256_file(base / "sample_ids.csv"),
                "mask": sha256_file(base / "mask.csv"), "features": list(X.columns),
                "dtypes": [str(t) for t in X.dtypes], "SEED": 42, "ddof": 1,
                "implementation": sha256_file(Path(__file__)), "environment": environment,
                "threads": {name: os.environ[name] for name in THREAD_ENV},
                "python": platform.python_version(), "step": "4.3_reconstruction"}
    diagnostics, fold_records, attempts = [], [], []
    for method in config.PHASE4_METHODS:
        for fold, train, validation in iter_manifest_folds(masked, folds):
            params = [make_imputer(method, seed).get_params() for seed in
                      (range(5) if method == "posterior_avg" else [42])]
            item = parameter_metadata({**identity, "method": method, "fold": fold, "parameters": params,
                    "knn_scaler": StandardScaler().get_params() if method.startswith("knn") else None})
            cache = cache_read(base / "reconstruction", item) if use_cache else None
            hit = cache is not None
            if hit:
                scores, metadata = cache
                require(scores.feature.tolist() == list(X.columns) and len(scores) == 7 and
                        scores.rmse.map(np.isfinite).all() and scores.nrmse.notna().any() and
                        np.isfinite(scores.nrmse.dropna()).all(), "Invalid cached scores")
                score, warning_list, seconds = metadata["score"], metadata["warnings"], metadata["compute_seconds"]
                iterations = metadata["iterations"]
                require(float(scores.nrmse.mean()) == score, "Cached aggregate mismatch")
            else:
                prediction, posterior, warning_list, seconds, iterations = fit_predict(method, train, validation)
                scores, score = score_reconstruction(train, validation, prediction, mask, posterior)
                cache_write(base / "reconstruction", item, scores, {"score": score,
                            "warnings": warning_list, "compute_seconds": seconds, "iterations": iterations})
            for warning in warning_list if hit else []:
                print(f"cached {method}: {warning['category']}: {warning['message']}")
            scores = scores.assign(method=method, fold=fold)
            diagnostics.append(scores)
            fold_records.append({"method": method, "fold": fold, "nrmse": score,
                                 "train_rows": len(train), "validation_rows": len(validation),
                                 "compute_seconds": seconds, "warning_count": len(warning_list),
                                 "iterations": json.dumps(iterations, sort_keys=True),
                                 "convergence_warnings": sum(w["category"] == "ConvergenceWarning" for w in warning_list)})
            attempts.append({"method": method, "fold": fold, "cache_hit": hit, "key": fingerprint(item)})
            print(f"{'SMOKE' if fast else 'FULL'} {method} fold {fold}: NRMSE={score:.12g}, seconds={seconds:.3f}, cache={hit}", flush=True)
    diagnostic = pd.concat(diagnostics, ignore_index=True)
    fold_table = pd.DataFrame(fold_records)
    summary = fold_table.groupby("method", sort=False).agg(
        mean_nrmse=("nrmse", "mean"), std_nrmse=("nrmse", "std"), n_folds=("fold", "count"),
        compute_seconds=("compute_seconds", "sum"), warnings=("warning_count", "sum"),
        convergence_warnings=("convergence_warnings", "sum")).reset_index()
    for feature in X:
        values = diagnostic.loc[diagnostic.feature.eq(feature)].groupby("method").rmse.agg(["mean", "std"])
        summary[f"rmse_{feature}_mean"] = summary.method.map(values["mean"])
        summary[f"rmse_{feature}_std"] = summary.method.map(values["std"])
    winner = select_imputer(summary)
    summary["eligible"] = summary.method.isin(config.PHASE4_CANDIDATES)
    selection = pd.DataFrame([{"selected_imputer": winner, "mean_nrmse": float(summary.set_index("method").loc[winner, "mean_nrmse"]),
                               "FAST": fast, "accepted_full": not fast, "rule": "minimum_unrounded_fold_macro_nrmse_exact_ties_in_approved_order"}])
    out = base if fast else root / "results"
    for name, table in (("folds", fold_table), ("summary", summary), ("diagnostics", diagnostic), ("selection", selection)):
        write_csv(out / f"tabular_imputation_{name}.csv", table)
    elapsed = time.perf_counter() - started
    write_json(base / "run.json", {"identity": identity, "attempts": attempts, "elapsed_seconds": elapsed,
               "selected_imputer": winner, "FAST": fast, "preparation": preparation})
    print(summary[["method", "mean_nrmse", "std_nrmse", "compute_seconds", "convergence_warnings"]].to_string(index=False))
    print(f"Selected: {winner}; FAST={fast}; invocation seconds={elapsed:.3f}")
    return {"summary": summary, "folds": fold_table, "diagnostics": diagnostic, "selection": selection,
            "elapsed_seconds": elapsed, "cache_hits": sum(a["cache_hit"] for a in attempts), "identity": identity}


def compare_accepted_science(result, root=None):
    """Retained reference covers every original scientific column, excluding runtime."""
    root = Path(root or config.ROOT)
    contract = config.PHASE4_ACCEPTED_SCIENCE
    for name in ("summary", "folds", "diagnostics"):
        rows = []
        for row in result[name][contract[name]["columns"]].to_dict("records"):
            rows.append({key: None if pd.isna(value) or value == "" else round(value, 12) if isinstance(value, float)
                         else value for key, value in row.items()})
        require(fingerprint(rows) == contract[name]["sha256_rounded12"], f"Scientific {name} differs at 12 decimals")
    require(sha256_file(root / "data/processed/full/phase4/mask.csv") == contract["mask_sha256"], "Mask changed")
    require(canonical_text_sha256(root / "data/processed/credit_cv_folds.csv") == contract["manifest_sha256"], "Folds changed")
    require(sha256_file(root / "data/processed/full/phase4/sample_ids.csv") == contract["sample_sha256"], "Population changed")
    actual = result["summary"].set_index("method").mean_nrmse.to_dict()
    difference = max(abs(actual[method] - score) for method, score in contract["scores"].items())
    require(result["selection"].selected_imputer.iloc[0] == "mice", "Accepted selection changed")
    return difference


def verify_notebook_and_book(base):
    """Retained, platform-neutral fresh-kernel/build checks using the pinned tools."""
    env = dict(os.environ, **{name: "1" for name in THREAD_ENV}, PHASE4_FAST="0", PYTHONDONTWRITEBYTECODE="1")
    for name in ("IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR", "MPLCONFIGDIR"):
        directory = base / name.lower()
        directory.mkdir(parents=True, exist_ok=True)
        env[name] = str(directory)

    def execute(label, command):
        result = subprocess.run(command, cwd=config.ROOT, env=env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        atomic_bytes(base / (label + ".log"), (result.stdout + result.stderr).encode())
        require(result.returncode == 0, label + " failed:\n" + result.stdout + result.stderr)

    launcher = ("import asyncio,sys; "
                "asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()) if sys.platform=='win32' else None; "
                "from nbconvert.nbconvertapp import main; main()")
    hashes = {name: sha256_file(config.ROOT / name) for name in config.PHASE4_RESULTS}
    for attempt in (1, 2):
        execute(f"fresh_kernel_{attempt}", [sys.executable, "-B", "-c", launcher, "--to", "notebook", "--execute",
                "--inplace", "book/02_preprocessing_tabular.ipynb", "--ExecutePreprocessor.timeout=1800"])
        nb = json.loads((config.ROOT / "book/02_preprocessing_tabular.ipynb").read_text(encoding="utf-8"))
        cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code" and "".join(cell["source"]).strip()]
        require([cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1)), "Notebook cell order")
        require(not any(out["output_type"] == "error" for cell in cells for out in cell["outputs"]), "Notebook error output")
        require("".join("".join(out.get("text", [])) for out in cells[0]["outputs"]) == "FAST=False\n", "Notebook mode")
        require({name: sha256_file(config.ROOT / name) for name in config.PHASE4_RESULTS} == hashes, "Fresh-kernel CSV differences")
    builder = Path(sys.executable).parent / ("jupyter-book.exe" if os.name == "nt" else "jupyter-book")
    execute("book_existing_toc", [str(builder), "build", "book", "--all", "--warningiserror", "--keep-going",
                                "--path-output", str(base / "book_existing")])
    toc = base / "checkpoint_toc.yml"
    atomic_bytes(toc, b"format: jb-book\nroot: index\nchapters:\n  - file: 01_EDA_tabular\n  - file: 02_preprocessing_tabular\n")
    execute("book_checkpoint_toc", [str(builder), "build", "book", "--all", "--warningiserror", "--keep-going",
                                  "--toc", str(toc), "--path-output", str(base / "book_checkpoint")])
    execute("git_diff_check", ["git", "diff", "--check"])


def run_checkpoint_verification(full=False, live=False):
    """Reproducible checks retained in project source; no pytest/new dependencies.

    CLI: python -B -m src.tabular --verify [--full] [--live]
    Simulated acquisition mocks ONLY remote transport; approved acquisition,
    validation, audits and preparation still execute on all source records.
    """
    import contextlib
    import shutil
    import types
    from unittest import mock
    from src import data
    base = config.PROCESSED_DIR / "full/phase4/review_fixes"
    base.mkdir(parents=True, exist_ok=True)
    records = []

    def check(name, function, evidence):
        started = time.perf_counter()
        function()
        records.append({"check": name, "status": "PASS", "seconds": time.perf_counter() - started,
                        "evidence": evidence})
        write_csv(config.ROOT / "results/tabular_phase4_verification.csv", pd.DataFrame(records))
        print("PASS", name, flush=True)

    def rejects(function):
        try:
            function()
        except (ValueError, OSError):
            return
        raise AssertionError("Expected explicit rejection")

    def state(paths):
        return {str(path): (sha256_file(path), path.stat().st_mtime_ns) for path in paths if path.is_file()}

    preserved = [config.ROOT / name for name in config.PHASE4_PHASE2_HASHES]
    preserved += [config.ROOT / name for name in config.PHASE3_RESULTS + [config.OFFLINE_VERIFICATION_RESULT]]
    preserved += [p for p in config.RAW_DIR.rglob("*") if p.is_file()]
    preserved += [config.ROOT / name for name in ("src/data.py", "src/stats_utils.py", "book/01_EDA_tabular.ipynb")]
    before = state(preserved)
    write_json(base / "preservation_before_review.json", before)

    def fixture(root, newline):
        for name in config.PHASE4_PHASE2_HASHES:
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = (config.ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            destination.write_bytes(payload.replace(b"\n", newline))
        directory = root / "data/raw/imdb" / config.IMDB_REVISION
        directory.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((config.RAW_DIR / "imdb" / config.IMDB_REVISION / "manifest.json").read_text())
        for split in ("train", "test"):
            payload = (config.RAW_DIR / "imdb" / config.IMDB_REVISION / f"{split}.csv").read_bytes()
            destination = directory / f"{split}.csv"
            destination.write_bytes(payload.replace(b"\r\n", b"\n").replace(b"\n", newline))
            manifest["files"][split]["sha256"] = sha256_file(destination)
        write_json(directory / "manifest.json", manifest)
        credit = root / "data/raw/credit_risk/v1" / config.CREDIT_FILENAME
        credit.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config.RAW_DIR / "credit_risk/v1" / config.CREDIT_FILENAME, credit)

    remote_calls = []

    def simulated_worker(root, stage, mode):
        # Acquisition transport is simulated; all Phase 2 computations stay unchanged.
        # os.linesep is varied only inside this isolated verification context.
        def kaggle_download(handle, path, force_download):
            require(handle == config.CREDIT_HANDLE and path == config.CREDIT_FILENAME, "Kaggle source changed")
            destination = Path(root) / "data/raw/.cache/kagglehub" / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original_raw / "credit_risk/v1" / path, destination)
            remote_calls.append("simulated_kaggle")
            return str(destination)

        def load_dataset(dataset, **kwargs):
            require(dataset == config.IMDB_DATASET and kwargs["revision"] == config.IMDB_REVISION and
                    kwargs["streaming"] is True and kwargs["data_files"] == config.IMDB_DATA_FILES,
                    "IMDb acquisition parameters changed")
            remote_calls.append("simulated_imdb_fullscan")
            return {split: pd.read_csv(original_raw / "imdb" / config.IMDB_REVISION / f"{split}.csv",
                                      keep_default_na=False).to_dict("records") for split in ("train", "test")}

        with mock.patch.multiple(config, ROOT=Path(root), RAW_DIR=Path(root) / "data/raw",
                                 PROCESSED_DIR=Path(stage) / "processed", RESULTS_DIR=Path(stage) / "results", FAST=False), \
             mock.patch.dict(sys.modules, {"kagglehub": types.SimpleNamespace(dataset_download=kaggle_download),
                                           "datasets": types.SimpleNamespace(load_dataset=load_dataset)}), \
             mock.patch.object(os, "linesep", serialization_newline):
            if mode == "acquire":
                data.acquire_credit_risk()
                data.acquire_imdb()
            else:
                if mode == "audits":
                    data.run_acquisition_and_audit()
                data.run_phase2b()

    original_raw = config.RAW_DIR
    for label, newline in (("LF", b"\n"), ("CRLF", b"\r\n")):
        serialization_newline = newline.decode()

        def recovery_case():
            with tempfile.TemporaryDirectory(dir=base) as temporary:
                root = Path(temporary)
                fixture(root, newline)
                paths = [root / name for name in config.PHASE4_PHASE2_HASHES]
                valid_state = state(paths)
                require(validate_phase2_inputs(root)["recovered"] == [], "Equivalent checkout not reused")
                require(state(paths) == valid_state, "Line-ending-only checkout rewritten")
                missing = root / "data/processed/full/credit_development.csv"
                missing.unlink()
                corrupted = root / "data/processed/credit_cv_folds.csv"
                corrupted.write_bytes(corrupted.read_bytes().replace(b",1", b",9", 1))
                sidecar = corrupted.with_name(corrupted.name + ".meta.json")
                meta = json.loads(sidecar.read_text())
                meta["data_sha256"] = sha256_file(corrupted)
                write_json(sidecar, meta)
                audit = root / config.DATA_AUDIT_RESULTS[0]
                audit.write_text("corrupt\n")
                unchanged = state([p for p in paths if p not in (missing, corrupted, sidecar, audit)])
                with mock.patch.object(sys.modules[__name__], "_phase2_subprocess", simulated_worker):
                    result = validate_phase2_inputs(root)
                require(set(result["recovered"]) == {"full/credit_development.csv", "credit_cv_folds.csv", config.DATA_AUDIT_RESULTS[0]}, "Recovery set mismatch")
                require(all(state([Path(p)])[p] == value for p, value in unchanged.items()), "Valid artifacts rewritten")
                # Incomplete IMDb cache: preserve surviving raw file and manifest.
                imdb = root / "data/raw/imdb" / config.IMDB_REVISION
                surviving = state([imdb / "manifest.json", imdb / "train.csv"])
                (imdb / "test.csv").unlink()
                with mock.patch.object(sys.modules[__name__], "_phase2_subprocess", simulated_worker):
                    restored = validate_phase2_inputs(root)
                require(len(restored["acquired"]) == 1, "Partial IMDb recovery did not occur")
                require(state([Path(p) for p in surviving]) == surviving, "Valid raw cache rewritten")
                # A real content edit, including a forged source manifest, must fail.
                bad = imdb / "train.csv"
                bad.write_bytes(bad.read_bytes() + b"corrupt")
                rejects(lambda: validate_phase2_inputs(root))

        check("B2_" + label + "_checkout_recovery", recovery_case,
              "SIMULATED platform serialization; approved Phase 2 functions; content corruption rejected; valid mtimes preserved")

        def fresh_case():
            with tempfile.TemporaryDirectory(dir=base) as temporary:
                root = Path(temporary)
                with mock.patch.object(sys.modules[__name__], "_phase2_subprocess", simulated_worker):
                    result = validate_phase2_inputs(root)
                require(len(result["acquired"]) == 4 and len(result["recovered"]) == 35, "Fresh recovery incomplete")
                require(not inspect_preparation(root, source_contract(root))[0], "Fresh artifacts invalid")

        check("B1_" + label + "_empty_clone_simulated", fresh_case,
              "SIMULATED remote transport only; approved full 25,000-row/split acquisition, audits and preparation")

    def cache_cases():
        directory = base / "cache_metadata_cases"
        identity = {"method": "mean", "features": list(config.CREDIT_NUMERIC), "FAST": True, "fold": 1}
        frame = pd.DataFrame({"feature": config.CREDIT_NUMERIC, "n_scored": 2, "train_sd": 1., "rmse": 1.,
            "nrmse": 1., "nrmse_reason": "", "variance_ratio": 0., "variance_reason": "", "posterior_sd_mean": np.nan,
            "n_imputed_validation": 2, "negative_imputations": 0, "minimum_imputation": 1., "outside_train_range": 0})
        details = {"score": 1., "compute_seconds": .1, "warnings": [],
                   "iterations": [{"seed": 42, "n_iter": None, "early_stopping_applies": False}]}
        path = directory / (fingerprint(identity) + ".csv")
        bad_values = [None, [], [1], "metadata", 2, {}, {"rows": 7}]
        cache_write(directory, identity, frame, details)
        good = json.loads(path.with_suffix(".meta.json").read_text())
        for key, value in (("identity", []), ("identity", None), ("status", 1), ("rows", "7"), ("rows", True),
                           ("columns", "feature"), ("columns", [[1]]), ("sha256", 42), ("score", None),
                           ("score", True), ("score", "1"), ("compute_seconds", -1), ("warnings", {}),
                           ("warnings", [None]), ("iterations", None)):
            bad_values.append(dict(good, **{key: value}))
        bad_values.extend({k: v for k, v in good.items() if k != omitted} for omitted in good)
        for bad in bad_values:
            atomic_bytes(path.with_suffix(".meta.json"), json.dumps(bad).encode())
            require(cache_read(directory, identity) is None, "Malformed cache sidecar accepted")
        cache_write(directory, identity, frame, details)
        require(cache_read(directory, identity) is not None, "Valid cache rejected")
        path.write_bytes(path.read_bytes() + b"content corruption")
        require(cache_read(directory, identity) is None, "Cache content corruption accepted")

    check("N1_malformed_sidecars_and_corruption", cache_cases,
          "Null, arrays, scalar roots, missing fields, invalid field types, invalid warnings/iterations, genuine data corruption")

    def arithmetic_cases():
        train = pd.DataFrame({"x": [1., 2., 3.], "c": [2., 2., 2.]})
        val = pd.DataFrame({"x": [np.nan] * 3, "c": [np.nan] * 3}, index=[3, 4, 5])
        pred = pd.DataFrame({"x": [2., 4., 999.], "c": [2., 2., 999.]}, index=val.index)
        mask = pd.DataFrame({"row_id": [3, 4, 3, 4], "feature": ["x", "x", "c", "c"], "truth": [1., 2., 2., 2.]})
        table, score = score_reconstruction(train, val, pred, mask)
        require(np.isclose(score, np.sqrt(2.5)) and table.n_scored.sum() == 4, "Scoring arithmetic")
        rejects(lambda: score_reconstruction(train.assign(x=np.nan), val, pred, mask))
        rejects(lambda: score_reconstruction(train, val, pred * np.inf, mask))
        summary = pd.DataFrame({"method": config.PHASE4_CANDIDATES, "mean_nrmse": [1.] * 7, "n_folds": [5] * 7})
        require(select_imputer(summary) == "mean", "Exact tie order")
        summary.loc[6, "mean_nrmse"] = np.nextafter(1., 0.)
        require(select_imputer(summary) == "mice", "Unrounded selection")
        rejects(lambda: select_imputer(summary.iloc[:-1]))
        frame, folds = load_development()
        ids = make_sample_ids(frame, folds)
        require(ids.equals(make_sample_ids(frame.iloc[::-1], folds.iloc[::-1])), "Sample order dependence")
        X = frame.loc[ids, list(config.CREDIT_NUMERIC)]
        mask = make_missingness_mask(X)
        pd.testing.assert_frame_equal(mask, make_missingness_mask(X.iloc[::-1]))
        masked = apply_mask(X, mask)
        require(masked.isna().sum().sum() == X.isna().sum().sum() + len(mask), "Actual missingness scored")
        rng = np.random.default_rng(42)
        train = pd.DataFrame(rng.normal(size=(60, 7)), columns=config.CREDIT_NUMERIC)
        train.iloc[::4, 1] = np.nan
        val = pd.DataFrame(rng.normal(size=(10, 7)), columns=train.columns, index=range(100, 110))
        val.iloc[:, 1] = np.nan
        changed = val.copy()
        changed.iloc[-1, 0] = 1e8
        for method in config.PHASE4_CANDIDATES:
            a = fit_predict(method, train, val)[0]
            b = fit_predict(method, train, changed)[0]
            np.testing.assert_array_equal(a.iloc[:-1], b.iloc[:-1])

    check("A4_arithmetic_masks_folds_leakage_ties_failures", arithmetic_cases,
          "Independent ddof=1 arithmetic, real-NaN exclusion, zero SD, deterministic samples/masks, validation perturbation")
    first = run_imputation_review(fast=True, use_cache=False)
    second = run_imputation_review(fast=True, use_cache=False)
    for name in ("summary", "folds", "diagnostics"):
        columns = [column for column in first[name] if column != "compute_seconds"]
        pd.testing.assert_frame_equal(first[name][columns], second[name][columns], check_exact=True)
    # A malformed entry must trigger recomputation, rather than terminating a run.
    smoke = config.PROCESSED_DIR / "fast/phase4"
    attempts = json.loads((smoke / "run.json").read_text())["attempts"]
    atomic_bytes(smoke / "reconstruction" / (attempts[0]["key"] + ".meta.json"), b"null")
    third = run_imputation_review(fast=True)
    check("N1_recompute_malformed_entry_smoke_determinism", lambda: require(third["cache_hits"] == 39, "Expected 39 hits and one recomputation"),
          "Two uncached smoke runs match exactly; malformed sidecar recomputed; all 40 methods/folds complete")
    if full:
        result = run_imputation_review(fast=False, use_cache=False)
        difference = compare_accepted_science(result)
        write_json(base / "full_rerun.json", {"seconds": result["elapsed_seconds"], "max_mean_nrmse_difference": difference,
                   "identity": result["identity"], "cache_hits": result["cache_hits"]})
        check("full_scientific_reference_comparison", lambda: None,
              f"All 40 uncached folds; original scientific columns match at 12 decimals; max mean NRMSE difference={difference!r}; masks/folds/population exact; MICE selected")
        check("N4_fresh_kernels_book_warningiserror_git_diff", lambda: verify_notebook_and_book(base),
              "Two fresh kernels with identical CSV bytes; existing/generated checkpoint TOCs; --warningiserror; git diff --check")
    if live:
        root = Path(tempfile.mkdtemp(prefix="live_", dir=base))
        result = validate_phase2_inputs(root)
        write_json(base / "live_acquisition.json", {"root": str(root), **result})
        check("B1_live_network_acquisition", lambda: None, json.dumps(result))
    check("N5_thread_configuration", lambda: require(all(os.environ[name] == "1" for name in THREAD_ENV), "Thread override failed"),
          "Six thread controls forced before numerical imports and in worker environment; included in cache identity")
    check("phase1_3_preservation", lambda: require(state([Path(p) for p in before]) == before, "Accepted artifacts changed"),
          f"{len(before)} accepted artifact/source entries retain bytes and mtimes")
    return pd.DataFrame(records)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--live", action="store_true")
    arguments = parser.parse_args()
    if arguments.verify:
        run_checkpoint_verification(full=arguments.full, live=arguments.live)
    elif arguments.live:
        base = config.PROCESSED_DIR / "full/phase4/review_fixes"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="live_", dir=base))
        result = validate_phase2_inputs(root)
        write_json(base / "live_acquisition.json", {"root": str(root), **result})
        print(result)
    else:
        run_imputation_review(fast=False, use_cache=not arguments.full)
