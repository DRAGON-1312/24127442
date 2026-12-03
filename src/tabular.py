"""Checkpoint 4A.1: independent preparation validation and paired imputation.

Only approved analysis libraries and Python's standard library are imported.
Section 4.4 adds isolated descriptive detection and fold-local treatment CV.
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
    checked_results = config.PHASE4_RESULTS + config.PHASE4_OUTLIER_RESULTS
    hashes = {name: sha256_file(config.ROOT / name) for name in checked_results}
    for attempt in (1, 2):
        execute(f"fresh_kernel_{attempt}", [sys.executable, "-B", "-c", launcher, "--to", "notebook", "--execute",
                "--inplace", "book/02_preprocessing_tabular.ipynb", "--ExecutePreprocessor.timeout=1800"])
        nb = json.loads((config.ROOT / "book/02_preprocessing_tabular.ipynb").read_text(encoding="utf-8"))
        cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code" and "".join(cell["source"]).strip()]
        require([cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1)), "Notebook cell order")
        require(not any(out["output_type"] == "error" for cell in cells for out in cell["outputs"]), "Notebook error output")
        require("".join("".join(out.get("text", [])) for out in cells[0]["outputs"]) == "FAST=False\n", "Notebook mode")
        require({name: sha256_file(config.ROOT / name) for name in checked_results} == hashes, "Fresh-kernel CSV differences")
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


# Section 4.4. These imports use only the already pinned, approved libraries.
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.stats import ks_2samp
from statsmodels.stats.multitest import multipletests
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
import ast


def imputation_prerequisite(fast=False):
    """Reuse accepted reconstruction evidence without rewriting its bytes/mtimes."""
    if fast:
        return run_imputation_review(fast=True)
    validate_phase2_inputs()
    result = {name: pd.read_csv(config.ROOT / f"results/tabular_imputation_{name}.csv",
                               float_precision="round_trip")
              for name in ("summary", "folds", "diagnostics", "selection")}
    compare_accepted_science(result)
    result.update(elapsed_seconds=0., cache_hits=40)
    print("Validated accepted 4A.1 reconstruction evidence; no artifacts rewritten.")
    return result


def numeric_columns(X):
    return [c for c in config.CREDIT_NUMERIC if c in X]


def categorical_columns(X):
    return [c for c in config.CREDIT_CATEGORICAL if c in X]


def check_named(X, y=None, finite=False):
    require(isinstance(X, pd.DataFrame) and X.index.is_unique and X.columns.is_unique,
            "Named unique DataFrame required")
    require(set(X.columns) <= set(config.CREDIT_NUMERIC + config.CREDIT_CATEGORICAL), "Predictor schema")
    if y is not None:
        require(isinstance(y, pd.Series) and X.index.equals(y.index) and y.isin([0, 1]).all(), "X/y alignment")
    if finite:
        require(np.isfinite(X[numeric_columns(X)].to_numpy(dtype=float)).all(), "Nonfinite numeric input")


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Resolve all pairs from the original pairwise-complete train matrices."""
    def fit(self, X, y=None):
        check_named(X, y)
        columns = numeric_columns(X)
        self.pearson_ = X[columns].corr(method="pearson")
        self.spearman_ = X[columns].corr(method="spearman")
        mean = self.spearman_.abs().where(~np.eye(len(columns), dtype=bool)).mean()
        dropped = set()
        for i, a in enumerate(columns):
            for b in columns[i + 1:]:
                if abs(self.pearson_.at[a, b]) > .9 or abs(self.spearman_.at[a, b]) > .9:
                    dropped.add(a if mean[a] > mean[b] else b)
        self.dropped_columns_ = [c for c in columns if c in dropped]
        self.feature_names_in_ = list(X.columns)
        self.fit_ids_ = X.index.tolist()
        return self

    def transform(self, X):
        check_named(X)
        require(list(X.columns) == self.feature_names_in_, "Correlation schema changed")
        return X.drop(columns=self.dropped_columns_).copy()


class NumericImputer(TransformerMixin, BaseEstimator):
    def __init__(self, method="mice"):
        self.method = method

    def fit(self, X, y=None):
        check_named(X, y)
        self.columns_ = numeric_columns(X)
        self.fit_ids_ = X.index.tolist()
        self.imputer_ = None
        if self.columns_:
            require(X[self.columns_].notna().any().all(), "All-missing training column")
            self.imputer_ = make_imputer(self.method)
            self.imputer_.fit(X[self.columns_])
        return self

    def transform(self, X):
        check_named(X)
        require(numeric_columns(X) == self.columns_, "Imputer schema changed")
        result = X.copy()
        if self.columns_:
            result[self.columns_] = self.imputer_.transform(X[self.columns_])
        check_named(result, finite=True)
        return result


class IQRCapping(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        check_named(X, y, finite=True)
        self.columns_ = numeric_columns(X)
        self.fit_ids_ = X.index.tolist()
        q = X[self.columns_].quantile([.25, .75], interpolation="linear")
        spread = q.loc[.75] - q.loc[.25]
        self.lower_ = q.loc[.25] - 1.5 * spread
        self.upper_ = q.loc[.75] + 1.5 * spread
        return self

    def transform(self, X):
        check_named(X, finite=True)
        result = X.copy()
        result[self.columns_] = X[self.columns_].clip(self.lower_, self.upper_, axis=1)
        return result


def remove_training_outliers(X, y):
    check_named(X, y, finite=True)
    columns = numeric_columns(X)
    keep = (IsolationForest(contamination=.01, random_state=42).fit_predict(X[columns]) != -1
            if columns else np.ones(len(X), dtype=bool))
    result, labels = X.loc[keep].copy(), y.loc[keep].copy()
    check_named(result, labels, finite=True)
    require(set(labels) == {0, 1}, "Removal lost a training class")
    return result, labels


def treatment_pipeline(treatment, imputer="mice"):
    require(treatment in config.PHASE4_TREATMENTS, "Unknown treatment")
    return Pipeline([
        ("correlation", CorrelationFilter()), ("imputer", NumericImputer(imputer)),
        ("treatment", IQRCapping() if treatment == "Capping" else
         FunctionSampler(func=remove_training_outliers, validate=False) if treatment == "Remove" else "passthrough"),
        ("preprocess", ColumnTransformer([
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)])),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))])


def select_treatment(cv, fast=False):
    require(set(cv.treatment) == set(config.PHASE4_TREATMENTS), "Incomplete treatments")
    scores = {}
    for name in config.PHASE4_TREATMENTS:
        rows = cv.loc[cv.treatment.eq(name)]
        require(len(rows) == 5 and set(rows.fold) == set(range(1, 6)), "Incomplete five-fold treatment")
        require(np.isfinite(rows.f1_macro).all(), "Invalid required F1")
        scores[name] = float(np.mean(rows.f1_macro.to_numpy(dtype=np.float64)))
    maximum = max(scores.values())
    eligible = [name for name in config.PHASE4_TREATMENTS if scores[name] >= maximum - .005]
    chosen = eligible[0]
    return pd.DataFrame([{"treatment": name, "mean_f1_macro": scores[name],
                          "std_f1_macro": float(cv.loc[cv.treatment.eq(name), "f1_macro"].std(ddof=1)),
                          "maximum_mean": maximum, "gap_to_maximum": maximum - scores[name],
                          "tolerance": .005, "within_tolerance": name in eligible,
                          "selected": name == chosen and not fast, "provisional_choice": name == chosen,
                          "accepted_full": not fast, "FAST": fast,
                          "rule": "unrounded_mean_ge_max_minus_0.005; Keep<Capping<Remove"}
                         for name in config.PHASE4_TREATMENTS])


def outlier_cache_read(base, identity, schema, rows):
    path = Path(base) / (fingerprint(identity) + ".csv")
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        require(meta["identity"] == identity and meta["status"] == "complete" and
                meta["sha256"] == sha256_file(path), "identity/status/checksum")
        frame = pd.read_csv(path, float_precision="round_trip")
        require(meta["columns"] == schema == frame.columns.tolist() and
                type(meta["rows"]) is int and meta["rows"] == len(frame) == rows, "schema/rows")
        require(isinstance(meta["details"], dict), "details")
        details = meta["details"]
        if "seconds" in details:
            require(type(details["seconds"]) in (int, float) and np.isfinite(details["seconds"]) and details["seconds"] >= 0,
                    "timing")
            require(type(details["warnings"]) is list and all(type(w) is dict and set(w) == {"category", "message"}
                    and all(type(v) is str for v in w.values()) for w in details["warnings"]), "warnings")
        if "row_id" in schema:
            require(frame.row_id.is_unique and np.isfinite(frame.row_id).all(), "row IDs")
        if "outlier" in schema:
            require(frame.outlier.isin([0, 1]).all(), "flags")
            require(set(details) == {"seconds", "warnings", "eps"}, "detector details")
            if identity.get("detector") == "DBSCAN":
                require(type(details["eps"]) in (int, float) and np.isfinite(details["eps"]) and details["eps"] > 0
                        and np.isfinite(frame.kdistance).all()
                        and details["eps"] == float(np.quantile(frame.kdistance, .99)), "DBSCAN distance/eps")
        elif "row_id" in schema:
            require(np.isfinite(frame.drop(columns="row_id").to_numpy(dtype=float)).all(), "common space values")
        if "f1_macro" in schema:
            require(np.isfinite(frame.f1_macro).all() and frame.f1_macro.between(0, 1).all(), "F1")
            require(frame.fold.iloc[0] == identity["fold"] and frame.treatment.iloc[0] == identity["treatment"], "fold/treatment")
            require(frame.predicted_rows.iloc[0] == frame.validation_rows.iloc[0] > 0 and
                    frame.remaining_class_0.iloc[0] > 0 and frame.remaining_class_1.iloc[0] > 0 and
                    frame.remaining_class_0.iloc[0] + frame.remaining_class_1.iloc[0] + frame.removed_rows.iloc[0] == frame.train_rows.iloc[0], "row/class counts")
            prediction = Path(base).parent / "predictions" / (fingerprint(identity) + ".csv")
            require(sha256_file(prediction) == details["prediction_sha256"], "prediction checksum")
        return frame, meta["details"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        if path.exists() or path.with_suffix(".meta.json").exists():
            print("Invalid Section 4.4 cache; recomputing:", path.name)
        return None


def outlier_cache_write(base, identity, frame, details):
    path = Path(base) / (fingerprint(identity) + ".csv")
    write_csv(path, frame)
    write_json(path.with_suffix(".meta.json"), {"identity": identity, "status": "complete",
               "sha256": sha256_file(path), "columns": frame.columns.tolist(), "rows": len(frame),
               "details": details})


def jaccard_tables(flags):
    names = list(flags.columns)
    similarity, bounds = pd.DataFrame(index=names, columns=names, dtype=float), pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            union, largest = (flags[a] | flags[b]).sum(), max(flags[a].sum(), flags[b].sum())
            similarity.at[a, b] = (flags[a] & flags[b]).sum() / union if union else np.nan
            bounds.at[a, b] = min(flags[a].sum(), flags[b].sum()) / largest if largest else np.nan
    return similarity, bounds


def removal_ks(C, flags):
    records = []
    for name in flags:
        keep, pi = ~flags[name], float(flags[name].mean())
        for feature in C:
            reason = "no removal" if pi == 0 else "all rows removed" if pi == 1 else ""
            D, p = (np.nan, np.nan) if reason else ks_2samp(C[feature], C.loc[keep, feature])
            records.append({"detector": name, "feature": feature, "D": D, "p_value": p,
                            "pi": pi, "D_over_pi": D / pi if not reason else np.nan,
                            "before_rows": len(C), "after_rows": int(keep.sum()), "undefined_reason": reason})
    result = pd.DataFrame(records)
    valid = result.p_value.notna()
    result["p_bh_63"] = np.nan
    # Retain the full planned family when tests are undefined: placeholders p=1
    # enter BH, then undefined rows are restored to NaN with explicit reasons.
    adjusted = multipletests(result.p_value.fillna(1.), method="fdr_bh")[1]
    result.loc[valid, "p_bh_63"] = adjusted[valid]
    result["planned_family_size"] = len(result)
    return result


def _capture_warnings(action):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = action()
    records = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
    for record in records:
        print(record["category"] + ": " + record["message"])
    return value, records


def run_outlier_review(fast=None, use_cache=True):
    started = time.perf_counter()
    fast = config.PHASE4_FAST if fast is None else fast
    require(type(fast) is bool, "FAST must be bool")
    prerequisite = imputation_prerequisite(False)
    imputer = prerequisite["selection"].selected_imputer.iloc[0]
    require(imputer == "mice", "Accepted imputer changed")
    frame, folds = load_development()
    if fast:
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
    base = config.PROCESSED_DIR / ("fast" if fast else "full") / "phase4/outlier"
    base.mkdir(parents=True, exist_ok=True)
    sample = pd.DataFrame({"row_id": frame.index, "validation_fold": folds.to_numpy()})
    write_csv(base / "sample_ids.csv", sample)
    identity = parameter_metadata({"step": "4.4", "FAST": fast, "design": config.PHASE4_OUTLIER_DESIGN,
        "input_design": "V3.2", "SEED": 42, "source": source_contract(config.ROOT),
        "dependencies": {name: canonical_text_sha256(config.ROOT / name) for name in
                         ("data/processed/full/credit_development.csv", "data/processed/credit_cv_folds.csv",
                          "data/processed/credit_split.csv", "results/tabular_imputation_selection.csv")},
        "sample": fingerprint(sample.to_dict("list")), "features": list(config.CREDIT_NUMERIC + config.CREDIT_CATEGORICAL),
        "imputer": imputer, "implementation": fingerprint([ast.dump(node) for node in
            ast.parse(Path(__file__).read_text(encoding="utf-8")).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name not in ("run_outlier_verification", "verify_notebook_and_book", "run_checkpoint_verification")]),
        "environment": {p: importlib.metadata.version(p) for p in
                        ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "imbalanced-learn")},
        "python": platform.python_version(), "threads": {n: os.environ[n] for n in THREAD_ENV}})
    # Descriptive branch: all seven numeric features, no CorrelationFilter or y.
    t = time.perf_counter()
    numeric = frame[list(config.CREDIT_NUMERIC)]
    def common_space():
        fitted = make_imputer(imputer).fit(numeric)
        filled = fitted.transform(numeric)
        return pd.DataFrame(StandardScaler().fit_transform(filled), index=numeric.index, columns=numeric.columns)
    common_identity = {**identity, "branch": "common_space", "parameters": parameter_metadata(make_imputer(imputer).get_params()),
                       "scaler": StandardScaler().get_params()}
    common_cached = outlier_cache_read(base / "common", common_identity, ["row_id", *numeric.columns], len(numeric)) if use_cache else None
    if common_cached:
        common_payload, common_details = common_cached
        require(common_payload.row_id.tolist() == numeric.index.tolist(), "Common-space IDs")
        C = common_payload.set_index("row_id")
        common_warnings = common_details["warnings"]
    else:
        C, common_warnings = _capture_warnings(common_space)
        common_details = {"warnings": common_warnings, "seconds": time.perf_counter() - t}
        outlier_cache_write(base / "common", common_identity, C.reset_index(), common_details)
    require(np.isfinite(C.to_numpy()).all(), "Nonfinite common space")
    diagnostics = [{"branch": "description", "item": "common_space", "seconds": common_details["seconds"],
                    "warnings": json.dumps(common_warnings), "details": json.dumps({
                        "rows": len(C), "dimensions": C.shape[1], "duplicate_rows_beyond_first": int(C.duplicated().sum()),
                        "rows_in_duplicate_groups": int(C.duplicated(keep=False).sum()),
                        "unique_points": len(C.drop_duplicates())})}]
    flags, rates, attempts = pd.DataFrame(index=C.index), [], []
    kdistance, eps = None, None
    for name in config.PHASE4_OUTLIER_METHODS:
        t = time.perf_counter()
        estimator = (IsolationForest(contamination=float(name.split("-")[1]), random_state=42) if name.startswith("IF-") else
                     LocalOutlierFactor(n_neighbors=int(name.split("-")[1]), contamination="auto") if name.startswith("LOF-") else
                     DBSCAN(min_samples=14) if name == "DBSCAN" else None)
        params = estimator.get_params() if estimator is not None else {"factor": 1.5, "quantile": "linear"} if name == "IQR" else {"threshold": 3., "ddof": 0}
        item = parameter_metadata({**identity, "branch": "descriptive", "detector": name, "parameters": params,
                                  "space_hash": fingerprint(C.to_dict("split")),
                                  "dbscan_eps_rule": "linear quantile 0.99 of explicit kneighbors(C)[:,13]"})
        schema = ["row_id", "outlier", "kdistance"]
        cached = outlier_cache_read(base / "descriptive", item, schema, len(C)) if use_cache else None
        if cached:
            payload, details = cached
            require(payload.row_id.tolist() == C.index.tolist() and payload.outlier.isin([0, 1]).all(), "Cached detector alignment/flags")
        else:
            def detect():
                distance = np.full(len(C), np.nan)
                effective_eps = None
                if name == "IQR":
                    q = C.quantile([.25, .75]); spread = q.loc[.75] - q.loc[.25]
                    mask = ((C < q.loc[.25] - 1.5 * spread) | (C > q.loc[.75] + 1.5 * spread)).any(axis=1).to_numpy()
                elif name == "Z-score":
                    sd = C.std(ddof=0).replace(0, np.nan)
                    mask = ((C - C.mean()).div(sd).abs() > 3).any(axis=1).to_numpy()
                elif name == "DBSCAN":
                    distance = NearestNeighbors(n_neighbors=14).fit(C).kneighbors(C)[0][:, 13]
                    effective_eps = float(np.quantile(distance, .99, method="linear"))
                    require(effective_eps > 0, "DBSCAN eps nonpositive")
                    mask = DBSCAN(eps=effective_eps, min_samples=14).fit_predict(C) == -1
                else:
                    mask = estimator.fit_predict(C) == -1
                return mask, distance, effective_eps
            (mask, distance, effective_eps), caught = _capture_warnings(detect)
            payload = pd.DataFrame({"row_id": C.index, "outlier": np.asarray(mask, dtype=int), "kdistance": distance})
            details = {"seconds": time.perf_counter() - t, "warnings": caught, "eps": effective_eps}
            outlier_cache_write(base / "descriptive", item, payload, details)
        for w in details["warnings"] if cached else []:
            print("cached", w)
        flags[name] = payload.outlier.to_numpy(dtype=bool)
        if name == "DBSCAN":
            kdistance, eps = payload.kdistance.to_numpy(), details["eps"]
            require(np.isfinite(kdistance).all() and eps > 0 and eps == float(np.quantile(kdistance, .99)), "Cached eps")
        rates.append({"detector": name, "rows": len(C), "outliers": int(flags[name].sum()),
                      "rate": float(flags[name].mean()), "compute_seconds": details["seconds"],
                      "warning_count": len(details["warnings"]), "eps": details["eps"]})
        diagnostics.append({"branch": "description", "item": name, "seconds": details["seconds"],
                            "warnings": json.dumps(details["warnings"]), "details": json.dumps(item["parameters"])})
        attempts.append({"branch": "description", "item": name, "cache_hit": bool(cached), "key": fingerprint(item)})
        print(f"{'SMOKE' if fast else 'FULL'} {name}: {rates[-1]['outliers']}/{len(C)}; cache={bool(cached)}", flush=True)
    jaccard, bounds = jaccard_tables(flags)
    ks = removal_ks(C, flags)
    cv_records = []
    X, y = frame.drop(columns=config.CREDIT_TARGET), frame[config.CREDIT_TARGET]
    for treatment in config.PHASE4_TREATMENTS:
        for fold, train, validation in iter_manifest_folds(X, folds):
            pipeline = treatment_pipeline(treatment, imputer)
            params = {name: parameter_metadata(estimator.get_params(deep=False))
                      for name, estimator in pipeline.steps if estimator != "passthrough" and name != "preprocess"}
            # FunctionSampler's func is represented by its stable source name.
            if "treatment" in params and "func" in params["treatment"]:
                params["treatment"]["func"] = "remove_training_outliers"
            encoder_params = OneHotEncoder(handle_unknown="ignore").get_params()
            encoder_params["dtype"] = "numpy.float64"
            params["preprocess"] = {"numeric": StandardScaler().get_params(), "categorical": encoder_params}
            item = parameter_metadata({**identity, "branch": "treatment_cv", "treatment": treatment, "fold": fold,
                    "parameters": params, "train_ids": fingerprint(train.index.tolist()),
                    "validation_ids": fingerprint(validation.index.tolist())})
            schema = ["treatment", "fold", "f1_macro", "train_rows", "validation_rows", "predicted_rows",
                      "removed_rows", "remaining_class_0", "remaining_class_1", "capped_train_cells", "capped_validation_cells",
                      "numeric_columns", "categorical_columns", "dropped_columns", "compute_seconds", "warning_count", "warnings"]
            cached = outlier_cache_read(base / "cv", item, schema, 1) if use_cache else None
            if cached:
                table, detail = cached
                record = table.iloc[0].to_dict()
                require(record["treatment"] == treatment and record["fold"] == fold and
                        np.isfinite(record["f1_macro"]) and 0 <= record["f1_macro"] <= 1 and
                        record["train_rows"] == len(train) and record["validation_rows"] == record["predicted_rows"] == len(validation), "CV cache scores/counts")
            else:
                t = time.perf_counter()
                def fit_and_score():
                    pipeline.fit(train, y.loc[train.index])
                    prediction = pipeline.predict(validation)
                    require(len(prediction) == len(validation) and np.isfinite(prediction).all(), "Validation row preservation")
                    probability = pipeline.predict_proba(validation)[:, 1]
                    require(np.isfinite(probability).all(), "Nonfinite probabilities")
                    return prediction, probability
                (prediction, probability), caught = _capture_warnings(fit_and_score)
                corr, imp = pipeline.named_steps["correlation"], pipeline.named_steps["imputer"]
                require(corr.fit_ids_ == imp.fit_ids_ == train.index.tolist(), "Fold-local fitting")
                a, b = imp.transform(corr.transform(train)), imp.transform(corr.transform(validation))
                check_named(a, y.loc[a.index], finite=True)
                remaining, labels, cap_train, cap_val = a, y.loc[a.index], 0, 0
                if treatment == "Remove":
                    # Reapply the same deterministic sampler solely for diagnostics.
                    remaining, labels = remove_training_outliers(a, labels)
                elif treatment == "Capping":
                    cap = pipeline.named_steps["treatment"]
                    require(cap.fit_ids_ == train.index.tolist(), "Capping train IDs")
                    cap_train = int((cap.transform(a)[numeric_columns(a)] != a[numeric_columns(a)]).sum().sum())
                    cap_val = int((cap.transform(b)[numeric_columns(b)] != b[numeric_columns(b)]).sum().sum())
                require(pipeline.named_steps["classifier"].n_features_in_ >= 1, "Empty classifier matrix")
                record = dict(zip(schema, [treatment, fold, float(f1_score(y.loc[validation.index], prediction, average="macro", zero_division=0)),
                    len(train), len(validation), len(prediction), len(a) - len(remaining), int(labels.eq(0).sum()), int(labels.eq(1).sum()),
                    cap_train, cap_val, json.dumps(numeric_columns(a)), json.dumps(categorical_columns(a)),
                    json.dumps(corr.dropped_columns_), time.perf_counter() - t, len(caught), json.dumps(caught)]))
                trace = pd.DataFrame({"row_id": validation.index, "truth": y.loc[validation.index].to_numpy(), "prediction": prediction, "probability": probability})
                write_csv(base / "predictions" / (fingerprint(item) + ".csv"), trace)
                detail = {"train_ids_hash": fingerprint(train.index.tolist()), "retained_ids_hash": fingerprint(remaining.index.tolist()),
                          "validation_ids_hash": fingerprint(validation.index.tolist()), "prediction_sha256": sha256_file(base / "predictions" / (fingerprint(item) + ".csv"))}
                outlier_cache_write(base / "cv", item, pd.DataFrame([record], columns=schema), detail)
            trace_path = base / "predictions" / (fingerprint(item) + ".csv")
            require(sha256_file(trace_path) == detail["prediction_sha256"], "CV prediction checksum")
            trace = pd.read_csv(trace_path, float_precision="round_trip")
            require(trace.row_id.tolist() == validation.index.tolist() and np.array_equal(trace.truth, y.loc[validation.index]) and
                    float(f1_score(trace.truth, trace.prediction, average="macro", zero_division=0)) == record["f1_macro"], "Independent F1/alignment")
            cv_records.append(record)
            diagnostics.append({"branch": "treatment_cv", "item": f"{treatment}/{fold}", "seconds": record["compute_seconds"],
                                "warnings": record["warnings"], "details": json.dumps(detail, sort_keys=True)})
            attempts.append({"branch": "treatment_cv", "item": f"{treatment}/{fold}", "cache_hit": bool(cached), "key": fingerprint(item)})
            print(f"{'SMOKE' if fast else 'FULL'} {treatment}/{fold}: F1={record['f1_macro']:.12g}, removed={record['removed_rows']}, cache={bool(cached)}", flush=True)
    cv = pd.DataFrame(cv_records)
    selection = select_treatment(cv, fast)
    tables = {"rates": pd.DataFrame(rates), "jaccard": jaccard.rename_axis("detector").reset_index(),
              "jaccard_bounds": bounds.rename_axis("detector").reset_index(), "ks": ks, "cv": cv,
              "diagnostics": pd.DataFrame(diagnostics), "selection": selection}
    out = base if fast else config.RESULTS_DIR
    for name, table in tables.items():
        path = out / f"tabular_outlier_{name}.csv"
        payload = table.to_csv(index=False, lineterminator="\n").encode()
        if not path.exists() or path.read_bytes() != payload:
            atomic_bytes(path, payload)
    elapsed = time.perf_counter() - started
    write_json(base / "run.json", {"identity": identity, "attempts": attempts, "elapsed_seconds": elapsed,
               "accepted_full": not fast, "selected_treatment": selection.loc[selection.selected, "treatment"].tolist()})
    print(selection.to_string(index=False))
    print(f"Section 4.4 invocation seconds={elapsed:.3f}")
    return {**tables, "C": C, "flags": flags, "kdistance": kdistance, "eps": eps,
            "elapsed_seconds": elapsed, "attempts": attempts}


def run_outlier_verification(full=True, inherited=True):
    """Checkpoint 4A.2 acceptance, preserving all accepted verifier rows."""
    from unittest import mock
    base = config.PROCESSED_DIR / "full/phase4/outlier"
    base.mkdir(parents=True, exist_ok=True)
    records = []
    accepted_path = config.RESULTS_DIR / "tabular_phase4_verification.csv"
    accepted = pd.read_csv(accepted_path, float_precision="round_trip")
    accepted = accepted.loc[~accepted.check.str.startswith("4A2_")]

    def check(name, action, evidence):
        start = time.perf_counter()
        action()
        records.append({"check": "4A2_" + name, "status": "PASS", "seconds": time.perf_counter() - start,
                        "evidence": evidence})
        write_csv(accepted_path, pd.concat([accepted, pd.DataFrame(records)], ignore_index=True))
        print("PASS 4A2_" + name, flush=True)

    def rejects(action):
        try:
            action()
        except (ValueError, OSError):
            return
        raise AssertionError("Expected rejection")

    def arithmetic():
        flags = pd.DataFrame({"a": [True, True, False, False], "b": [False, True, True, False],
                              "empty": [False] * 4, "all": [True] * 4})
        j, bound = jaccard_tables(flags)
        require(j.at["a", "b"] == 1 / 3 and bound.at["a", "b"] == 1 and
                bound.at["a", "all"] == .5 and np.isnan(j.at["empty", "empty"]), "Jaccard arithmetic")
        C = pd.DataFrame({"x": [0., 1., 2., 3.]})
        ks = removal_ks(C, flags)
        require(ks.loc[ks.detector.eq("a"), "D"].iloc[0] == .5 and
                ks.loc[ks.detector.isin(["all", "empty"]), "D"].isna().all(), "Nested KS arithmetic/undefined")
        require((ks.D.dropna() <= ks.loc[ks.D.notna(), "pi"] + 1e-14).all(), "KS bound")
        def score_table(values):
            return pd.DataFrame([{"treatment": name, "fold": f, "f1_macro": value}
                for name, value in zip(config.PHASE4_TREATMENTS, values) for f in range(1, 6)])
        def winner(values):
            table = select_treatment(score_table(values))
            return table.loc[table.selected, "treatment"].iloc[0]
        require(winner([.8, .804, .805]) == "Keep", "Inclusive tolerance")
        require(winner([.799, .804, .805]) == "Capping", "Simplicity order")
        require(winner([.79, .79, .805]) == "Remove", "Maximum")
        require(winner([.8, .8, .8]) == "Keep", "Exact tie")
        threshold = float(np.float64(.805) - np.float64(.005))
        require(winner([threshold, .805, .805]) == "Keep", "Unrounded boundary inclusion")
        require(winner([float(np.nextafter(threshold, -np.inf)), .805, .805]) == "Capping", "Unrounded nextafter boundary exclusion")
        rejects(lambda: select_treatment(score_table([.8, .8, .8]).iloc[:-1]))
        require(not select_treatment(score_table([.8, .8, .8]), fast=True).selected.any(), "Smoke accepted selection")
        X = pd.DataFrame({config.CREDIT_NUMERIC[0]: [0., 1., 2., 3., 100.],
                          config.CREDIT_NUMERIC[1]: [2.] * 5}, index=range(5))
        cap = IQRCapping().fit(X)
        require(cap.lower_.iloc[0] == -2. and cap.upper_.iloc[0] == 6. and cap.transform(X).iloc[-1, 0] == 6., "Linear IQR fences")
        z = ((X - X.mean()).div(X.std(ddof=0).replace(0, np.nan)).abs() > 3)
        require(not z.iloc[:, 1].any(), "Constant z-score")
        distance = NearestNeighbors(n_neighbors=14).fit(np.arange(20.).reshape(-1, 1)).kneighbors(np.arange(20.).reshape(-1, 1))[0]
        require(distance[0, 0] == 0. and distance[0, 13] == 13., "Explicit self-inclusive 14th distance")
        zeros = np.zeros((20, 7))
        eps = float(np.quantile(NearestNeighbors(n_neighbors=14).fit(zeros).kneighbors(zeros)[0][:, 13], .99))
        rejects(lambda: require(eps > 0, "DBSCAN eps nonpositive"))
    check("mathematical_edge_selection", arithmetic, "Independent Jaccard/size bounds, nested KS, undefined sets, IQR, constant Z, explicit 14-neighbor self query; unrounded inclusive tolerance and smoke exclusion")

    def leakage():
        frame, folds = load_development()
        ids = make_sample_ids(frame, folds)
        X = frame.loc[ids].drop(columns=config.CREDIT_TARGET)
        y = frame.loc[ids, config.CREDIT_TARGET]
        train = X.loc[folds.loc[ids].ne(1)]
        val = X.loc[folds.loc[ids].eq(1)]
        changed = val.copy()
        changed.loc[:, numeric_columns(changed)] = 1e9
        changed.loc[:, categorical_columns(changed)] = "UNSEEN"
        for name in config.PHASE4_TREATMENTS:
            pipeline = treatment_pipeline(name)
            pipeline.fit(train, y.loc[train.index])
            a = pipeline.predict(val)
            before = pipeline.named_steps["classifier"].coef_.copy()
            b = pipeline.predict(changed)
            require(len(a) == len(b) == len(val), "Validation rows removed")
            np.testing.assert_array_equal(before, pipeline.named_steps["classifier"].coef_)
            for step in ("correlation", "imputer") + (("treatment",) if name == "Capping" else ()):
                require(pipeline.named_steps[step].fit_ids_ == train.index.tolist(), "Validation entered fit")
            corr = pipeline.named_steps["correlation"]
            mean = corr.spearman_.abs().where(~np.eye(len(corr.spearman_), dtype=bool)).mean()
            expected = set()
            columns = list(corr.spearman_.columns)
            for i, a in enumerate(columns):
                for b in columns[i+1:]:
                    if max(abs(corr.pearson_.at[a, b]), abs(corr.spearman_.at[a, b])) > .9:
                        expected.add(a if mean[a] > mean[b] else b)
            require(set(corr.dropped_columns_) == expected, "Original-matrix correlation rule")
        cat = train[categorical_columns(train)]
        for name in config.PHASE4_TREATMENTS:
            pipeline = treatment_pipeline(name).fit(cat, y.loc[cat.index])
            require(len(pipeline.predict(val[cat.columns])) == len(val), "Empty numeric branch")
        numeric = train[numeric_columns(train)]
        require(len(treatment_pipeline("Keep").fit(numeric, y.loc[numeric.index]).predict(val[numeric.columns])) == len(val), "Empty categorical branch")
        rejects(lambda: check_named(train, y.loc[train.index].iloc[::-1]))
    check("leakage_alignment_dynamic_branches", leakage, "Extreme/unseen validation perturbation cannot change fitted state; train-ID traces; validation keeps every row; original correlation matrix; numeric/categorical empty branches; misalignment rejection")

    def cache_cases():
        folder = base / "verification_cache"
        identity = {"FAST": True, "source": "a", "fold": 1, "upstream": "mice", "seed": 42}
        table = pd.DataFrame({"row_id": [1, 2], "outlier": [0, 1], "kdistance": [1., 2.]})
        schema = table.columns.tolist()
        details = {"seconds": 1., "warnings": [], "eps": 2.}
        outlier_cache_write(folder, identity, table, details)
        require(outlier_cache_read(folder, identity, schema, 2) is not None, "Good cache miss")
        path = folder / (fingerprint(identity) + ".csv")
        sidecar = path.with_suffix(".meta.json")
        good = json.loads(sidecar.read_text())
        for bad in (None, [], {}, {**good, "status": "partial"}, {**good, "rows": True},
                    {**good, "columns": ["bad"]}, {**good, "details": None},
                    {**good, "details": {"seconds": -1, "warnings": []}}):
            atomic_bytes(sidecar, json.dumps(bad).encode())
            require(outlier_cache_read(folder, identity, schema, 2) is None, "Malformed cache accepted")
        for key in identity:
            require(outlier_cache_read(folder, {**identity, key: "changed"}, schema, 2) is None, "Dependency change reused cache")
        outlier_cache_write(folder, identity, table, details)
        atomic_bytes(path, b"corruption")
        require(outlier_cache_read(folder, identity, schema, 2) is None, "Corruption accepted")
    check("cache_metadata_dependencies_corruption", cache_cases, "Checksum, metadata roots/types/schema/status, incomplete writes, mode/source/fold/upstream/seed invalidation")

    if inherited:
        original_write = write_csv
        def redirected(path, frame):
            return original_write(base / "inherited_verification.csv" if Path(path) == accepted_path else path, frame)
        with mock.patch.object(sys.modules[__name__], "write_csv", redirected):
            inherited_results = run_checkpoint_verification(full=False)
        check("inherited_recovery", lambda: require(inherited_results.status.eq("PASS").all(), "Inherited failure"),
              "Retained 4A.1 verifier rerun: staged missing/corrupt recovery, LF/CRLF simulation, cold-clone simulated transport, raw integrity, imputation smoke/cache; accepted evidence redirected and preserved")

    first, second = run_outlier_review(True, use_cache=False), run_outlier_review(True, use_cache=False)
    def smoke_equal():
        for name in ("rates", "cv", "diagnostics", "jaccard", "jaccard_bounds", "ks", "selection"):
            columns = [c for c in first[name] if c not in ("seconds", "compute_seconds")]
            pd.testing.assert_frame_equal(first[name][columns], second[name][columns], check_exact=True)
        pd.testing.assert_frame_equal(first["flags"], second["flags"], check_exact=True)
        require(not second["selection"].selected.any(), "Smoke selected")
    check("uncached_smoke_determinism", smoke_equal, "Two independent 2,000-row runs, nine configurations and all 15 treatment-folds; exact science equality; original restricted manifest; provisional only")
    smoke_base = config.PROCESSED_DIR / "fast/phase4/outlier"
    attempt = next(a for a in second["attempts"] if a["branch"] == "treatment_cv")
    atomic_bytes(smoke_base / "cv" / (attempt["key"] + ".meta.json"), b"null")
    third = run_outlier_review(True)
    check("smoke_cache_recompute", lambda: require(sum(a["cache_hit"] for a in third["attempts"]) == 23, "Expected 23 hits"),
          "One malformed CV sidecar recomputed; other eight/nine descriptive and fourteen CV items reused (24 total items)")

    if full:
        result = run_outlier_review(False)
        def full_arithmetic():
            require(len(result["ks"]) == 63 and len(result["rates"]) == 9 and len(result["cv"]) == 15, "Missing configurations/tests")
            require((result["ks"].D <= result["ks"].pi + 1e-12).all(), "Nested D > pi")
            require(np.nanmax(result["jaccard"].iloc[:, 1:].to_numpy() - result["jaccard_bounds"].iloc[:, 1:].to_numpy()) <= 1e-12, "Jaccard > size bound")
            for attempt in result["attempts"]:
                if attempt["branch"] != "treatment_cv":
                    continue
                trace = pd.read_csv(base / "predictions" / (attempt["key"] + ".csv"))
                scores = []
                for label in (0, 1):
                    tp = ((trace.truth == label) & (trace.prediction == label)).sum()
                    fp = ((trace.truth != label) & (trace.prediction == label)).sum()
                    fn = ((trace.truth == label) & (trace.prediction != label)).sum()
                    scores.append(2 * tp / (2 * tp + fp + fn))
                name, fold = attempt["item"].split("/")
                actual = result["cv"].loc[result["cv"].treatment.eq(name) & result["cv"].fold.eq(int(fold)), "f1_macro"].iloc[0]
                require(abs(np.mean(scores) - actual) < 1e-15, "Independent confusion-count F1")
        check("full_detection_cv_arithmetic", full_arithmetic, "25,931 rows; nine detectors; 63 KS/BH; 15 manifest-fold scores independently reconstructed from confusion counts; nested and size bounds")
        check("fresh_kernels_book_diff", lambda: verify_notebook_and_book(base / "build_verification"),
              "Two fresh full kernels; original and checkpoint TOCs; warnings-as-errors builds; git diff --check")

    def preservation():
        before = json.loads((base / "preservation_before.json").read_text())
        for name, metadata in before.items():
            if name.replace("\\", "/") == "results/tabular_phase4_verification.csv":
                continue
            path = config.ROOT / name
            require(sha256_file(path) == metadata["sha256"] and path.stat().st_mtime_ns == metadata["mtime_ns"], "Accepted artifact changed: " + name)
        # These accepted ignored artifacts predate the initial task snapshot;
        # their scientific hashes are independently fixed by the accepted code.
        phase4 = base.parent
        for name, expected in (("mask.csv", config.PHASE4_ACCEPTED_SCIENCE["mask_sha256"]),
                               ("sample_ids.csv", config.PHASE4_ACCEPTED_SCIENCE["sample_sha256"])):
            path = phase4 / name
            require(sha256_file(path) == expected and path.stat().st_mtime_ns <= (base / "preservation_before.json").stat().st_mtime_ns,
                    "Accepted 4A.1 mask/sample changed")
        require((phase4 / "run.json").stat().st_mtime_ns <= (base / "preservation_before.json").stat().st_mtime_ns,
                "Accepted 4A.1 run record rewritten")
        current = pd.read_csv(accepted_path, float_precision="round_trip")
        pd.testing.assert_frame_equal(current.iloc[:len(accepted)].reset_index(drop=True), accepted.reset_index(drop=True), check_exact=True)
    check("accepted_artifact_preservation", preservation, "Original 71-entry snapshot: 70 files byte/mtime identical; original eleven verification rows retained verbatim in values and order; accepted 4A.1 mask/sample hashes exact and original mtimes predate task; run record not rewritten")
    return pd.DataFrame(records)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--outlier", action="store_true", help="Section 4.4 only")
    arguments = parser.parse_args()
    if arguments.outlier and arguments.verify:
        run_outlier_verification(full=arguments.full)
    elif arguments.outlier:
        run_outlier_review(fast=False, use_cache=not arguments.full)
    elif arguments.verify:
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
