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


class SafetyContractViolation(ValueError):
    """Leakage, alignment, integrity or infrastructure contract: always fatal."""


class CandidateFailure(ValueError):
    """An eligible estimator-specific fit/predict or nonfinite-score failure."""


def require(condition, message):
    if not condition:
        raise SafetyContractViolation(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()



def blas_runtime():
    """Identify the active NumPy AND SciPy OpenBLAS kernels, not just an env var.

    Runtime API: OpenBLAS USAGE.md (openblas_get_corename/get_config).
    Paths are intentionally omitted from published notebook output/cache identity.
    Changing an environment variable after BLAS initialization cannot fake a core.
    """
    import ctypes
    import scipy.linalg
    if not hasattr(blas_runtime, "_libraries"):
        np.dot(np.ones((2, 2)), np.ones((2, 2)))
        scipy.linalg.blas.dgemm(1., np.ones((2, 2)), np.ones((2, 2)))
        libraries = []
        for package in (np, scipy):
            directory = Path(package.__file__).parent.parent / (package.__name__ + ".libs")
            paths = sorted(p for p in directory.glob("*openblas*") if p.suffix in (".dll", ".so", ".dylib"))
            require(bool(paths), "Cannot identify pinned " + package.__name__ + " OpenBLAS runtime")
            for path in paths:
                library = ctypes.CDLL(str(path))
                def query(stem, text=False):
                    function = next((getattr(library, prefix + stem + suffix)
                                     for prefix in ("", "scipy_") for suffix in ("", "64_", "_")
                                     if hasattr(library, prefix + stem + suffix)), None)
                    require(function is not None, "Missing OpenBLAS runtime API: " + stem)
                    function.restype = ctypes.c_char_p if text else ctypes.c_int
                    return function().decode("ascii") if text else int(function())
                libraries.append({"package": package.__name__, "library_sha256": sha256_file(path),
                                  "core": query("openblas_get_corename", True),
                                  "configuration": query("openblas_get_config", True),
                                  "threads": query("openblas_get_num_threads")})
        blas_runtime._libraries = libraries
    libraries = blas_runtime._libraries
    requested = os.environ.get("OPENBLAS_CORETYPE", "")
    expected = os.environ.get("PHASE4_EXPECTED_CORETYPE", "")
    require(all(item["threads"] == 1 for item in libraries), "Reference BLAS single-thread contract")
    if requested:
        require(all(item["core"].casefold() == requested.casefold() for item in libraries), "Requested OpenBLAS core is not actually active")
    if expected.casefold() == "default":
        require(not requested, "Default verification must unset OPENBLAS_CORETYPE")
    elif expected:
        require(requested.casefold() == expected.casefold() and
                all(item["core"].casefold() == expected.casefold() for item in libraries), "Expected OpenBLAS kernel is not active")
    return {"requested_core": requested or "automatic", "libraries": libraries}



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
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.05 * (attempt + 1))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, frame):
    path = Path(path)
    if path.name in config.PHASE4_SCIENTIFIC_RESULTS:
        if path.parent.resolve() == config.RESULTS_DIR.resolve():
            # Accepted references are immutable, including their timing bytes.
            validate_scientific_frame(path.name, frame, exact=True)
            require(path.is_file(), "Accepted reference missing; restore it from Git")
            validate_scientific_frame(path.name, pd.read_csv(path, float_precision="round_trip"), exact=True)
            return
        if path.parent.resolve() == generated_results_dir().resolve():
            validate_scientific_frame(path.name, frame, exact=False)
            if path.name == "tabular_outlier_selection.csv":
                verify_treatment_result_pair(path.parent, frame)
    payload = frame.to_csv(index=False, lineterminator="\n").encode()
    if not path.exists() or path.read_bytes() != payload:
        atomic_bytes(path, payload)


def generated_results_dir():
    return config.PROCESSED_DIR / "full/phase4" / config.PHASE4_GENERATED_RESULTS


def validate_scientific_frame(name, frame, exact=False):
    """Shared writer/identity policy: strict schema; no implicit tolerance."""
    require(name in config.PHASE4_SCIENTIFIC_RESULTS, "Unknown scientific result: " + name)
    columns = [c for c in frame if c not in config.PHASE4_TIMING_FIELDS]
    expected = config.PHASE4_SCIENTIFIC_RESULTS[name]["columns"]
    extension = {"tabular_outlier_cv.csv": ["status", "reason"],
                 "tabular_outlier_selection.csv": ["eligible", "exclusion_reason"]}.get(name)
    # Failure-aware schemas are explicit regenerated evidence, never a relaxed
    # interpretation of an immutable canonical reference.
    extended = not exact and extension is not None and columns == expected + extension
    require(columns == expected or extended, "Scientific schema changed: " + name)
    if name == "tabular_outlier_cv.csv":
        summary = candidate_fold_summary(frame, "treatment", config.PHASE4_TREATMENTS, "Keep")
        require(extended == (not summary.eligible.all()), "Treatment CV failure schema/outcomes mismatch")
    elif name == "tabular_outlier_selection.csv":
        require(frame.treatment.tolist() == list(config.PHASE4_TREATMENTS), "Treatment selection order/completeness")
        eligible = frame.eligible if extended else pd.Series(True, index=frame.index)
        reasons = frame.exclusion_reason.fillna("") if extended else pd.Series("", index=frame.index)
        require(eligible.isin([True, False]).all() and (not extended or not eligible.all()), "Selection eligibility schema")
        require(all((np.isfinite(m) and 0 <= m <= 1 and np.isfinite(s) and s >= 0 and reason == "") if ok else
                    (pd.isna(m) and pd.isna(s) and isinstance(reason, str) and bool(reason.strip()))
                    for m, s, ok, reason in zip(frame.mean_f1_macro, frame.std_f1_macro, eligible, reasons)),
                "Selection exclusion/score contract")
        summary = pd.DataFrame({"candidate": frame.treatment, "mean": frame.mean_f1_macro,
                                "std": frame.std_f1_macro, "eligible": eligible, "reason": reasons})
        require(frame.FAST.isin([True, False]).all() and frame.FAST.nunique() == 1, "Selection mode")
        require(scientific_digest(frame) == scientific_digest(treatment_selection_from_summary(summary, bool(frame.FAST.iloc[0]))),
                "Treatment selection arithmetic/flags")
    if exact:
        require(scientific_digest(frame) == config.PHASE4_SCIENTIFIC_RESULTS[name]["sha256"],
                "Exact scientific verification differs: " + name)
    return scientific_digest(frame)


def scientific_digest(frame):
    """Exact scientific content; ignore ONLY the explicitly registered timings.

    Normalize CSV missing values, numeric dtypes and embedded JSON key order,
    without rounding scores, dropping warnings or relaxing cache checksums.
    """
    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if value is None or isinstance(value, str) and value == "" or not isinstance(value, (str, dict, list)) and pd.isna(value):
            return None
        if isinstance(value, (int, float, np.number)):
            return float(value)
        if isinstance(value, str) and value[:1] in ("{", "["):
            try:
                return normalize(json.loads(value))
            except (ValueError, TypeError):
                pass
        return value
    scientific = frame.drop(columns=[c for c in config.PHASE4_TIMING_FIELDS if c in frame])
    return fingerprint({"columns": scientific.columns.tolist(),
                        "records": [normalize(row) for row in scientific.to_dict("records")]})


def scientific_result_identity(path, exact=False):
    """Current regenerated identity; exact comparison is always explicit.

    The accepted reference directory is byte/content protected even in reporting
    mode. A regenerated identity is never substituted with a baseline identity.
    """
    path = Path(path)
    frame = pd.read_csv(path, float_precision="round_trip")
    canonical = exact or path.parent.resolve() == config.RESULTS_DIR.resolve()
    identity = validate_scientific_frame(path.name, frame, exact=canonical)
    if not canonical and path.name == "tabular_outlier_selection.csv":
        verify_treatment_result_pair(path.parent, frame)
    return identity


def verify_exact_scientific_results(directory=None, reference=None):
    """Dedicated zero-tolerance scientific check, excluding registered timings.

    Pass two regenerated directories for same-environment repeat verification.
    With no reference directory, check the immutable accepted scientific hashes.
    No cross-hardware acceptance is inferred from unchanged selections.
    """
    directory = Path(directory or generated_results_dir())
    for name in config.PHASE4_SCIENTIFIC_RESULTS:
        actual = scientific_result_identity(directory / name)
        expected = (scientific_result_identity(Path(reference) / name) if reference is not None
                    else config.PHASE4_SCIENTIFIC_RESULTS[name]["sha256"])
        require(actual == expected, "Exact scientific verification differs: " + name)
    print("EXACT_SCIENCE_PASS: all 15 scientific tables; no rounding/tolerance", flush=True)
    return True


def numerical_difference_report(directory=None, reference=None, output=None):
    """One record per changed metric/row, including method, fold and feature.

    This is a report, never a numerical acceptance test. Even one ULP difference
    requires review until the student approves a justified numerical policy.
    """
    directory = Path(directory or generated_results_dir())
    reference = Path(reference or config.RESULTS_DIR)
    changes = []
    for name in config.PHASE4_SCIENTIFIC_RESULTS:
        actual = pd.read_csv(directory / name, float_precision="round_trip")
        baseline = pd.read_csv(reference / name, float_precision="round_trip")
        validate_scientific_frame(name, actual)
        validate_scientific_frame(name, baseline, exact=reference.resolve() == config.RESULTS_DIR.resolve())
        failure_schema = name in ("tabular_outlier_cv.csv", "tabular_outlier_selection.csv")
        require((actual.columns.tolist() == baseline.columns.tolist() or failure_schema) and len(actual) == len(baseline),
                "Scientific table shape changed: " + name)
        if name == "tabular_outlier_selection.csv":
            verify_treatment_result_pair(directory, actual)
        keys = [c for c in ("method", "treatment", "scaler", "detector", "fold", "feature", "branch", "item") if c in actual]
        for i in range(len(actual)):
            for column in dict.fromkeys([*baseline.columns, *actual.columns]):
                if column in config.PHASE4_TIMING_FIELDS:
                    continue
                a = actual.iloc[i][column] if column in actual else np.nan
                b = baseline.iloc[i][column] if column in baseline else np.nan
                # Use the same canonical semantics as exact scientific identity,
                # including missing values and embedded JSON key order.
                if scientific_digest(pd.DataFrame({column: [a]})) == scientific_digest(pd.DataFrame({column: [b]})):
                    continue
                numeric = (isinstance(a, (int, float, np.number)) and not isinstance(a, (bool, np.bool_))
                           and isinstance(b, (int, float, np.number)) and np.isfinite(a) and np.isfinite(b))
                record = {"file": name, "row": i, "metric": column,
                          **{key: str(actual.iloc[i][key]) for key in keys},
                          "baseline": str(b), "regenerated": str(a),
                          "absolute_difference": abs(float(a)-float(b)) if numeric else np.nan,
                          "relative_difference": abs(float(a)-float(b))/abs(float(b)) if numeric and b != 0 else np.nan,
                          "classification": "numeric" if numeric else "non_numeric_or_missing",
                          "acceptance": "REVIEW_REQUIRED"}
                changes.append(record)
    report = pd.DataFrame(changes, columns=["file", "row", "metric", "method", "treatment", "scaler", "detector", "fold", "feature", "branch", "item",
                                           "baseline", "regenerated", "absolute_difference", "relative_difference", "classification", "acceptance"])
    folder = Path(output) if output is not None else directory.parent / "numerical_review"
    write_csv(folder / "differences.csv", report)
    summary = {"policy": config.PHASE4_NUMERICAL_POLICY, "differences": len(report),
               "numerical_acceptance": "EXACT_MATCH" if not len(report) else "REVIEW_REQUIRED",
               "tolerance": None, "selections_alone_do_not_authorize_acceptance": True}
    write_json(folder / "summary.json", summary)
    return summary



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
    runtime = blas_runtime()
    print("Active OpenBLAS:", json.dumps(runtime, sort_keys=True), flush=True)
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
                "blas": blas_runtime(), "threads": {name: os.environ[name] for name in THREAD_ENV},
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
    out = base if fast else root / "data/processed/full/phase4" / config.PHASE4_GENERATED_RESULTS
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
    # A later approved checkpoint can extend the same retained verifier without
    # requiring its outputs when reproducing earlier checkpoints alone.
    checked_results += [name for name in config.PHASE4_SCALING_RESULTS if (config.ROOT / name).is_file()]
    hashes = {name: scientific_digest(pd.read_csv(config.ROOT / name, float_precision="round_trip")) for name in checked_results}
    for attempt in (1, 2):
        execute(f"fresh_kernel_{attempt}", [sys.executable, "-B", "-c", launcher, "--to", "notebook", "--execute",
                "--inplace", "book/02_preprocessing_tabular.ipynb", "--ExecutePreprocessor.timeout=1800"])
        nb = json.loads((config.ROOT / "book/02_preprocessing_tabular.ipynb").read_text(encoding="utf-8"))
        cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code" and "".join(cell["source"]).strip()]
        require([cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1)), "Notebook cell order")
        require(not any(out["output_type"] == "error" for cell in cells for out in cell["outputs"]), "Notebook error output")
        require("".join("".join(out.get("text", [])) for out in cells[0]["outputs"]) == "FAST=False\n", "Notebook mode")
        require({name: scientific_digest(pd.read_csv(config.ROOT / name, float_precision="round_trip"))
                 for name in checked_results} == hashes, "Fresh-kernel scientific differences (excluding registered timings only)")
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
    """Validate/reuse or regenerate every prerequisite through its real runner."""
    return run_imputation_review(fast=fast)


def numeric_columns(X):
    return [c for c in config.CREDIT_NUMERIC if c in X]


def categorical_columns(X):
    return [c for c in config.CREDIT_CATEGORICAL if c in X]


def check_named(X, y=None, finite=False):
    require(isinstance(X, pd.DataFrame) and X.index.is_unique and X.columns.is_unique,
            "Named unique DataFrame required")
    allowed = set(config.CREDIT_NUMERIC + config.CREDIT_CATEGORICAL)
    if X.attrs.get("encoding_section") == "4.6":
        allowed.add("intent_grade")
        if {"intent_grade", "loan_intent", "loan_grade"}.issubset(X):
            require(X.intent_grade.equals(X.loan_intent.astype(str) + "_" + X.loan_grade.astype(str)), "Target-free intent_grade definition")
    require(set(X.columns) <= allowed, "Predictor schema")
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


def candidate_predictions(pipeline, train, labels, validation):
    """Only estimator-local numerical/value failures are eligible exclusions.

    Contracts checked before/after estimator calls are fatal. RuntimeError,
    OSError, MemoryError and interrupts are infrastructure failures and propagate.
    """
    check_named(train, labels)
    check_named(validation)
    require(set(train.index).isdisjoint(validation.index) and list(train) == list(validation), "CV split/schema contract")
    try:
        pipeline.fit(train, labels)
        prediction = pipeline.predict(validation)
        probability = pipeline.predict_proba(validation)[:, 1]
    except SafetyContractViolation:
        raise
    except (ValueError, FloatingPointError) as error:
        raise CandidateFailure(type(error).__name__ + ": " + str(error)) from error
    require(len(prediction) == len(probability) == len(validation), "Validation row preservation")
    if not np.isfinite(prediction).all() or not np.isfinite(probability).all():
        raise CandidateFailure("nonfinite estimator predictions/probabilities")
    return prediction, probability


def candidate_fold_summary(cv, candidate_column, candidates, default):
    """P8 terminal-outcome contract, reusable by Sections 4.6-4.8.

    Legacy successful tables omit status/reason. Failure-aware tables require
    both, explicit valid/invalid outcomes and reasons, for every candidate/fold.
    One invalid fold excludes the entire candidate; surviving folds never average.
    """
    require({candidate_column, "fold", "f1_macro"}.issubset(cv), "Missing candidate outcome columns")
    require(set(cv[candidate_column]) == set(candidates) and default in candidates, "Incomplete candidates")
    require(("status" in cv) == ("reason" in cv), "Paired status/reason required")
    records = []
    for name in candidates:
        rows = cv.loc[cv[candidate_column].eq(name)]
        require(len(rows) == 5 and set(rows.fold) == set(range(1, 6)), "Incomplete five-fold candidate")
        status = rows.status if "status" in cv else pd.Series("valid", index=rows.index)
        reasons = rows.reason.fillna("") if "reason" in cv else pd.Series("", index=rows.index)
        require(status.isin(["valid", "invalid"]).all(), "Nonterminal/unknown candidate outcome")
        valid = status.eq("valid")
        require(np.isfinite(rows.loc[valid, "f1_macro"]).all() and rows.loc[valid, "f1_macro"].between(0, 1).all(), "Valid fold score domain")
        require(rows.loc[~valid, "f1_macro"].isna().all(), "Invalid fold must have no score")
        require(reasons.loc[valid].eq("").all() and reasons.loc[~valid].map(lambda s: isinstance(s, str) and bool(s.strip())).all(),
                "Candidate outcome reason contract")
        eligible = bool(valid.all())
        records.append({"candidate": name, "eligible": eligible,
                        "mean": float(np.mean(rows.f1_macro.to_numpy(dtype=np.float64))) if eligible else np.nan,
                        "std": float(rows.f1_macro.std(ddof=1)) if eligible else np.nan,
                        "reason": "; ".join(reasons.loc[~valid].unique())})
    summary = pd.DataFrame(records)
    require(summary.set_index("candidate").loc[default, "eligible"], "Default candidate invalid; stop")
    return summary


def treatment_selection_from_summary(summary, fast=False):
    require(type(fast) is bool, "FAST must be bool")
    require(summary.candidate.tolist() == list(config.PHASE4_TREATMENTS), "Treatment summary completeness")
    require(summary.set_index("candidate").loc["Keep", "eligible"], "Default Keep candidate invalid; stop")
    scores = dict(zip(summary.candidate, summary["mean"]))
    require(np.isfinite(scores["Keep"]), "Default Keep candidate invalid; stop")
    maximum = max(value for value in scores.values() if np.isfinite(value))
    eligible = [name for name in config.PHASE4_TREATMENTS if np.isfinite(scores[name]) and scores[name] >= maximum - .005]
    chosen = eligible[0]
    result = pd.DataFrame([{"treatment": name, "mean_f1_macro": scores[name],
                          "std_f1_macro": float(summary.set_index("candidate").loc[name, "std"]),
                          "maximum_mean": maximum, "gap_to_maximum": maximum - scores[name],
                          "tolerance": .005, "within_tolerance": name in eligible,
                          "selected": name == chosen and not fast, "provisional_choice": name == chosen,
                          "accepted_full": not fast, "FAST": fast,
                          "rule": "unrounded_mean_ge_max_minus_0.005; Keep<Capping<Remove"}
                         for name in config.PHASE4_TREATMENTS])
    if any(not np.isfinite(v) for v in scores.values()):
        result["eligible"] = result.treatment.map(lambda name: np.isfinite(scores[name]))
        result["exclusion_reason"] = summary.reason.tolist()
    return result


def select_treatment(cv, fast=False):
    return treatment_selection_from_summary(candidate_fold_summary(cv, "treatment", config.PHASE4_TREATMENTS, "Keep"), fast)


def treatment_cv_frame(records):
    frame = pd.DataFrame(records)
    if "status" in frame:
        frame["status"] = frame.status.fillna("valid")
        frame["reason"] = frame.reason.fillna("")
        columns = list(config.PHASE4_SCIENTIFIC_RESULTS["tabular_outlier_cv.csv"]["columns"])
        columns.insert(columns.index("warning_count"), "compute_seconds")
        frame = frame.reindex(columns=columns + ["status", "reason"])
    return frame


def verify_treatment_result_pair(directory, selection):
    cv = pd.read_csv(Path(directory) / "tabular_outlier_cv.csv", float_precision="round_trip")
    validate_scientific_frame("tabular_outlier_cv.csv", cv)
    expected = select_treatment(cv, bool(selection.FAST.iloc[0]))
    require(scientific_digest(selection) == scientific_digest(expected), "Selection differs from complete treatment outcomes")


def verify_treatment_evidence(base, run, development, folds):
    """Reconstruct successful caches AND hashed P8 terminal-failure records."""
    base = Path(base)
    attempts = [a for a in run["attempts"] if a["branch"] == "treatment_cv"]
    require([a["item"] for a in attempts] == [f"{m}/{f}" for m in config.PHASE4_TREATMENTS for f in range(1, 6)],
            "Incomplete/duplicate treatment terminal attempts")
    records, diagnostics = [], []
    for attempt in attempts:
        name, fold = attempt["item"].split("/"); fold = int(fold)
        ids, train_ids = development.index[folds.eq(fold)], development.index[folds.ne(fold)]
        invalid = attempt.get("status") == "invalid"
        require(attempt.get("status", "valid") in ("valid", "invalid"), "Nonterminal treatment attempt")
        path = base / ("failures" if invalid else "cv") / (attempt["key"] + (".json" if invalid else ".meta.json"))
        if invalid:
            require(attempt["cache_hit"] is False and sha256_file(path) == attempt["failure_sha256"], "Failure record integrity")
        meta = json.loads(path.read_text(encoding="utf-8"))
        identity = meta["identity"]
        require(fingerprint(identity) == attempt["key"] and all(identity.get(k) == v for k, v in run["identity"].items()), "Treatment/run dependency linkage")
        require(identity["branch"] == "treatment_cv" and identity["treatment"] == name and identity["fold"] == fold and
                identity["train_ids"] == fingerprint(train_ids.tolist()) and identity["validation_ids"] == fingerprint(ids.tolist()),
                "Treatment fold identity")
        if invalid:
            record = meta["record"]
            require(set(meta) == {"identity", "record"} and set(record) ==
                    {"treatment", "fold", "f1_macro", "status", "reason", "train_rows", "validation_rows", "compute_seconds"},
                    "Terminal failure schema")
            require(record["treatment"] == name and record["fold"] == fold and record["status"] == "invalid" and
                    record["f1_macro"] is None and record["reason"] == attempt["reason"] and
                    isinstance(record["reason"], str) and bool(record["reason"].strip()) and
                    record["train_rows"] == len(train_ids) and record["validation_rows"] == len(ids) and
                    np.isfinite(record["compute_seconds"]) and record["compute_seconds"] >= 0, "Terminal failure outcome")
            diagnostics.append({"branch": "treatment_cv", "item": attempt["item"], "seconds": record["compute_seconds"],
                                "warnings": "[]", "details": json.dumps({"status": "invalid", "reason": record["reason"],
                                "failure_sha256": attempt["failure_sha256"]}, sort_keys=True)})
        else:
            cached = outlier_cache_read(base / "cv", identity, meta["columns"], 1)
            require(cached is not None, "Invalid regenerated treatment cache")
            table, detail = cached
            schema = list(config.PHASE4_SCIENTIFIC_RESULTS["tabular_outlier_cv.csv"]["columns"])
            schema.insert(schema.index("warning_count"), "compute_seconds")
            require(table.columns.tolist() == schema, "Treatment cache schema")
            record = table.iloc[0].to_dict()
            require(record["train_rows"] == len(train_ids) and record["validation_rows"] == len(ids), "Treatment row counts")
            trace = pd.read_csv(base / "predictions" / (attempt["key"] + ".csv"), float_precision="round_trip")
            require(trace.columns.tolist() == ["row_id", "truth", "prediction", "probability"] and
                    trace.row_id.tolist() == ids.tolist() and np.array_equal(trace.truth, development.loc[ids, config.CREDIT_TARGET]),
                    "Treatment prediction alignment")
            require(trace.prediction.isin([0, 1]).all() and np.isfinite(trace.probability).all() and trace.probability.between(0, 1).all(), "Treatment finite predictions")
            f1s = []
            for label in (0, 1):
                tp = ((trace.truth == label) & (trace.prediction == label)).sum()
                fp = ((trace.truth != label) & (trace.prediction == label)).sum()
                fn = ((trace.truth == label) & (trace.prediction != label)).sum()
                f1s.append(2 * tp / (2 * tp + fp + fn))
            # Existing independent arithmetic check, not a hardware tolerance.
            require(abs(float(np.mean(f1s)) - record["f1_macro"]) < 1e-15, "Treatment confusion arithmetic")
            diagnostics.append({"branch": "treatment_cv", "item": attempt["item"], "seconds": record["compute_seconds"],
                                "warnings": record["warnings"], "details": json.dumps(detail, sort_keys=True)})
        records.append(record)
    cv = treatment_cv_frame(records)
    validate_scientific_frame("tabular_outlier_cv.csv", cv)
    return cv, diagnostics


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
    prerequisite = imputation_prerequisite(fast)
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
                          "data/processed/credit_split.csv")},
        "selected_imputer_science": scientific_digest(prerequisite["selection"]),
        "sample": fingerprint(sample.to_dict("list")), "features": list(config.CREDIT_NUMERIC + config.CREDIT_CATEGORICAL),
        "imputer": imputer, "implementation": fingerprint([ast.dump(node) for node in
            ast.parse(Path(__file__).read_text(encoding="utf-8")).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name not in ("run_outlier_verification", "verify_notebook_and_book", "run_checkpoint_verification")]),
        "environment": {p: importlib.metadata.version(p) for p in
                        ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "imbalanced-learn")},
        "python": platform.python_version(), "blas": blas_runtime(), "threads": {n: os.environ[n] for n in THREAD_ENV}})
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
                    return candidate_predictions(pipeline, train, y.loc[train.index], validation)
                try:
                    (prediction, probability), caught = _capture_warnings(fit_and_score)
                    if pipeline.named_steps["classifier"].n_features_in_ <= 0:
                        raise CandidateFailure("Empty classifier input")
                    score = float(f1_score(y.loc[validation.index], prediction, average="macro", zero_division=0))
                    if not np.isfinite(score):
                        raise CandidateFailure("Nonfinite F1")
                except CandidateFailure as error:
                    record = {"treatment": treatment, "fold": fold, "f1_macro": None,
                        "status": "invalid", "reason": str(error), "train_rows": len(train),
                        "validation_rows": len(validation), "compute_seconds": time.perf_counter() - t}
                    cv_records.append(record)
                    failure_path = base / "failures" / (fingerprint(item) + ".json")
                    write_json(failure_path, {"identity": item, "record": record})
                    attempts.append({"branch": "treatment_cv", "item": f"{treatment}/{fold}",
                                     "cache_hit": False, "key": fingerprint(item), "status": "invalid", "reason": str(error),
                                     "failure_sha256": sha256_file(failure_path)})
                    diagnostics.append({"branch": "treatment_cv", "item": f"{treatment}/{fold}", "seconds": record["compute_seconds"],
                                        "warnings": "[]", "details": json.dumps({"status": "invalid", "reason": str(error),
                                        "failure_sha256": sha256_file(failure_path)}, sort_keys=True)})
                    print(f"INVALID {treatment}/{fold}: {error}; no cache written", flush=True)
                    continue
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
                record = dict(zip(schema, [treatment, fold, score,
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
    cv = treatment_cv_frame(cv_records)
    selection = select_treatment(cv, fast)
    tables = {"rates": pd.DataFrame(rates), "jaccard": jaccard.rename_axis("detector").reset_index(),
              "jaccard_bounds": bounds.rename_axis("detector").reset_index(), "ks": ks, "cv": cv,
              "diagnostics": pd.DataFrame(diagnostics), "selection": selection}
    out = base if fast else generated_results_dir()
    for name, table in tables.items():
        write_csv(out / f"tabular_outlier_{name}.csv", table)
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


# Section 4.5 uses accepted upstream decisions; full execution is explicit in CLI.
from sklearn.preprocessing import MinMaxScaler, RobustScaler, QuantileTransformer
from scipy import stats


def scaling_upstream(fast=False, regenerate=True):
    """Execute upstream runners in the same mode; full science excludes timings."""
    result = outlier_prerequisite(fast) if regenerate else None
    if not fast:
        for name in config.PHASE4_SCIENTIFIC_RESULTS:
            if name.startswith(("tabular_imputation_", "tabular_outlier_")):
                scientific_result_identity(generated_results_dir() / name)
        selected = result["selection"] if result is not None else pd.read_csv(generated_results_dir() / "tabular_outlier_selection.csv")
        require(selected.loc[selected.selected, "treatment"].tolist() == ["Keep"] and selected.accepted_full.all(),
                "Accepted treatment changed")
    require(config.PHASE4_SCALING_UPSTREAM == {"imputer": "mice", "treatment": "Keep"}, "Upstream scope changed")


def outlier_prerequisite(fast=False):
    """Real dependency-aware detector/treatment execution, including cache misses."""
    return run_outlier_review(fast=fast)


def rule_choice(p_bh, skewness, outlier_rate):
    # Strict cutoffs match V3.5 section 4.1; undefined normality is not normal.
    if np.isfinite(p_bh) and p_bh >= .05:
        return "Standard"
    if outlier_rate > .05:
        return "Robust"
    if np.isfinite(skewness) and abs(skewness) > 1:
        return "Quantile-normal"
    return "MinMax"


def normality_diagnostics(X):
    require(isinstance(X, pd.DataFrame) and X.columns.is_unique and X.index.is_unique,
            "RuleScaler requires named numeric columns and unique IDs")
    require(np.isfinite(X.to_numpy(dtype=float)).all(), "Nonfinite RuleScaler input")
    records = []
    for feature in X:
        values = X[feature].to_numpy(dtype=float)
        require(len(values) >= 3, "Insufficient RuleScaler observations")
        reason = "constant feature: normality/skewness undefined" if np.ptp(values) == 0 else ""
        if reason:
            statistic, p, skewness = np.nan, np.nan, np.nan
        else:
            test = stats.shapiro(values) if len(values) <= 5000 else stats.normaltest(values)
            statistic, p = float(test.statistic), float(test.pvalue)
            skewness = float(stats.skew(values, bias=True))  # Match accepted EDA convention.
        q1, q3 = np.quantile(values, [.25, .75], method="linear")
        rate = float(np.mean((values < q1 - 1.5 * (q3 - q1)) | (values > q3 + 1.5 * (q3 - q1))))
        records.append({"feature": feature, "n": len(values), "normality_test": "shapiro" if len(values) <= 5000 else "normaltest",
                        "statistic": statistic, "p_value": p, "skewness": skewness,
                        "iqr_outlier_rate": rate, "undefined_reason": reason})
    table = pd.DataFrame(records, columns=["feature", "n", "normality_test", "statistic", "p_value", "skewness", "iqr_outlier_rate", "undefined_reason"])
    table["p_bh"] = np.nan
    if len(table):
        valid = table.p_value.notna()
        adjusted = multipletests(table.p_value.fillna(1.), method="fdr_bh")[1]
        table.loc[valid, "p_bh"] = adjusted[valid]
    table["chosen"] = [rule_choice(r.p_bh, r.skewness, r.iqr_outlier_rate) for r in table.itertuples()]
    return table


class RuleScaler(TransformerMixin, BaseEstimator):
    """Fit rules and independent per-feature scalers on post-treatment train only."""
    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        self.fit_ids_ = X.index.tolist()
        self.diagnostics_ = normality_diagnostics(X)
        self.chosen_ = self.diagnostics_.set_index("feature").chosen.to_dict()
        self.scalers_ = {c: make_scaler(self.chosen_[c]).fit(X[[c]]) for c in X}
        return self

    def transform(self, X):
        require(isinstance(X, pd.DataFrame) and list(X) == self.feature_names_in_ and X.index.is_unique,
                "RuleScaler schema/alignment")
        require(np.isfinite(X.to_numpy(dtype=float)).all(), "Nonfinite RuleScaler transform")
        result = X.copy()
        for c in X:
            result[c] = self.scalers_[c].transform(X[[c]]).ravel()
        require(np.isfinite(result.to_numpy()).all(), "Nonfinite scaling output")
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def make_scaler(name):
    if name == "Standard":
        return StandardScaler()
    if name == "MinMax":
        return MinMaxScaler()
    if name == "Robust":
        return RobustScaler()
    if name in ("Quantile-uniform", "Quantile-normal"):
        return QuantileTransformer(n_quantiles=1000, output_distribution=name.split("-")[1], subsample=None, random_state=42)
    require(name == "Rule", "Unknown scaler")
    return RuleScaler()


def scaling_pipeline(name):
    # Reuse accepted physical order and callable selectors; Keep is passthrough.
    pipeline = treatment_pipeline("Keep", "mice")
    pipeline.set_params(preprocess=ColumnTransformer([
        ("numeric", make_scaler(name), numeric_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)]))
    return pipeline


def scaling_levene(X, y):
    require(X.index.equals(y.index) and set(y) == {0, 1}, "Levene X/y classes/alignment")
    records = []
    for feature in X:
        a, b = X.loc[y.eq(0), feature].to_numpy(), X.loc[y.eq(1), feature].to_numpy()
        require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite Levene input")
        mad0, mad1 = float(np.mean(np.abs(a - np.median(a)))), float(np.mean(np.abs(b - np.median(b))))
        reason = "zero class-0 mean absolute median deviation" if mad0 == 0 else ""
        effect = mad1 / mad0 if mad0 else np.nan
        z = np.concatenate([np.abs(a - np.median(a)), np.abs(b - np.median(b))])
        residual = ((np.abs(a - np.median(a)) - mad0) ** 2).sum() + ((np.abs(b - np.median(b)) - mad1) ** 2).sum()
        undefined = "insufficient class observations" if min(len(a), len(b)) < 2 else "zero within-group absolute-deviation variance" if residual == 0 else ""
        if undefined:
            statistic, p = np.nan, np.nan
        else:
            test = stats.levene(a, b, center="median")
            statistic, p = float(test.statistic), float(test.pvalue)
            if not np.isfinite(statistic) or not np.isfinite(p):
                statistic, p, undefined = np.nan, np.nan, "nonfinite Levene calculation"
        records.append({"feature": feature, "statistic": statistic, "p_value": p,
                        "effect_ratio_1_over_0": effect, "mean_abs_dev_0": mad0, "mean_abs_dev_1": mad1,
                        "class_0_rows": len(a), "class_1_rows": len(b), "undefined_reason": undefined, "effect_reason": reason})
    return pd.DataFrame(records)


def select_scaler(cv, fast=False):
    require(set(cv.scaler) == set(config.PHASE4_SCALERS), "Incomplete scaler candidates")
    records = []
    for name in config.PHASE4_SCALERS:
        rows = cv.loc[cv.scaler.eq(name)]
        require(len(rows) == 5 and set(rows.fold) == set(range(1, 6)), "Incomplete scaler folds")
        valid = rows.status.eq("valid") & np.isfinite(rows.f1_macro) & rows.f1_macro.between(0, 1)
        eligible = bool(valid.all())
        reason = "; ".join(sorted(set(rows.loc[~valid, "reason"].fillna("invalid/nonfinite score").astype(str))))
        records.append({"scaler": name, "eligible": eligible, "exclusion_reason": reason,
                        "mean_f1_macro": float(np.mean(rows.f1_macro.to_numpy(dtype=np.float64))) if eligible else np.nan,
                        "std_f1_macro": float(rows.f1_macro.std(ddof=1)) if eligible else np.nan,
                        "n_folds": len(rows), "valid_folds": int(valid.sum())})
    result = pd.DataFrame(records)
    require(result.eligible.iloc[0] and result.eligible.any(), "Default Standard or all scaling candidates invalid; stop")
    maximum = float(result.mean_f1_macro.max())
    result["maximum_mean"] = maximum
    result["gap_to_maximum"] = maximum - result.mean_f1_macro
    result["tolerance"] = .005
    result["within_tolerance"] = result.eligible & result.mean_f1_macro.ge(maximum - .005)
    winner = result.loc[result.within_tolerance, "scaler"].iloc[0]
    result["provisional_choice"] = result.scaler.eq(winner)
    result["selected"] = result.provisional_choice & (not fast)
    result["FAST"], result["accepted_full"] = fast, not fast
    result["rule"] = "unrounded_mean_ge_max_minus_0.005; " + "<".join(config.PHASE4_SCALERS)
    return result


def scaling_parameters():
    params = {name: parameter_metadata(make_scaler(name).get_params()) for name in config.PHASE4_SCALERS}
    params.update(imputer=parameter_metadata(make_imputer("mice").get_params()), treatment="Keep",
                  one_hot={"handle_unknown": "ignore", "dtype": "numpy.float64", "drop": None, "sparse_output": True},
                  classifier=LogisticRegression(max_iter=2000, random_state=42).get_params(),
                  normality={"shapiro_max_n": 5000, "alpha_bh": .05, "skew_bias": True,
                             "outlier_rate_strict_gt": .05, "abs_skew_strict_gt": 1., "iqr_factor": 1.5},
                  levene={"center": "median", "planned_family": 42}, n_vis=5000)
    return params


def scaling_identity(fast, frame, folds):
    relevant = {"rule_choice", "normality_diagnostics", "RuleScaler", "make_scaler", "scaling_pipeline", "scaling_levene",
                "select_scaler", "scaling_parameters", "scaling_identity", "scaling_cache_read", "run_scaling_review",
                "CorrelationFilter", "NumericImputer", "treatment_pipeline", "numeric_columns", "categorical_columns",
                "make_imputer", "check_named", "iter_manifest_folds", "make_sample_ids", "outlier_cache_write", "parameter_metadata",
                "candidate_predictions", "require", "SafetyContractViolation", "CandidateFailure",
                "blas_runtime", "generated_results_dir", "scientific_result_identity", "validate_scientific_frame"}
    source = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    return parameter_metadata({"step": "4.5", "FAST": fast, "design": "V3.5", "input_design": "V3.2", "SEED": 42,
        "source": source_contract(config.ROOT), "upstream": config.PHASE4_SCALING_UPSTREAM,
        "upstream_science": ({name: scientific_result_identity(generated_results_dir() / name)
                             for name in config.PHASE4_SCIENTIFIC_RESULTS if name.startswith(("tabular_imputation_", "tabular_outlier_"))} if not fast else {"FAST": True}),
        "dependencies": {n: canonical_text_sha256(config.PROCESSED_DIR / n) for n in
                         ("full/credit_development.csv", "credit_split.csv", "credit_cv_folds.csv")},
        "sample": fingerprint({"ids": frame.index.tolist(), "folds": folds.tolist()}),
        "features": list(frame.drop(columns=config.CREDIT_TARGET)), "parameters": scaling_parameters(),
        "implementation": fingerprint([ast.dump(n) for n in source.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in relevant]),
        "environment": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "imbalanced-learn")},
        "python": platform.python_version(), "blas": blas_runtime(), "threads": {n: os.environ[n] for n in THREAD_ENV}})


def scaling_cache_read(base, identity, schema, rows):
    """Same atomic CSV/metadata convention as 4A.2; section-specific validation."""
    path = Path(base) / (fingerprint(identity) + ".csv")
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        require(type(meta) is dict and meta["identity"] == identity and meta["status"] == "complete" and
                meta["sha256"] == sha256_file(path), "identity/status/checksum")
        table = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
        # Restore only numeric missing tokens; text reasons stay empty strings.
        numeric = [c for c in schema if c not in ("row_id", "scaler", "status", "reason", "warnings", "feature", "chosen", "normality_test",
                   "undefined_reason", "effect_reason", "numeric_columns", "categorical_columns", "dropped_columns", "branch", "fit_ids_hash")]
        for c in numeric:
            table[c] = pd.to_numeric(table[c].replace("", np.nan), errors="raise")
        require(meta["columns"] == table.columns.tolist() == schema and type(meta["rows"]) is int and meta["rows"] == rows == len(table), "schema/rows")
        details = meta["details"]
        require(type(details) is dict and type(details["seconds"]) in (int, float) and np.isfinite(details["seconds"]) and details["seconds"] >= 0,
                "timing")
        require(type(details["warnings"]) is list and all(type(w) is dict and set(w) == {"category", "message"}
                and all(type(v) is str for v in w.values()) for w in details["warnings"]), "warning schema")
        if "row_id" in schema:
            require(table.row_id.is_unique and np.isfinite(pd.to_numeric(table.row_id)).all(), "IDs")
            require(np.isfinite(table.drop(columns="row_id").to_numpy(dtype=float)).all(), "numeric payload")
        if "f1_macro" in schema:
            require(table.status.eq("valid").all() and table.scaler.eq(identity["scaler"]).all() and table.fold.eq(identity["fold"]).all()
                    and np.isfinite(table.f1_macro).all() and table.f1_macro.between(0, 1).all(), "CV score")
            require(table.validation_rows.eq(table.predicted_rows).all() and table.validation_rows.gt(0).all(), "validation preservation")
            trace = Path(base).parent / "predictions" / (fingerprint(identity) + ".csv")
            require(sha256_file(trace) == details["prediction_sha256"], "prediction trace")
        if "choices" in details:
            require(type(details["choices"]) is list and all(type(r) is dict and r.get("chosen") in config.PHASE4_SCALERS for r in details["choices"]), "Rule choices")
        return table, details
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        if path.exists() or path.with_suffix(".meta.json").exists():
            print("Invalid Section 4.5 cache; recomputing:", path.name, flush=True)
        return None


def scaling_progress(base, message):
    print(message, flush=True)
    with (Path(base) / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def scaling_choices(estimator, branch, fold, ids):
    if not isinstance(estimator, RuleScaler) or not hasattr(estimator, "diagnostics_"):
        return []
    table = estimator.diagnostics_.assign(branch=branch, fold=fold, fit_ids_hash=fingerprint(list(ids)))
    # JSON-safe explained NaNs, restored on conversion to DataFrame.
    return table.astype(object).where(pd.notna(table), None).to_dict("records")


def run_scaling_review(fast=None, use_cache=True):
    """All six scalers, all manifest folds; only violin rendering uses n_vis IDs."""
    started = time.perf_counter()
    fast = config.PHASE4_FAST if fast is None else fast
    require(type(fast) is bool, "FAST must be bool")
    scaling_upstream(fast)
    frame, folds = load_development()
    if fast:
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
    require(len(frame) == (2000 if fast else 25931) and set(folds) == set(range(1, 6)), "Scaling experiment population/folds")
    base = config.PROCESSED_DIR / ("fast" if fast else "full") / "phase4/scaling"
    base.mkdir(parents=True, exist_ok=True)
    identity = scaling_identity(fast, frame, folds)
    scaling_progress(base, f"START 4.5 {'SMOKE' if fast else 'FULL'} rows={len(frame)} key={fingerprint(identity)}")
    sample = pd.DataFrame({"row_id": frame.index, "validation_fold": folds.to_numpy()})
    outlier_cache_write(base / "population", {**identity, "branch": "sample_ids"}, sample, {"seconds": 0., "warnings": []})
    # Descriptive refit uses all seven features and the common accepted Keep population.
    numeric, y = frame[list(config.CREDIT_NUMERIC)], frame[config.CREDIT_TARGET]
    common_id = {**identity, "branch": "common_post_treatment"}
    cached = scaling_cache_read(base / "common", common_id, ["row_id", *numeric], len(numeric)) if use_cache else None
    if cached:
        common_table, common_detail = cached
        require(common_table.row_id.tolist() == numeric.index.tolist(), "Common population IDs")
        common = common_table.set_index("row_id")
    else:
        t = time.perf_counter()
        def common_fit():
            fitted = make_imputer("mice").fit(numeric)
            return pd.DataFrame(fitted.transform(numeric), index=numeric.index, columns=numeric.columns)
        common, caught = _capture_warnings(common_fit)
        common_detail = {"seconds": time.perf_counter() - t, "warnings": caught}
        outlier_cache_write(base / "common", common_id, common.reset_index(), common_detail)
    require(common.index.equals(y.index) and np.isfinite(common.to_numpy()).all(), "Common-space alignment")
    # A separate generator samples canonical IDs once, shared by every scaler.
    canonical = np.asarray(sorted(common.index))
    vis_ids = np.sort(np.random.default_rng(42).choice(canonical, min(5000, len(canonical)), replace=False))
    vis_id = {**identity, "branch": "violin_ids", "population": fingerprint(common.index.tolist())}
    outlier_cache_write(base / "population", vis_id, pd.DataFrame({"row_id": vis_ids}), {"seconds": 0., "warnings": []})
    scaling_progress(base, f"Common Keep population before/after={len(frame)}/{len(common)} class0={int(y.eq(0).sum())} class1={int(y.eq(1).sum())}; n_vis={len(vis_ids)}")
    baseline, baseline_warnings = _capture_warnings(lambda: scaling_levene(common, y))
    levene_tables, choices, visuals, attempts = [], [], {}, []
    for name in config.PHASE4_SCALERS:
        item = {**identity, "branch": "descriptive", "scaler": name, "common_hash": fingerprint(common.to_dict("split")),
                "vis_ids_hash": fingerprint(vis_ids.tolist())}
        cached = scaling_cache_read(base / "descriptive", item, ["row_id", *common], len(common)) if use_cache else None
        if cached:
            scaled_table, detail = cached
            require(scaled_table.row_id.tolist() == common.index.tolist(), "Scaled population IDs")
            scaled = scaled_table.set_index("row_id")
        else:
            t = time.perf_counter()
            estimator = make_scaler(name)
            def fit_description():
                transformed = estimator.fit_transform(common)
                return pd.DataFrame(np.asarray(transformed), index=common.index, columns=common.columns)
            scaled, caught = _capture_warnings(fit_description)
            require(np.isfinite(scaled.to_numpy()).all(), "Nonfinite descriptive scaling")
            detail = {"seconds": time.perf_counter() - t, "warnings": caught,
                      "choices": scaling_choices(estimator, "description", 0, common.index)}
            outlier_cache_write(base / "descriptive", item, scaled.reset_index(), detail)
        visuals[name] = scaled.loc[vis_ids].copy()
        choices.extend(detail["choices"])
        table, caught = _capture_warnings(lambda: scaling_levene(scaled, y))
        table["scaler"] = name
        for c in ("statistic", "p_value", "effect_ratio_1_over_0"):
            table["baseline_" + c] = baseline[c].to_numpy()
        table["compute_seconds"], table["warnings"] = detail["seconds"], json.dumps(detail["warnings"] + caught, sort_keys=True)
        levene_tables.append(table)
        attempts.append({"branch": "descriptive", "scaler": name, "key": fingerprint(item), "cache_hit": bool(cached)})
        scaling_progress(base, f"{'SMOKE' if fast else 'FULL'} description {name}: rows={len(common)}, seconds={detail['seconds']:.3f}, cache={bool(cached)}")
    levene = pd.concat(levene_tables, ignore_index=True)
    valid = levene.p_value.notna()
    levene["p_bh_42"] = np.nan
    levene.loc[valid, "p_bh_42"] = multipletests(levene.p_value.fillna(1.), method="fdr_bh")[1][valid]
    levene["planned_family_size"] = 42
    require(len(levene) == 42, "Levene planned family")
    X = frame.drop(columns=config.CREDIT_TARGET)
    records = []
    schema = ["scaler", "fold", "status", "reason", "f1_macro", "train_rows", "validation_rows", "predicted_rows",
              "removed_rows", "numeric_columns", "categorical_columns", "dropped_columns", "compute_seconds", "warning_count", "warnings"]
    for name in config.PHASE4_SCALERS:
        for fold, train, validation in iter_manifest_folds(X, folds):
            require(set(y.loc[train.index]) == set(y.loc[validation.index]) == {0, 1}, "CV class coverage")
            item = {**identity, "branch": "cv", "scaler": name, "fold": fold,
                    "train_ids": fingerprint(train.index.tolist()), "validation_ids": fingerprint(validation.index.tolist())}
            cached = scaling_cache_read(base / "cv", item, schema, 1) if use_cache else None
            if cached:
                table, detail = cached
                record = table.iloc[0].to_dict()
                require(record["train_rows"] == len(train) and record["validation_rows"] == len(validation), "Cached fold counts")
            else:
                t = time.perf_counter()
                pipeline = scaling_pipeline(name)
                caught = []
                try:
                    def fit_cv():
                        return candidate_predictions(pipeline, train, y.loc[train.index], validation)
                    (prediction, probability), caught = _capture_warnings(fit_cv)
                    corr, imp = pipeline.named_steps["correlation"], pipeline.named_steps["imputer"]
                    require(corr.fit_ids_ == imp.fit_ids_ == train.index.tolist(), "Fold-local fitting")
                    processed = imp.transform(corr.transform(train))
                    check_named(processed, y.loc[train.index], finite=True)
                    numeric_estimator = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
                    if name == "Rule" and numeric_columns(processed):
                        require(numeric_estimator.fit_ids_ == train.index.tolist(), "Rule fit IDs")
                    if pipeline.named_steps["classifier"].n_features_in_ <= 0:
                        raise CandidateFailure("Empty classifier input")
                    score = float(f1_score(y.loc[validation.index], prediction, average="macro", zero_division=0))
                    if not np.isfinite(score):
                        raise CandidateFailure("Nonfinite F1")
                except CandidateFailure as error:
                    # Environmental OSError/MemoryError/interrupts propagate and stop the run.
                    record = dict(zip(schema, [name, fold, "invalid", type(error).__name__ + ": " + str(error), np.nan,
                        len(train), len(validation), 0, 0, "[]", "[]", "[]", time.perf_counter() - t, len(caught), json.dumps(caught)]))
                    records.append(record)
                    attempts.append({"branch": "cv", "scaler": name, "fold": fold, "key": fingerprint(item),
                                     "cache_hit": False, "status": "invalid", "reason": record["reason"]})
                    scaling_progress(base, f"INVALID {name}/{fold}: {record['reason']}; no cache written")
                    continue
                record = dict(zip(schema, [name, fold, "valid", "", score, len(train), len(validation), len(prediction), 0,
                    json.dumps(numeric_columns(processed)), json.dumps(categorical_columns(processed)), json.dumps(corr.dropped_columns_),
                    time.perf_counter() - t, len(caught), json.dumps(caught, sort_keys=True)]))
                trace = pd.DataFrame({"row_id": validation.index, "truth": y.loc[validation.index].to_numpy(), "prediction": prediction, "probability": probability})
                trace_path = base / "predictions" / (fingerprint(item) + ".csv")
                write_csv(trace_path, trace)
                detail = {"seconds": record["compute_seconds"], "warnings": caught, "prediction_sha256": sha256_file(trace_path),
                          "choices": scaling_choices(numeric_estimator, "cv", fold, train.index)}
                outlier_cache_write(base / "cv", item, pd.DataFrame([record], columns=schema), detail)
            trace = pd.read_csv(base / "predictions" / (fingerprint(item) + ".csv"), float_precision="round_trip")
            require(trace.row_id.tolist() == validation.index.tolist() and np.array_equal(trace.truth, y.loc[validation.index]) and
                    float(f1_score(trace.truth, trace.prediction, average="macro", zero_division=0)) == record["f1_macro"], "Cached F1/ID alignment")
            records.append(record)
            choices.extend(detail["choices"])
            attempts.append({"branch": "cv", "scaler": name, "fold": fold, "key": fingerprint(item), "cache_hit": bool(cached)})
            for warning in detail["warnings"]:
                scaling_progress(base, f"{name}/{fold} {warning['category']}: {warning['message']}")
            scaling_progress(base, f"{'SMOKE' if fast else 'FULL'} CV {name}/{fold}: F1={record['f1_macro']:.12g}, seconds={record['compute_seconds']:.3f}, cache={bool(cached)}")
    cv = pd.DataFrame(records, columns=schema)
    selection = select_scaler(cv, fast)
    choices = pd.DataFrame(choices, columns=["feature", "n", "normality_test", "statistic", "p_value", "skewness",
        "iqr_outlier_rate", "undefined_reason", "p_bh", "chosen", "branch", "fold", "fit_ids_hash"])
    tables = {"levene": levene, "cv": cv, "choices": choices, "selection": selection}
    out = base if fast else generated_results_dir()
    for name, table in tables.items():
        write_csv(out / f"tabular_scaling_{name}.csv", table)
    elapsed = time.perf_counter() - started
    write_json(base / "run.json", {"status": "complete", "identity": identity, "attempts": attempts,
        "elapsed_seconds": elapsed, "common_compute_seconds": common_detail["seconds"], "common_warnings": common_detail["warnings"] + baseline_warnings,
        "population_rows": len(common), "before_class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "after_class_counts": {str(k): int(v) for k, v in y.value_counts().items()}, "n_vis": len(vis_ids),
        "violin_ids_key": fingerprint(vis_id), "common_key": fingerprint(common_id),
        "results": {name: sha256_file(out / f"tabular_scaling_{name}.csv") for name in tables},
        "selected_scaler": selection.loc[selection.selected, "scaler"].tolist(), "accepted_full": not fast})
    scaling_progress(base, selection.to_string(index=False))
    scaling_progress(base, f"SCALING_COMPLETE FAST={fast} rows={len(frame)} folds=30 Levene=42 n_vis={len(vis_ids)} seconds={elapsed:.3f}; " +
                     ("PROVISIONAL ONLY" if fast else "selected=" + selection.loc[selection.selected, "scaler"].iloc[0]))
    if not fast:
        report = numerical_difference_report()
        print("NUMERICAL_REPORT:", json.dumps(report, sort_keys=True), flush=True)
    return {**tables, "visuals": visuals, "vis_ids": vis_ids, "baseline": baseline, "identity": identity,
            "attempts": attempts, "elapsed_seconds": elapsed, "common": common}


def validate_saved_scaling(fast=False):
    """Read-only acceptance arithmetic; no scaler/classifier fitting or CV reruns."""
    scaling_upstream(fast, regenerate=False)
    base = config.PROCESSED_DIR / ("fast" if fast else "full") / "phase4/scaling"
    run = json.loads((base / "run.json").read_text(encoding="utf-8"))
    frame, folds = load_development()
    if fast:
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
    require(run["status"] == "complete" and run["identity"] == scaling_identity(fast, frame, folds), "Saved scaling dependencies/code/mode changed")
    require(run["accepted_full"] == (not fast) and run["population_rows"] == len(frame), "Mode/population")
    out = base if fast else generated_results_dir()
    tables = {}
    for name in ("levene", "cv", "choices", "selection"):
        path = out / f"tabular_scaling_{name}.csv"
        require(sha256_file(path) == run["results"][name], "Saved result checksum: " + name)
        tables[name] = pd.read_csv(path, float_precision="round_trip")
    expected = select_scaler(tables["cv"], fast)
    pd.testing.assert_frame_equal(expected, tables["selection"].fillna({"exclusion_reason": ""}), check_exact=True)
    require(run["selected_scaler"] == expected.loc[expected.selected, "scaler"].tolist(), "Saved selection arithmetic")
    if not fast:
        accepted_cv = pd.read_csv(generated_results_dir() / "tabular_outlier_cv.csv", float_precision="round_trip")
        np.testing.assert_array_equal(tables["cv"].loc[tables["cv"].scaler.eq("Standard")].sort_values("fold").f1_macro,
            accepted_cv.loc[accepted_cv.treatment.eq("Keep")].sort_values("fold").f1_macro)
    common_id = {**run["identity"], "branch": "common_post_treatment"}
    common_cache = scaling_cache_read(base / "common", common_id, ["row_id", *config.CREDIT_NUMERIC], len(frame))
    require(common_cache is not None, "Missing/invalid common cache")
    common = common_cache[0].set_index("row_id")
    require(common.index.equals(frame.index), "Common IDs")
    y = frame[config.CREDIT_TARGET]
    classes = {str(k): int(v) for k, v in y.value_counts().items()}
    require(run["before_class_counts"] == run["after_class_counts"] == classes, "Keep class counts")
    canonical = np.asarray(sorted(common.index))
    vis_ids = np.sort(np.random.default_rng(42).choice(canonical, min(5000, len(canonical)), replace=False))
    vis_identity = {**run["identity"], "branch": "violin_ids", "population": fingerprint(common.index.tolist())}
    vis_cache = scaling_cache_read(base / "population", vis_identity, ["row_id"], len(vis_ids))
    require(vis_cache is not None and vis_cache[0].row_id.tolist() == vis_ids.tolist() and run["n_vis"] == len(vis_ids), "Shared violin sample")
    levene = tables["levene"]
    require(len(levene) == 42 and not levene.duplicated(["scaler", "feature"]).any() and
            set(levene.scaler) == set(config.PHASE4_SCALERS) and set(levene.feature) == set(config.CREDIT_NUMERIC), "42 planned Levene tests")
    # Independent BH: sort p, multiply by m/rank, reverse cumulative minimum.
    p = levene.p_value.fillna(1.).to_numpy()
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(42)
    adjusted[order] = np.minimum(1., np.minimum.accumulate((p[order] * 42 / np.arange(1, 43))[::-1])[::-1])
    np.testing.assert_allclose(levene.loc[levene.p_value.notna(), "p_bh_42"], adjusted[levene.p_value.notna()], rtol=1e-14, atol=1e-15)
    choices = tables["choices"]
    require(not choices.duplicated(["branch", "fold", "feature"]).any(), "Duplicate Rule choices")
    if tables["cv"].status.eq("valid").all():
        require(len(choices) == 42 and set(choices.fold) == set(range(6)), "Rule description + five-fold choices")
    for row in choices.itertuples():
        require(row.chosen == rule_choice(row.p_bh, row.skewness, row.iqr_outlier_rate), "Rule decision arithmetic")
        fitted_ids = frame.index if row.branch == "description" else frame.index[folds.ne(row.fold)]
        require(row.branch in ("description", "cv") and row.fit_ids_hash == fingerprint(fitted_ids.tolist()) and
                row.n == len(fitted_ids), "Rule post-treatment fit population")
        require(row.normality_test == ("shapiro" if row.n <= 5000 else "normaltest"), "Rule normality sample-size branch")
    attempts = run["attempts"]
    require(sum(a["branch"] == "descriptive" for a in attempts) == 6 and len(tables["cv"]) == 30, "Required configurations")
    for attempt in attempts:
        branch, name = attempt["branch"], attempt["scaler"]
        path = base / ("descriptive" if branch == "descriptive" else "cv") / (attempt["key"] + ".meta.json")
        meta = json.loads(path.read_text(encoding="utf-8"))
        identity = meta["identity"]
        require(all(identity.get(k) == v for k, v in run["identity"].items()), "Cache dependency linkage")
        rows = levene.loc[levene.scaler.eq(name)]
        if branch == "descriptive":
            cached = scaling_cache_read(base / "descriptive", identity, ["row_id", *config.CREDIT_NUMERIC], len(frame))
            require(cached is not None, "Descriptive cache invalid")
            transformed = cached[0].set_index("row_id")
            require(transformed.index.equals(common.index), "Descriptive row IDs")
            for row in rows.itertuples():
                a, b = transformed.loc[y.eq(0), row.feature].to_numpy(), transformed.loc[y.eq(1), row.feature].to_numpy()
                z0, z1 = np.abs(a - np.median(a)), np.abs(b - np.median(b))
                mean0, mean1 = z0.mean(), z1.mean()
                grand = (z0.sum() + z1.sum()) / (len(z0) + len(z1))
                residual = ((z0 - mean0)**2).sum() + ((z1 - mean1)**2).sum()
                statistic = (len(z0) + len(z1) - 2) * (len(z0)*(mean0-grand)**2 + len(z1)*(mean1-grand)**2) / residual if residual else np.nan
                ratio = mean1 / mean0 if mean0 else np.nan
                np.testing.assert_allclose([row.statistic, row.effect_ratio_1_over_0], [statistic, ratio], rtol=1e-11, atol=1e-12, equal_nan=True)
                affine = name in ("Standard", "MinMax", "Robust") or (name == "Rule" and choices.loc[
                    choices.branch.eq("description") & choices.feature.eq(row.feature), "chosen"].iloc[0] != "Quantile-normal")
                if affine:
                    np.testing.assert_allclose([row.p_value, row.effect_ratio_1_over_0],
                        [row.baseline_p_value, row.baseline_effect_ratio_1_over_0], rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            fold = attempt["fold"]
            cached = scaling_cache_read(base / "cv", identity, tables["cv"].columns.tolist(), 1)
            require(cached is not None, "CV cache invalid")
            trace = pd.read_csv(base / "predictions" / (attempt["key"] + ".csv"), float_precision="round_trip")
            ids = frame.index[folds.eq(fold)]
            require(trace.row_id.tolist() == ids.tolist() and np.array_equal(trace.truth, y.loc[ids]) and
                    trace.prediction.isin([0, 1]).all() and np.isfinite(trace.probability).all(), "Validation IDs/labels/predictions")
            scores = []
            for label in (0, 1):
                tp = ((trace.truth == label) & (trace.prediction == label)).sum()
                fp = ((trace.truth != label) & (trace.prediction == label)).sum()
                fn = ((trace.truth == label) & (trace.prediction != label)).sum()
                scores.append(2 * tp / (2 * tp + fp + fn))
            row = tables["cv"].loc[tables["cv"].scaler.eq(name) & tables["cv"].fold.eq(fold)].iloc[0]
            require(row.status == "valid" and row.train_rows == len(frame) - len(ids) and
                    row.predicted_rows == row.validation_rows == len(ids) and row.removed_rows == 0, "Fold counts/Keep")
            require(abs(float(np.mean(scores)) - row.f1_macro) < 1e-15, "Independent F1 confusion arithmetic")
    print(f"SAVED_SCALING_VALID FAST={fast} rows={len(frame)} CV=30 Levene=42 n_vis={len(vis_ids)}; no models fitted", flush=True)
    return tables


def scaling_preservation():
    base = config.PROCESSED_DIR / "fast/phase4/scaling"
    before = json.loads((base / "preservation_before.json").read_text(encoding="utf-8"))
    for name, state in before.items():
        path = config.ROOT / name
        require(sha256_file(path) == state["sha256"] and path.stat().st_mtime_ns == state["mtime_ns"], "Accepted file changed: " + name)
    prefix = (base / "accepted_verification.csv").read_bytes()
    require((config.RESULTS_DIR / "tabular_phase4_verification.csv").read_bytes().startswith(prefix), "Accepted verification prefix changed")
    return len(before)


def verify_scaling_smoke_notebook():
    """Execute only a smoke copy; retain accepted upstream notebook outputs."""
    base = config.PROCESSED_DIR / "fast/phase4/scaling"
    base.mkdir(parents=True, exist_ok=True)
    path = config.ROOT / "book/02_preprocessing_tabular.ipynb"
    original = json.loads(path.read_text(encoding="utf-8"))
    copy = base / "smoke_notebook.ipynb"
    atomic_bytes(copy, path.read_bytes())
    env = dict(os.environ, PHASE4_FAST="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    env.update({name: "1" for name in THREAD_ENV})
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
    execute("fresh_kernel_smoke", [sys.executable, "-B", "-X", "utf8", "-c", launcher, "--to", "notebook", "--execute",
                                  "--inplace", str(copy), "--ExecutePreprocessor.timeout=1800"])
    executed = json.loads(copy.read_text(encoding="utf-8"))
    cells = [c for c in executed["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    require([c["execution_count"] for c in cells] == list(range(1, len(cells)+1)), "Fresh smoke kernel cell order")
    require(not any(o["output_type"] == "error" for c in cells for o in c["outputs"]), "Notebook error")
    require("".join("".join(o.get("text", [])) for o in cells[0]["outputs"]) == "FAST=True\n", "Smoke notebook mode")
    images = sum("image/png" in o.get("data", {}) for c in executed["cells"] if c.get("id", "").startswith("phase4a3-") for o in c.get("outputs", []))
    require(images == 7, "Seven shared-ID violin figures required")
    for i, cell in enumerate(original["cells"]):
        if cell.get("id", "").startswith("phase4a3-"):
            require(cell["source"] == executed["cells"][i]["source"], "Notebook source changed during execution")
            original["cells"][i] = executed["cells"][i]
    atomic_bytes(path, (json.dumps(original, ensure_ascii=False, indent=1) + "\n").encode())
    builder = Path(sys.executable).parent / ("jupyter-book.exe" if os.name == "nt" else "jupyter-book")
    execute("book_existing", [str(builder), "build", "book", "--all", "--warningiserror", "--keep-going", "--path-output", str(base / "book_existing")])
    toc = base / "checkpoint_toc.yml"
    atomic_bytes(toc, b"format: jb-book\nroot: index\nchapters:\n  - file: 01_EDA_tabular\n  - file: 02_preprocessing_tabular\n")
    execute("book_checkpoint", [str(builder), "build", "book", "--all", "--warningiserror", "--keep-going", "--toc", str(toc), "--path-output", str(base / "book_checkpoint")])
    execute("git_diff_check", ["git", "diff", "--check"])
    for flags in (("--scaling",), ("--scaling", "--smoke", "--full"), ("--smoke",)):
        result = subprocess.run([sys.executable, "-B", "-m", "src.tabular", *flags], cwd=config.ROOT,
                                env=env, capture_output=True)
        require(result.returncode == 2, "Explicit-mode CLI guard")
    scaling_progress(base, f"Fresh smoke kernel PASS: {len(cells)} code cells; seven scaling figures; upstream outputs retained; both --warningiserror builds PASS")


def run_scaling_verification():
    """Smoke-only computational verification; never starts a full experiment."""
    from unittest import mock
    base = config.PROCESSED_DIR / "fast/phase4/scaling"
    base.mkdir(parents=True, exist_ok=True)
    records = []
    def check(name, action, evidence):
        t = time.perf_counter()
        action()
        records.append({"check": "4A3_SMOKE_" + name, "status": "PASS", "seconds": time.perf_counter() - t,
                        "evidence": "PROVISIONAL smoke verification; " + evidence})
        # Append to exact accepted bytes. Full acceptance is deliberately absent.
        prefix = (base / "accepted_verification.csv").read_bytes()
        suffix = pd.DataFrame(records).to_csv(index=False, header=False, lineterminator="\n").encode()
        atomic_bytes(config.RESULTS_DIR / "tabular_phase4_verification.csv", prefix + suffix)
        scaling_progress(base, "PASS 4A3_SMOKE_" + name)
    def rejects(action):
        try:
            action()
        except (ValueError, OSError):
            return
        raise AssertionError("Expected rejection")
    def mathematical():
        X = pd.DataFrame({"x": [1., 2., 4., 9.], "constant": [3.] * 4})
        standard = make_scaler("Standard").fit_transform(X)
        np.testing.assert_allclose(standard[:, 0], (X.x-X.x.mean())/X.x.std(ddof=0))
        np.testing.assert_allclose(make_scaler("MinMax").fit_transform(X)[:, 0], (X.x-X.x.min())/(X.x.max()-X.x.min()))
        np.testing.assert_allclose(make_scaler("Robust").fit_transform(X)[:, 0], (X.x-X.x.median())/(X.x.quantile(.75)-X.x.quantile(.25)))
        require(rule_choice(.05, 9., .9) == "Standard" and rule_choice(.049, 9., .051) == "Robust" and
                rule_choice(.049, 1.01, .05) == "Quantile-normal" and rule_choice(.049, 1., .05) == "MinMax", "Rule precedence/strict thresholds")
        constant = RuleScaler().fit(X[["constant"]])
        require(constant.chosen_["constant"] == "MinMax" and constant.diagnostics_.p_bh.isna().all(), "Undefined normality policy")
        require((constant.transform(X[["constant"]]).to_numpy() == 0).all(), "Constant transform")
        for name in ("Quantile-uniform", "Quantile-normal"):
            scaler = make_scaler(name)
            require(scaler.n_quantiles == 1000 and scaler.subsample is None and scaler.random_state == 42, "Quantile approved parameters")
            # 1,000 distinct values avoid the intentional small-fixture quantile warning.
            grid = np.linspace(0, 1, 1000).reshape(-1, 1)
            transformed = scaler.fit_transform(grid).ravel()
            expected = grid.ravel() if name == "Quantile-uniform" else stats.norm.ppf(grid.ravel()[1:-1])
            np.testing.assert_allclose(transformed if name == "Quantile-uniform" else transformed[1:-1], expected, rtol=1e-10, atol=1e-10)
        y = pd.Series([0, 0, 1, 1], index=X.index)
        result = scaling_levene(X[["constant"]], y)
        require(result.p_value.isna().all() and result.effect_ratio_1_over_0.isna().all() and result.effect_reason.str.len().gt(0).all(), "Undefined Levene/effect")
        with mock.patch.object(stats, "normaltest", wraps=stats.normaltest) as larger:
            normality_diagnostics(pd.DataFrame({"x": np.random.default_rng(42).normal(size=5001)}))
            require(larger.call_count == 1, "n>5000 normality branch")
        def cv(values):
            return pd.DataFrame([{"scaler": n, "fold": f, "f1_macro": v, "status": "valid", "reason": ""}
                                 for n, v in zip(config.PHASE4_SCALERS, values) for f in range(1, 6)])
        threshold = float(np.float64(.805) - .005)
        table = cv([threshold, .805, .79, .79, .79, .79])
        require(select_scaler(table).loc[lambda x: x.selected, "scaler"].tolist() == ["Standard"], "Inclusive tolerance")
        table.loc[table.scaler.eq("Standard"), "f1_macro"] = np.nextafter(threshold, -np.inf)
        require(select_scaler(table).loc[lambda x: x.selected, "scaler"].tolist() == ["MinMax"], "Unrounded boundary")
        require(not select_scaler(table, fast=True).selected.any(), "Smoke acceptance forbidden")
        rejects(lambda: select_scaler(table.iloc[:-1]))
        table.loc[table.scaler.eq("Rule") & table.fold.eq(1), ["status", "reason", "f1_macro"]] = ["invalid", "fixture error", np.nan]
        require(not select_scaler(table).set_index("scaler").loc["Rule", "eligible"], "Invalid candidate not excluded")
        table.loc[table.scaler.eq("Standard"), "status"] = "invalid"
        rejects(lambda: select_scaler(table))
    check("mathematics_rules_edges_selection", mathematical, "Independent affine/quantile formulas; strict Rule cutoffs; normality branch; NaNs; invalid/default failures; unrounded tolerance and provisional selection")
    def leakage():
        frame, folds = load_development()
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
        X, y = frame.drop(columns=config.CREDIT_TARGET), frame[config.CREDIT_TARGET]
        train, val = X.loc[folds.ne(1)], X.loc[folds.eq(1)]
        for name in config.PHASE4_SCALERS:
            pipeline = scaling_pipeline(name).fit(train, y.loc[train.index])
            before = pipeline.named_steps["classifier"].coef_.copy()
            changed = val.copy()
            changed[numeric_columns(val)] = 1e9
            changed[categorical_columns(val)] = "UNSEEN"
            require(len(pipeline.predict(changed)) == len(val), "Validation removal")
            np.testing.assert_array_equal(before, pipeline.named_steps["classifier"].coef_)
            corr, imp = pipeline.named_steps["correlation"], pipeline.named_steps["imputer"]
            require(corr.fit_ids_ == imp.fit_ids_ == train.index.tolist(), "Training fit IDs")
            numeric = imp.transform(corr.transform(train))[numeric_columns(imp.transform(corr.transform(train)))]
            fitted = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
            independent = make_scaler(name).fit(numeric)
            np.testing.assert_allclose(fitted.transform(numeric), independent.transform(numeric), rtol=0, atol=0)
            if name == "Rule":
                require(fitted.fit_ids_ == train.index.tolist() and fitted.chosen_ == independent.chosen_, "Rule post-treatment train decisions")
        for columns in (numeric_columns(train), categorical_columns(train)):
            for name in config.PHASE4_SCALERS:
                pipeline = scaling_pipeline(name).fit(train[columns], y.loc[train.index])
                require(len(pipeline.predict(val[columns])) == len(val), "Dynamic empty branch")
        rejects(lambda: check_named(train, y.loc[train.index].iloc[::-1]))
    check("leakage_alignment_empty_branches", leakage, "Extreme/unseen validation perturbation; independent train-only scaler refit; Rule train IDs/choices; empty numeric/categorical branches; X/y alignment")
    first, second = run_scaling_review(True, use_cache=False), run_scaling_review(True, use_cache=False)
    def deterministic():
        for key in ("levene", "cv", "choices", "selection"):
            cols = [c for c in first[key] if c != "compute_seconds"]
            pd.testing.assert_frame_equal(first[key][cols], second[key][cols], check_exact=True)
        np.testing.assert_array_equal(first["vis_ids"], second["vis_ids"])
        for name in config.PHASE4_SCALERS:
            pd.testing.assert_frame_equal(first["visuals"][name], second["visuals"][name], check_exact=True)
        validate_saved_scaling(True)
    check("uncached_determinism_and_saved_arithmetic", deterministic, "Two independent 2,000-row runs; six descriptions, 30 folds, 42 Levene/BH; shared IDs; independent F1/Levene/BH and affine invariance")
    third = run_scaling_review(True)
    check("cache_reuse", lambda: require(sum(a["cache_hit"] for a in third["attempts"]) == 36, "Expected all 36 cache hits"),
          "All six descriptive and thirty CV entries reused; saved result checksums remain stable")
    def corruption():
        cv_attempt = next(a for a in third["attempts"] if a["branch"] == "cv")
        path = base / "cv" / (cv_attempt["key"] + ".csv")
        sidecar = path.with_suffix(".meta.json")
        original = sidecar.read_bytes()
        good = json.loads(original)
        identity, schema = good["identity"], good["columns"]
        for bad in (None, [], {}, {**good, "status": "partial"}, {**good, "rows": True},
                    {**good, "details": {"seconds": -1, "warnings": []}}, {**good, "columns": []}):
            atomic_bytes(sidecar, json.dumps(bad).encode())
            require(scaling_cache_read(base / "cv", identity, schema, 1) is None, "Bad metadata accepted")
        atomic_bytes(sidecar, original)
        for key in ("FAST", "upstream", "sample", "parameters", "implementation", "dependencies", "environment", "fold"):
            require(scaling_cache_read(base / "cv", {**identity, key: "changed"}, schema, 1) is None, "Dependency reused")
        prediction = base / "predictions" / (cv_attempt["key"] + ".csv")
        atomic_bytes(prediction, prediction.read_bytes() + b"corruption")
        require(scaling_cache_read(base / "cv", identity, schema, 1) is None, "Trace corruption accepted")
        rerun = run_scaling_review(True)
        require(sum(a["cache_hit"] for a in rerun["attempts"]) == 35, "Expected one corrupted-entry recompute")
        validate_saved_scaling(True)
    check("cache_corruption_invalidation_recompute", corruption, "Malformed sidecars and partial status; mode/upstream/IDs/parameters/code/data/environment/fold invalidation; corrupted trace recomputed, 35 other hits")
    check("fresh_kernel_smoke_book_cli_guards", verify_scaling_smoke_notebook,
          "Fresh smoke-copy execution only; sixteen sequential code cells, seven scaling figures, upstream outputs retained; two saved-output --warningiserror builds; explicit-mode guards; git diff --check. Full execution/acceptance still pending")
    check("accepted_preservation", lambda: scaling_progress(base, f"Preserved {scaling_preservation()} accepted files by bytes/mtime"),
          "Accepted 038d144 artifacts retain bytes/mtime; original twenty verifier rows retain exact byte prefix; no full scaling experiment executed")
    scaling_progress(base, "SMOKE_VERIFICATION_COMPLETE; full execution and full acceptance remain pending")
    return pd.DataFrame(records)


def run_scaling_full_verification():
    """Finalize saved 4A.3 science with two cached full kernels; no CV refits."""
    base = config.PROCESSED_DIR / "full/phase4/scaling"
    run_path = base / "run.json"
    require(run_path.is_file(), "Run the explicit full scaling experiment first")
    if not (base / "user_full_run.json").exists():
        atomic_bytes(base / "user_full_run.json", run_path.read_bytes())
    original_run = json.loads((base / "user_full_run.json").read_text(encoding="utf-8"))
    require(original_run["status"] == "complete" and original_run["accepted_full"], "Original full-run provenance")
    prefix_path = base / "verification_before_finalization.csv"
    if not prefix_path.exists():
        atomic_bytes(prefix_path, (config.RESULTS_DIR / "tabular_phase4_verification.csv").read_bytes())
    snapshot_path = base / "finalization_before.json"
    if not snapshot_path.exists():
        paths = [config.ROOT / name for name in config.PHASE4_SCALING_RESULTS]
        for folder in ("common", "descriptive", "cv", "predictions"):
            paths.extend((base / folder).glob("*"))
        write_json(snapshot_path, {str(p.relative_to(config.ROOT)).replace("\\", "/"):
                   {"sha256": sha256_file(p), "mtime_ns": p.stat().st_mtime_ns} for p in paths if p.is_file()})
    prefix = prefix_path.read_bytes()
    records = []
    def check(name, action, evidence):
        start = time.perf_counter()
        value = action()
        records.append({"check": "4A3_FULL_" + name, "status": "PASS", "seconds": time.perf_counter() - start,
                        "evidence": evidence})
        atomic_bytes(config.RESULTS_DIR / "tabular_phase4_verification.csv", prefix +
                     pd.DataFrame(records).to_csv(index=False, header=False, lineterminator="\n").encode())
        print("PASS 4A3_FULL_" + name, flush=True)
        return value
    tables = check("saved_science_integrity", lambda: validate_saved_scaling(False),
        "All six variants, 30 valid CV scores, 42 Levene/BH tests, 42 Rule diagnostic rows, 5,000 shared visualization IDs; raw/prepared/upstream/code/environment/cache/result checksums; no models fitted")

    def selection_arithmetic():
        # Independent of select_scaler: compute float64 means, sample SDs and
        # direct eligibility against the unrounded maximum in literal design order.
        order = ("Standard", "MinMax", "Robust", "Quantile-uniform", "Quantile-normal", "Rule")
        means = []
        saved = tables["selection"].set_index("scaler")
        for name in order:
            values = tables["cv"].loc[tables["cv"].scaler.eq(name)].sort_values("fold").f1_macro.to_numpy(dtype=np.float64)
            require(len(values) == 5 and np.isfinite(values).all(), "Five required scores")
            mean = float(np.sum(values, dtype=np.float64) / np.float64(5))
            sd = float(np.sqrt(np.sum((values - mean)**2) / np.float64(4)))
            require(mean == saved.loc[name, "mean_f1_macro"], "Independent unrounded mean")
            np.testing.assert_allclose(sd, saved.loc[name, "std_f1_macro"], rtol=1e-14, atol=1e-15)
            means.append(mean)
        threshold = max(means) - .005
        eligible = [name for name, score in zip(order, means) if score >= threshold]
        require(tables["selection"].loc[tables["selection"].within_tolerance, "scaler"].tolist() == eligible, "Independent tolerance set")
        require(tables["selection"].loc[tables["selection"].selected, "scaler"].tolist() == [eligible[0]], "Independent simplest choice")
        write_json(base / "selection_arithmetic.json", {"order": list(order), "means": means,
                   "threshold": threshold, "eligible": eligible, "selected": eligible[0]})
    check("independent_selection", selection_arithmetic,
          "Independent float64 five-fold means and ddof=1 SD; maximum-minus-0.005 inclusive comparison; literal simplicity order; no rounded arithmetic; Standard selected")

    def diagnostics_and_manifests():
        frame, folds = load_development()
        require(len(frame) == 25931 and config.FAST is False, "Full preparation/experiment population")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        identity = run["identity"]
        require(identity["FAST"] is False and identity["input_design"] == "V3.2" and identity["design"] == "V3.5"
                and identity["SEED"] == 42 and all(value == "1" for value in identity["threads"].values()), "Mode/provenance/threads")
        for name in ("Quantile-uniform", "Quantile-normal"):
            parameters = identity["parameters"][name]
            require(parameters["n_quantiles"] == 1000 and parameters["subsample"] is None and parameters["random_state"] == 42, "Quantile approved settings")
        require(len(run["attempts"]) == 36, "Six descriptions and 30 CV cache entries")
        for attempt in run["attempts"]:
            if attempt["branch"] != "cv":
                continue
            meta = json.loads((base / "cv" / (attempt["key"] + ".meta.json")).read_text(encoding="utf-8"))
            fold = attempt["fold"]
            require(meta["identity"]["train_ids"] == fingerprint(frame.index[folds.ne(fold)].tolist()) and
                    meta["identity"]["validation_ids"] == fingerprint(frame.index[folds.eq(fold)].tolist()), "Manifest train/validation IDs")
        for name in config.PHASE4_SCALERS:
            rows = tables["cv"].loc[tables["cv"].scaler.eq(name)]
            require(rows.validation_rows.sum() == rows.predicted_rows.sum() == 25931 and rows.removed_rows.eq(0).all(), "All validation rows preserved per candidate")
        for _, rows in tables["choices"].groupby(["branch", "fold"]):
            require(set(rows.feature) == set(config.CREDIT_NUMERIC) and len(rows) == 7 and rows.normality_test.eq("normaltest").all(), "Full Rule normality family")
            p = rows.p_value.fillna(1.).to_numpy()
            sort = np.argsort(p, kind="stable")
            adjusted = np.empty(7)
            adjusted[sort] = np.minimum(1., np.minimum.accumulate((p[sort] * 7 / np.arange(1, 8))[::-1])[::-1])
            np.testing.assert_allclose(rows.p_bh.to_numpy(), adjusted, rtol=1e-13, atol=0, equal_nan=True)
        levene = tables["levene"]
        expected_p = stats.f.sf(levene.statistic, 1, levene.class_0_rows + levene.class_1_rows - 2)
        np.testing.assert_allclose(levene.p_value, expected_p, rtol=1e-12, atol=0, equal_nan=True)
        require(levene.class_0_rows.eq(20261).all() and levene.class_1_rows.eq(5670).all(), "Full descriptive class counts")
        require(tables["cv"].warning_count.sum() == 0 and not original_run["common_warnings"] and
                all(json.loads(w) == [] for w in levene.warnings), "Reported full numerical warnings")
    check("folds_rule_levene_parameters", diagnostics_and_manifests,
          "Actual manifest train/validation hashes, all 25,931 validation rows per variant; post-Keep Rule families/BH; Levene F-tail p arithmetic; affine invariance from saved validator; approved Quantile settings; V3.2 provenance and one-thread controls; zero numerical warnings")

    def fresh_kernels():
        verify_notebook_and_book(base / "full_verification")
        # Each fresh kernel is required to use every previously validated entry.
        notebook = json.loads((config.ROOT / "book/02_preprocessing_tabular.ipynb").read_text(encoding="utf-8"))
        cell = next(c for c in notebook["cells"] if c.get("id") == "phase4a3-031")
        output = "".join("".join(o.get("text", [])) for o in cell["outputs"])
        require(output.count("cache=True") == 36 and "cache=False" not in output, "Fresh full kernel repeated a scaling fit")
        latest = json.loads(run_path.read_text(encoding="utf-8"))
        require(len(latest["attempts"]) == 36 and all(a["cache_hit"] for a in latest["attempts"]), "Full cache reuse")
        require(sum("image/png" in o.get("data", {}) for c in notebook["cells"] if c.get("id", "").startswith("phase4a3-")
                    for o in c.get("outputs", [])) == 7, "Seven full-sample violin figures")
    check("fresh_kernels_cache_build_diff", fresh_kernels,
          "Two fresh full kernels; original and checkpoint TOC --warningiserror builds; all 15 accepted/scaling result CSVs byte-identical; every scaling entry reused (36/36), no CV refits; seven shared 5,000-ID violin figures; git diff --check")

    def preservation():
        require(scaling_preservation() == 548, "Original preservation manifest")
        before = json.loads(snapshot_path.read_text(encoding="utf-8"))
        for name, metadata in before.items():
            path = config.ROOT / name
            require(sha256_file(path) == metadata["sha256"] and path.stat().st_mtime_ns == metadata["mtime_ns"], "Full result/cache artifact changed: " + name)
        require((config.RESULTS_DIR / "tabular_phase4_verification.csv").read_bytes().startswith(prefix), "Prior accepted/smoke verifier evidence changed")
        # All tracked changes must stay within the explicitly approved scope.
        allowed = {"src/config.py", "src/tabular.py", "book/02_preprocessing_tabular.ipynb", "README.md",
                   "results/tabular_phase4_verification.csv", *config.PHASE4_SCALING_RESULTS}
        changed = subprocess.check_output(["git", "diff", "--name-only", "038d144"], cwd=config.ROOT, text=True, stderr=subprocess.PIPE).splitlines()
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=config.ROOT, text=True, stderr=subprocess.PIPE).splitlines()
        require(set(changed + untracked) <= allowed, "Changes outside approved checkpoint scope")
        require(not subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=config.ROOT, text=True, stderr=subprocess.PIPE).strip(), "Unexpected staged files")
    check("preservation_scope", preservation,
          "548 accepted files retain bytes/mtimes; 108 user full-result/common/descriptive/CV/prediction files retain bytes/mtimes; all 27 prior accepted/smoke verifier rows remain exact byte prefix; only approved 4A.3 scope changed; nothing staged")
    write_json(base / "full_verification_summary.json", {"status": "PASS", "records": records,
        "original_user_elapsed_seconds": original_run["elapsed_seconds"], "selected_scaler": "Standard",
        "full_computation_repeated": False, "approval": "pending user approval"})
    print("FULL_SCALING_VERIFICATION_COMPLETE; Checkpoint 4A.3 awaits approval", flush=True)
    return pd.DataFrame(records)


def prepare_review_clone(clone_name="clean_clone"):
    """Local isolated clone + approved prepared inputs, never any full Phase 4 cache.

    No experiment is started. Overlay only the five authorized uncommitted fix
    files so a pre-commit review tests the actual fixes, not baseline source.
    """
    import shutil
    base = config.PROCESSED_DIR / "fast/phase4/review_fixes"
    base.mkdir(parents=True, exist_ok=True)
    require(Path(clone_name).name == clone_name, "Clone name must be a single directory name")
    clone = (base / clone_name).resolve()
    require(clone.is_relative_to(config.ROOT.resolve()), "Review clone must stay inside workspace")
    require(not (clone / "data/processed/full/phase4").exists(),
            "Review clone already has full Phase 4 data; preserve it and inspect its completed evidence")
    if not (clone / ".git").exists():
        require(not clone.exists(), "Clone destination must be new")
        process = subprocess.run(["git", "clone", "--no-hardlinks", str(config.ROOT), str(clone)],
                                 capture_output=True, text=True)
        require(process.returncode == 0, "Local clone failed: " + process.stderr)
        process = subprocess.run(["git", "checkout", "--detach", "2f456a3"], cwd=clone,
                                 capture_output=True, text=True)
        require(process.returncode == 0, "Baseline checkout failed: " + process.stderr)
    fixes = ("src/config.py", "src/tabular.py", "book/02_preprocessing_tabular.ipynb", "README.md",
             "results/tabular_phase4_verification.csv")
    for name in fixes:
        shutil.copy2(config.ROOT / name, clone / name)
    # Copy bytes, never hardlink data that corruption fixtures will edit.
    sources = [p for p in config.RAW_DIR.rglob("*") if p.is_file()]
    sources += [p for p in config.PROCESSED_DIR.glob("*") if p.is_file()]
    sources += [p for p in (config.PROCESSED_DIR / "full").glob("*") if p.is_file()]
    for source in sources:
        target = clone / source.relative_to(config.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha256_file(target) != sha256_file(source):
            shutil.copy2(source, target)
    require(not (clone / "data/processed/full/phase4").exists(), "Full Phase 4 must be absent")
    write_json(clone / "review_clone_setup.json", {"baseline": "2f456a3", "full_phase4_present_at_setup": False,
               "copied_prepared_inputs_only": True, "overlay": {n: sha256_file(clone / n) for n in fixes},
               "runtime_python": sys.executable, "blas": blas_runtime(),
               "baseline_csv_sha256": {n: sha256_file(clone / "results" / n) for n in config.PHASE4_SCIENTIFIC_RESULTS},
               "notebook_sources": fingerprint([c["source"] for c in json.loads((clone / "book/02_preprocessing_tabular.ipynb").read_text(encoding="utf-8"))["cells"]])})
    print("REVIEW_CLONE_READY", str(clone), "full Phase 4 absent; no experiment launched", flush=True)
    return clone


def verify_regenerated_evidence(fast=False):
    """Reconstruct ALL 15 scientific tables from strict regenerated caches.

    Never substitutes results/ baseline copies for regenerated evidence and never
    fits a model. Metadata, predictions, masks, folds, statistics and selections
    are checked before an execution verdict can be emitted.
    """
    base = config.PROCESSED_DIR / ("fast" if fast else "full") / "phase4"
    result_dir = base if fast else generated_results_dir()
    runs = {part: json.loads((base / part / "run.json").read_text(encoding="utf-8"))
            for part in ("", "outlier", "scaling")}
    runtime = blas_runtime()
    development, folds = load_development()
    if fast:
        ids = make_sample_ids(development, folds)
        development, folds = development.loc[ids], folds.loc[ids]
    require(len(development) == (2000 if fast else 25931), "Regenerated population")
    for part, run in runs.items():
        identity = run["identity"]
        require(identity["FAST"] is fast and identity["blas"] == runtime, "Cache mode/actual BLAS mismatch")
        require(identity["source"] == source_contract(config.ROOT), "Cache source identity changed")
        for dep, digest in identity["dependencies"].items():
            path = config.ROOT / dep if dep.startswith("data/") else config.PROCESSED_DIR / dep
            require(canonical_text_sha256(path) == digest, "Cache dependency changed: " + dep)
        require(identity["python"] == platform.python_version() and
                all(importlib.metadata.version(k) == v for k, v in identity["environment"].items()), "Cache environment changed")
    require(runs[""]["identity"]["implementation"] == sha256_file(Path(__file__)), "Reconstruction code changed")
    source = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    out_code = fingerprint([ast.dump(n) for n in source.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                           and n.name not in ("run_outlier_verification", "verify_notebook_and_book", "run_checkpoint_verification")])
    require(runs["outlier"]["identity"]["implementation"] == out_code, "Outlier code changed")
    require(runs["scaling"]["identity"] == scaling_identity(fast, development, folds), "Scaling code/dependencies changed")
    tables = {}
    def save(name, table, section=""):
        path = (base / section if fast else result_dir) / name
        stored = pd.read_csv(path, float_precision="round_trip")
        require(scientific_digest(stored) == scientific_digest(table), "Regenerated cache/result mismatch: " + name)
        tables[name] = stored
    def cached(part, folder, attempt, reconstruction=False):
        directory = base / part / folder
        meta = json.loads((directory / (attempt["key"] + ".meta.json")).read_text(encoding="utf-8"))
        require(all(meta["identity"].get(k) == v for k, v in runs[part]["identity"].items()), "Cache/run linkage")
        value = (cache_read(directory, meta["identity"]) if reconstruction else
                 outlier_cache_read(directory, meta["identity"], meta["columns"], meta["rows"]))
        require(value is not None, "Invalid regenerated evidence cache")
        return value, meta
    mask = make_missingness_mask(development[list(config.CREDIT_NUMERIC)])
    require(sha256_file(base / "mask.csv") == runs[""]["identity"]["mask"], "Mask integrity")
    pd.testing.assert_frame_equal(mask, pd.read_csv(base / "mask.csv", float_precision="round_trip"), check_exact=True)
    sample = pd.read_csv(base / "sample_ids.csv")
    require(sha256_file(base / "sample_ids.csv") == runs[""]["identity"]["sample"] and
            sample.row_id.tolist() == development.index.tolist() and np.array_equal(sample.validation_fold, folds), "Manifest/sample integrity")
    diag, records = [], []
    attempts = runs[""]["attempts"]
    require([(a["method"], a["fold"]) for a in attempts] == [(m, f) for m in config.PHASE4_METHODS for f in range(1, 6)], "All reconstruction configurations")
    masked = apply_mask(development[list(config.CREDIT_NUMERIC)], mask)
    for a in attempts:
        (scores, meta), _ = cached("", "reconstruction", a, True)
        train, val = masked.loc[folds.ne(a["fold"])], masked.loc[folds.eq(a["fold"])]
        for row in scores.itertuples():
            require(row.train_sd == float(train[row.feature].std(ddof=1)), "Training normalization SD")
            require(row.n_scored == len(mask.loc[mask.feature.eq(row.feature) & mask.row_id.isin(val.index)]), "Reconstruction scoring cells")
            if row.train_sd > 0:
                require(row.nrmse == row.rmse / row.train_sd, "NRMSE arithmetic")
        require(meta["score"] == float(scores.nrmse.mean()), "Fold macro arithmetic")
        diag.append(scores.assign(method=a["method"], fold=a["fold"]))
        records.append({"method": a["method"], "fold": a["fold"], "nrmse": meta["score"], "train_rows": len(train), "validation_rows": len(val),
                        "compute_seconds": meta["compute_seconds"], "warning_count": len(meta["warnings"]),
                        "iterations": json.dumps(meta["iterations"], sort_keys=True),
                        "convergence_warnings": sum(w["category"] == "ConvergenceWarning" for w in meta["warnings"])})
    diag, cv = pd.concat(diag, ignore_index=True), pd.DataFrame(records)
    summary = cv.groupby("method", sort=False).agg(mean_nrmse=("nrmse", "mean"), std_nrmse=("nrmse", "std"), n_folds=("fold", "count"),
             compute_seconds=("compute_seconds", "sum"), warnings=("warning_count", "sum"), convergence_warnings=("convergence_warnings", "sum")).reset_index()
    for feature in config.CREDIT_NUMERIC:
        values = diag.loc[diag.feature.eq(feature)].groupby("method").rmse.agg(["mean", "std"])
        summary[f"rmse_{feature}_mean"], summary[f"rmse_{feature}_std"] = summary.method.map(values["mean"]), summary.method.map(values["std"])
    summary["eligible"] = summary.method.isin(config.PHASE4_CANDIDATES)
    independent_imputer = min(config.PHASE4_CANDIDATES, key=lambda m: float(np.mean(cv.loc[cv.method.eq(m), "nrmse"].to_numpy(dtype=np.float64))))
    require(independent_imputer == runs[""]["selected_imputer"] and (fast or independent_imputer == "mice"), "Independently recomputed imputer choice changed")
    selection = pd.DataFrame([{"selected_imputer": independent_imputer, "mean_nrmse": float(summary.set_index("method").loc[independent_imputer, "mean_nrmse"]),
                 "FAST": fast, "accepted_full": not fast, "rule": "minimum_unrounded_fold_macro_nrmse_exact_ties_in_approved_order"}])
    for key, table in (("folds", cv), ("diagnostics", diag), ("summary", summary), ("selection", selection)):
        save("tabular_imputation_" + key + ".csv", table)
    out = base / "outlier"
    common_id = {**runs["outlier"]["identity"], "branch": "common_space", "parameters": parameter_metadata(make_imputer("mice").get_params()), "scaler": StandardScaler().get_params()}
    common_meta = json.loads((out / "common" / (fingerprint(common_id) + ".meta.json")).read_text(encoding="utf-8"))
    common = outlier_cache_read(out / "common", common_id, ["row_id", *config.CREDIT_NUMERIC], len(development))
    require(common is not None, "Outlier common cache")
    C, common_detail = common[0].set_index("row_id"), common[1]
    require(C.index.equals(development.index), "Outlier common alignment")
    flags, rates, treatment_records = pd.DataFrame(index=C.index), [], []
    diagnostics = [{"branch": "description", "item": "common_space", "seconds": common_detail["seconds"], "warnings": json.dumps(common_detail["warnings"]),
                    "details": json.dumps({"rows": len(C), "dimensions": C.shape[1], "duplicate_rows_beyond_first": int(C.duplicated().sum()),
                                           "rows_in_duplicate_groups": int(C.duplicated(keep=False).sum()), "unique_points": len(C.drop_duplicates())})}]
    require(len(runs["outlier"]["attempts"]) == 24, "All detector/treatment configurations")
    for a in runs["outlier"]["attempts"]:
        if a["branch"] != "description":
            continue
        (table, detail), meta = cached("outlier", "descriptive", a)
        if a["branch"] == "description":
            require(table.row_id.tolist() == C.index.tolist(), "Detector ID alignment")
            flags[a["item"]] = table.outlier.to_numpy(dtype=bool)
            rates.append({"detector": a["item"], "rows": len(C), "outliers": int(table.outlier.sum()), "rate": float(table.outlier.mean()),
                          "compute_seconds": detail["seconds"], "warning_count": len(detail["warnings"]), "eps": detail["eps"]})
            diagnostics.append({"branch": "description", "item": a["item"], "seconds": detail["seconds"], "warnings": json.dumps(detail["warnings"]), "details": json.dumps(meta["identity"]["parameters"])})
    jaccard, bounds = jaccard_tables(flags)
    treatment_cv, treatment_diagnostics = verify_treatment_evidence(out, runs["outlier"], development, folds)
    diagnostics.extend(treatment_diagnostics)
    ks = removal_ks(C, flags)
    treatment_selection = select_treatment(treatment_cv, fast)
    # Independent choice arithmetic excludes the whole candidate on any failure.
    means = {m: float(np.mean(rows.f1_macro.to_numpy(dtype=np.float64)))
             for m in config.PHASE4_TREATMENTS
             for rows in [treatment_cv.loc[treatment_cv.treatment.eq(m)]]
             if ("status" not in rows or rows.status.eq("valid").all())}
    chosen = next(m for m in config.PHASE4_TREATMENTS if m in means and means[m] >= max(means.values()) - .005)
    require(chosen == treatment_selection.loc[treatment_selection.provisional_choice, "treatment"].iloc[0] and (fast or chosen == "Keep"), "Independently recomputed treatment choice changed")
    for key, table in (("rates", pd.DataFrame(rates)), ("jaccard", jaccard.rename_axis("detector").reset_index()), ("jaccard_bounds", bounds.rename_axis("detector").reset_index()),
                       ("ks", ks), ("cv", treatment_cv), ("diagnostics", pd.DataFrame(diagnostics)), ("selection", treatment_selection)):
        save("tabular_outlier_" + key + ".csv", table, "outlier")
    scaling = validate_saved_scaling(fast)
    scale_base = base / "scaling"
    common_id = {**runs["scaling"]["identity"], "branch": "common_post_treatment"}
    common = scaling_cache_read(scale_base / "common", common_id, ["row_id", *config.CREDIT_NUMERIC], len(development))[0].set_index("row_id")
    y = development[config.CREDIT_TARGET]
    baseline, _ = _capture_warnings(lambda: scaling_levene(common, y))
    levene, choices, scale_cv = [], [], []
    for a in runs["scaling"]["attempts"]:
        folder = "descriptive" if a["branch"] == "descriptive" else "cv"
        meta = json.loads((scale_base / folder / (a["key"] + ".meta.json")).read_text(encoding="utf-8"))
        cached_value = scaling_cache_read(scale_base / folder, meta["identity"], meta["columns"], meta["rows"])
        require(cached_value is not None, "Scaling regenerated payload")
        payload, detail = cached_value
        choices.extend(detail["choices"])
        if folder == "cv":
            scale_cv.append(payload)
        else:
            tests, caught = _capture_warnings(lambda: scaling_levene(payload.set_index("row_id"), y))
            tests["scaler"] = a["scaler"]
            for column in ("statistic", "p_value", "effect_ratio_1_over_0"):
                tests["baseline_" + column] = baseline[column].to_numpy()
            tests["compute_seconds"], tests["warnings"] = detail["seconds"], json.dumps(detail["warnings"] + caught, sort_keys=True)
            levene.append(tests)
    levene = pd.concat(levene, ignore_index=True)
    valid = levene.p_value.notna(); levene["p_bh_42"] = np.nan
    levene.loc[valid, "p_bh_42"] = multipletests(levene.p_value.fillna(1.), method="fdr_bh")[1][valid]
    levene["planned_family_size"] = 42
    choices = pd.DataFrame(choices, columns=["feature", "n", "normality_test", "statistic", "p_value", "skewness", "iqr_outlier_rate", "undefined_reason", "p_bh", "chosen", "branch", "fold", "fit_ids_hash"])
    scale_cv = pd.concat(scale_cv, ignore_index=True)
    scale_selection = select_scaler(scale_cv, fast)
    means = {m: float(np.mean(scale_cv.loc[scale_cv.scaler.eq(m), "f1_macro"].to_numpy(dtype=np.float64))) for m in config.PHASE4_SCALERS}
    scaler_choice = next(m for m in config.PHASE4_SCALERS if means[m] >= max(means.values()) - .005)
    require(scaler_choice == scale_selection.loc[scale_selection.provisional_choice, "scaler"].iloc[0] and (fast or scaler_choice == "Standard"), "Independently recomputed scaler choice changed")
    for key, table in (("levene", levene), ("choices", choices), ("cv", scale_cv), ("selection", scale_selection)):
        save("tabular_scaling_" + key + ".csv", table, "scaling")
    # Domains are checked independently of matching selections or baselines.
    for name, table in tables.items():
        for metric in ("f1_macro", "mean_f1_macro", "p_value", "p_bh_63", "p_bh_42", "rate", "D", "pi"):
            if metric in table:
                require(table[metric].dropna().between(0, 1).all(), "Scientific metric domain: " + name + "/" + metric)
        for metric in ("nrmse", "rmse", "mean_nrmse", "train_sd", "statistic", "effect_ratio_1_over_0"):
            if metric in table:
                require(np.isfinite(table[metric].dropna()).all() and table[metric].dropna().ge(0).all(), "Scientific finite/nonnegative metric: " + metric)
    require(len(tables) == 15 and (ks.loc[ks.D.notna(), "D"] <= ks.loc[ks.D.notna(), "pi"] + 1e-15).all(), "All tables and nested KS bound")
    print("REGENERATED_EVIDENCE_VALID: 15 tables reconstructed from caches; masks/folds/IDs/statistics and independent selections valid; no fits", flush=True)
    return {"status": "PASS", "scientific_results": {name: scientific_digest(table) for name, table in tables.items()},
            "regenerated_csv_sha256": {name: sha256_file((base / ("outlier" if name.startswith("tabular_outlier") else "scaling" if name.startswith("tabular_scaling") else "") if fast else result_dir) / name) for name in tables},
            "selection": [independent_imputer, chosen, scaler_choice], "blas": runtime, "FAST": fast}


def verify_review_clone(exact=False):
    """Validate cold regenerated science. Difference reporting is not acceptance."""
    setup = json.loads((config.ROOT / "review_clone_setup.json").read_text(encoding="utf-8"))
    require(setup["full_phase4_present_at_setup"] is False and setup["baseline"] == "2f456a3", "Genuine cold clone setup")
    for name in ("src/config.py", "src/tabular.py"):
        require(sha256_file(config.ROOT / name) == setup["overlay"][name], "Clone source changed after setup")
    require(setup["blas"] == blas_runtime(), "Cold clone kernel differs from prepared verification environment")
    for name, digest in setup["baseline_csv_sha256"].items():
        require(sha256_file(config.RESULTS_DIR / name) == digest, "Cold clone accepted reference bytes changed: " + name)
    require(sha256_file(config.ROOT / "book/02_preprocessing_tabular.ipynb") != setup["overlay"]["book/02_preprocessing_tabular.ipynb"],
            "Notebook outputs were never refreshed after cold setup")
    notebook = json.loads((config.ROOT / "book/02_preprocessing_tabular.ipynb").read_text(encoding="utf-8"))
    require(fingerprint([c["source"] for c in notebook["cells"]]) == setup["notebook_sources"], "Cold notebook sources changed")
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    require([c["execution_count"] for c in cells] == list(range(1, len(cells)+1)), "Cold clone cell order")
    require(not any(o["output_type"] == "error" for c in cells for o in c["outputs"]), "Cold clone notebook errors")
    require("".join("".join(o.get("text", [])) for o in cells[0]["outputs"]) == "FAST=False\n", "Cold clone full mode")
    streams = "".join("".join(o.get("text", [])) for c in cells for o in c["outputs"] if o["output_type"] == "stream")
    require("Active OpenBLAS: " + json.dumps(blas_runtime(), sort_keys=True) in streams, "Notebook did not record the requested active kernels")
    regenerated = verify_regenerated_evidence(False)
    differences = numerical_difference_report()
    if exact:
        verify_exact_scientific_results()
    result = {**regenerated, "status": "PASS" if differences["numerical_acceptance"] == "EXACT_MATCH" else "REVIEW_REQUIRED",
              "execution_integrity": "PASS", "scientific_invariants": "PASS", "baseline": "2f456a3", "cold_full_notebook": True,
              "numerical_report": differences, "timing_fields_excluded": list(config.PHASE4_TIMING_FIELDS), "code_cells": len(cells)}
    write_json(config.ROOT / "review_clone_evidence.json", result)
    print("COLD_CLONE_EXECUTION_PASS: regenerated caches and all 15 regenerated scientific tables verified; no model fits", flush=True)
    print("NUMERICAL_ACCEPTANCE=" + differences["numerical_acceptance"], flush=True)
    return result



def compare_review_clones(default_name="b2_full_default", haswell_name="b2_full_haswell"):
    """Compare the two students' regenerated full runs; never fits or accepts drift."""
    base = config.PROCESSED_DIR / "fast/phase4/review_fixes"
    roots = [base / default_name, base / haswell_name]
    evidence = [json.loads((root / "review_clone_evidence.json").read_text(encoding="utf-8")) for root in roots]
    for root, item in zip(roots, evidence):
        require(item["execution_integrity"] == item["scientific_invariants"] == "PASS" and
                item["selection"] == ["mice", "Keep", "Standard"], "Full regenerated evidence not valid")
        for name, digest in item["regenerated_csv_sha256"].items():
            require(sha256_file(root / "data/processed/full/phase4" / config.PHASE4_GENERATED_RESULTS / name) == digest, "Pair comparison evidence changed")
    require(evidence[0]["blas"]["requested_core"] == "automatic" and
            evidence[1]["blas"]["requested_core"].casefold() == "haswell" and
            all(item["core"].casefold() == "haswell" for item in evidence[1]["blas"]["libraries"]), "Default/Haswell actual kernel evidence")
    report = numerical_difference_report(roots[1] / "data/processed/full/phase4" / config.PHASE4_GENERATED_RESULTS,
                                        roots[0] / "data/processed/full/phase4" / config.PHASE4_GENERATED_RESULTS,
                                        output=base / "b2_full_comparison")
    write_json(base / "b2_full_comparison" / "evidence.json", {"execution_integrity": "PASS", "runs": evidence, "comparison": report})
    print("PAIR_EXECUTION_VALID; NUMERICAL_ACCEPTANCE=" + report["numerical_acceptance"], flush=True)
    return report



def run_g01_verification():
    """V3.6 G-01: real full-mode export in small isolated failure fixtures.

    The 200-row fixture is not a full scientific experiment or new baseline.
    Methods/parameters stay unchanged; only population/prerequisite providers
    are injected. No accepted full cache is read as a fixture computation.
    """
    from unittest import mock
    import contextlib
    import shutil
    original_root, original_results = config.ROOT, config.RESULTS_DIR
    base = config.PROCESSED_DIR / "fast/phase4/review_fixes" / ("g01_" + str(time.time_ns()))
    base.mkdir(parents=True)
    tracked = subprocess.check_output(["git", "ls-files"], cwd=original_root, text=True).splitlines()
    protected = {original_root / p for p in tracked if p != "results/tabular_phase4_verification.csv"}
    protected.update(p for p in (config.PROCESSED_DIR / "full").rglob("*") if p.is_file())
    for profile in ("b2_full_default", "b2_full_haswell", "b2_full_comparison"):
        protected.update(p for p in (base.parent / profile).rglob("*") if p.is_file())
    snapshot = {str(p.relative_to(original_root)): {"sha256": sha256_file(p), "mtime_ns": p.stat().st_mtime_ns}
                for p in protected if p.is_file()}
    write_json(base / "preservation.json", snapshot)
    prefix = (original_results / "tabular_phase4_verification.csv").read_bytes()
    frame, folds = load_development()
    ids = make_sample_ids(frame, folds, size=200)
    frame, folds = frame.loc[ids], folds.loc[ids]
    records = []
    def check(name, action, evidence):
        start = time.perf_counter()
        action()
        records.append({"check": "G01_" + name + "__" + base.name[4:], "status": "PASS", "seconds": time.perf_counter() - start, "evidence": evidence})
        write_json(base / "checks.json", {"status": "RUNNING", "records": records})
        print("PASS G01_" + name, flush=True)
    def rejects(action, kind=SafetyContractViolation):
        try:
            action()
        except kind:
            return
        raise AssertionError("Expected rejection: " + kind.__name__)
    @contextlib.contextmanager
    def fixture(name):
        root = base / name
        (root / "results").mkdir(parents=True)
        for dep in ("full/credit_development.csv", "credit_cv_folds.csv", "credit_split.csv"):
            target = root / "data/processed" / dep
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(config.PROCESSED_DIR / dep, target)
        for csv in config.PHASE4_SCIENTIFIC_RESULTS:
            shutil.copy2(original_results / csv, root / "results" / csv)
        with mock.patch.multiple(config, ROOT=root, RESULTS_DIR=root / "results", PROCESSED_DIR=root / "data/processed"), \
             mock.patch.object(sys.modules[__name__], "load_development", return_value=(frame, folds)), \
             mock.patch.object(sys.modules[__name__], "source_contract", return_value={"fixture": "G01_200_rows"}), \
             mock.patch.object(sys.modules[__name__], "imputation_prerequisite", return_value={"selection": pd.read_csv(original_results / "tabular_imputation_selection.csv")}):
            yield root
    builder = treatment_pipeline
    def injected(target, failure, one_fold=True):
        count = 0
        def build(name, *args):
            nonlocal count
            pipeline = builder(name, *args)
            if name == target:
                count += 1
                if not one_fold or count == 2:
                    def fail(*args, **kwargs):
                        raise failure
                    pipeline.fit = fail
            return pipeline
        return build
    holder = {}
    def exclusion():
        with fixture("full_exclusion") as root, mock.patch.object(sys.modules[__name__], "treatment_pipeline", injected("Capping", ValueError("G01 estimator-local fold failure"))):
            result = run_outlier_review(False, use_cache=False)
            cv, selection = result["cv"], result["selection"].set_index("treatment")
            require(len(cv) == 15 and cv.status.eq("invalid").sum() == 1 and cv.loc[cv.status.eq("invalid"), "fold"].tolist() == [2], "Single failure, fifteen terminal folds")
            require(not selection.loc["Capping", "eligible"] and not selection.loc["Capping", "selected"] and
                    pd.isna(selection.loc["Capping", "mean_f1_macro"]) and bool(selection.loc["Capping", "exclusion_reason"]), "Whole candidate excluded without surviving-fold mean")
            out = config.PROCESSED_DIR / "full/phase4/outlier"
            run = json.loads((out / "run.json").read_text())
            reconstructed, diagnostics = verify_treatment_evidence(out, run, frame, folds)
            require(scientific_digest(reconstructed) == scientific_digest(cv) and len(diagnostics) == 15, "Failure-aware regenerated evidence")
            for name in ("cv", "selection"):
                scientific_result_identity(generated_results_dir() / f"tabular_outlier_{name}.csv")
            require(selection.selected.sum() == 1 and selection.accepted_full.all(), "Full-mode isolated selection export")
            # Fill unrelated tables from immutable references only for reporting;
            # they are not claimed to be fixture-regenerated scientific evidence.
            for name in config.PHASE4_SCIENTIFIC_RESULTS:
                path = generated_results_dir() / name
                if not path.exists():
                    shutil.copy2(original_results / name, path)
            report = numerical_difference_report(output=root / "report")
            require(report["numerical_acceptance"] == "REVIEW_REQUIRED" and report["tolerance"] is None, "Exclusion differences disclosed, never auto-accepted")
            failure = next(a for a in run["attempts"] if a.get("status") == "invalid")
            path = out / "failures" / (failure["key"] + ".json")
            saved = path.read_bytes()
            atomic_bytes(path, saved + b" ")
            rejects(lambda: verify_treatment_evidence(out, run, frame, folds))
            atomic_bytes(path, saved)
            changed = json.loads(json.dumps(run)); changed["identity"]["SEED"] = -1
            rejects(lambda: verify_treatment_evidence(out, changed, frame, folds))
            rejects(lambda: write_csv(config.RESULTS_DIR / "tabular_outlier_cv.csv", cv))
            rejects(lambda: scientific_result_identity(generated_results_dir() / "tabular_outlier_cv.csv", exact=True))
            holder["cv"] = cv
    check("full_exclusion_export_evidence", exclusion, "ISOLATED 200-row full-mode runner; one Capping fold fails, all 15 terminal outcomes retained, failed candidate excluded/no surviving mean; export/identity/evidence reconstruction and difference reporting pass; exact/canonical checks reject altered science; failure checksum/dependency tampering rejected")
    def contracts():
        cv = holder["cv"]
        for broken in (cv.iloc[:-1], pd.concat([cv, cv.iloc[[0]]]), cv.assign(status="pending"), cv.drop(columns="reason")):
            rejects(lambda b=broken: select_treatment(b))
            rejects(lambda b=broken: validate_scientific_frame("tabular_outlier_cv.csv", b))
        default = cv.copy(); default.loc[default.treatment.eq("Keep") & default.fold.eq(1), ["f1_macro", "status", "reason"]] = [np.nan, "invalid", "default failure"]
        rejects(lambda: select_treatment(default))
        smoke = select_treatment(cv, True)
        require(not smoke.selected.any() and not smoke.accepted_full.any(), "Smoke cannot select officially")
        for column in ("encoder", "candidate", "sampler"):
            summary = candidate_fold_summary(cv.rename(columns={"treatment": column}), column, config.PHASE4_TREATMENTS, "Keep")
            require(not summary.set_index("candidate").loc["Capping", "eligible"], "Reusable outcome contract")
        edge = pd.DataFrame([{"treatment": m, "fold": f, "f1_macro": v} for m, v in zip(config.PHASE4_TREATMENTS, (.795, .8, .79)) for f in range(1, 6)])
        require(select_treatment(edge).loc[lambda x: x.selected, "treatment"].tolist() == ["Keep"], "Absolute inclusive 0.005 threshold")
        edge.loc[edge.treatment.eq("Keep"), "f1_macro"] = np.nextafter(.8 - .005, -np.inf)
        require(select_treatment(edge).loc[lambda x: x.selected, "treatment"].tolist() == ["Capping"], "Unrounded boundary")
    check("P8_terminal_schema_reuse", contracts, "Incomplete/duplicate/pending/unpaired outcomes and failed default rejected; smoke never official; candidate-column contract reused for encoder/feature-selector/sampler fixtures; inclusive 0.005 and nextafter boundary checked")
    def fatal_paths():
        for name, target, error in (("default", "Keep", ValueError("default failure")),
                                    ("safety", "Capping", SafetyContractViolation("alignment/leakage fixture")),
                                    ("infrastructure", "Capping", MemoryError("OOM fixture"))):
            with fixture(name), mock.patch.object(sys.modules[__name__], "treatment_pipeline", injected(target, error, False)):
                rejects(lambda: run_outlier_review(False, use_cache=False), MemoryError if name == "infrastructure" else SafetyContractViolation)
                require(not (generated_results_dir() / "tabular_outlier_selection.csv").exists(), "Aborted experiment published selection")
        iterator = iter_manifest_folds
        with fixture("incomplete"), mock.patch.object(sys.modules[__name__], "iter_manifest_folds",
                side_effect=lambda X, f: (item for item in iterator(X, f) if item[0] != 5)):
            rejects(lambda: run_outlier_review(False, use_cache=False))
            require(not (generated_results_dir() / "tabular_outlier_selection.csv").exists(), "Incomplete experiment published selection")
    check("fatal_no_publication", fatal_paths, "Real full-mode runner: failed Keep, non-default SafetyContractViolation and MemoryError, and missing terminal folds stop; no regenerated official selection published")
    def success_and_smoke():
        with fixture("success"):
            result = run_outlier_review(False, use_cache=False)
            require("status" not in result["cv"] and "eligible" not in result["selection"], "Successful schemas changed")
            out = config.PROCESSED_DIR / "full/phase4/outlier"
            run = json.loads((out / "run.json").read_text())
            cv, diagnostics = verify_treatment_evidence(out, run, frame, folds)
            require(scientific_digest(cv) == scientific_digest(result["cv"]) and len(diagnostics) == 15, "Successful evidence reconstruction")
            cached = run_outlier_review(False)
            require(sum(a["cache_hit"] for a in cached["attempts"]) == 24, "Actual 24/24 hits")
            require(scientific_digest(cached["cv"]) == scientific_digest(result["cv"]), "Cached determinism")
            attempt = next(a for a in cached["attempts"] if a["branch"] == "treatment_cv")
            path = out / "cv" / (attempt["key"] + ".csv")
            original = path.read_bytes()
            atomic_bytes(path, original + b" ")
            rejects(lambda: verify_treatment_evidence(out, run, frame, folds))
            repaired = run_outlier_review(False)
            require(sum(a["cache_hit"] for a in repaired["attempts"]) == 23, "Corrupt cache not selectively regenerated")
            require(scientific_digest(repaired["cv"]) == scientific_digest(result["cv"]), "Cache repair science changed")
            with mock.patch.object(sys.modules[__name__], "make_sample_ids", return_value=frame.index.to_numpy()):
                smoke = run_outlier_review(True, use_cache=False)
            require(not smoke["selection"].selected.any() and all(not a["cache_hit"] for a in smoke["attempts"]), "Smoke isolation")
            require((config.PROCESSED_DIR / "fast/phase4/outlier/run.json").is_file(), "Smoke evidence missing")
    check("success_cache_smoke", success_and_smoke, "Real unchanged-parameter 200-row fixture; legacy success schemas; strict evidence; actual 24/24 full hits, 23/24 after selective checksum-corruption recovery with exact science; smoke cold 0/24 hits, no official selection, separate paths")
    def preservation():
        for name in config.PHASE4_SCIENTIFIC_RESULTS:
            scientific_result_identity(original_results / name, exact=True)
        for name, state in snapshot.items():
            path = original_root / name
            require(sha256_file(path) == state["sha256"] and path.stat().st_mtime_ns == state["mtime_ns"], "Protected artifact changed: " + name)
        require((original_results / "tabular_phase4_verification.csv").read_bytes() == prefix, "Prior verifier changed")
    check("accepted_artifact_preservation", preservation, f"All 15 canonical scientific identities exact; {len(snapshot)} tracked/full/cache/profile artifacts retain bytes/mtimes; previous verification rows preserved; no accepted full experiments rerun")
    evidence = {"status": "PASS", "gate": "G-01", "design": "V3.6", "fixture_rows": len(frame),
                "full_scientific_experiments_rerun": False, "protected_files": len(snapshot), "records": records}
    write_json(base / "checks.json", evidence)
    atomic_bytes(original_results / "tabular_phase4_verification.csv", prefix + pd.DataFrame(records).to_csv(index=False, header=False, lineterminator="\n").encode())
    print("G01_PASS " + str(base.relative_to(original_root)), flush=True)
    return evidence


def run_review_fix_verification():
    """F1-F7 smoke/fixture checks only. The cold full clone run is USER work."""
    from unittest import mock
    import contextlib
    base = config.PROCESSED_DIR / "fast/phase4/review_fixes"
    # Capture this invocation's accepted artifacts; no pre-existing local fixture
    # or hard-coded file count is required to reproduce the verifier.
    tracked = subprocess.check_output(["git", "ls-files"], cwd=config.ROOT, text=True).splitlines()
    mutable = {"src/config.py", "src/tabular.py", "README.md",
               "book/02_preprocessing_tabular.ipynb", "results/tabular_phase4_verification.csv"}
    protected = {config.ROOT / name for name in tracked if name not in mutable}
    protected.update(p for p in config.RAW_DIR.rglob("*") if p.is_file())
    protected.update(p for p in config.PROCESSED_DIR.glob("*") if p.is_file())
    protected.update(p for p in (config.PROCESSED_DIR / "full").rglob("*") if p.is_file())
    snapshot = {str(p.relative_to(config.ROOT)): {"sha256": sha256_file(p), "mtime_ns": p.stat().st_mtime_ns}
                for p in protected if p.is_file()}
    write_json(base / "main_preservation.json", snapshot)
    clone = prepare_review_clone("smoke_clone_" + str(time.time_ns()))
    prefix = (config.RESULTS_DIR / "tabular_phase4_verification.csv").read_bytes()
    records = []
    def check(name, action, evidence):
        start = time.perf_counter()
        action()
        records.append({"check": "P4_REVIEW_" + name, "status": "PASS", "seconds": time.perf_counter() - start,
                        "evidence": evidence})
        atomic_bytes(config.RESULTS_DIR / "tabular_phase4_verification.csv", prefix +
                     pd.DataFrame(records).to_csv(index=False, header=False, lineterminator="\n").encode())
        print("PASS P4_REVIEW_" + name, flush=True)
    @contextlib.contextmanager
    def fixture():
        with mock.patch.multiple(config, ROOT=clone, RAW_DIR=clone / "data/raw", PROCESSED_DIR=clone / "data/processed", RESULTS_DIR=clone / "results"):
            yield
    def fatal(action, kind=SafetyContractViolation):
        try:
            action()
        except kind:
            return
        raise AssertionError("Expected fatal contract/infrastructure failure")
    def scientific_cases():
        for name, contract in config.PHASE4_SCIENTIFIC_RESULTS.items():
            table = pd.read_csv(config.RESULTS_DIR / name, float_precision="round_trip")
            require(scientific_digest(table) == contract["sha256"], "Accepted scientific contract")
            changed = table.copy()
            for field in config.PHASE4_TIMING_FIELDS:
                if field in changed:
                    changed[field] += 10.
            require(scientific_digest(changed) == scientific_digest(table), "Timing-sensitive scientific identity")
        path = clone / "results/tabular_imputation_folds.csv"
        before = path.read_bytes()
        changed = pd.read_csv(path, float_precision="round_trip")
        changed.compute_seconds += 10
        with fixture():
            write_csv(path, changed)
        require(path.read_bytes() == before, "Valid accepted timing bytes overwritten")
        broken = pd.read_csv(clone / "results/tabular_outlier_cv.csv", float_precision="round_trip")
        broken.loc[0, "f1_macro"] += 1e-6
        with fixture():
            fatal(lambda: write_csv(config.RESULTS_DIR / "tabular_outlier_cv.csv", broken))
        # Verify orchestration uses full mode without launching a full fit here.
        with mock.patch.object(sys.modules[__name__], "run_imputation_review", return_value={"probe": True}) as runner:
            require(imputation_prerequisite(False) == {"probe": True}, "Full prerequisite dispatcher")
            runner.assert_called_once_with(fast=False)
        with mock.patch.object(sys.modules[__name__], "run_outlier_review", return_value={"probe": True}) as runner:
            require(outlier_prerequisite(False) == {"probe": True}, "Full outlier dispatcher")
            runner.assert_called_once_with(fast=False)
    check("F1_F2_scientific_identity", scientific_cases,
          "All 15 accepted scientific contracts exact; only compute_seconds/seconds ignored; non-timing score tamper rejected; accepted CSV bytes preserved; full dispatcher probes mocked, NOT numerical full verification")
    holder = {}
    def recovery_and_cache():
        with fixture():
            # Start without either mode's Phase 4 artifacts or tracked imputation
            # selection in this isolated clone: smoke must not depend on full.
            missing = config.RESULTS_DIR / "tabular_imputation_selection.csv"
            saved = missing.read_bytes()
            missing.unlink()
            try:
                first = imputation_prerequisite(True)
                second = imputation_prerequisite(True)
                require(first["cache_hits"] == 0 and second["cache_hits"] == 40, "Real reconstruction miss/hit counts")
                fastbase = config.PROCESSED_DIR / "fast/phase4"
                (fastbase / "mask.csv").unlink()
                (fastbase / "sample_ids.csv").write_bytes(b"corrupt")
                attempt = json.loads((fastbase / "run.json").read_text())["attempts"][0]
                atomic_bytes(fastbase / "reconstruction" / (attempt["key"] + ".meta.json"), b"null")
                third = imputation_prerequisite(True)
                require(third["cache_hits"] == 39 and (fastbase / "mask.csv").is_file(), "Missing/corrupt imputation recovery")
                out = outlier_prerequisite(True)
                again = outlier_prerequisite(True)
                require(sum(a["cache_hit"] for a in out["attempts"]) == 0 and
                        sum(a["cache_hit"] for a in again["attempts"]) == 24, "Real outlier cache counts")
                # The payload checksum is strict even though scientific CSV
                # reproducibility excludes timing columns.
                a = again["attempts"][0]
                atomic_bytes(fastbase / "outlier/descriptive" / (a["key"] + ".csv"), b"corrupt")
                repaired = outlier_prerequisite(True)
                require(sum(a["cache_hit"] for a in repaired["attempts"]) == 23, "Corrupt detector cache not regenerated")
                first_scaling = run_scaling_review(True, use_cache=False)
                second_scaling = run_scaling_review(True, use_cache=False)
                for name in ("levene", "cv", "choices", "selection"):
                    require(scientific_digest(first_scaling[name]) == scientific_digest(second_scaling[name]), "Smoke science nondeterministic")
                cached = run_scaling_review(True)
                require(sum(a["cache_hit"] for a in cached["attempts"]) == 36, "Scaling hit report")
                cv_attempt = next(a for a in cached["attempts"] if a["branch"] == "cv")
                sidecar = fastbase / "scaling/cv" / (cv_attempt["key"] + ".meta.json")
                meta = json.loads(sidecar.read_text())
                altered = {**meta["identity"], "environment": "changed"}
                require(scaling_cache_read(sidecar.parent, altered, meta["columns"], 1) is None, "Changed dependency reused")
                atomic_bytes(sidecar, b"null")
                repaired = run_scaling_review(True)
                require(sum(a["cache_hit"] for a in repaired["attempts"]) == 35, "Malformed scaling cache not regenerated")
                require(not repaired["selection"].selected.any(), "Smoke supplied accepted selection")
                holder["outlier"], holder["scaling"] = repaired, cached
            finally:
                atomic_bytes(missing, saved)
        require(not (clone / "data/processed/full/phase4").exists(), "Smoke generated full artifacts")
    check("F1_F2_smoke_recovery_cache_isolation", recovery_and_cache,
          "REAL isolated-clone smoke: no Phase 4 cache; missing full selection not needed; 0/40/39 reconstruction hits, 0/24/23 outlier hits, 36/35 scaling hits; missing/corrupt artifacts regenerated; strict payload/dependency checks; deterministic uncached smoke; full Phase 4 remains absent")

    def failure_policy():
        original_scaler = scaling_pipeline
        original_treatment = treatment_pipeline
        def injected(builder, target, failure):
            def build(name, *args):
                pipeline = builder(name, *args)
                if name == target:
                    def fail(*args, **kwargs):
                        raise failure
                    pipeline.fit = fail
                return pipeline
            return build
        with fixture():
            with mock.patch.object(sys.modules[__name__], "scaling_pipeline", injected(original_scaler, "Robust", SafetyContractViolation("injected fold-local fitting violation"))):
                fatal(lambda: run_scaling_review(True, use_cache=False))
            with mock.patch.object(sys.modules[__name__], "treatment_pipeline", injected(original_treatment, "Capping", SafetyContractViolation("injected X/y alignment violation"))):
                fatal(lambda: run_outlier_review(True, use_cache=False))
            with mock.patch.object(sys.modules[__name__], "scaling_pipeline", injected(original_scaler, "Robust", ValueError("eligible estimator-local fixture failure"))):
                result = run_scaling_review(True, use_cache=False)
                rows = result["selection"].set_index("scaler")
                require(not rows.loc["Robust", "eligible"] and rows.loc["Robust", "valid_folds"] == 0, "Scaling candidate not excluded")
            with mock.patch.object(sys.modules[__name__], "treatment_pipeline", injected(original_treatment, "Capping", ValueError("eligible estimator-local fixture failure"))):
                result = run_outlier_review(True, use_cache=False)
                rows = result["selection"].set_index("treatment")
                require(not rows.loc["Capping", "eligible"] and rows.loc["Capping", "exclusion_reason"], "Treatment candidate not excluded")
            X, folds = load_development()
            train = X.iloc[:10].drop(columns=config.CREDIT_TARGET)
            y = X.iloc[:10][config.CREDIT_TARGET]
            val = X.iloc[10:12].drop(columns=config.CREDIT_TARGET)
            class BrokenEstimator:
                def fit(self, *args): raise MemoryError("injected infrastructure failure")
            fatal(lambda: candidate_predictions(BrokenEstimator(), train, y, val), MemoryError)
            fatal(lambda: candidate_predictions(original_scaler("Standard"), train, y.iloc[::-1], val))
            # A failed default cannot choose another treatment/scaler.
            cv = pd.DataFrame([{"treatment": n, "fold": f, "f1_macro": np.nan if n == "Keep" else .8,
                                "status": "invalid" if n == "Keep" else "valid", "reason": "fixture"}
                               for n in config.PHASE4_TREATMENTS for f in range(1,6)])
            fatal(lambda: select_treatment(cv, True))
    check("F3_failure_policy", failure_policy,
          "Injected fold-local fitting and alignment SafetyContractViolation stop 4.5/4.4; MemoryError propagates; only estimator-local failures excluded with five terminal folds and selection reasons; failed Keep default stops; no invalid cache reused")
    def preservation():
        for name, state in snapshot.items():
            path = config.ROOT / name
            require(sha256_file(path) == state["sha256"] and path.stat().st_mtime_ns == state["mtime_ns"], "Main artifact changed: " + name)
        require((config.RESULTS_DIR / "tabular_phase4_verification.csv").read_bytes().startswith(prefix), "Prior verifier evidence changed")
    check("accepted_science_phase1_3_preservation", preservation,
          f"{len(snapshot)} main tracked/raw/prepared/accepted full cache/result files byte-and-mtime identical; prior accepted verifier rows remain exact byte prefix; all numerical executions isolated; cold full Notebook 02 verification deliberately pending USER run")
    write_json(base / "smoke_review_evidence.json", {"status": "PASS", "records": records, "clone": str(clone),
               "full_verification_launched": False, "full_clone_acceptance": "pending user execution"})
    print("REVIEW_SMOKE_FIXES_PASS; genuine cold full Notebook 02 acceptance remains pending user execution", flush=True)
    return pd.DataFrame(records)


def plot_scaling_violins(result):
    """Only rendering uses the one shared sample; no statistics/CV are sampled."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    for feature in config.CREDIT_NUMERIC:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, name in zip(axes.flat, config.PHASE4_SCALERS):
            visual = result["visuals"][name]
            require(visual.index.tolist() == result["vis_ids"].tolist(), "Shared violin IDs")
            sns.violinplot(y=visual[feature], ax=ax, inner="quart", cut=0, color="#4c78a8")
            ax.set(title=name, xlabel="", ylabel=feature)
        fig.suptitle(f"{feature}: common post-Keep sample n={len(result['vis_ids'])}")
        fig.tight_layout()
        plt.show()


# Section 4.6: frozen V3.6. No Section 4.7 or later implementation.
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder
from sklearn.exceptions import ConvergenceWarning
from scipy import sparse


def encoding_scientific_digest(frame):
    """CSV semantics: fold may mix integer CV folds and descriptive identifiers.

    Normalize only declared textual columns; numbers retain round-trip float64
    precision. Byte checksums remain a separate artifact-integrity contract.
    """
    import io
    text_columns = {c: str for c in ('fold', 'value', 'reason', 'diagnostic', 'attribute') if c in frame}
    normalized = pd.read_csv(io.StringIO(frame.to_csv(index=False)),
        float_precision='round_trip', keep_default_na=False, dtype=text_columns)
    for c in ('f1_macro','mean_f1','std_f1','vif','r2'):
        if c in normalized:
            normalized[c] = pd.to_numeric(normalized[c].replace('', np.nan), errors='raise')
    return scientific_digest(normalized.replace({np.inf:'inf', -np.inf:'-inf'}))


def encoding_matrix(parts, n):
    matrix = (sparse.hstack(parts, format="csr") if any(sparse.issparse(p) for p in parts) else
              np.column_stack(parts)) if parts else np.empty((n, 0))
    require(np.isfinite(matrix.data if sparse.issparse(matrix) else matrix).all(), "Nonfinite encoded matrix")
    return matrix


class BinaryEncoder(TransformerMixin, BaseEstimator):
    """Lexicographic train codes 1..K; unseen=0; ceil(log2(K+1)) bits."""
    def fit(self, X, y=None):
        require(isinstance(X, pd.DataFrame) and X.index.is_unique and X.columns.is_unique, "Named binary input")
        self.feature_names_in_ = list(X)
        self.fit_ids_ = X.index.tolist()
        self.maps_ = {c: {v: i + 1 for i, v in enumerate(sorted(X[c].unique()))} for c in X}
        self.widths_ = {c: int(np.ceil(np.log2(len(self.maps_[c]) + 1))) for c in X}
        return self

    def transform(self, X):
        require(list(X) == self.feature_names_in_, "Binary input schema")
        arrays = []
        for c in X:
            codes = X[c].map(self.maps_[c]).fillna(0).to_numpy(dtype=np.int64)
            arrays.append(((codes[:, None] >> np.arange(self.widths_[c] - 1, -1, -1)) & 1).astype(float))
        return np.column_stack(arrays) if arrays else np.empty((len(X), 0))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_bit{i}" for c in self.feature_names_in_ for i in range(self.widths_[c])], dtype=object)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Relative train frequency, one column/attribute; unseen=0."""
    def fit(self, X, y=None):
        require(isinstance(X, pd.DataFrame) and X.index.is_unique and X.columns.is_unique, "Named frequency input")
        self.feature_names_in_, self.fit_ids_ = list(X), X.index.tolist()
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in X}
        return self

    def transform(self, X):
        require(list(X) == self.feature_names_in_, "Frequency input schema")
        return np.column_stack([X[c].map(self.maps_[c]).fillna(0).to_numpy(dtype=float) for c in X])

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_in_, dtype=object)


class EncodingFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, feature_set="F0"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        check_named(X, y)
        self.fit_ids_ = X.index.tolist()
        return self

    def transform(self, X):
        check_named(X)
        result = X.copy()
        if self.feature_set == "F1" and {"loan_intent", "loan_grade"}.issubset(X):
            result["intent_grade"] = X.loan_intent.astype(str) + "_" + X.loan_grade.astype(str)
            result.attrs["encoding_section"] = "4.6"
        return result


def encoding_categorical_columns(X):
    return [c for c in (*config.CREDIT_CATEGORICAL, "intent_grade") if c in X]


class CategoricalEncoding(TransformerMixin, BaseEstimator):
    """Dynamic original/interacted branches, including true Target cross-fitting."""
    def __init__(self, encoder="E1", vif=False):
        self.encoder, self.vif = encoder, vif

    def _fit(self, X, y, cross_fit):
        check_named(X, y)
        self.fit_ids_, self.feature_names_in_ = X.index.tolist(), list(X)
        self.parts_, self.names_, self.target_changed_ = [], [], 0
        outputs = []
        for columns in ([c for c in X if c != "intent_grade"], [c for c in X if c == "intent_grade"]):
            if not columns:
                continue
            interacted = columns == ["intent_grade"]
            kind = self.encoder if interacted or self.encoder == "E2" else "E1"
            if kind == "E1":
                model = OneHotEncoder(drop="first" if self.vif else None,
                    min_frequency=.01 if interacted else None,
                    handle_unknown="infrequent_if_exist" if interacted else "ignore")
            elif kind == "E2":
                categories = [list("ABCDEFG") if c == "loan_grade" else sorted(X[c].unique()) for c in columns]
                model = OrdinalEncoder(categories=categories, handle_unknown="use_encoded_value", unknown_value=-1)
            elif kind == "E3":
                model = TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=42)
            elif kind == "E4":
                model = BinaryEncoder()
            else:
                require(kind == "E5", "Unknown encoding")
                model = FrequencyEncoder()
            part = X[columns]
            values = model.fit_transform(part, y) if cross_fit else model.fit(part, y).transform(part)
            if kind == "E3":
                self.target_changed_ = int(np.count_nonzero(values != model.transform(part)))
            scaler = StandardScaler() if kind in ("E2", "E3", "E5") else None
            if scaler is not None:
                values = scaler.fit_transform(values)
            outputs.append(values)
            self.parts_.append((columns, kind, model, scaler))
            self.names_.extend(model.get_feature_names_out(columns).tolist())
        return encoding_matrix(outputs, len(X))

    def fit(self, X, y=None):
        self._fit(X, y, False)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        return self._fit(X, y, True)

    def transform(self, X):
        require(list(X) == self.feature_names_in_, "Categorical encoding schema")
        outputs = []
        for columns, kind, model, scaler in self.parts_:
            values = model.transform(X[columns])
            outputs.append(scaler.transform(values) if scaler is not None else values)
        return encoding_matrix(outputs, len(X))

    def get_feature_names_out(self, input_features=None):
        return np.array(self.names_, dtype=object)


def encoding_pipeline(candidate):
    require(candidate in config.PHASE4_ENCODING_CANDIDATES, "Unknown encoding candidate")
    feature_set, encoder = candidate.split("-")
    return Pipeline([
        ("features", EncodingFeatures(feature_set)), ("correlation", CorrelationFilter()),
        ("imputer", NumericImputer("mice")),
        ("preprocess", ColumnTransformer([
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", CategoricalEncoding(encoder), encoding_categorical_columns)])),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))])


def encoding_prerequisites(recover=True):
    """Frozen accepted science, not a trigger to rerun Phase 4A CV."""
    required = ("full/credit_development.csv", "full/credit_development.csv.meta.json", "credit_cv_folds.csv", "credit_split.csv")
    invalid = any(not (config.PROCESSED_DIR / p).is_file() for p in required)
    for p in required:
        name = "data/processed/" + p
        if name in config.PHASE4_PHASE2_CANONICAL_HASHES and (config.PROCESSED_DIR / p).is_file():
            invalid |= canonical_text_sha256(config.PROCESSED_DIR / p) != config.PHASE4_PHASE2_CANONICAL_HASHES[name]
    if invalid:
        require(recover, "Missing prepared dependency; run encoding recovery")
        validate_phase2_inputs(config.ROOT)  # Existing approved prerequisite recovery.
    for p in required:
        name = "data/processed/" + p
        if name in config.PHASE4_PHASE2_CANONICAL_HASHES:
            require(canonical_text_sha256(config.PROCESSED_DIR / p) == config.PHASE4_PHASE2_CANONICAL_HASHES[name], "Approved development/fold/split content changed")
    for name in config.PHASE4_SCIENTIFIC_RESULTS:
        path = config.RESULTS_DIR / name
        if not path.exists():
            require(recover, "Missing accepted reference; run encoding recovery")
            saved = subprocess.run(["git", "show", "HEAD:results/" + name], cwd=config.ROOT, capture_output=True)
            require(saved.returncode == 0, "Cannot restore missing accepted reference: " + name)
            validate_scientific_frame(name, pd.read_csv(__import__("io").BytesIO(saved.stdout), float_precision="round_trip"), exact=True)
            atomic_bytes(path, saved.stdout)
            print("Restored missing accepted reference from Git:", name, flush=True)
        scientific_result_identity(path, exact=True)  # Corrupt canonical files stop, never overwrite.
    selected = [pd.read_csv(config.RESULTS_DIR / "tabular_imputation_selection.csv").selected_imputer.iloc[0],
                pd.read_csv(config.RESULTS_DIR / "tabular_outlier_selection.csv").query("selected").treatment.iloc[0],
                pd.read_csv(config.RESULTS_DIR / "tabular_scaling_selection.csv").query("selected").scaler.iloc[0]]
    require(selected == ["mice", "Keep", "Standard"], "Approved upstream choices changed")
    path = config.PROCESSED_DIR / "full/credit_development.csv"
    meta = json.loads(path.with_suffix(".csv.meta.json").read_text())
    require(canonical_text_sha256(path) == meta["data_sha256"] and meta["source"]["credit_sha256"] == config.CREDIT_SHA256,
            "Development source/integrity changed")
    return {name: sha256_file(config.RESULTS_DIR / name) for name in config.PHASE4_SCIENTIFIC_RESULTS}



def actual_numerical_profile():
    profile = blas_runtime()
    require(all(v['core']=='Cooperlake' and v['threads']==1 for v in profile['libraries']),
            'Canonical active single-thread Cooperlake libraries required')
    return {'libraries':profile['libraries']}


def section_implementation(section, source_override=None):
    """AST closure of section execution/validation, shared helpers and config.

    Follow global function/class/constant references transitively across our
    modules. Unreferenced downstream definitions are excluded. External estimator
    behavior is bound by pinned versions plus explicit effective parameters.
    """
    import ast
    modules = {}
    support_configuration = {}
    for name in ('tabular','data','stats_utils'):
        path = config.ROOT/'src'/(name+'.py')
        tree = ast.parse(source_override if name=='tabular' and source_override is not None else path.read_text(encoding='utf-8'))
        if name != 'tabular':
            for child in ast.walk(tree):
                if isinstance(child,ast.Attribute) and isinstance(child.value,ast.Name) and child.value.id=='config':
                    value=getattr(config,child.attr)
                    support_configuration[child.attr] = child.attr if isinstance(value,Path) else parameter_metadata(value)
        for node in tree.body:
            names = ([node.name] if isinstance(node,(ast.FunctionDef,ast.ClassDef)) else
                     [t.id for t in node.targets if isinstance(t,ast.Name)] if isinstance(node,ast.Assign) else [])
            for n in names: modules.setdefault(n,(name,node))
    roots = ['run_encoding_review','verify_encoding_results','encoding_status']
    if section=='4.7': roots += ['run_selection','verify_selection','selection_status']
    todo=list(roots); seen={}; configuration=dict(support_configuration)
    while todo:
        name=todo.pop()
        if name in seen or name not in modules: continue
        module,node=modules[name]; seen[name]={'module':module,'ast':ast.dump(node,include_attributes=False)}
        for child in ast.walk(node):
            if isinstance(child,ast.Name) and child.id in modules and child.id not in seen: todo.append(child.id)
            if isinstance(child,ast.Attribute) and isinstance(child.value,ast.Name) and child.value.id=='config':
                value=getattr(config,child.attr)
                configuration[child.attr] = child.attr if isinstance(value,Path) else parameter_metadata(value)
    return {'version':2,'definitions':fingerprint(seen),'configuration':fingerprint(configuration),
            'supporting_modules':{name:fingerprint(ast.dump(ast.parse((config.ROOT/'src'/(name+'.py')).read_text(encoding='utf-8')),include_attributes=False)) for name in ('data','stats_utils')},
            'definition_names':sorted(seen),'configuration_names':sorted(configuration)}


def preserve_outdated_section(base, identity):
    """Copy all old evidence before any regeneration; never delete old packets."""
    path=base/'completion.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('identity') != identity:
            import shutil
            archive=config.PROCESSED_DIR/'evidence_archive'/(base.name+'_'+str(time.time_ns()))
            shutil.copytree(base,archive,ignore=shutil.ignore_patterns("writer.lock"))
            print('Preserved previous section evidence:',archive,flush=True)


def ensure_encoding(fast=False):
    try:
        return verify_encoding_results(fast)
    except (OSError, KeyError, ValueError):
        # The runner checks immutable official science before publishing. Source
        # and upstream corruption are rechecked by encoding_prerequisites.
        run_encoding_review(fast)
        return verify_encoding_results(fast)


def ensure_selection(fast=False):
    ensure_encoding(fast)
    frame, folds = load_development()
    if fast:
        ids=make_sample_ids(frame,folds); frame=frame.loc[ids]
    try:
        persisted_visual_ids(fast,frame)
    except (OSError, ValueError):
        run_scaling_review(fast=fast)  # approved missing prerequisite recovery
    try:
        return verify_selection(fast)
    except (OSError, KeyError, ValueError):
        run_selection(fast)
        return verify_selection(fast)


def encoding_context(fast, recover=True):
    require(type(fast) is bool, "Encoding mode must be bool")
    upstream = encoding_prerequisites(recover)
    frame, folds = load_development()
    require(set(folds) == set(range(1, config.CV_N_SPLITS + 1)), "Required encoding fold manifest")
    if fast:
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
    base = config.PROCESSED_DIR / ("fast" if fast else "full") / "phase4/encoding"
    identity = {"section": "4.6", "design": "V3.6", "FAST": fast, "SEED": config.SEED,
        "population": fingerprint({"ids": frame.index.tolist(), "folds": folds.tolist()}), "upstream": upstream,
        "dependencies": {p: canonical_text_sha256(config.PROCESSED_DIR / p) for p in
                         ("full/credit_development.csv", "credit_cv_folds.csv", "credit_split.csv")},
        "implementation": section_implementation("4.6"),
        "environment": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "imbalanced-learn")},
        "python": platform.python_version(), "blas": actual_numerical_profile(), "threads": {p: os.environ[p] for p in THREAD_ENV},
        "candidates": list(config.PHASE4_ENCODING_CANDIDATES), "threshold": .005,
        "encoder_parameters": {
            "one_hot_original": parameter_metadata({**OneHotEncoder(handle_unknown="ignore").get_params(), "dtype": "numpy.float64"}),
            "one_hot_interaction": parameter_metadata({**OneHotEncoder(min_frequency=.01, handle_unknown="infrequent_if_exist").get_params(), "dtype": "numpy.float64"}),
            "ordinal": {"handle_unknown": "use_encoded_value", "unknown_value": -1, "loan_grade": list("ABCDEFG"), "other_order": "lexicographic_train"},
            "target": TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=42).get_params(),
            "binary": {"codes": "lexical_1_to_K", "unknown": 0, "width": "ceil(log2(K+1))"},
            "frequency": {"count": "relative_train", "unknown": 0},
            "single_column_scaler": StandardScaler().get_params(), "vif_one_hot_drop": "first"},
        "classifier": LogisticRegression(max_iter=2000, random_state=42).get_params(),
        "imputer": parameter_metadata(make_imputer("mice").get_params())}
    return frame, folds, base, identity


def encoding_read_csv(path):
    table = pd.read_csv(path, float_precision="round_trip", keep_default_na=False,
                        dtype={"reason": str, "diagnostic": str, "attribute": str, "value": str})
    for column in ("f1_macro", "mean_f1", "std_f1", "vif", "r2"):
        if column in table:
            table[column] = pd.to_numeric(table[column].mask(table[column].eq(""), np.nan), errors="raise")
    return table


def encoding_unit_read(base, identity):
    directory = Path(base) / "units" / fingerprint(identity)
    try:
        meta = json.loads((directory / "meta.json").read_text())
        require(meta["identity"] == identity and meta["status"] == "complete", "Encoding cache dependency/status")
        tables = {}
        require(set(meta["files"]) == ({"vif", "diagnostics"} if identity["unit"].startswith("vif/") else {"cv", "diagnostics", "predictions"}), "Encoding unit file set")
        for name, info in meta["files"].items():
            path = directory / (name + ".csv")
            require(sha256_file(path) == info["sha256"], "Encoding cache payload checksum")
            table = encoding_read_csv(path)
            require(table.columns.tolist() == info["columns"] and len(table) == info["rows"], "Encoding cache schema/count")
            if name in config.PHASE4_ENCODING_SCHEMAS:
                require(table.columns.tolist() == config.PHASE4_ENCODING_SCHEMAS[name], "Encoding result schema")
            tables[name] = table
        return tables
    except (OSError, ValueError, KeyError, TypeError):
        if directory.exists():
            print("Invalid encoding unit; recovering:", identity["unit"], flush=True)
        return None


def encoding_unit_write(base, identity, tables):
    directory = Path(base) / "units" / fingerprint(identity)
    files = {}
    for name, table in tables.items():
        path = directory / (name + ".csv")
        write_csv(path, table)
        files[name] = {"sha256": sha256_file(path), "columns": table.columns.tolist(), "rows": len(table)}
    write_json(directory / "meta.json", {"identity": identity, "status": "complete", "requested_blas_core": os.environ.get("OPENBLAS_CORETYPE", "automatic"), "files": files})


def encoding_diagnostics(pipeline, train, y, validation, candidate, fold):
    records = []
    def add(diagnostic, attribute, value):
        records.append({"fold": fold, "candidate": candidate, "diagnostic": diagnostic, "attribute": attribute, "value": value})
    features = pipeline.named_steps["features"]
    corr, imp = pipeline.named_steps["correlation"], pipeline.named_steps["imputer"]
    require(features.fit_ids_ == corr.fit_ids_ == imp.fit_ids_ == train.index.tolist(), "Encoding fold-local fit IDs")
    a = imp.transform(corr.transform(features.transform(train)))
    b = imp.transform(corr.transform(features.transform(validation)))
    require(a.index.equals(train.index) and b.index.equals(validation.index), "Encoding row preservation")
    cats = encoding_categorical_columns(a)
    pre = pipeline.named_steps["preprocess"]
    if numeric_columns(a):
        require(pre.named_transformers_["numeric"].n_samples_seen_ == len(train), "Numeric scaler fit scope")
    add("numeric_columns", "", json.dumps(numeric_columns(a)))
    add("categorical_columns", "", json.dumps(cats))
    unknown_any = np.zeros(len(validation), dtype=bool)
    for c in cats:
        add("train_n_categories", c, a[c].nunique())
        unseen = ~b[c].isin(a[c].unique())
        add("validation_unseen_rows", c, int(unseen.sum()))
        unknown_any |= unseen.to_numpy()
    add("validation_any_unseen_rows", "", int(unknown_any.sum()))
    add("fit_ids_sha256", "", fingerprint(train.index.tolist()))
    add("validation_ids_sha256", "", fingerprint(validation.index.tolist()))
    if cats:
        encoder = pre.named_transformers_["categorical"]
        require(encoder.fit_ids_ == train.index.tolist(), "Categorical fit scope")
        for columns, kind, model, scaler in encoder.parts_:
            if kind == "E1" and columns == ["intent_grade"]:
                infrequent = model.infrequent_categories_[0]
                add("infrequent_combinations", "intent_grade", 0 if infrequent is None else len(infrequent))
            if kind == "E3":
                groups = y.groupby(a.intent_grade).agg(["count", "mean", "var"])
                counts = a.intent_grade.value_counts()
                smallest = sorted(counts.index, key=lambda c: (counts[c], c))[0]
                add("target_smallest_category", "intent_grade", smallest)
                add("target_n_c", smallest, int(counts[smallest]))
                add("target_ybar_c", smallest, float(groups.loc[smallest, "mean"]))
                # Population variance: singleton/pure categories have sigma_c^2=0.
                add("target_zero_variance_categories", "intent_grade", int(y.groupby(a.intent_grade).var(ddof=0).eq(0).sum()))
                add("target_crossfit_changed_values", "intent_grade", encoder.target_changed_)
            if kind == "E4":
                require(model.widths_["intent_grade"] == int(np.ceil(np.log2(a.intent_grade.nunique() + 1))), "Binary dimension")
                add("binary_n_cols", "intent_grade", model.widths_["intent_grade"])
            if kind == "E5":
                add("frequency_collision_groups", "intent_grade", int(a.intent_grade.value_counts().value_counts().gt(1).sum()))
    return pd.DataFrame(records, columns=config.PHASE4_ENCODING_SCHEMAS["diagnostics"])


def encoding_common_population(frame, fast, base, identity, allow_fit=True):
    numeric = frame[list(config.CREDIT_NUMERIC)]
    item = {**identity, "branch": "common_post_Keep"}
    schema = ["row_id", *numeric]
    cached = outlier_cache_read(base / "population", item, schema, len(frame))
    if cached:
        require(cached[0].row_id.tolist() == frame.index.tolist(), "Encoding common IDs")
        return cached[0].set_index("row_id")
    require(allow_fit, "Missing/invalid encoding descriptive population; run section recovery")
    common = None
    if not fast:
        # Read-only reuse of an accepted descriptive unit requires an explicitly
        # matching numerical profile as well as data/parameters/selection hashes.
        for path in sorted((config.PROCESSED_DIR / "full/phase4/scaling/common").glob("*.meta.json")):
            try:
                meta = json.loads(path.read_text())
                saved = meta["identity"]
                if saved.get("branch") != "common_post_treatment" or saved.get("FAST") is not False or saved.get("blas") != identity["blas"]:
                    continue
                require(path.name == fingerprint(saved) + ".meta.json", "Historical common key")
                require(saved["upstream"] == {"imputer": "mice", "treatment": "Keep"}, "Historical common upstream")
                require(saved["parameters"]["imputer"] == parameter_metadata(make_imputer("mice").get_params()), "Historical common imputer parameters")
                require(all(canonical_text_sha256(config.PROCESSED_DIR / p) == h for p, h in saved["dependencies"].items()), "Historical common dependencies")
                require(all(sha256_file(config.ROOT / p) == h for p, h in saved["upstream_hashes"].items()), "Historical common accepted references")
                value = scaling_cache_read(path.parent, saved, schema, len(frame))
                if value:
                    require(value[0].row_id.tolist() == frame.index.tolist(), "Historical common population IDs")
                    common = value[0].set_index("row_id")
                    print("4.6 common population: reused strict accepted 4.5 cache", flush=True)
                    break
            except (OSError, ValueError, KeyError, TypeError):
                print("Invalid historical descriptive cache; recovering Section 4.6 population separately", flush=True)
    if common is None:
        print("4.6 common population: recovering approved descriptive MICE only; no upstream CV", flush=True)
        common = pd.DataFrame(make_imputer("mice").fit_transform(numeric), index=numeric.index, columns=numeric.columns)
    require(common.index.equals(frame.index) and np.isfinite(common.to_numpy()).all(), "Common post-Keep finite population")
    outlier_cache_write(base / "population", item, common.reset_index(), {"seconds": 0., "warnings": []})
    return common


def encoding_vif_unit(frame, common, candidate):
    from src.stats_utils import vif_table
    rows, diagnostics = [], []
    numeric = StandardScaler().fit_transform(common)
    names = list(common)
    matrix = numeric
    if candidate != "numeric_reference":
        feature_set, kind = candidate.split("-")
        X = EncodingFeatures(feature_set).fit_transform(frame.drop(columns=config.CREDIT_TARGET))
        cats = X[encoding_categorical_columns(X)]
        encoder = CategoricalEncoding(kind, vif=True)
        encoded = encoder.fit_transform(cats, frame[config.CREDIT_TARGET])
        matrix = encoding_matrix([numeric, encoded], len(frame))
        names += encoder.get_feature_names_out().tolist()
        if candidate == "F1-E2" and "intent_grade" in cats:
            orig, interacted = encoder.parts_[0][2], encoder.parts_[1][2]
            codes = orig.transform(cats[encoder.parts_[0][0]])
            ig = interacted.transform(cats[["intent_grade"]])[:, 0]
            residual = float(np.max(np.abs(ig - 7 * codes[:, encoder.parts_[0][0].index("loan_intent")] - codes[:, encoder.parts_[0][0].index("loan_grade")])))
            diagnostics.append({"fold": "descriptive", "candidate": candidate, "diagnostic": "ordinal_intent_grade_max_residual", "attribute": "intent_grade", "value": residual})
            print("ORDINAL_INTENT_GRADE_MAX_RESIDUAL:", residual, "combinations:", cats.intent_grade.nunique(), flush=True)
    dense = matrix.toarray() if sparse.issparse(matrix) else matrix
    data = pd.DataFrame(dense, index=frame.index, columns=names)
    table = vif_table(data)
    for row in table.itertuples():
        rows.append({"variant": candidate, "column": row.feature, "vif": row.vif, "r2": row.r_squared,
                     "vif_label": "inf" if np.isinf(row.vif) else "finite", "n_rows": len(frame)})
    for column in table.attrs["dropped_constant_columns"]:
        rows.append({"variant": candidate, "column": column, "vif": np.nan, "r2": np.nan, "vif_label": "undefined_constant", "n_rows": len(frame)})
    return pd.DataFrame(rows, columns=config.PHASE4_ENCODING_SCHEMAS["vif"]), pd.DataFrame(diagnostics, columns=config.PHASE4_ENCODING_SCHEMAS["diagnostics"])


def encoding_vif_summaries(vif):
    records = []
    for name in ("numeric_reference", *config.PHASE4_ENCODING_CANDIDATES):
        values = vif.loc[vif.variant.eq(name), "vif"]
        require(len(values) > 0, "Missing descriptive VIF variant")
        summaries = {"vif_n_cols": len(values), "vif_n_gt10": int(values.gt(10).sum()), "vif_n_inf": int(np.isinf(values).sum()),
                     "vif_max": float(values.max()), "vif_median": float(values.median())}
        for diagnostic, value in summaries.items():
            records.append({"fold": "descriptive", "candidate": name, "diagnostic": diagnostic, "attribute": "", "value": value})
    return pd.DataFrame(records, columns=config.PHASE4_ENCODING_SCHEMAS["diagnostics"])


def select_encoding(cv, fast=False):
    summary = candidate_fold_summary(cv, "candidate", config.PHASE4_ENCODING_CANDIDATES, config.PHASE4_ENCODING_CANDIDATES[0])
    maximum = float(summary["mean"].max())
    accepted = summary.eligible & summary["mean"].ge(maximum - .005)
    winner = summary.loc[accepted, "candidate"].iloc[0]
    return pd.DataFrame([{"candidate": row.candidate, "simplicity_rank": rank,
        "mean_f1": row.mean, "std_f1": row.std, "accepted": bool(accepted.iloc[rank - 1]) and not fast,
        "selected": row.candidate == winner and not fast,
        "reason": row.reason if not row.eligible else "SMOKE: provisional only" if fast else ""}
        for rank, row in enumerate(summary.itertuples(index=False), 1)], columns=config.PHASE4_ENCODING_SCHEMAS["selection"])


def validate_encoding_cv_unit(tables, candidate, fold, train, validation, frame):
    cv, trace = tables["cv"], tables["predictions"]
    require(len(cv) == 1 and cv.candidate.iloc[0] == candidate and cv.fold.iloc[0] == fold, "Encoding CV identity")
    row = cv.iloc[0]
    require(row.feature_set == candidate.split("-")[0] and row.encoder == candidate.split("-")[1] and
            row.simplicity_rank == config.PHASE4_ENCODING_CANDIDATES.index(candidate) + 1, "Candidate/rank metadata")
    require(row.status in ("valid", "invalid") and np.isfinite(row.compute_seconds) and row.compute_seconds >= 0, "Terminal encoding outcome")
    require(trace.columns.tolist() == ["row_id", "truth", "prediction", "probability"], "Encoding prediction schema")
    if row.status == "invalid":
        require(pd.isna(row.f1_macro) and bool(str(row.reason).strip()) and len(trace) == 0, "Invalid candidate score/reason")
    else:
        require(row.reason == "" and np.isfinite(row.f1_macro) and 0 <= row.f1_macro <= 1 and row.n_cols_classifier > 0,
                "Valid encoding score/dimension")
        require(trace.row_id.tolist() == validation.index.tolist() and np.array_equal(trace.truth, frame.loc[validation.index, config.CREDIT_TARGET]), "Encoding prediction row IDs/truth")
        require(trace.prediction.isin([0, 1]).all() and np.isfinite(trace.probability).all() and trace.probability.between(0, 1).all(), "Encoding prediction domain")
        require(float(f1_score(trace.truth, trace.prediction, average="macro", zero_division=0)) == row.f1_macro, "Independent encoding F1")
        diagnostics = tables["diagnostics"]
        for diagnostic, ids in (("fit_ids_sha256", train.index), ("validation_ids_sha256", validation.index)):
            values = diagnostics.loc[diagnostics.diagnostic.eq(diagnostic), "value"].tolist()
            require(values == [fingerprint(ids.tolist())], "Encoding fold-local diagnostic identity")


def encoding_cv_unit(frame, train, validation, candidate, fold):
    pipeline = encoding_pipeline(candidate)
    start = time.perf_counter()
    diagnostic = pd.DataFrame(columns=config.PHASE4_ENCODING_SCHEMAS["diagnostics"])
    trace = pd.DataFrame(columns=["row_id", "truth", "prediction", "probability"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            prediction, probability = candidate_predictions(pipeline, train, frame.loc[train.index, config.CREDIT_TARGET], validation)
            score = float(f1_score(frame.loc[validation.index, config.CREDIT_TARGET], prediction, average="macro", zero_division=0))
            if not np.isfinite(score) or pipeline.named_steps["classifier"].n_features_in_ <= 0:
                raise CandidateFailure("Nonfinite score/empty classifier input")
            diagnostic = encoding_diagnostics(pipeline, train, frame.loc[train.index, config.CREDIT_TARGET], validation, candidate, fold)
            trace = pd.DataFrame({"row_id": validation.index, "truth": frame.loc[validation.index, config.CREDIT_TARGET].to_numpy(), "prediction": prediction, "probability": probability})
            status, reason, dimensions = "valid", "", pipeline.named_steps["classifier"].n_features_in_
        except CandidateFailure as error:
            score, status, reason, dimensions = np.nan, "invalid", str(error), 0
    cv = pd.DataFrame([{"candidate": candidate, "feature_set": candidate.split("-")[0], "encoder": candidate.split("-")[1],
        "simplicity_rank": config.PHASE4_ENCODING_CANDIDATES.index(candidate) + 1, "fold": fold, "f1_macro": score,
        "n_cols_classifier": dimensions, "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        "compute_seconds": time.perf_counter() - start, "status": status, "reason": reason}], columns=config.PHASE4_ENCODING_SCHEMAS["cv"])
    return {"cv": cv, "diagnostics": diagnostic, "predictions": trace}


def encoding_unit_plan(frame, folds, identity):
    X = frame.drop(columns=config.CREDIT_TARGET)
    return [(dict(identity, unit=f"cv/{name}/{fold}", train_ids=fingerprint(train.index.tolist()),
                  validation_ids=fingerprint(validation.index.tolist())), name, fold, train, validation)
            for name in config.PHASE4_ENCODING_CANDIDATES for fold, train, validation in iter_manifest_folds(X, folds)]


def validate_encoding_vif(table, variant, n_rows):
    require(len(table) > 0 and table.variant.eq(variant).all() and table.column.is_unique and table.n_rows.eq(n_rows).all(), "VIF variant/population/column identity")
    for row in table.itertuples():
        if row.vif_label == "undefined_constant":
            require(pd.isna(row.vif) and pd.isna(row.r2), "Constant VIF definition")
        elif row.vif_label == "inf":
            require(np.isposinf(row.vif) and row.r2 == 1, "Infinite VIF definition")
        else:
            require(row.vif_label == "finite" and np.isfinite(row.vif) and row.vif > 0 and row.r2 == 1 - 1 / row.vif, "VIF/R2 arithmetic")


def assemble_encoding(tables, fast):
    cv = pd.concat([t["cv"] for t in tables if "cv" in t], ignore_index=True)
    vif = pd.concat([t["vif"] for t in tables if "vif" in t], ignore_index=True)
    diagnostics = pd.concat([t["diagnostics"] for t in tables], ignore_index=True)
    summaries = encoding_vif_summaries(vif)
    # Compare best eligible mean-score F1 and F0 variants on the same folds.
    # Do not choose a different oracle candidate independently within each fold.
    selection = select_encoding(cv, fast)
    compared = {}
    for group in ("F0", "F1"):
        eligible = selection.loc[selection.candidate.str.startswith(group) & selection.mean_f1.notna()]
        compared[group] = eligible.loc[eligible.mean_f1.eq(eligible.mean_f1.max()), "candidate"].iloc[0] if len(eligible) else None
    deltas = []
    for fold in sorted(cv.fold.unique()):
        rows = cv.loc[cv.fold.eq(fold) & cv.status.eq("valid")]
        a = rows.loc[rows.candidate.eq(compared["F0"]), "f1_macro"].max()
        b = rows.loc[rows.candidate.eq(compared["F1"]), "f1_macro"].max()
        deltas.append({"fold": fold, "candidate": "F1_vs_F0", "diagnostic": "delta_best_F1_minus_best_F0", "attribute": "", "value": b - a})
    values = [r["value"] for r in deltas]
    deltas.append({"fold": "summary", "candidate": "F1_vs_F0", "diagnostic": "n_folds_F1_wins", "attribute": "", "value": sum(v > 0 for v in values) if all(np.isfinite(values)) else np.nan})
    for group, candidate in compared.items():
        deltas.append({"fold": "summary", "candidate": "F1_vs_F0", "diagnostic": "compared_" + group + "_candidate", "attribute": "", "value": candidate or "undefined: no eligible candidate"})
    diagnostics = pd.concat([diagnostics, summaries, pd.DataFrame(deltas)], ignore_index=True)
    diagnostics["value"] = diagnostics["value"].map(str)
    return {"cv": cv, "vif": vif, "diagnostics": diagnostics, "selection": selection}


def encoding_progress(base, value):
    base.mkdir(parents=True, exist_ok=True)
    print(value, flush=True)
    with (base / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(value + "\n")


def run_encoding_review(fast=None, use_cache=True):
    started = time.perf_counter()
    fast = config.PHASE4_FAST if fast is None else fast
    _, _, base, _ = encoding_context(fast)
    with selection_writer(base):
        return _run_encoding_review(fast, use_cache, started)


def _run_encoding_review(fast=None, use_cache=True, started=None):
    started = time.perf_counter() if started is None else started
    fast = config.PHASE4_FAST if fast is None else fast
    frame, folds, base, identity = encoding_context(fast)
    print("Active OpenBLAS:", json.dumps(identity["blas"], sort_keys=True), flush=True)
    preserve_outdated_section(base, identity)
    plan = encoding_unit_plan(frame, folds, identity)
    variants = ("numeric_reference", *config.PHASE4_ENCODING_CANDIDATES)
    expected = len(plan) + len(variants)
    encoding_progress(base, f"START 4.6 {'SMOKE' if fast else 'FULL'} rows={len(frame)} cv_units={len(plan)} vif_units={len(variants)} identity={fingerprint(identity)}")
    attempts, all_tables = [], []
    def finish(item, tables, hit):
        all_tables.append(tables)
        attempts.append({"unit": item["unit"], "key": fingerprint(item), "cache_hit": bool(hit)})
        write_json(base / "progress.json", {"status": "running", "identity": identity, "expected_units": expected,
                                           "completed_units": len(attempts), "attempts": attempts})
        encoding_progress(base, f"4.6 {len(attempts)}/{expected} {item['unit']} cache={bool(hit)}")
    for item, candidate, fold, train, validation in plan:
        tables = encoding_unit_read(base, item) if use_cache else None
        hit = tables is not None
        if tables is None:
            tables = encoding_cv_unit(frame, train, validation, candidate, fold)
            validate_encoding_cv_unit(tables, candidate, fold, train, validation, frame)
            encoding_unit_write(base, item, tables)
        else:
            validate_encoding_cv_unit(tables, candidate, fold, train, validation, frame)
        finish(item, tables, hit)
    # Refuse a failed default/incomplete CV before descriptive work or publication.
    select_encoding(pd.concat([t["cv"] for t in all_tables], ignore_index=True), fast)
    common = None
    for variant in variants:
        item = dict(identity, unit="vif/" + variant)
        tables = encoding_unit_read(base, item) if use_cache else None
        hit = tables is not None
        if tables is None:
            if common is None:
                common = encoding_common_population(frame, fast, base, identity)
            vif, diagnostics = encoding_vif_unit(frame, common, variant)
            tables = {"vif": vif, "diagnostics": diagnostics}
            validate_encoding_vif(vif, variant, len(frame))
            encoding_unit_write(base, item, tables)
        else:
            validate_encoding_vif(tables["vif"], variant, len(frame))
        finish(item, tables, hit)
    result = assemble_encoding(all_tables, fast)
    require(len(attempts) == expected, "Incomplete encoding experiment cannot publish")
    output = base / "results"
    payloads = {}
    for name, table in result.items():
        require(table.columns.tolist() == config.PHASE4_ENCODING_SCHEMAS[name], "Encoding export schema")
        path = output / f"tabular_encoding_{name}.csv"
        write_csv(path, table)
        payloads[name] = {"sha256": sha256_file(path), "science": encoding_scientific_digest(table)}
    if not fast:
        # Preflight ALL official files before changing any: existing science is immutable.
        for name, table in result.items():
            path = config.RESULTS_DIR / f"tabular_encoding_{name}.csv"
            if path.exists():
                require(encoding_scientific_digest(encoding_read_csv(path)) == encoding_scientific_digest(table),
                        "Existing encoding science differs; preserve it and request review: " + name)
        for name, table in result.items():
            path = config.RESULTS_DIR / f"tabular_encoding_{name}.csv"
            if not path.exists():
                write_csv(path, table)
            payloads[name]["official_sha256"] = sha256_file(path)
    completion = {"status": "complete", "identity": identity, "FAST": fast, "population_rows": len(frame),
                  "seconds": time.perf_counter() - started, "requested_blas_core": os.environ.get("OPENBLAS_CORETYPE", "automatic"),
                  "expected_cv_units": len(plan), "expected_vif_units": len(variants), "expected_units": expected,
                  "attempts": attempts, "results": payloads,
                  "selected_encoder": result["selection"].loc[result["selection"].selected, "candidate"].tolist()}
    write_json(base / "completion.json", completion)  # Commit marker written LAST.
    encoding_progress(base, f"ENCODING_{'SMOKE' if fast else 'FULL'}_COMPLETE cv={len(plan)} vif={len(variants)} cache_hits={sum(a['cache_hit'] for a in attempts)}/{expected} selected={completion['selected_encoder']}")
    print(result["selection"].to_string(index=False), flush=True)
    return {**result, "attempts": attempts, "completion": completion}


def verify_encoding_results(fast=False):
    """Read-only, no model or VIF fits. Reconstruct all exports from strict units."""
    frame, folds, base, identity = encoding_context(fast, recover=False)
    completion = json.loads((base / "completion.json").read_text())
    require(completion["status"] == "complete" and completion["identity"] == identity and completion["FAST"] is fast and
            completion["population_rows"] == len(frame) and set(completion["results"]) == set(config.PHASE4_ENCODING_SCHEMAS), "Encoding completion/dependencies/mode")
    plan = encoding_unit_plan(frame, folds, identity)
    tables, units = [], []
    for item, candidate, fold, train, validation in plan:
        unit = encoding_unit_read(base, item)
        require(unit is not None, "Missing/invalid encoding CV unit; resume run")
        validate_encoding_cv_unit(unit, candidate, fold, train, validation, frame)
        tables.append(unit); units.append(item)
    for variant in ("numeric_reference", *config.PHASE4_ENCODING_CANDIDATES):
        item = dict(identity, unit="vif/" + variant)
        unit = encoding_unit_read(base, item)
        require(unit is not None, "Missing/invalid VIF unit; resume run")
        validate_encoding_vif(unit["vif"], variant, len(frame))
        tables.append(unit); units.append(item)
    require(completion["expected_cv_units"] == len(plan) and completion["expected_vif_units"] == len(units) - len(plan) and
            completion["expected_units"] == len(units) and
            [(a["unit"], a["key"]) for a in completion["attempts"]] == [(u["unit"], fingerprint(u)) for u in units], "Complete manifest-derived unit accounting")
    result = assemble_encoding(tables, fast)
    for name, table in result.items():
        path = base / "results" / f"tabular_encoding_{name}.csv"
        require(sha256_file(path) == completion["results"][name]["sha256"] and
                encoding_scientific_digest(table) == completion["results"][name]["science"], "Encoding export/cache equivalence")
        if not fast:
            require(sha256_file(config.RESULTS_DIR / path.name) == completion["results"][name]["official_sha256"], "Official encoding artifact changed")
    require(completion["selected_encoder"] == result["selection"].loc[result["selection"].selected, "candidate"].tolist(), "Encoding choice consistency")
    print(f"ENCODING_VERIFY_PASS mode={'smoke' if fast else 'full'} cv={len(plan)} vif={len(units)-len(plan)} no_refits=True", flush=True)
    return {**result, "completion": completion}


def encoding_status(fast=False):
    frame, folds, base, identity = encoding_context(fast, recover=False)
    plan = [p[0] for p in encoding_unit_plan(frame, folds, identity)] + [dict(identity, unit="vif/" + v) for v in ("numeric_reference", *config.PHASE4_ENCODING_CANDIDATES)]
    valid = sum(encoding_unit_read(base, item) is not None for item in plan)
    print(f"ENCODING_STATUS mode={'smoke' if fast else 'full'} valid_units={valid}/{len(plan)} cv_required={len(config.PHASE4_ENCODING_CANDIDATES)*folds.nunique()} vif_required={len(plan)-len(config.PHASE4_ENCODING_CANDIDATES)*folds.nunique()}")
    return valid, len(plan)


def run_encoding_verification():
    """Executable targeted tests and genuine isolated 2,000-row smoke only."""
    import contextlib
    import shutil
    from unittest import mock
    root, results = config.ROOT, config.RESULTS_DIR
    base = config.PROCESSED_DIR / "fast/phase4/review_fixes" / ("encoding_verification_" + str(time.time_ns()))
    base.mkdir(parents=True)
    tracked = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
    protected = {root / p for p in tracked if p != "results/tabular_phase4_verification.csv"}
    protected.update(p for p in (config.PROCESSED_DIR / "full").rglob("*") if p.is_file())
    snapshot = {str(p.relative_to(root)): {"sha256": sha256_file(p), "mtime_ns": p.stat().st_mtime_ns} for p in protected if p.is_file()}
    write_json(base / "preservation.json", snapshot)
    prefix = (results / "tabular_phase4_verification.csv").read_bytes()
    records = []
    def check(name, action, evidence):
        start = time.perf_counter(); action()
        records.append({"check": "4B1_" + name + "__" + base.name.rsplit("_", 1)[1], "status": "PASS", "seconds": time.perf_counter() - start, "evidence": evidence})
        write_json(base / "checks.json", {"status": "RUNNING", "records": records})
        print("PASS 4B1_" + name, flush=True)
    def rejects(action, kind=SafetyContractViolation):
        try: action()
        except kind: return
        raise AssertionError("Expected " + kind.__name__)
    def synthetic():
        X = pd.DataFrame({"intent_grade": ["a", "b", "c", "a", "b", "d", "a"]})
        binary = BinaryEncoder().fit(X)
        require(binary.transform(X).shape[1] == 3 and np.array_equal(binary.transform(pd.DataFrame({"intent_grade": ["unseen"]})), [[0, 0, 0]]), "Binary K+1 width/unseen")
        require(np.array_equal(binary.transform(X), BinaryEncoder().fit(X.iloc[::-1]).transform(X)), "Binary row-order independence")
        frequency = FrequencyEncoder().fit(X)
        require(frequency.transform(X)[0, 0] == 3/7 and frequency.transform(pd.DataFrame({"intent_grade": ["unseen"]}))[0, 0] == 0, "Frequency train relative/unseen")
        toy = pd.DataFrame({"loan_intent": np.tile(["a", "b", "c", "d"], 20)})
        y = pd.Series(np.random.default_rng(42).integers(0, 2, len(toy)), index=toy.index)
        def target(): return TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=42)
        model = target(); oof = model.fit_transform(toy, y)
        require(np.any(oof != target().fit(toy, y).transform(toy)), "Controlled target cross-fit must differ")
        new = pd.DataFrame({"loan_intent": ["a", "unseen"]})
        np.testing.assert_array_equal(model.transform(new), target().fit(toy, y).transform(new))
        np.testing.assert_array_equal(oof, target().fit_transform(toy, y))
        require(model.transform(new)[1, 0] == y.mean(), "Target unknown uses global train mean")
        for kind in ("E1", "E2", "E3", "E4", "E5"):
            train = EncodingFeatures("F1").fit_transform(pd.DataFrame({"loan_intent": np.tile(["a", "b", "c", "d"], 20), "loan_grade": np.tile(["A", "B"], 40)}))
            validation = EncodingFeatures("F1").fit_transform(pd.DataFrame({"loan_intent": ["unseen"], "loan_grade": ["G"]}, index=[1000]))
            encoder = CategoricalEncoding(kind); matrix = encoder.fit_transform(train, y)
            encoded = encoder.transform(validation)
            require(np.isfinite(encoded.data if sparse.issparse(encoded) else encoded).all(), "Unknown category produced NaN")
            if kind == "E2":
                raw = encoder.parts_[0][2].transform(validation[encoder.parts_[0][0]])
                require(raw[0, 0] == -1 and raw[0, 1] == 6, "Ordinal unseen=-1/explicit grade A-G")
        grid = pd.DataFrame([(i, g) for i in "abcdef" for g in "ABCDEFG"], columns=["loan_intent", "loan_grade"])
        rng = np.random.default_rng(42)
        for c in config.CREDIT_NUMERIC: grid[c] = rng.normal(size=len(grid))
        grid[config.CREDIT_TARGET] = np.arange(len(grid)) % 2
        vif, diagnostic = encoding_vif_unit(grid, grid[list(config.CREDIT_NUMERIC)], "F1-E2")
        require(float(diagnostic.value.iloc[0]) == 0 and np.isposinf(vif.loc[vif.column.eq("intent_grade"), "vif"]).all(), "Ordinal structural linear dependency/VIF infinity")
    check("encoders_target_crossfit", synthetic, "Binary ceil(log2(K+1)), lexical/row-order-independent mapping, unknown zeros; Frequency relative train counts/unknown zero; Target synthetic OOF-vs-full difference, full mapping on new data, deterministic repeat and unknown mean; all encoder unknowns finite; Ordinal explicit A-G and 42-combination linear dependency/infinite VIF")
    def selection_contract():
        cv = pd.DataFrame([{"candidate": c, "fold": f, "f1_macro": .795 if i == 0 else .8, "status": "valid", "reason": ""}
                           for i, c in enumerate(config.PHASE4_ENCODING_CANDIDATES) for f in range(1, 6)])
        require(select_encoding(cv).loc[lambda x: x.selected, "candidate"].tolist() == ["F0-E1"], "Inclusive 0.005 simplicity boundary")
        cv.loc[cv.candidate.eq("F0-E1"), "f1_macro"] = np.nextafter(.8 - .005, -np.inf)
        require(select_encoding(cv).loc[lambda x: x.selected, "candidate"].tolist() == ["F0-E2"], "Unrounded boundary")
        cv.f1_macro = .8
        require(select_encoding(cv).loc[lambda x: x.selected, "candidate"].tolist() == ["F0-E1"], "Exact tie order")
        cv.loc[cv.candidate.eq("F1-E3") & cv.fold.eq(2), ["f1_macro", "status", "reason"]] = [np.nan, "invalid", "eligible fixture"]
        selected = select_encoding(cv).set_index("candidate")
        require(not selected.loc["F1-E3", "accepted"] and pd.isna(selected.loc["F1-E3", "mean_f1"]), "No surviving-fold average")
        require(not select_encoding(cv, True).selected.any() and not select_encoding(cv, True).accepted.any(), "No smoke acceptance")
        rejects(lambda: select_encoding(cv.iloc[:-1]))
        cv.loc[cv.candidate.eq("F0-E1") & cv.fold.eq(1), ["f1_macro", "status", "reason"]] = [np.nan, "invalid", "default fixture"]
        rejects(lambda: select_encoding(cv))
        frame, _ = load_development(); X = frame.iloc[:30].drop(columns=config.CREDIT_TARGET); y = frame.iloc[:30][config.CREDIT_TARGET]
        class Broken:
            def __init__(self, error): self.error = error
            def fit(self, *args): raise self.error
        for error in (SafetyContractViolation("leakage fixture"), MemoryError("OOM fixture"), OSError("I/O fixture")):
            rejects(lambda e=error: candidate_predictions(Broken(e), X.iloc[:20], y.iloc[:20], X.iloc[20:]), type(error))
        rejects(lambda: candidate_predictions(Broken(ValueError("estimator")), X.iloc[:20], y.iloc[:20].iloc[::-1], X.iloc[20:]))
    check("G01_selection_safety", selection_contract, "All seven in exact order; inclusive/unrounded boundary, exact tie, candidate exclusion, failed default, incomplete folds; smoke never accepted/selected; leakage/alignment/OOM/I-O propagate")
    # Short ignored root avoids legacy Windows MAX_PATH for 64-character keys.
    clone = config.PROCESSED_DIR / ("e46_" + hex(time.time_ns())[-10:])
    for name in ("src/config.py", "src/tabular.py", "data/processed/full/credit_development.csv", "data/processed/full/credit_development.csv.meta.json", "data/processed/credit_cv_folds.csv", "data/processed/credit_split.csv"):
        path = clone / name; path.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(root / name, path)
    for name in config.PHASE4_SCIENTIFIC_RESULTS:
        path = clone / "results" / name; path.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(results / name, path)
    @contextlib.contextmanager
    def fixture():
        with mock.patch.multiple(config, ROOT=clone, PROCESSED_DIR=clone / "data/processed", RESULTS_DIR=clone / "results"):
            yield
    def smoke():
        with fixture():
            first = run_encoding_review(True)
            second = run_encoding_review(True)
            require(all(a["cache_hit"] for a in second["attempts"]) and all(not a["cache_hit"] for a in first["attempts"]), "Actual cold/warm unit counts")
            for name in config.PHASE4_ENCODING_SCHEMAS:
                require(encoding_scientific_digest(first[name]) == encoding_scientific_digest(second[name]), "Cached smoke science differs: " + name)
            third = run_encoding_review(True, use_cache=False)
            for name in config.PHASE4_ENCODING_SCHEMAS:
                require(encoding_scientific_digest(first[name]) == encoding_scientific_digest(third[name]), "Fresh deterministic smoke differs: " + name)
            frame, folds, directory, identity = encoding_context(True)
            item = encoding_unit_plan(frame, folds, identity)[0][0]
            path = directory / "units" / fingerprint(item) / "cv.csv"
            atomic_bytes(path, path.read_bytes() + b" ")
            rejects(lambda: verify_encoding_results(True))
            recovered = run_encoding_review(True)
            require(sum(a["cache_hit"] for a in recovered["attempts"]) == len(recovered["attempts"]) - 1, "Corrupt unit not selectively recovered")
            meta_path = path.parent / "meta.json"; saved = meta_path.read_bytes()
            changed = json.loads(saved); changed["identity"]["SEED"] = -1; write_json(meta_path, changed)
            require(encoding_unit_read(directory, item) is None, "Cache dependency mismatch reused")
            atomic_bytes(meta_path, saved)
            with mock.patch.object(sys.modules[__name__], "encoding_pipeline", side_effect=AssertionError("Verifier refit")), \
                 mock.patch.object(sys.modules[__name__], "encoding_vif_unit", side_effect=AssertionError("Verifier recalculated VIF")):
                verified = verify_encoding_results(True)
            require(not verified["selection"].selected.any() and not (config.PROCESSED_DIR / "full/phase4/encoding").exists(), "Smoke/full isolation")
            require(all(not (config.RESULTS_DIR / Path(p).name).exists() for p in config.PHASE4_ENCODING_RESULTS), "Smoke wrote official results")
            require(encoding_scientific_digest(encoding_vif_summaries(verified["vif"]).assign(value=lambda x: x.value.map(str))) ==
                    encoding_scientific_digest(verified["diagnostics"].loc[verified["diagnostics"].diagnostic.str.startswith("vif_")].reset_index(drop=True)), "VIF summary source consistency")
            # Exercise an eligible failure through the real fit/predict wrapper,
            # persistence and G-01 accounting, not just a synthetic selection row.
            _, candidate, fold, train, validation = encoding_unit_plan(frame, folds, identity)[-1]
            pipeline = encoding_pipeline(candidate)
            def fail(*args, **kwargs): raise ValueError("eligible encoding fixture")
            pipeline.fit = fail
            with mock.patch.object(sys.modules[__name__], "encoding_pipeline", return_value=pipeline):
                failed = encoding_cv_unit(frame, train, validation, candidate, fold)
            validate_encoding_cv_unit(failed, candidate, fold, train, validation, frame)
            failure_item = dict(identity, unit=f"cv/{candidate}/{fold}", train_ids=fingerprint(train.index.tolist()), validation_ids=fingerprint(validation.index.tolist()))
            encoding_unit_write(directory / "failure_case", failure_item, failed)
            restored = encoding_unit_read(directory / "failure_case", failure_item)
            require(restored is not None, "Terminal failure cache missing")
            validate_encoding_cv_unit(restored, candidate, fold, train, validation, frame)
            cv = verified["cv"].copy()
            mask = cv.candidate.eq(candidate) & cv.fold.eq(fold)
            cv = pd.concat([cv.loc[~mask], failed["cv"]], ignore_index=True)
            require(pd.isna(select_encoding(cv, True).set_index("candidate").loc[candidate, "mean_f1"]), "Actual failure averaged surviving folds")
            # Both dynamic empty-branch cases use the real pipeline.
            X = frame.drop(columns=config.CREDIT_TARGET)
            for columns in (list(config.CREDIT_NUMERIC), list(config.CREDIT_CATEGORICAL)):
                a, b = X.loc[train.index, columns], X.loc[validation.index, columns]
                candidate_predictions(encoding_pipeline("F1-E3"), a, frame.loc[a.index, config.CREDIT_TARGET], b)
    check("isolated_smoke_cache_vif", smoke, "REAL 2000-row smoke: all 35 CV + eight descriptive variants; exact cached and fresh deterministic repeats, all seven candidates; cold/warm and selective corruption recovery counts; dependency tampering rejected; read-only verifier cannot fit; VIF summary recomputed from per-column table; no official/full outputs")
    for name, state in snapshot.items():
        path = root / name
        require(sha256_file(path) == state["sha256"] and path.stat().st_mtime_ns == state["mtime_ns"], "Protected artifact changed: " + name)
    require((results / "tabular_phase4_verification.csv").read_bytes() == prefix, "Old verification evidence changed")
    for name in config.PHASE4_SCIENTIFIC_RESULTS: scientific_result_identity(results / name, exact=True)
    evidence = {"status": "PASS", "section": "4.6", "design": "V3.6", "full_experiment_run": False,
                "protected_files": len(snapshot), "records": records, "fixture": str(clone.relative_to(root))}
    write_json(base / "checks.json", evidence)
    atomic_bytes(results / "tabular_phase4_verification.csv", prefix + pd.DataFrame(records).to_csv(index=False, header=False, lineterminator="\n").encode())
    print("ENCODING_TESTS_PASS " + str(base.relative_to(root)) + "; full experiment pending student", flush=True)
    return evidence


# Section 4.7: frozen V3.6.
from contextlib import contextmanager
from sklearn.base import clone
from sklearn.feature_selection import f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.stats import chi2_contingency

SELECTION_METHODS = ('none', 'anova_chi2', 'mi', 'rf', 'gb', 'rfe')
SELECTION_GRID = [('No Selection', 'none', 1.)] + [
    (f'{method}-{int(k*100)}', method, k)
    for method in SELECTION_METHODS[1:] for k in (.25, .5, .75)]
PCA_GRID = [(f'pca-{int(k*100)}', 'pca', k) for k in (.25, .5, .75, 1.)]
SELECTION_SCHEMAS = {
    'scores': ['fold', 'method', 'attribute', 'score', 'rank'],
    'cv': ['candidate', 'method', 'k', 'fold', 'f1_macro', 'p_prime', 'd', 'm',
           'n_attributes_selected', 'n_cols_classifier', 'role', 'convergence_warnings',
           'compute_seconds', 'status', 'reason'],
    'stability': ['method', 'k', 'attribute', 'n_folds_selected'],
    'selection': ['candidate', 'mean_n_cols', 'simplicity_rank', 'mean_f1', 'std_f1',
                  'accepted', 'selected', 'reason'],
    'variance': ['component', 'explained_variance_ratio', 'cumulative_ratio']}


def selection_filename(name):
    return 'tabular_pca_variance.csv' if name == 'variance' else f'tabular_selection_{name}.csv'


def scoring_preprocessing():
    return Pipeline([('imputer', NumericImputer('mice')),
        ('preprocess', ColumnTransformer([
            ('numeric', StandardScaler(), numeric_columns),
            ('categorical', CategoricalEncoding('E1'), encoding_categorical_columns)]))])


def encoded_identity(preprocess, X):
    names, parents = [], []
    nums = numeric_columns(X)
    names.extend('numeric__' + c for c in nums); parents.extend(nums)
    if encoding_categorical_columns(X):
        encoder = preprocess.named_transformers_['categorical']
        for columns, kind, model, _ in encoder.parts_:
            require(kind == 'E1', 'Frozen Section 4.7 encoder must be E1')
            part_names = model.get_feature_names_out(columns).tolist()
            position = 0
            for i, c in enumerate(columns):
                count = len(model._compute_transformed_categories(i))
                names.extend('categorical__' + n for n in part_names[position:position+count])
                parents.extend([c] * count); position += count
            require(position == len(part_names), 'Encoder mapping width')
    require(len(names) == len(parents) and len(names) == len(set(names)), 'Encoded feature identities')
    return names, parents


class AttributeSelector(TransformerMixin, BaseEstimator):
    """Original attributes; cached scores are bound to exact training IDs."""
    def __init__(self, method='anova_chi2', k=.5, cached_scores=None, score_ids=None):
        self.method, self.k = method, k
        self.cached_scores, self.score_ids = cached_scores, score_ids

    def fit(self, X, y):
        check_named(X, y)
        require(self.method in SELECTION_METHODS[1:5] and 0 < self.k <= 1, 'Selector parameters')
        self.fit_ids_ = X.index.tolist()
        self.feature_names_in_ = [c for c in (*config.CREDIT_NUMERIC, *config.CREDIT_CATEGORICAL, 'intent_grade') if c in X]
        self.expected_below_five_ = {}
        if self.cached_scores is not None:
            require(tuple(self.fit_ids_) == self.score_ids, 'Cached score training IDs')
            self.scores_ = dict(self.cached_scores)
            require(list(self.scores_) == self.feature_names_in_, 'Cached score identities')
        else:
            self.scoring_preprocessing_ = clone(scoring_preprocessing())
            matrix = self.scoring_preprocessing_.fit_transform(X, y)
            imputed = self.scoring_preprocessing_.named_steps['imputer'].transform(X)
            if self.method in ('rf', 'gb'):
                model = (RandomForestClassifier(n_estimators=200, random_state=42)
                         if self.method == 'rf' else GradientBoostingClassifier(random_state=42))
                try:
                    model.fit(matrix, y)
                except SafetyContractViolation:
                    raise
                except (ValueError, FloatingPointError) as error:
                    raise CandidateFailure(str(error)) from error
                _, parents = encoded_identity(self.scoring_preprocessing_.named_steps['preprocess'], X)
                require(len(parents) == matrix.shape[1], 'MDI mapping')
                self.scores_ = {c: float(sum(v for v, parent in zip(model.feature_importances_, parents) if parent == c))
                                for c in self.feature_names_in_}
            else:
                self.scores_ = {}
                for c in self.feature_names_in_:
                    numeric = c in config.CREDIT_NUMERIC
                    values = imputed[c].to_numpy() if numeric else pd.factorize(X[c], sort=True)[0]
                    if self.method == 'mi':
                        score = mutual_info_classif(values[:, None], y, discrete_features=not numeric, random_state=42)[0]
                    elif numeric:
                        f = f_classif(values[:, None], y)[0][0]
                        score = 1. if np.isposinf(f) else f / (f + len(X) - 2)
                    else:
                        chi, _, _, expected = chi2_contingency(pd.crosstab(X[c], y), correction=False)
                        self.expected_below_five_[c] = int((expected < 5).sum())
                        score = chi / len(X)
                    self.scores_[c] = float(score)
        if not np.isfinite(list(self.scores_.values())).all():
            if self.cached_scores is not None: raise SafetyContractViolation('Nonfinite cached attribute scores')
            raise CandidateFailure('Nonfinite attribute scores')
        ranked = sorted(self.feature_names_in_, key=lambda c: -self.scores_[c])
        self.ranks_ = {c: i+1 for i, c in enumerate(ranked)}
        count = max(1, int(np.ceil(self.k * len(ranked))))
        self.selected_ = [c for c in self.feature_names_in_ if c in ranked[:count]]
        return self

    def transform(self, X):
        check_named(X)
        require(set(X) == set(self.feature_names_in_), 'Attribute input schema')
        return X[self.selected_].copy()


class CeilRFE(TransformerMixin, BaseEstimator):
    def __init__(self, k=.5):
        self.k = k

    def fit(self, X, y):
        require(0 < self.k <= 1 and X.shape[1] >= 1, 'RFE dimensions')
        self.n_features_in_ = X.shape[1]
        self.n_features_to_select_ = max(1, int(np.ceil(self.k * X.shape[1])))
        self.rfe_ = RFE(LogisticRegression(max_iter=2000, random_state=42),
                        n_features_to_select=self.n_features_to_select_, step=.1).fit(X, y)
        self.support_, self.ranking_ = self.rfe_.support_, self.rfe_.ranking_
        require(int(self.support_.sum()) == self.n_features_to_select_, 'RFE support count')
        return self

    def transform(self, X):
        require(X.shape[1] == self.n_features_in_, 'RFE input dimensions')
        return X[:, self.support_]

    def get_support(self):
        return self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        require(input_features is not None and len(input_features) == self.n_features_in_, 'RFE feature names')
        return np.asarray(input_features)[self.support_]


class CeilPCA(TransformerMixin, BaseEstimator):
    def __init__(self, k=1.):
        self.k = k

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.model_ = PCA(n_components=max(1, int(np.ceil(self.k * X.shape[1]))), random_state=42)
        self.model_.fit(X.toarray() if sparse.issparse(X) else X)
        return self

    def transform(self, X):
        return self.model_.transform(X.toarray() if sparse.issparse(X) else X)


def selection_pipeline(method, k, score_packet=None, train_ids=None):
    steps = [('features', EncodingFeatures('F1')), ('correlation', CorrelationFilter())]
    if method in SELECTION_METHODS[1:5]:
        steps.append(('selector', AttributeSelector(method, k, score_packet, train_ids)))
    steps.extend(scoring_preprocessing().steps)
    if method == 'rfe': steps.append(('reduction', CeilRFE(k)))
    if method == 'pca': steps.append(('reduction', CeilPCA(k)))
    steps.append(('classifier', LogisticRegression(max_iter=2000, random_state=42)))
    return Pipeline(steps)


def accepted_encoding_evidence(fast=False):
    """Current section provenance, never a historical-commit bypass."""
    return verify_encoding_results(fast)['completion']


def persisted_visual_ids(fast, frame):
    folder = config.PROCESSED_DIR/('fast' if fast else 'full')/'phase4/scaling/population'
    matches = []
    for path in folder.glob('*.meta.json'):
        meta = json.loads(path.read_text())
        if meta.get('identity', {}).get('branch') == 'violin_ids' and meta['identity']['FAST'] is fast:
            csv = path.with_name(path.name.replace('.meta.json', '.csv'))
            require(sha256_file(csv) == meta['sha256'] and meta['status'] == 'complete', 'Persisted visualization IDs integrity')
            ids = pd.read_csv(csv).row_id.tolist()
            if len(ids) == min(5000, len(frame)) and set(ids).issubset(frame.index):
                matches.append((ids, sha256_file(csv)))
    require(bool(matches) and all(x == matches[0] for x in matches), 'Missing/ambiguous Section 4.5 visualization IDs')
    return matches[0]


def selection_context(fast):
    accepted = accepted_encoding_evidence(fast)
    frame, folds, _, upstream = encoding_context(fast, recover=False)
    ids, ids_hash = persisted_visual_ids(fast, frame)
    base = config.PROCESSED_DIR/('fast' if fast else 'full')/'phase4/selection'
    identity = dict(upstream, section='4.7', candidates=SELECTION_GRID, pca=PCA_GRID,
        implementation=section_implementation('4.7'),
        encoding_completion=fingerprint(accepted['identity']),
        encoding_results={n:v['science'] for n,v in accepted['results'].items()}, visualization_ids=ids_hash,
        parameters={'rf':RandomForestClassifier(n_estimators=200, random_state=42).get_params(),
            'gb':GradientBoostingClassifier(random_state=42).get_params(), 'rfe_step':.1,
            'tsne':TSNE(perplexity=30, random_state=42).get_params()})
    identity = json.loads(json.dumps(identity))
    return frame, folds, base, identity, ids


@contextmanager
def selection_writer(base):
    """OS lock released on process death; never delete a stale lock by guessing."""
    base.mkdir(parents=True, exist_ok=True)
    handle = (base/'writer.lock').open('a+b')
    handle.seek(0); handle.write(b'0'); handle.flush(); handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SafetyContractViolation('Section 4.7 writer already active; wait for exit')
    try:
        yield
    finally:
        handle.close()


def selection_read_csv(path):
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=False, na_values=[''])


def selection_unit_read(base, item):
    directory = base/'units'/fingerprint(item)
    try:
        meta = json.loads((directory/'meta.json').read_text())
        require(meta['identity'] == item and meta['status'] == 'complete', 'Selection unit identity')
        result = {}
        for name, info in meta['files'].items():
            path = directory/(name+'.csv')
            require(sha256_file(path) == info['sha256'], 'Selection payload checksum')
            table = selection_read_csv(path)
            require(table.columns.tolist() == info['columns'] and len(table) == info['rows'], 'Selection payload schema/count')
            result[name] = table
        expected = ({'scores', 'diagnostics'} if item['unit'].startswith('scores/') else
                    {'cv', 'predictions', 'features', 'warnings'} if item['unit'].startswith('cv/') else
                    {'variance', 'coordinates', 'warnings'} if item['unit'] == 'descriptive/pca' else {'coordinates', 'warnings'})
        require(set(result) == expected, 'Selection unit inventory')
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def select_features(cv, fast=False):
    candidates = [x[0] for x in SELECTION_GRID]
    require(len(cv) == 100 and set(cv.candidate) == set(candidates+[x[0] for x in PCA_GRID]), 'Complete 100 CV outcomes required')
    for name, method, k in SELECTION_GRID + PCA_GRID:
        part = cv.loc[cv.candidate.eq(name)]
        require(len(part) == 5 and set(part.fold) == set(range(1,6)) and part.method.eq(method).all() and
                part.k.eq(k).all() and part.role.eq('comparison' if method == 'pca' else 'candidate').all(), 'CV identity/role accounting')
    summary = candidate_fold_summary(cv.loc[cv.role.eq('candidate')], 'candidate', candidates, 'No Selection')
    # Comparison failures remain diagnostics; they cannot exclude or select a selector.
    for name,_,_ in PCA_GRID:
        rows = cv.loc[cv.candidate.eq(name)]
        require(rows.status.isin(['valid','invalid']).all() and
                np.isfinite(rows.loc[rows.status.eq('valid'),'f1_macro']).all() and
                rows.loc[rows.status.eq('invalid'),'f1_macro'].isna().all(), 'PCA terminal outcomes')
    summary['mean_n_cols'] = [float(np.mean(cv.loc[cv.candidate.eq(n), 'n_cols_classifier'].to_numpy(dtype=np.float64)))
                              if ok else np.nan for n, ok in zip(summary.candidate, summary.eligible)]
    params = {n:(SELECTION_METHODS.index(method),k) for n,method,k in SELECTION_GRID}
    by_name = summary.set_index('candidate')
    ordered = sorted(summary.loc[summary.eligible, 'candidate'], key=lambda n:(by_name.at[n,'mean_n_cols'], *params[n]))
    maximum = float(summary['mean'].max())
    qualifying = set(summary.loc[summary.eligible & ((maximum-summary['mean']) <= .005), 'candidate'])
    chosen = next(n for n in ordered if n in qualifying)
    return pd.DataFrame([{'candidate':r.candidate, 'mean_n_cols':r.mean_n_cols,
        'simplicity_rank':ordered.index(r.candidate)+1 if r.eligible else np.nan,
        'mean_f1':r.mean, 'std_f1':r.std, 'accepted':r.candidate in qualifying and not fast,
        'selected':r.candidate == chosen and not fast,
        'reason':r.reason if not r.eligible else ('smoke_provisional_only' if fast else '')}
        for r in summary.itertuples(index=False)], columns=SELECTION_SCHEMAS['selection'])


def selection_score_unit(train, y, method, fold):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        X = CorrelationFilter().fit_transform(EncodingFeatures('F1').fit_transform(train), y)
        try:
            selector = AttributeSelector(method, 1.).fit(X, y)
        except SafetyContractViolation:
            raise
        except (ValueError, FloatingPointError) as error:
            return {'scores':pd.DataFrame(columns=SELECTION_SCHEMAS['scores']),
                    'diagnostics':pd.DataFrame([{'item':method,'value':str(error),'kind':'candidate_failure'}] +
                        [{'item':w.category.__name__,'value':str(w.message),'kind':'warning'} for w in caught],columns=['item','value','kind'])}
    scores = pd.DataFrame([{'fold':fold,'method':method,'attribute':c,'score':s,'rank':selector.ranks_[c]}
                          for c,s in selector.scores_.items()], columns=SELECTION_SCHEMAS['scores'])
    diagnostics = [{'item':c,'value':str(n),'kind':'expected_cells_below_five'} for c,n in selector.expected_below_five_.items()]
    if method == 'anova_chi2':
        imputed = selector.scoring_preprocessing_.named_steps['imputer'].transform(X)
        for c in selector.feature_names_in_:
            if c in config.CREDIT_NUMERIC:
                statistic, pvalue = (float(v[0]) for v in f_classif(imputed[[c]], y))
                kind = 'anova_F_pvalue'
            else:
                statistic, pvalue, _, _ = chi2_contingency(pd.crosstab(X[c], y), correction=False)
                kind = 'chi2_pvalue'
            diagnostics.append({'item':c,'value':json.dumps({'statistic':statistic,'p_value':pvalue}),'kind':kind})
    diagnostics += [{'item':w.category.__name__,'value':str(w.message),'kind':'warning'} for w in caught]
    return {'scores':scores,'diagnostics':pd.DataFrame(diagnostics,columns=['item','value','kind'])}


def selection_cv_unit(frame, train, validation, method, k, name, fold, scores=None, failed_reason=None):
    packet = tuple(zip(scores.attribute,scores.score)) if scores is not None else None
    pipeline = selection_pipeline(method,k,packet,tuple(train.index) if packet else None)
    start = time.perf_counter()
    trace = pd.DataFrame(columns=['row_id','truth','prediction','probability'])
    features = pd.DataFrame(columns=['feature','attribute','selected'])
    p = d = m = a = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            if failed_reason is not None: raise CandidateFailure(failed_reason)
            prediction, probability = candidate_predictions(pipeline,train,frame.loc[train.index,config.CREDIT_TARGET],validation)
            score = float(f1_score(frame.loc[validation.index,config.CREDIT_TARGET],prediction,average='macro',zero_division=0))
            corr = pipeline.named_steps['correlation'].transform(pipeline.named_steps['features'].transform(train))
            p = len(corr.columns)
            selected = pipeline.named_steps['selector'].transform(corr) if 'selector' in pipeline.named_steps else corr
            names, parents = encoded_identity(pipeline.named_steps['preprocess'], selected)
            d, a = len(names), len(selected.columns)
            m = int(pipeline.named_steps['classifier'].n_features_in_)
            mask = pipeline.named_steps['reduction'].support_ if method == 'rfe' else np.ones(d,dtype=bool)
            if method == 'rfe': a = len(set(np.asarray(parents)[mask]))
            features = pd.DataFrame({'feature':names,'attribute':parents,'selected':mask})
            trace = pd.DataFrame({'row_id':validation.index,'truth':frame.loc[validation.index,config.CREDIT_TARGET].to_numpy(),
                                  'prediction':prediction,'probability':probability})
            status, reason = 'valid',''
        except CandidateFailure as error:
            score, status, reason = np.nan,'invalid',str(error)
    cv = pd.DataFrame([[name,method,k,fold,score,p,d,m,a,m,'comparison' if method=='pca' else 'candidate',
        sum(issubclass(w.category,ConvergenceWarning) for w in caught),time.perf_counter()-start,status,reason]],columns=SELECTION_SCHEMAS['cv'])
    return {'cv':cv,'predictions':trace,'features':features,
            'warnings':pd.DataFrame([{'category':w.category.__name__,'message':str(w.message)} for w in caught],columns=['category','message'])}


def validate_selection_cv(tables, frame, validation, name, method, k, fold):
    row = tables['cv'].iloc[0]
    require(tables['cv'].columns.tolist() == SELECTION_SCHEMAS['cv'] and len(tables['cv']) == 1 and
            (row.candidate,row.method,row.k,row.fold) == (name,method,k,fold), 'CV unit identity')
    require(row.status in ('valid','invalid') and np.isfinite(row.compute_seconds) and row.compute_seconds>=0, 'CV terminal outcome')
    if row.status == 'invalid':
        require(pd.isna(row.f1_macro) and isinstance(row.reason,str) and bool(row.reason), 'Failed CV reason')
        require(name != 'No Selection','Default candidate failure')
        return
    require((method == 'pca' and k == 1.) or pd.isna(row.reason) or row.reason == '', 'Valid CV reason')
    trace = tables['predictions']
    require(trace.row_id.tolist() == validation.index.tolist() and
            np.array_equal(trace.truth,frame.loc[validation.index,config.CREDIT_TARGET]) and
            trace.prediction.isin([0,1]).all() and trace.probability.between(0,1).all(), 'Prediction alignment/domain')
    require(float(f1_score(trace.truth,trace.prediction,average='macro',zero_division=0)) == row.f1_macro, 'Saved F1 arithmetic')
    f = tables['features']
    require(len(f) == row.d and f.feature.is_unique and row.m == row.n_cols_classifier and row.m >= 1, 'Feature dimensions')
    if method == 'rfe': require(int(f.selected.sum()) == row.m == max(1,int(np.ceil(k*row.d))), 'RFE support/ceil')
    elif method == 'pca': require(row.m == max(1,int(np.ceil(k*row.d))), 'PCA ceil')
    else: require(row.m == row.d and row.n_attributes_selected == (row.p_prime if method=='none' else max(1,int(np.ceil(k*row.p_prime)))), 'Attribute ceil')


def validate_selection_scores(tables, train, method, fold):
    table = tables['scores']
    require(table.columns.tolist() == SELECTION_SCHEMAS['scores'], 'Score schema')
    failure = tables['diagnostics'].kind.eq('candidate_failure')
    if failure.any():
        require(len(table)==0 and failure.sum()==1 and bool(str(tables['diagnostics'].loc[failure,'value'].iloc[0])), 'Score failure evidence')
        return
    X = train.copy()
    X['intent_grade'] = X.loan_intent.astype(str)+'_'+X.loan_grade.astype(str)
    X.attrs['encoding_section'] = '4.6'
    # Correlation computation is deterministic train-only metadata, no learned refit
    # in the verifier: derive the same pairwise rule directly.
    cols = numeric_columns(X); pearson=X[cols].corr(); spearman=X[cols].corr(method='spearman')
    mean=spearman.abs().where(~np.eye(len(cols),dtype=bool)).mean()
    dropped=set()
    for i,a in enumerate(cols):
        for b in cols[i+1:]:
            if abs(pearson.at[a,b])>.9 or abs(spearman.at[a,b])>.9: dropped.add(a if mean[a]>mean[b] else b)
    attributes=[c for c in (*config.CREDIT_NUMERIC,*config.CREDIT_CATEGORICAL,'intent_grade') if c in X and c not in dropped]
    require(table.attribute.tolist()==attributes and table.method.eq(method).all() and table.fold.eq(fold).all() and
            np.isfinite(table.score).all(), 'Score fold/attribute identities')
    ranked=sorted(attributes,key=lambda c:-table.set_index('attribute').at[c,'score'])
    require(table['rank'].tolist()==[ranked.index(c)+1 for c in attributes], 'Deterministic score ranks')


def selection_descriptive(frame, ids, tsne=False, pca_coordinates=None):
    X = frame.drop(columns=config.CREDIT_TARGET)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if tsne:
            columns = [c for c in pca_coordinates if c.startswith('pc')]
            values = TSNE(perplexity=30, random_state=42).fit_transform(pca_coordinates[columns].to_numpy())
            tables = {'coordinates':pd.DataFrame({'row_id':ids,'x':values[:,0],'y':values[:,1]})}
        else:
            prep = selection_pipeline('none',1.)[:-1]
            values = prep.fit_transform(X,frame[config.CREDIT_TARGET])
            values = values.toarray() if sparse.issparse(values) else values
            model = PCA(random_state=42).fit(values)
            ratio = model.explained_variance_ratio_
            variance = pd.DataFrame({'component':np.arange(1,len(ratio)+1),'explained_variance_ratio':ratio,'cumulative_ratio':np.cumsum(ratio)})
            points = model.transform(values[frame.index.get_indexer(ids)])
            coords = pd.DataFrame(points[:,:min(50,values.shape[1])],columns=[f'pc{i+1}' for i in range(min(50,values.shape[1]))])
            coords.insert(0,'row_id',ids)
            tables = {'variance':variance,'coordinates':coords}
    tables['warnings'] = pd.DataFrame([{'category':w.category.__name__,'message':str(w.message)} for w in caught],columns=['category','message'])
    return tables


def selection_plan(identity):
    return [dict(identity,unit=f'scores/{method}/{fold}') for method in SELECTION_METHODS[1:5] for fold in range(1,6)] + [
        dict(identity,unit=f'cv/{name}/{fold}') for name,_,_ in SELECTION_GRID+PCA_GRID for fold in range(1,6)] + [
        dict(identity,unit='descriptive/pca'),dict(identity,unit='descriptive/tsne')]


def assemble_selection(all_tables, fast):
    scores = pd.concat([x['scores'] for x in all_tables if 'scores' in x],ignore_index=True)
    cv = pd.concat([x['cv'] for x in all_tables if 'cv' in x],ignore_index=True)
    selection = select_features(cv,fast)
    stability = []
    packets = [x for x in all_tables if 'cv' in x]
    for name,method,k in SELECTION_GRID:
        units = [x for x in packets if x['cv'].candidate.iloc[0] == name]
        # Failed candidates have no five-fold stability estimate.
        if not all(x['cv'].status.iloc[0]=='valid' for x in units): continue
        field = 'feature' if method == 'rfe' else 'attribute'
        universe = (sorted(set(scores.attribute)) if method in SELECTION_METHODS[1:5] else
                    sorted(set().union(*(set(x['features'][field]) for x in units))))
        for c in universe:
            count = sum(c in set(x['features'].loc[x['features'].selected,field]) for x in units)
            stability.append([method,k,c,count])
    variance = next(x['variance'] for x in all_tables if 'variance' in x)
    return {'scores':scores,'cv':cv,'stability':pd.DataFrame(stability,columns=SELECTION_SCHEMAS['stability']),
            'selection':selection,'variance':variance}


def selection_consistency(all_tables, fast):
    units = {x['cv'].candidate.iloc[0]+'/'+str(int(x['cv'].fold.iloc[0])):x for x in all_tables if 'cv' in x}
    reports = []
    for fold in range(1,6):
        no = units[f'No Selection/{fold}']; pca = units[f'pca-100/{fold}']
        if True:
            base = config.PROCESSED_DIR/('fast' if fast else 'full')/'phase4/encoding'
            completion = json.loads((base/'completion.json').read_text())
            attempt = next(a for a in completion['attempts'] if a['unit']==f'cv/F1-E1/{fold}')
            old = selection_read_csv(base/'units'/attempt['key']/'predictions.csv')
            cv = selection_read_csv(base/'units'/attempt['key']/'cv.csv')
            require(no['cv'].f1_macro.iloc[0] == cv.f1_macro.iloc[0] and
                    encoding_scientific_digest(no['predictions']) == encoding_scientific_digest(old), 'No Selection exact Section 4.6 correspondence')
        if pca['cv'].status.iloc[0] == 'valid':
            reports.append({'fold':fold,'f1_difference':float(pca['cv'].f1_macro.iloc[0]-no['cv'].f1_macro.iloc[0]),
                'prediction_disagreements':int(np.count_nonzero(pca['predictions'].prediction.to_numpy()!=no['predictions'].prediction.to_numpy()))})
            require(json.loads(pca['cv'].reason.iloc[0]) == reports[-1], 'PCA diagnostic CV evidence')
        else:
            reports.append({'fold':fold,'status':'invalid','reason':str(pca['cv'].reason.iloc[0])})
    return reports


def selection_figures(result, all_tables, frame, base):
    import matplotlib.pyplot as plt
    folder = base/'figures'; folder.mkdir(parents=True,exist_ok=True)
    variance = result['variance']
    fig,ax = plt.subplots()
    ax.plot(variance.component,variance.explained_variance_ratio,label='Individual')
    ax.plot(variance.component,variance.cumulative_ratio,label='Cumulative')
    ax.legend(); ax.set(xlabel='PCA components',ylabel='Explained variance ratio')
    fig.savefig(folder/'scree.png',bbox_inches='tight'); plt.close(fig)
    for table,kind,cols in [(next(x['coordinates'] for x in all_tables if 'variance' in x),'pca',('pc1','pc2')),
                            (all_tables[-1]['coordinates'],'tsne',('x','y'))]:
        labels = frame.loc[table.row_id]
        for color in (config.CREDIT_TARGET,'loan_grade'):
            fig,ax = plt.subplots()
            for value in sorted(labels[color].unique()):
                mask = labels[color].eq(value).to_numpy()
                ax.scatter(table.loc[mask,cols[0]],table.loc[mask,cols[1]],s=5,alpha=.5,label=str(value))
            ax.legend(title=color); ax.set_title(kind.upper()+' descriptive'); ax.set(xlabel='PC1' if kind=='pca' else 't-SNE dimension 1', ylabel='PC2' if kind=='pca' else 't-SNE dimension 2')
            fig.savefig(folder/f'{kind}_{color}.png',bbox_inches='tight'); plt.close(fig)
    fig,ax = plt.subplots()
    for method, rows in result['cv'].groupby('method',sort=False):
        summary = rows.groupby('candidate').agg(x=('n_cols_classifier','mean'),y=('f1_macro','mean'),sd=('f1_macro','std'),valid=('status',lambda s:s.eq('valid').all()))
        summary = summary.loc[summary.valid].sort_values('x')
        ax.errorbar(summary.x,summary.y,yerr=summary.sd,marker='o',label=method)
    ax.legend(); ax.set(xlabel='Mean actual classifier-input columns',ylabel='Macro F1 mean ± sample SD')
    fig.savefig(folder/'f1_columns.png',bbox_inches='tight'); plt.close(fig)


def run_selection(fast=False):
    started = time.perf_counter()
    ensure_encoding(fast)
    frame,folds,base,identity,ids = selection_context(fast)
    plan = selection_plan(identity)
    X = frame.drop(columns=config.CREDIT_TARGET)
    fold_data = {fold:(a,b) for fold,a,b in iter_manifest_folds(X,folds)}
    with selection_writer(base):
        preserve_outdated_section(base, identity)
        attempts, tables = [], []
        score_tables = {}
        for index,item in enumerate(plan,1):
            encoding_progress(base,f'4.7 START {index}/{len(plan)} {item["unit"]}')
            cached = selection_unit_read(base,item)
            hit = cached is not None
            parts = item['unit'].split('/')
            if parts[0] == 'scores':
                method,fold = parts[1],int(parts[2]); train,_ = fold_data[fold]
                if cached is None: cached = selection_score_unit(train,frame.loc[train.index,config.CREDIT_TARGET],method,fold)
                validate_selection_scores(cached,train,method,fold)
                score_tables[method,fold] = cached
            elif parts[0] == 'cv':
                name,fold = parts[1],int(parts[2]); train,validation = fold_data[fold]
                _,method,k = next(g for g in SELECTION_GRID+PCA_GRID if g[0]==name)
                if cached is None:
                    scoring = score_tables.get((method,fold))
                    failures = scoring['diagnostics'].loc[scoring['diagnostics'].kind.eq('candidate_failure'),'value'] if scoring is not None else []
                    cached = selection_cv_unit(frame,train,validation,method,k,name,fold,
                        scoring['scores'] if scoring is not None and len(scoring['scores']) else None,
                        str(failures.iloc[0]) if len(failures) else None)
                    if method == 'pca' and k == 1. and cached['cv'].status.iloc[0] == 'valid':
                        no = next(t for t in tables if 'cv' in t and t['cv'].candidate.iloc[0]=='No Selection' and t['cv'].fold.iloc[0]==fold)
                        diagnostic = {'fold':fold,'f1_difference':float(cached['cv'].f1_macro.iloc[0]-no['cv'].f1_macro.iloc[0]),
                            'prediction_disagreements':int(np.count_nonzero(cached['predictions'].prediction.to_numpy()!=no['predictions'].prediction.to_numpy()))}
                        cached['cv']['reason'] = json.dumps(diagnostic,sort_keys=True)
                validate_selection_cv(cached,frame,validation,name,method,k,fold)
            elif parts[1] == 'pca':
                if cached is None: cached = selection_descriptive(frame,ids)
            else:
                if cached is None: cached = selection_descriptive(frame,ids,True,tables[-1]['coordinates'])
            if not hit: encoding_unit_write(base,item,cached)
            tables.append(cached)
            attempts.append({'unit':item['unit'],'key':fingerprint(item),'cache_hit':hit})
            write_json(base/'progress.json',{'status':'running','completed_units':index,'expected_units':len(plan),'attempts':attempts})
            encoding_progress(base,f'4.7 DONE {index}/{len(plan)} {item["unit"]} cache_hit={hit}')
        result = assemble_selection(tables,fast)
        diagnostics = selection_consistency(tables,fast)
        selection_figures(result,tables,frame,base)
        payloads = {}
        for name,table in result.items():
            require(table.columns.tolist()==SELECTION_SCHEMAS[name],'Official schema')
            path = base/'results'/selection_filename(name); write_csv(path,table)
            payloads[name] = {'sha256':sha256_file(path),'science':encoding_scientific_digest(table)}
        if not fast:
            for name,table in result.items():
                path = config.RESULTS_DIR/selection_filename(name)
                if path.exists(): require(encoding_scientific_digest(selection_read_csv(path))==encoding_scientific_digest(table),'Existing selection science differs; preserve for review')
            for name,table in result.items():
                path = config.RESULTS_DIR/selection_filename(name)
                if not path.exists(): write_csv(path,table)
                payloads[name]['official_sha256'] = sha256_file(path)
        completion = {'status':'complete','FAST':fast,'identity':identity,'population_rows':len(frame),
            'seconds':time.perf_counter()-started,'requested_blas_core':os.environ.get('OPENBLAS_CORETYPE','automatic'),
            'expected_units':122,'score_units':20,'selection_cv_units':80,'pca_comparison_units':15,'pca_consistency_units':5,
            'descriptive_units':2,'attempts':attempts,'results':payloads,'pca_100_diagnostics':diagnostics,
            'selected_selector':result['selection'].loc[result['selection'].selected,'candidate'].tolist(),
            'variance_components':{str(target):int(np.searchsorted(result['variance'].cumulative_ratio,target)+1) for target in (.9,.95)},
            'figures':{p.name:sha256_file(p) for p in sorted((base/'figures').glob('*.png'))}}
        write_json(base/'completion.json',completion)
        write_json(base/'progress.json',{'status':'complete','completed_units':len(plan),'expected_units':len(plan),'attempts':attempts})
        encoding_progress(base,f'SELECTION_{"SMOKE" if fast else "FULL"}_COMPLETE units=122 cache_hits={sum(a["cache_hit"] for a in attempts)} selected={completion["selected_selector"]}')
        print(json.dumps({'pca_100':diagnostics,'variance_components':completion['variance_components']}),flush=True)
        return {**result,'completion':completion}


def verify_selection(fast=False):
    frame,folds,base,identity,ids = selection_context(fast)
    completion = json.loads((base/'completion.json').read_text())
    plan = selection_plan(identity)
    require(completion['identity']==identity and completion['status']=='complete' and completion['FAST'] is fast and
            completion['expected_units']==len(plan)==122 and completion['population_rows']==len(frame),'Selection completion identity/count')
    require([(a['unit'],a['key']) for a in completion['attempts']]==[(a['unit'],fingerprint(a)) for a in plan],'Complete selection manifest')
    tables = []
    fold_data = {fold:(a,b) for fold,a,b in iter_manifest_folds(frame.drop(columns=config.CREDIT_TARGET),folds)}
    for item in plan:
        unit = selection_unit_read(base,item)
        require(unit is not None,'Missing/corrupt selection unit; resume to recover '+item['unit'])
        if item['unit'].startswith('cv/'):
            _,name,fold = item['unit'].split('/'); fold=int(fold)
            _,method,k = next(g for g in SELECTION_GRID+PCA_GRID if g[0]==name)
            validate_selection_cv(unit,frame,fold_data[fold][1],name,method,k,fold)
        if item['unit'].startswith('scores/'):
            _,method,fold = item['unit'].split('/')
            validate_selection_scores(unit,fold_data[int(fold)][0],method,int(fold))
        if item['unit'].startswith('descriptive/'):
            require(unit['coordinates'].row_id.tolist()==ids,'Descriptive row order')
        tables.append(unit)
    result = assemble_selection(tables,fast)
    require(selection_consistency(tables,fast)==completion['pca_100_diagnostics'],'PCA 100 diagnostics')
    for name,table in result.items():
        path=base/'results'/selection_filename(name); info=completion['results'][name]
        require(sha256_file(path)==info['sha256'] and encoding_scientific_digest(table)==info['science'] and
                encoding_scientific_digest(selection_read_csv(path))==info['science'],'Selection export/unit equivalence')
        if not fast: require(sha256_file(config.RESULTS_DIR/path.name)==info['official_sha256'],'Official selection artifact changed')
    require(completion['selected_selector']==result['selection'].loc[result['selection'].selected,'candidate'].tolist(),'Selected selector correspondence')
    require(set(completion['figures']) == {'scree.png','pca_loan_status.png','pca_loan_grade.png','tsne_loan_status.png','tsne_loan_grade.png','f1_columns.png'} and
            all(sha256_file(base/'figures'/name)==digest for name,digest in completion['figures'].items()), 'Saved figures integrity')
    print(f'SELECTION_VERIFY_PASS mode={"smoke" if fast else "full"} units=122 no_refits=True',flush=True)
    return result


def selection_status(fast=False):
    _,_,base,identity,_ = selection_context(fast)
    plan=selection_plan(identity)
    valid=sum(selection_unit_read(base,item) is not None for item in plan)
    print(json.dumps({'valid_units':valid,'missing_or_invalid':len(plan)-valid,'expected_units':122,'completion_exists':(base/'completion.json').exists()}),flush=True)


# ---------------------------------------------------------------------------
# Phase 4C: class imbalance (4.8), final pipeline (4.9), ablation and holdout
# evaluation (4.10). Only appended definitions: no earlier definition changes,
# so the cache identities of Sections 4.6 and 4.7 stay valid.
# ---------------------------------------------------------------------------
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def make_sampler(variant):
    require(variant in config.PHASE4C_VARIANTS, "Unknown imbalance variant: " + str(variant))
    if variant not in config.PHASE4C_SAMPLERS:
        return None
    kind = {"RUS": RandomUnderSampler, "SMOTE": SMOTE, "ADASYN": ADASYN}[variant]
    return kind(**config.PHASE4C_SAMPLERS[variant])


def phase4c_classifier(variant, kind="lr"):
    weight = "balanced" if variant == "class_weight" else None
    if kind == "lr":
        return LogisticRegression(max_iter=2000, random_state=42, class_weight=weight)
    require(kind == "forest", "Unknown classifier")
    return RandomForestClassifier(n_estimators=config.PHASE4C_FOREST_TREES, random_state=42, class_weight=weight)


def phase4c_pipeline(spec, variant="None", kind="lr"):
    """Single imblearn Pipeline in the physical order of Section 4.9.

    Outlier 'Keep' adds no step. A sampler, if any, is immediately before the
    classifier; imblearn runs it during fit only.
    """
    require(spec["outlier"] == "Keep" and spec["scaler"] == "Standard" and spec["encoder"] == "E1",
            "Only the selected outlier, scaler and encoder procedures are implemented")
    require(spec["feature_set"] in ("F0", "F1") and spec["imputer"] in ("mice", "median") and
            spec["selector"] in ("rfe", "none"), "Unknown pipeline specification")
    steps = [("features", EncodingFeatures(spec["feature_set"])), ("correlation", CorrelationFilter()),
             ("imputer", NumericImputer(spec["imputer"])),
             ("preprocess", scoring_preprocessing().named_steps["preprocess"])]
    if spec["selector"] == "rfe":
        steps.append(("reduction", CeilRFE(spec["k"])))
    sampler = make_sampler(variant)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("classifier", phase4c_classifier(variant, kind)))
    return Pipeline(steps)


def transform_until(pipeline, X, stop):
    """Apply the fitted transformers that precede step `stop`."""
    for name, step in pipeline.steps:
        if name == stop:
            return X
        X = step.transform(X)
    raise SafetyContractViolation("Unknown pipeline step: " + stop)


def phase4c_metrics(truth, prediction, probability):
    return {"p_macro": float(precision_score(truth, prediction, average="macro", zero_division=0)),
            "r_macro": float(recall_score(truth, prediction, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(truth, prediction, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(truth, probability)),
            "p1": float(precision_score(truth, prediction, pos_label=1, zero_division=0)),
            "r1": float(recall_score(truth, prediction, pos_label=1, zero_division=0))}


def class_balance_table(frame, folds):
    """n0, n1, pi1 and IR = n0/n1 for development and every training fold."""
    rows = []
    populations = [("development", frame)] + [(f"train fold {f}", frame.loc[folds.ne(f)]) for f in range(1, 6)]
    for name, part in populations:
        n1 = int(part[config.CREDIT_TARGET].sum())
        n0 = len(part) - n1
        rows.append({"population": name, "n0": n0, "n1": n1, "pi1": n1 / len(part), "IR": n0 / n1})
    return pd.DataFrame(rows)


def invalid_category_rate(real, synthetic, mapping, tolerance=1e-9):
    """Encoded categorical values/blocks of synthetic rows that no real row has.

    `mapping` has one entry per matrix column: (attribute, encoder) for a
    categorical column and None otherwise. A block is the set of columns of one
    attribute that is still present (possibly partial after RFE).
    rate_single: some column takes a value unseen in that column among real rows.
    rate_block: the retained tuple matches no real row's projection.
    """
    dense = lambda m: np.asarray(m.toarray() if sparse.issparse(m) else m, dtype=float)
    real, synthetic = dense(real), dense(synthetic)
    require(real.ndim == synthetic.ndim == 2 and real.shape[1] == synthetic.shape[1] == len(mapping),
            "Diagnostic matrix and column mapping differ")
    blocks = {}
    for column, entry in enumerate(mapping):
        if entry is not None:
            blocks.setdefault(tuple(entry), []).append(column)
    n = len(synthetic)
    if not blocks or n == 0:
        return pd.DataFrame([{"scope": "overall", "attribute": "not applicable", "encoder": "not applicable",
                              "n_cols_retained": 0, "rate_single": np.nan, "rate_block": np.nan, "rate_any": np.nan}])
    any_single, any_block = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    records = []
    for (attribute, encoder), columns in blocks.items():
        single = np.zeros(n, dtype=bool)
        for column in columns:
            seen = np.unique(real[:, column])
            single |= np.abs(synthetic[:, column, None] - seen).min(axis=1) > tolerance
        tuples = np.unique(real[:, columns], axis=0)
        matched = np.zeros(n, dtype=bool)
        for row in tuples:
            matched |= np.all(np.abs(synthetic[:, columns] - row) <= tolerance, axis=1)
        block = ~matched
        any_single |= single
        any_block |= block
        records.append({"scope": "attribute", "attribute": attribute, "encoder": encoder,
                        "n_cols_retained": len(columns), "rate_single": float(single.mean()),
                        "rate_block": float(block.mean()), "rate_any": float((single | block).mean())})
    encoders = "+".join(sorted({encoder for _, encoder in blocks}))
    overall = {"scope": "overall", "attribute": "all", "encoder": encoders,
               "n_cols_retained": sum(len(c) for c in blocks.values()), "rate_single": float(any_single.mean()),
               "rate_block": float(any_block.mean()), "rate_any": float((any_single | any_block).mean())}
    return pd.DataFrame([overall] + records)


def phase4c_feature_table(pipeline, train):
    """Encoded column names, parent attributes and the classifier-input mask."""
    imputed = transform_until(pipeline, train, "preprocess")
    names, parents = encoded_identity(pipeline.named_steps["preprocess"], imputed)
    mask = (pipeline.named_steps["reduction"].support_ if "reduction" in pipeline.named_steps
            else np.ones(len(names), dtype=bool))
    return pd.DataFrame({"feature": names, "attribute": parents, "selected": mask})


def phase4c_sampler_effect(pipeline, train, labels, features):
    """Replay the fitted sampler on its own input: class counts and diagnostics."""
    Z = transform_until(pipeline, train, "sampler")
    resampled, y = clone(pipeline.named_steps["sampler"]).fit_resample(Z, labels)
    replay = clone(pipeline.named_steps["classifier"]).fit(resampled, y)
    require(np.allclose(replay.coef_, pipeline.named_steps["classifier"].coef_, rtol=0, atol=1e-8),
            "Sampler replay does not reproduce the fitted classifier")
    counts = np.bincount(np.asarray(y), minlength=2)
    synthetic = None
    if not isinstance(pipeline.named_steps["sampler"], RandomUnderSampler):
        n = Z.shape[0]
        difference = resampled[:n] - Z
        difference = difference.data if sparse.issparse(difference) else np.asarray(difference)
        require(not np.any(difference), "Over-sampler must keep the real rows first")
        selected = features.loc[features.selected]
        mapping = [None if f.startswith("numeric__") else (a, "E1")
                   for f, a in zip(selected.feature, selected.attribute)]
        synthetic = invalid_category_rate(Z, resampled[n:], mapping)
    return int(counts[0]), int(counts[1]), max(0, len(y) - len(labels)), synthetic


def phase4c_cv_unit(frame, train, validation, spec, variant, fold):
    pipeline = phase4c_pipeline(spec, variant)
    labels = frame.loc[train.index, config.CREDIT_TARGET]
    truth = frame.loc[validation.index, config.CREDIT_TARGET]
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    row = {c: np.nan for c in config.PHASE4C_SCHEMAS["tabular_imbalance_cv.csv"]}
    row.update(variant=variant, fold=fold, n0_train=n0, n1_train=n1, pi1_train=n1 / len(labels), status="valid", reason="")
    predictions = pd.DataFrame(columns=["row_id", "truth", "prediction", "probability"])
    features = pd.DataFrame(columns=["feature", "attribute", "selected"])
    diagnostics = pd.DataFrame(columns=config.PHASE4C_SCHEMAS["tabular_imbalance_diagnostics.csv"])
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            prediction, probability = candidate_predictions(pipeline, train, labels, validation)
            row["compute_seconds"] = time.perf_counter() - started
            for name in ("correlation", "imputer"):
                require(pipeline.named_steps[name].fit_ids_ == train.index.tolist(), "Fold-local fit scope")
            row["convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            row.update(phase4c_metrics(truth, prediction, probability), mean_proba_val=float(np.mean(probability)))
            features = phase4c_feature_table(pipeline, train)
            after0, after1, synthetic_count, rates = n0, n1, 0, None
            if "sampler" in pipeline.named_steps:
                require(pipeline.steps[-2][0] == "sampler", "Sampler must immediately precede the classifier")
                after0, after1, synthetic_count, rates = phase4c_sampler_effect(pipeline, train, labels, features)
            row.update(n0_after_sampler=after0, n1_after_sampler=after1, n_synthetic=synthetic_count)
            if rates is not None:
                diagnostics = rates.assign(variant=variant, fold=fold)[diagnostics.columns]
            predictions = pd.DataFrame({"row_id": validation.index, "truth": truth.to_numpy(),
                                        "prediction": prediction, "probability": probability})
        except CandidateFailure as error:
            row.update(status="invalid", reason=str(error), compute_seconds=time.perf_counter() - started,
                       convergence_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught))
    return {"cv": pd.DataFrame([row])[config.PHASE4C_SCHEMAS["tabular_imbalance_cv.csv"]],
            "predictions": predictions, "features": features, "diagnostics": diagnostics,
            "warnings": pd.DataFrame([{"category": w.category.__name__, "message": str(w.message)} for w in caught],
                                     columns=["category", "message"])}


def phase4c_learned_state(frame, spec, variant):
    """Fit the frozen procedure once on its whole training population and check
    leakage and inference behaviour. No holdout row is involved."""
    X = frame.drop(columns=config.CREDIT_TARGET)
    y = frame[config.CREDIT_TARGET]
    original = X.copy()
    pipeline = phase4c_pipeline(spec, variant)
    pipeline.fit(X, y)
    records = []
    def add(step, item, state, value):
        records.append({"step": step, "item": item, "state": state, "value": str(value)})
    n1 = int(y.sum())
    add("training", "all", "rows", len(y))
    add("training", "all", "class_0", len(y) - n1)
    add("training", "all", "class_1", n1)
    correlation, imputer = pipeline.named_steps["correlation"], pipeline.named_steps["imputer"]
    add("correlation_filter", "all", "dropped_columns", json.dumps(correlation.dropped_columns_))
    add("imputer", "all", "numeric_columns", json.dumps(imputer.columns_))
    if hasattr(imputer.imputer_, "n_iter_"):
        add("imputer", "all", "n_iter", imputer.imputer_.n_iter_)
    preprocess = pipeline.named_steps["preprocess"]
    scaler = preprocess.named_transformers_["numeric"]
    for column, mean, scale in zip(imputer.columns_, scaler.mean_, scaler.scale_):
        add("scaler", column, "mean", repr(float(mean)))
        add("scaler", column, "scale", repr(float(scale)))
    for columns, _, model, _ in preprocess.named_transformers_["categorical"].parts_:
        for position, column in enumerate(columns):
            add("encoder", column, "n_train_categories", len(model.categories_[position]))
        if columns == ["intent_grade"] and model.infrequent_categories_[0] is not None:
            add("encoder", "intent_grade", "infrequent_categories",
                json.dumps(sorted(map(str, model.infrequent_categories_[0]))))
    features = phase4c_feature_table(pipeline, X)
    add("selector", "all", "d", len(features))
    add("selector", "all", "m", int(features.selected.sum()))
    for feature, selected in zip(features.feature, features.selected):
        add("selector", feature, "selected_full_fit", bool(selected))
    if "sampler" in pipeline.named_steps:
        after0, after1, synthetic_count, _ = phase4c_sampler_effect(pipeline, X, y, features)
        add("sampler", variant, "class_0_after", after0)
        add("sampler", variant, "class_1_after", after1)
        add("sampler", variant, "synthetic_rows", synthetic_count)
    classifier = pipeline.named_steps["classifier"]
    add("classifier", "all", "n_features_in", classifier.n_features_in_)
    add("classifier", "all", "n_iter", int(classifier.n_iter_[0]))
    add("classifier", "all", "intercept", repr(float(classifier.intercept_[0])))

    # Leakage and inference checks; any failure stops.
    def check(name, condition):
        require(bool(condition), "Final pipeline check failed: " + name)
        add("check", name, "passed", True)
    check("target_not_a_predictor", config.CREDIT_TARGET not in X.columns)
    check("fitted_on_training_ids_only", correlation.fit_ids_ == imputer.fit_ids_ ==
          pipeline.named_steps["features"].fit_ids_ == X.index.tolist())
    check("scaler_fitted_on_training_rows", int(np.max(scaler.n_samples_seen_)) == len(X))
    sample = X.iloc[:25]
    batch = pipeline.predict_proba(sample)[:, 1]
    single = np.array([pipeline.predict_proba(sample.iloc[[i]])[0, 1] for i in range(len(sample))])
    check("single_row_equals_batch", np.allclose(batch, single, rtol=0, atol=1e-10))
    check("inference_keeps_every_row", len(pipeline.predict(sample)) == len(sample))
    unseen = sample.copy()
    unseen["person_home_ownership"] = "UNSEEN_CATEGORY"
    unseen["loan_intent"] = "UNSEEN_CATEGORY"
    check("unseen_categories_accepted", np.isfinite(pipeline.predict_proba(unseen)).all())
    missing = sample.copy()
    missing[["person_emp_length", "loan_int_rate"]] = np.nan
    check("missing_numeric_values_accepted", np.isfinite(pipeline.predict_proba(missing)).all())
    check("input_not_modified", X.equals(original) and list(X.columns) == list(original.columns))
    return pd.DataFrame(records, columns=config.PHASE4C_SCHEMAS["tabular_final_learned_state.csv"])


def phase4c_implementation(roots):
    """AST closure of the prediction-producing definitions and their config values."""
    import ast
    nodes = {}
    for node in ast.parse((config.ROOT / "src/tabular.py").read_text(encoding="utf-8")).body:
        names = ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                 [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else [])
        for name in names:
            nodes.setdefault(name, node)
    pending, seen, values = list(roots), {}, {}
    while pending:
        name = pending.pop()
        if name in seen or name not in nodes:
            continue
        seen[name] = ast.dump(nodes[name], include_attributes=False)
        for child in ast.walk(nodes[name]):
            if isinstance(child, ast.Name) and child.id in nodes:
                pending.append(child.id)
            if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id == "config":
                value = getattr(config, child.attr)
                values[child.attr] = child.attr if isinstance(value, Path) else parameter_metadata(value)
    return {"definitions": fingerprint(seen), "configuration": fingerprint(values),
            "supporting_modules": {m: fingerprint(ast.dump(ast.parse((config.ROOT / "src" / (m + ".py")).read_text(encoding="utf-8")),
                                                           include_attributes=False)) for m in ("data", "stats_utils")}}


def phase4c_official(name):
    return selection_read_csv(config.RESULTS_DIR / name)


_PHASE4C_GATE_PASSED = set()


def phase4c_gate(fast):
    """Upstream selection gate. Full mode also requires valid 4.6/4.7 evidence."""
    chosen = {
        "imputer": phase4c_official("tabular_imputation_selection.csv").selected_imputer.iloc[0],
        "outlier": phase4c_official("tabular_outlier_selection.csv").query("selected").treatment.iloc[0],
        "scaler": phase4c_official("tabular_scaling_selection.csv").query("selected").scaler.iloc[0],
        "encoding": phase4c_official("tabular_encoding_selection.csv").query("selected").candidate.iloc[0],
        "selector": phase4c_official("tabular_selection_selection.csv").query("selected").candidate.iloc[0]}
    require(chosen == config.PHASE4C_UPSTREAM, "Upstream selection gate: unexpected choices " + str(chosen))
    key = (str(config.RESULTS_DIR), str(config.PROCESSED_DIR))
    if not fast and key not in _PHASE4C_GATE_PASSED:
        try:
            verify_selection(False)
        except (OSError, KeyError, ValueError) as error:
            raise SafetyContractViolation("Upstream gate: Sections 4.6-4.7 evidence is not valid; run "
                                          "scripts/phase4b_reproduce.py verify. Cause: " + str(error)) from error
        _PHASE4C_GATE_PASSED.add(key)
    return chosen


def phase4c_require_stage(stage, fast):
    """Sequential execution gate: the previous stage must be complete and valid."""
    try:
        return phase4c_verify(stage, fast)
    except (OSError, KeyError, ValueError) as error:
        raise SafetyContractViolation(f"Stage gate: '{stage}' is not complete and valid; run it first. "
                                      f"Cause: {error}") from error


def phase4c_data(fast):
    frame, folds, _, upstream = encoding_context(fast, recover=False)
    common = {"design": config.PHASE4C_DESIGN, "FAST": fast, "SEED": config.SEED,
              "population": upstream["population"], "dependencies": upstream["dependencies"],
              "environment": upstream["environment"], "python": upstream["python"],
              "blas": upstream["blas"], "threads": upstream["threads"],
              "upstream": {n: encoding_scientific_digest(phase4c_official(n)) for n in config.PHASE4C_UPSTREAM_FILES},
              "implementation": phase4c_implementation(["phase4c_cv_unit", "phase4c_learned_state"])}
    return frame, folds, json.loads(json.dumps(common))


def phase4c_base(fast, stage):
    return config.PROCESSED_DIR / ("fast" if fast else "full") / "phase4" / stage


def phase4c_unit_read(base, item):
    directory = Path(base) / "units" / fingerprint(item)
    try:
        meta = json.loads((directory / "meta.json").read_text())
        require(meta["identity"] == item and meta["status"] == "complete" and meta["files"], "Unit identity")
        tables = {}
        for name, info in meta["files"].items():
            path = directory / (name + ".csv")
            require(sha256_file(path) == info["sha256"], "Unit checksum")
            table = selection_read_csv(path)
            require(table.columns.tolist() == info["columns"] and len(table) == info["rows"], "Unit schema/count")
            tables[name] = table
        return tables
    except (OSError, ValueError, KeyError, TypeError):
        return None


def validate_phase4c_unit(tables, frame, validation, variant, fold):
    require(set(tables) == {"cv", "predictions", "features", "diagnostics", "warnings"}, "Unit file set")
    cv = tables["cv"]
    require(cv.columns.tolist() == config.PHASE4C_SCHEMAS["tabular_imbalance_cv.csv"] and len(cv) == 1, "Unit CV schema")
    row = cv.iloc[0]
    require(row.variant == variant and row.fold == fold and row.status in ("valid", "invalid"), "Unit identity/outcome")
    if row.status == "invalid":
        require(pd.isna(row.f1_macro) and isinstance(row.reason, str) and bool(row.reason), "Failed unit contract")
        return
    trace = tables["predictions"]
    truth = frame.loc[validation.index, config.CREDIT_TARGET].to_numpy()
    require(trace.row_id.tolist() == validation.index.tolist() and np.array_equal(trace.truth, truth) and
            trace.prediction.isin([0, 1]).all() and trace.probability.between(0, 1).all(),
            "Validation rows must be preserved, aligned and never resampled")
    metrics = phase4c_metrics(trace.truth, trace.prediction, trace.probability)
    require(all(metrics[m] == row[m] for m in config.PHASE4C_METRICS), "Saved metric arithmetic")
    require(row.mean_proba_val == float(np.mean(trace.probability.to_numpy())), "Mean probability arithmetic")
    before, after = (row.n0_train, row.n1_train), (row.n0_after_sampler, row.n1_after_sampler)
    if variant in ("None", "class_weight"):
        require(after == before and row.n_synthetic == 0, "No resampling expected")
    elif variant == "RUS":
        require(after == (min(before), min(before)) and row.n_synthetic == 0, "Under-sampling counts")
    else:
        require(row.n_synthetic > 0 and sum(after) == sum(before) + row.n_synthetic and
                (variant == "ADASYN" or after[0] == after[1]), "Over-sampling counts")
        require(len(tables["diagnostics"]) >= 1, "Missing invalid-category diagnostics")


def select_imbalance(cv, fast=False):
    """Highest mean macro-F1 minus 0.005; first admissible variant in fixed order."""
    variants = list(config.PHASE4C_VARIANTS)
    summary = candidate_fold_summary(cv, "variant", variants, "None")
    maximum = float(summary["mean"].max())
    qualifying = summary.loc[summary.eligible & ((maximum - summary["mean"]) <= config.PHASE4C_TOLERANCE), "candidate"].tolist()
    chosen = next(v for v in variants if v in qualifying)
    table = pd.DataFrame([{"candidate": r.candidate, "simplicity_rank": variants.index(r.candidate) + 1,
                           "mean_f1": r.mean, "std_f1": r.std, "accepted": r.candidate in qualifying and not fast,
                           "selected": r.candidate == chosen and not fast,
                           "reason": r.reason if not r.eligible else ("smoke_provisional_only" if fast else "")}
                          for r in summary.itertuples(index=False)],
                         columns=config.PHASE4C_SCHEMAS["tabular_imbalance_selection.csv"])
    return table, chosen


def phase4c_variant(imbalance, fast):
    """The 4.8 winner. In smoke mode it is only a provisional stand-in."""
    _, chosen = select_imbalance(imbalance["tabular_imbalance_cv.csv"], fast)
    if not fast:
        selected = imbalance["tabular_imbalance_selection.csv"].query("selected").candidate.tolist()
        require(selected == [chosen], "Official imbalance selection differs from its CV results")
    return chosen


def final_config_table(imbalance, fast):
    variant = phase4c_variant(imbalance, fast)
    imputation = phase4c_official("tabular_imputation_summary.csv")
    outlier = phase4c_official("tabular_outlier_selection.csv")
    scaling = phase4c_official("tabular_scaling_selection.csv")
    encoding = phase4c_official("tabular_encoding_selection.csv")
    selector = phase4c_official("tabular_selection_selection.csv")
    selected = imbalance["tabular_imbalance_selection.csv"]
    versions = {n: importlib.metadata.version(n) for n in ("scikit-learn", "imbalanced-learn")}
    records = []
    def add(section, step, option, parameters, criterion, mean, std, n, tie, decisions, design):
        records.append(dict(zip(config.PHASE4C_SCHEMAS["tabular_final_config.csv"],
            (section, step, option, json.dumps(parameters, sort_keys=True), criterion, mean, std, n, tie,
             decisions, design, versions["scikit-learn"], versions["imbalanced-learn"], config.SEED))))
    def pick(table, column, name, mean="mean_f1_macro", std="std_f1_macro"):
        row = table.loc[table[column].eq(name)].iloc[0]
        return float(row[mean]), float(row[std]), bool(row[mean] < table[mean].max())
    spec = config.PHASE4C_FINAL_SPEC
    mean, std, tie = pick(encoding, "candidate", "F1-E1", "mean_f1", "std_f1")
    add("4.6", "intent_grade", spec["feature_set"], {"formula": "loan_intent + '_' + loan_grade"},
        "F1_macro", mean, std, len(encoding), tie, "G2-4;D6-1;D6-2", "V3.6")
    add("4.0", "correlation_filter", "abs_correlation_gt_0.9", {"threshold": 0.9, "methods": ["pearson", "spearman"]},
        "", np.nan, np.nan, 1, False, "A3", "V3.5")
    row = imputation.loc[imputation.method.eq("mice")].iloc[0]
    add("4.3", "imputer", spec["imputer"], {"max_iter": 10, "random_state": 42, "sample_posterior": False,
        "artifact": "results/tabular_imputation_selection.csv"}, "NRMSE", float(row.mean_nrmse), float(row.std_nrmse),
        int(imputation.eligible.sum()), False, "A4", "V3.5")
    mean, std, tie = pick(outlier, "treatment", "Keep")
    add("4.4", "outlier", spec["outlier"], {"artifact": "results/tabular_outlier_selection.csv"},
        "F1_macro", mean, std, len(outlier), tie, "I-08", "V3.5")
    mean, std, tie = pick(scaling, "scaler", "Standard")
    add("4.5", "scaler", spec["scaler"], {"artifact": "results/tabular_scaling_selection.csv"},
        "F1_macro", mean, std, len(scaling), tie, "P8", "V3.5")
    mean, std, tie = pick(encoding, "candidate", "F1-E1", "mean_f1", "std_f1")
    add("4.6", "encoder", spec["encoder"], {"original": {"handle_unknown": "ignore"},
        "intent_grade": {"min_frequency": 0.01, "handle_unknown": "infrequent_if_exist"}},
        "F1_macro", mean, std, len(encoding), tie, "D6-1;D6-8", "V3.6")
    mean, std, tie = pick(selector, "candidate", "rfe-50", "mean_f1", "std_f1")
    add("4.7", "selector", spec["selector"], {"k": spec["k"], "step": 0.1, "max_iter": 2000, "random_state": 42},
        "F1_macro", mean, std, len(selector), tie, "D7-1;D7-2;D7-4", "V3.6")
    winner = selected.loc[selected.candidate.eq(variant)].iloc[0]
    tie = bool(winner.mean_f1 < selected.mean_f1.max())
    add("4.8", "imbalance", variant, config.PHASE4C_SAMPLERS.get(variant, {"class_weight": "balanced"} if variant == "class_weight" else {}),
        "F1_macro", float(winner.mean_f1), float(winner.std_f1), len(selected), tie, "D8-1;D8-2;D8-3", "V3.6")
    add("4.9", "classifier", "LogisticRegression", {"max_iter": 2000, "random_state": 42,
        "class_weight": "balanced" if variant == "class_weight" else None},
        "F1_macro", float(winner.mean_f1), float(winner.std_f1), 1, False, "D9-1;D9-3", "V3.6")
    return pd.DataFrame(records, columns=config.PHASE4C_SCHEMAS["tabular_final_config.csv"])


def pipeline_spec_from_config(table):
    """Rebuild specification and variant from the frozen configuration file."""
    require(table.columns.tolist() == config.PHASE4C_SCHEMAS["tabular_final_config.csv"] and table.step.is_unique,
            "Configuration schema")
    rows = table.set_index("step")
    option = rows.option.to_dict()
    parameters = {step: json.loads(text) for step, text in rows.parameters.items()}
    spec = {"feature_set": option["intent_grade"], "imputer": option["imputer"], "outlier": option["outlier"],
            "scaler": option["scaler"], "encoder": option["encoder"], "selector": option["selector"],
            "k": parameters["selector"]["k"]}
    require(spec == config.PHASE4C_FINAL_SPEC, "Configuration file differs from the selected procedures")
    variant = option["imbalance"]
    pipeline = phase4c_pipeline(spec, variant)
    effective = pipeline.named_steps["classifier"].get_params()
    require(all(effective[k] == v for k, v in parameters["classifier"].items()), "Classifier parameters differ")
    if "sampler" in pipeline.named_steps:
        effective = pipeline.named_steps["sampler"].get_params()
        require(all(effective[k] == v for k, v in parameters["imbalance"].items()), "Sampler parameters differ")
    return spec, variant


def ablation_rows(spec, variant):
    """(row, replaced step, baseline, spec, variant, same_as_a0) for A1-A7 and AB."""
    rows = []
    for name, step, baseline, changes in config.PHASE4C_ABLATION:
        changed = dict(spec, **{k: v for k, v in changes.items() if k != "variant"})
        changed_variant = changes.get("variant", variant)
        rows.append((name, step, baseline, changed, changed_variant, changed == spec and changed_variant == variant))
    return rows


def phase4c_cv_item(common, section, label, spec, variant, fold):
    return dict(common, unit=f"{section}/{label}/{fold}", spec=dict(spec), variant=variant, fold=fold)


def phase4c_stage(stage, fast):
    """Plan, computation, validation and assembly of one cross-validation stage."""
    require(stage in ("imbalance", "final", "ablation"), "Unknown stage")
    frame, folds, common = phase4c_data(fast)
    base = phase4c_base(fast, stage)
    X = frame.drop(columns=config.CREDIT_TARGET)
    split = {fold: (train, validation) for fold, train, validation in iter_manifest_folds(X, folds)}
    spec = config.PHASE4C_FINAL_SPEC
    result = {"base": base, "common": common, "frame": frame, "folds": folds, "prepare": lambda: None}

    def compute(item):
        if item["unit"].startswith("final/"):
            saved = selection_read_csv(base / "results/tabular_final_config.csv")
            require(pipeline_spec_from_config(saved) == (item["spec"], item["variant"]),
                    "Reproduction run must use the pipeline of the configuration file")
        if item["unit"] == "final/learned_state":
            return {"learned_state": phase4c_learned_state(frame, item["spec"], item["variant"])}
        train, validation = split[item["fold"]]
        return phase4c_cv_unit(frame, train, validation, item["spec"], item["variant"], item["fold"])

    def validate(item, tables):
        if item["unit"] == "final/learned_state":
            require(set(tables) == {"learned_state"} and tables["learned_state"].columns.tolist() ==
                    config.PHASE4C_SCHEMAS["tabular_final_learned_state.csv"], "Learned-state unit")
            return
        validate_phase4c_unit(tables, frame, split[item["fold"]][1], item["variant"], item["fold"])
        if stage != "imbalance":
            require(tables["cv"].status.eq("valid").all(), "Required pipeline failed: " + str(tables["cv"].reason.iloc[0]))

    result.update(compute=compute, validate=validate)

    if stage == "imbalance":
        result["identity"] = dict(common, stage=stage, variants=list(config.PHASE4C_VARIANTS))
        result["plan"] = [phase4c_cv_item(common, "imbalance", v, spec, v, f)
                          for v in config.PHASE4C_VARIANTS for f in range(1, 6)]

        def assemble(tables):
            cv = pd.concat([t["cv"] for t in tables], ignore_index=True)
            diagnostics = [t["diagnostics"] for t in tables if len(t["diagnostics"])]
            diagnostics = (pd.concat(diagnostics, ignore_index=True) if diagnostics else
                           pd.DataFrame(columns=config.PHASE4C_SCHEMAS["tabular_imbalance_diagnostics.csv"]))
            selection, _ = select_imbalance(cv, fast)
            if not fast:
                official = phase4c_official("tabular_selection_cv.csv")
                official = official.loc[official.candidate.eq("rfe-50")].sort_values("fold").f1_macro.to_numpy()
                none = cv.loc[cv.variant.eq("None")].sort_values("fold").f1_macro.to_numpy()
                require(np.array_equal(none, official), "Variant None must reproduce the Section 4.7 winner fold by fold")
            return {"tabular_imbalance_cv.csv": cv, "tabular_imbalance_diagnostics.csv": diagnostics,
                    "tabular_imbalance_selection.csv": selection}
        result["assemble"] = assemble
        return result

    imbalance = phase4c_require_stage("imbalance", fast)
    configuration = final_config_table(imbalance, fast)
    variant = phase4c_variant(imbalance, fast)
    winner = imbalance["tabular_imbalance_cv.csv"].query("variant == @variant").sort_values("fold")

    if stage == "final":
        result["identity"] = dict(common, stage=stage, variant=variant,
                                  configuration=encoding_scientific_digest(configuration))
        path = base / "results/tabular_final_config.csv"
        frozen_spec, frozen_variant = pipeline_spec_from_config(configuration)

        def prepare():
            # The configuration is written before the reproduction run reads it.
            write_csv(path, configuration)
        result["prepare"] = prepare
        result["plan"] = [phase4c_cv_item(common, "final", "pipeline", frozen_spec, frozen_variant, f)
                          for f in range(1, 6)]
        result["plan"].append(dict(common, unit="final/learned_state", spec=dict(frozen_spec), variant=frozen_variant))

        def assemble(tables):
            saved = selection_read_csv(path)
            require(pipeline_spec_from_config(saved) == (frozen_spec, frozen_variant) and
                    encoding_scientific_digest(saved) == encoding_scientific_digest(configuration), "Configuration changed")
            cv = pd.concat([t["cv"] for t in tables[:5]], ignore_index=True)
            require(np.array_equal(cv.f1_macro.to_numpy(), winner.f1_macro.to_numpy()),
                    "Pipeline from the configuration file does not reproduce the Section 4.8 winner")
            state = tables[5]["learned_state"].copy()
            state["value"] = state.value.astype(str)
            frequency = pd.concat([t["features"] for t in tables[:5]]).groupby("feature", sort=False).selected.sum()
            extra = [{"step": "selector", "item": f, "state": "n_folds_selected_cv", "value": str(int(n))}
                     for f, n in frequency.items()]
            earlier = phase4c_official("tabular_selection_stability.csv")
            earlier = earlier.loc[earlier.method.eq("rfe") & earlier.k.eq(0.5)]
            extra += [{"step": "selector", "item": f, "state": "n_folds_selected_section_4_7", "value": str(int(n))}
                      for f, n in zip(earlier.attribute, earlier.n_folds_selected)]
            if not fast:
                require(all(int(frequency.get(f, 0)) == int(n) for f, n in zip(earlier.attribute, earlier.n_folds_selected)),
                        "Fold selection frequencies differ from Section 4.7")
            for column, scores in (("f1_section_4_8_winner", winner.f1_macro),
                                   ("f1_pipeline_from_config_file", cv.f1_macro)):
                extra += [{"step": "reproduction", "item": f"fold_{f}", "state": column, "value": repr(float(v))}
                          for f, v in enumerate(scores, 1)]
            state = pd.concat([state, pd.DataFrame(extra)], ignore_index=True)
            return {"tabular_final_config.csv": configuration, "tabular_final_learned_state.csv": state}
        result["assemble"] = assemble
        return result

    final = phase4c_require_stage("final", fast)
    spec, variant = pipeline_spec_from_config(final["tabular_final_config.csv"])
    rows = ablation_rows(spec, variant)
    result["identity"] = dict(common, stage=stage, variant=variant,
                              configuration=encoding_scientific_digest(final["tabular_final_config.csv"]))
    # A7 is exactly the Section 4.8 'None' variant, so its units are reused.
    result["plan"] = [phase4c_cv_item(common, "ablation", name, changed, changed_variant, f)
                      for name, step, _, changed, changed_variant, same in rows
                      if not same and name != "A7" for f in range(1, 6)]

    def reused(stage_name, label, spec_, variant_, fold):
        item = phase4c_cv_item(common, stage_name, label, spec_, variant_, fold)
        tables = phase4c_unit_read(phase4c_base(fast, stage_name), item)
        require(tables is not None, "Missing reused unit: " + item["unit"])
        validate_phase4c_unit(tables, frame, split[fold][1], variant_, fold)
        return tables["cv"]

    def assemble(tables):
        own = {(i["unit"].split("/")[1], i["fold"]): t["cv"] for i, t in zip(result["plan"], tables)}
        a0 = pd.concat([reused("final", "pipeline", spec, variant, f) for f in range(1, 6)], ignore_index=True)
        require(np.array_equal(a0.f1_macro.to_numpy(), winner.f1_macro.to_numpy()), "A0 must equal the 4.8 winner")
        records, mean_delta = [], {}
        def add(row, step, baseline, fold, f1, auc, d1, d2, same):
            records.append(dict(zip(config.PHASE4C_SCHEMAS["tabular_ablation_cv.csv"],
                                    (row, step, baseline, fold, f1, auc, d1, d2, same))))
        for f in range(1, 6):
            add("A0", "none", "final pipeline", f, a0.f1_macro[f - 1], a0.roc_auc[f - 1], np.nan, np.nan, False)
        for name, step, baseline, changed, changed_variant, same in rows:
            if same:
                for f in range(1, 6):
                    add(name, step, baseline, f, np.nan, np.nan, np.nan, np.nan, True)
                continue
            cv = pd.concat([reused("imbalance", "None", changed, "None", f) if name == "A7" else own[name, f]
                            for f in range(1, 6)], ignore_index=True)
            d1 = a0.f1_macro.to_numpy() - cv.f1_macro.to_numpy()
            d2 = a0.roc_auc.to_numpy() - cv.roc_auc.to_numpy()
            mean_delta[name] = (float(np.mean(d1)), float(np.mean(d2)))
            for f in range(1, 6):
                add(name, step, baseline, f, cv.f1_macro[f - 1], cv.roc_auc[f - 1], d1[f - 1], d2[f - 1], False)
        require("AB" in mean_delta, "Baseline pipeline must differ from the final pipeline")
        total = mean_delta["AB"]
        parts = [v for k, v in mean_delta.items() if k != "AB"]
        summed = (float(sum(v[0] for v in parts)), float(sum(v[1] for v in parts)))
        for name, value in (("T", total), ("sum_delta", summed),
                            ("residual", (summed[0] - total[0], summed[1] - total[1]))):
            add(name, "summary", "", "mean", np.nan, np.nan, value[0], value[1], False)
        table = pd.DataFrame(records, columns=config.PHASE4C_SCHEMAS["tabular_ablation_cv.csv"])
        table["fold"] = table.fold.astype(str)
        return {"tabular_ablation_cv.csv": table}
    result["assemble"] = assemble
    return result


def phase4c_publish(base, fast, tables, supersede=None):
    """Write stage results; official full results are written once."""
    for name, table in tables.items():
        require(table.columns.tolist() == config.PHASE4C_SCHEMAS[name], "Result schema: " + name)
    if not fast:
        for name, table in tables.items():
            path = config.RESULTS_DIR / name
            if path.exists() and encoding_scientific_digest(selection_read_csv(path)) != encoding_scientific_digest(table):
                require(supersede is not None, "Existing official result differs; preserved for review: " + name)
                atomic_bytes(Path(supersede) / name, path.read_bytes())
                path.unlink()
    payloads = {}
    for name, table in tables.items():
        path = base / "results" / name
        write_csv(path, table)
        payloads[name] = {"sha256": sha256_file(path), "science": encoding_scientific_digest(table)}
        if not fast:
            official = config.RESULTS_DIR / name
            if not official.exists():
                write_csv(official, table)
    return payloads


def phase4c_check_published(base, fast, completion, tables):
    for name, table in tables.items():
        path, info = base / "results" / name, completion["results"][name]
        science = encoding_scientific_digest(table)
        require(sha256_file(path) == info["sha256"] and science == info["science"] and
                encoding_scientific_digest(selection_read_csv(path)) == science, "Saved result differs from units: " + name)
        if not fast:
            require(encoding_scientific_digest(phase4c_official(name)) == science, "Official result differs: " + name)


def phase4c_run(stage, fast=False):
    """Compute missing units and publish one stage; rerunning resumes."""
    started = time.perf_counter()
    phase4c_gate(fast)
    plan = phase4c_stage(stage, fast)
    base, mode = plan["base"], "smoke" if fast else "full"
    with selection_writer(base):
        preserve_outdated_section(base, plan["identity"])
        plan["prepare"]()
        tables, attempts = [], []
        for index, item in enumerate(plan["plan"], 1):
            unit_started = time.perf_counter()
            cached = phase4c_unit_read(base, item)
            hit = cached is not None
            if not hit:
                encoding_progress(base, f"{stage} {mode} START {index}/{len(plan['plan'])} {item['unit']}")
                computed = plan["compute"](item)
                plan["validate"](item, computed)
                encoding_unit_write(base, item, computed)
                cached = phase4c_unit_read(base, item)
                require(cached is not None, "Unit could not be read back: " + item["unit"])
            plan["validate"](item, cached)
            tables.append(cached)
            attempts.append({"unit": item["unit"], "key": fingerprint(item), "cache_hit": hit})
            encoding_progress(base, f"{stage} {mode} DONE {index}/{len(plan['plan'])} {item['unit']} "
                                    f"cache_hit={hit} seconds={time.perf_counter() - unit_started:.1f}")
        result = plan["assemble"](tables)
        payloads = phase4c_publish(base, fast, result)
        completion = {"status": "complete", "stage": stage, "FAST": fast, "identity": plan["identity"],
                      "expected_units": len(plan["plan"]), "attempts": attempts, "results": payloads,
                      "seconds": time.perf_counter() - started,
                      "cv_compute_seconds": float(sum(t["cv"].compute_seconds.sum() for t in tables if "cv" in t))}
        write_json(base / "completion.json", completion)
        encoding_progress(base, f"{stage} {mode} COMPLETE units={len(plan['plan'])} "
                                f"cache_hits={sum(a['cache_hit'] for a in attempts)} seconds={completion['seconds']:.1f}")
    if stage == "final":
        phase4c_print_final(base, result)
    return phase4c_verify(stage, fast)


def phase4c_verify(stage, fast=False):
    """Rebuild a stage from its saved units without fitting any model."""
    phase4c_gate(fast)
    plan = phase4c_stage(stage, fast)
    base = plan["base"]
    completion = json.loads((base / "completion.json").read_text())
    require(completion["identity"] == plan["identity"] and completion["status"] == "complete" and
            completion["FAST"] is fast and
            [(a["unit"], a["key"]) for a in completion["attempts"]] ==
            [(i["unit"], fingerprint(i)) for i in plan["plan"]], f"{stage}: completion identity or unit manifest")
    tables = []
    for item in plan["plan"]:
        unit = phase4c_unit_read(base, item)
        require(unit is not None, "Missing/corrupt unit; rerun to recover " + item["unit"])
        plan["validate"](item, unit)
        tables.append(unit)
    result = plan["assemble"](tables)
    phase4c_check_published(base, fast, completion, result)
    print(f"PHASE4C_VERIFY_PASS stage={stage} mode={'smoke' if fast else 'full'} units={len(plan['plan'])} no_refits=True", flush=True)
    return dict(result, completion=completion)


def phase4c_print_final(base, result):
    path = base / "results/tabular_final_config.csv"
    print(result["tabular_final_config.csv"][["section", "step", "option", "criterion", "cv_mean", "tie_rule_applied"]]
          .to_string(index=False))
    print("tabular_final_config.csv SHA-256:", sha256_file(path))
    state = result["tabular_final_learned_state.csv"]
    print(state.loc[state.step.eq("reproduction")].pivot(index="item", columns="state", values="value").to_string(),
          flush=True)


def ensure_phase4c(stage, fast=False):
    """Verify a stage, computing it first when its evidence is missing or stale."""
    try:
        return phase4c_verify(stage, fast)
    except (OSError, KeyError, ValueError):
        return phase4c_run(stage, fast)


# --- Holdout evaluation -----------------------------------------------------

def holdout_roles(variant):
    return (["primary", "dummy", "random_forest"] +
            ["imbalance_" + v for v in config.PHASE4C_VARIANTS if v != variant] + ["baseline_ab"])


def holdout_plan_table(variant):
    """The preregistered evaluation plan, printed before the holdout is read."""
    rows = []
    for role in holdout_roles(variant):
        if role == "primary":
            row = ("final pipeline + LogisticRegression", variant, "primary conclusion")
        elif role == "dummy":
            row = ("DummyClassifier(most_frequent)", "None", "floor and implementation check")
        elif role == "random_forest":
            row = (f"final preprocessing + RandomForestClassifier({config.PHASE4C_FOREST_TREES})", variant,
                   "descriptive; not a fair model-family comparison")
        elif role == "baseline_ab":
            row = ("all-baseline pipeline (AB) + LogisticRegression", "None", "selected vs default preprocessing")
        else:
            row = ("final preprocessing + LogisticRegression", role[len("imbalance_"):],
                   "remaining imbalance variant on the unresampled test set")
        rows.append(dict(zip(("role", "model", "imbalance", "purpose"), (role,) + row)))
    return pd.DataFrame(rows)


def holdout_model(role, variant):
    if role == "primary":
        return phase4c_pipeline(config.PHASE4C_FINAL_SPEC, variant)
    if role == "random_forest":
        return phase4c_pipeline(config.PHASE4C_FINAL_SPEC, variant, "forest")
    if role == "baseline_ab":
        changes = next(c for name, _, _, c in config.PHASE4C_ABLATION if name == "AB")
        spec = dict(config.PHASE4C_FINAL_SPEC, **{k: v for k, v in changes.items() if k != "variant"})
        return phase4c_pipeline(spec, changes["variant"])
    require(role.startswith("imbalance_"), "Unknown holdout role: " + role)
    return phase4c_pipeline(config.PHASE4C_FINAL_SPEC, role[len("imbalance_"):])


def holdout_predictions(train, labels, test, truth, variant, log=lambda message: None):
    """Fit every planned model once on `train` and predict `test` once."""
    frames, failures = [], {}
    for role in holdout_roles(variant):
        started = time.perf_counter()
        if role == "dummy":
            model = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train), 1)), labels)
            blank = np.zeros((len(test), 1))
            prediction, probability = model.predict(blank), model.predict_proba(blank)[:, 1]
        else:
            try:
                prediction, probability = candidate_predictions(holdout_model(role, variant), train, labels, test)
            except CandidateFailure as error:
                require(role != "primary", "Primary holdout model failed: " + str(error))
                failures[role] = str(error)
                log(f"holdout {role} FAILED: {error}")
                continue
        frames.append(pd.DataFrame({"row_id": test.index, "role": role, "y_true": truth.to_numpy(),
                                    "y_pred": prediction, "proba": probability}))
        log(f"holdout DONE {role} seconds={time.perf_counter() - started:.1f}")
    return pd.concat(frames, ignore_index=True), failures


def bootstrap_holdout(truth, models, B=None, seed=42, reference="primary"):
    """Paired percentile bootstrap of fixed predictions; numpy only, no refit.

    `models` maps role -> (predicted labels, class-1 probabilities). Every model
    uses the same resampled rows. Resamples with a single class leave the metrics
    undefined: they are counted and excluded.
    """
    B = config.PHASE4C_BOOTSTRAP_B if B is None else B
    truth = np.asarray(truth).astype(int)
    require(reference in models and B > 0 and set(np.unique(truth)) <= {0, 1}, "Bootstrap input")
    n = len(truth)
    prepared = {}
    for role, (prediction, probability) in models.items():
        prediction, probability = np.asarray(prediction).astype(int), np.asarray(probability, dtype=float)
        require(len(prediction) == len(probability) == n, "Bootstrap row alignment")
        values, group = np.unique(probability, return_inverse=True)
        prepared[role] = (prediction, group.reshape(-1), len(values))

    def ratio(a, b):
        return a / b if b > 0 else 0.0

    def metrics(weight, role):
        prediction, group, size = prepared[role]
        table = np.bincount(2 * truth + prediction, weights=weight, minlength=4)
        tn, fp, fn, tp = table
        p1, r1, f1 = ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)
        p0, r0, f0 = ratio(tn, tn + fn), ratio(tn, tn + fp), ratio(2 * tn, 2 * tn + fn + fp)
        positive = np.bincount(group, weights=weight * truth, minlength=size)
        negative = np.bincount(group, weights=weight * (1 - truth), minlength=size)
        below = np.cumsum(negative) - negative
        auc = float(positive @ (below + negative / 2)) / (positive.sum() * negative.sum())
        return ((p0 + p1) / 2, (r0 + r1) / 2, (f0 + f1) / 2, auc, p1, r1)

    require(0 < truth.sum() < n, "Both classes required")
    point = {role: np.array(metrics(np.ones(n), role)) for role in prepared}
    rng = np.random.default_rng(seed)
    draws = {role: [] for role in prepared}
    undefined = 0
    for _ in range(B):
        weight = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        positives = weight @ truth
        if positives == 0 or positives == n:
            undefined += 1
            continue
        for role in prepared:
            draws[role].append(metrics(weight, role))
    require(undefined < B, "Every bootstrap resample was undefined")
    draws = {role: np.array(v) for role, v in draws.items()}
    targets = [(role, point[role], draws[role]) for role in prepared]
    targets += [(f"diff:{role}-{reference}", point[role] - point[reference], draws[role] - draws[reference])
                for role in prepared if role != reference]
    records = []
    for target, estimate, sample in targets:
        low, high = np.percentile(sample, [2.5, 97.5], axis=0)
        for i, metric in enumerate(config.PHASE4C_METRICS):
            records.append({"target": target, "metric": metric, "estimate": float(estimate[i]),
                            "ci_low": float(low[i]), "ci_high": float(high[i]), "B": B, "n_undefined": undefined})
    return pd.DataFrame(records, columns=config.PHASE4C_SCHEMAS["tabular_holdout_bootstrap.csv"])


def holdout_split_ids():
    split = pd.read_csv(config.PROCESSED_DIR / "credit_split.csv")
    return sorted(split.loc[split.split.eq("holdout"), "row_id"].tolist())


def holdout_expected_ids(fast):
    """Evaluation row IDs without reading any holdout feature.

    Smoke never touches the real holdout: fold 5 of the smoke sample stands in.
    """
    if not fast:
        return holdout_split_ids()
    frame, folds = load_development()
    ids = make_sample_ids(frame, folds)
    return sorted(ids[folds.loc[ids].eq(5).to_numpy()].tolist())


def holdout_integrity():
    """Byte-level checksum of the holdout file; no feature is parsed."""
    name = "data/processed/full/credit_holdout.csv"
    path = config.PROCESSED_DIR / "full/credit_holdout.csv"
    require(canonical_text_sha256(path) == config.PHASE4_PHASE2_CANONICAL_HASHES[name], "Holdout integrity")
    return path


def holdout_load(fast):
    """Training data and evaluation features. The only holdout feature access."""
    frame, folds = load_development()
    if fast:
        ids = make_sample_ids(frame, folds)
        frame, folds = frame.loc[ids], folds.loc[ids]
        train, test = frame.loc[folds.ne(5)], frame.loc[folds.eq(5)]
    else:
        train = frame
        test = pd.read_csv(holdout_integrity(), index_col="row_id", float_precision="round_trip")[list(frame.columns)]
    require(set(test.index) == set(holdout_expected_ids(fast)) and test.index.is_unique and
            set(train.index).isdisjoint(test.index), "Holdout split identity")
    target = config.CREDIT_TARGET
    return train.drop(columns=target), train[target], test.drop(columns=target), test[target]


def holdout_identity(fast, configuration, variant):
    frame, folds, common = phase4c_data(fast)
    identity = {k: common[k] for k in ("design", "FAST", "SEED", "population", "dependencies", "environment",
                                       "python", "blas", "threads")}
    identity.update(section="4.10-holdout", configuration=encoding_scientific_digest(configuration),
                    plan=fingerprint(holdout_plan_table(variant)[["role", "imbalance"]].to_dict("records")),
                    evaluation_ids=fingerprint(holdout_expected_ids(fast)),
                    holdout_sha256=None if fast else config.PHASE4_PHASE2_CANONICAL_HASHES["data/processed/full/credit_holdout.csv"],
                    implementation=phase4c_implementation(["holdout_predictions", "holdout_load"]))
    return json.loads(json.dumps(identity))


def holdout_state(base, identity, fast, variant):
    """('absent'|'valid'|'mismatch', predictions, meta) for the saved artifact."""
    path, meta_path = base / "predictions.csv", base / "predictions.meta.json"
    if not path.is_file() and not meta_path.is_file():
        return "absent", None, None
    try:
        meta = json.loads(meta_path.read_text())
        require(meta["identity"] == identity and meta["status"] == "complete" and
                sha256_file(path) == meta["sha256"], "Prediction identity/checksum")
        table = selection_read_csv(path)
        require(table.columns.tolist() == ["row_id", "role", "y_true", "y_pred", "proba"], "Prediction schema")
        expected = holdout_expected_ids(fast)
        roles = [r for r in holdout_roles(variant) if r not in meta["failures"]]
        require(table.role.drop_duplicates().tolist() == roles, "Prediction roles")
        truth = None
        for role in roles:
            part = table.loc[table.role.eq(role)]
            require(sorted(part.row_id.tolist()) == expected and part.y_pred.isin([0, 1]).all() and
                    part.proba.between(0, 1).all(), "Prediction rows/domain: " + role)
            current = part[["row_id", "y_true"]].reset_index(drop=True)
            require(truth is None or current.equals(truth), "Models must share rows and labels")
            truth = current
        if not fast:
            require((int(truth.y_true.eq(0).sum()), int(truth.y_true.eq(1).sum())) == config.PHASE4C_HOLDOUT_COUNTS,
                    "Holdout class counts")
        return "valid", table, meta
    except (OSError, ValueError, KeyError, TypeError):
        return "mismatch", None, None


def holdout_tables(predictions, variant):
    """Metrics, Dummy arithmetic check and bootstrap from fixed predictions."""
    plan = holdout_plan_table(variant).set_index("role")
    records, models, truth = [], {}, None
    for role in holdout_roles(variant):
        part = predictions.loc[predictions.role.eq(role)]
        if not len(part):
            records.append(dict(role=role, model=plan.at[role, "model"], n=0,
                                **{m: np.nan for m in config.PHASE4C_METRICS}))
            continue
        truth = part.y_true.to_numpy()
        models[role] = (part.y_pred.to_numpy(), part.proba.to_numpy())
        label = plan.at[role, "model"] + (" [" + plan.at[role, "imbalance"] + "]" if role != "dummy" else "")
        records.append(dict(role=role, model=label, n=len(part),
                            **phase4c_metrics(truth, part.y_pred, part.proba)))
    metrics = pd.DataFrame(records)[config.PHASE4C_SCHEMAS["tabular_holdout.csv"]]
    pi0 = float(np.mean(truth == 0))
    dummy = metrics.set_index("role").loc["dummy"]
    require(np.allclose([dummy.p_macro, dummy.r_macro, dummy.f1_macro, dummy.roc_auc],
                        [pi0 / 2, 0.5, pi0 / (1 + pi0), 0.5], rtol=1e-12, atol=0), "DummyClassifier arithmetic check")
    return {"tabular_holdout.csv": metrics, "tabular_holdout_bootstrap.csv": bootstrap_holdout(truth, models)}


def holdout_official_exists():
    return any((config.RESULTS_DIR / n).exists() for n in config.PHASE4C_STAGE_RESULTS["holdout"])


def holdout_present_official():
    tables = {n: phase4c_official(n) for n in config.PHASE4C_STAGE_RESULTS["holdout"]}
    for name, table in tables.items():
        require(table.columns.tolist() == config.PHASE4C_SCHEMAS[name], "Official holdout schema")
    print("Holdout: saved official results are presented; the prediction artifact is absent, so nothing was "
          "recomputed or re-evaluated.", flush=True)
    return dict(tables, completion={"status": "presented_official_only"})


def holdout_frozen(fast):
    """The configuration must be complete, verified and written before holdout."""
    final = phase4c_require_stage("final", fast)
    phase4c_require_stage("ablation", fast)
    configuration = final["tabular_final_config.csv"]
    _, variant = pipeline_spec_from_config(configuration)
    path = (config.RESULTS_DIR if not fast else phase4c_base(fast, "final") / "results") / "tabular_final_config.csv"
    require(encoding_scientific_digest(selection_read_csv(path)) == encoding_scientific_digest(configuration),
            "Frozen configuration file differs")
    print("Frozen configuration SHA-256:", sha256_file(path))
    print("Preregistered evaluation plan:")
    print(holdout_plan_table(variant).to_string(index=False), flush=True)
    return configuration, variant


def run_holdout(fast=False, reevaluate=None):
    """One preregistered evaluation. Valid saved predictions are only reused."""
    started = time.perf_counter()
    require(reevaluate is None or (not fast and bool(reevaluate.strip())), "Re-evaluation needs a written reason (full mode)")
    phase4c_gate(fast)
    configuration, variant = holdout_frozen(fast)
    base = phase4c_base(fast, "holdout")
    identity = holdout_identity(fast, configuration, variant)
    ledger_path = base / "ledger.json"
    supersede = None
    with selection_writer(base):
        state, predictions, meta = holdout_state(base, identity, fast, variant)
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else []
        evaluate = False
        if reevaluate is not None:
            require(bool(ledger) or holdout_official_exists(), "Nothing to re-evaluate; run without a reason")
            evaluate = True
        elif state != "valid":
            if fast:
                evaluate = True
            elif state == "absent" and not holdout_official_exists() and not ledger:
                require("isolated_reproduction" not in str(config.ROOT), "First evaluation is not allowed in an isolated copy")
                evaluate = True
            elif state == "absent" and holdout_official_exists():
                return holdout_present_official()
            else:
                raise SafetyContractViolation(
                    "Holdout predictions are lost or do not match the current evidence. Inspect first; re-evaluation "
                    'needs your explicit approval: scripts/phase4c.py holdout --reevaluate-holdout "REASON"')
        if evaluate:
            if not fast:
                holdout_integrity()  # fail before anything is recorded as an access
            if reevaluate is not None:
                supersede = base / ("superseded_" + str(time.time_ns()))
                for name in ("predictions.csv", "predictions.meta.json"):
                    if (base / name).is_file():
                        atomic_bytes(supersede / name, (base / name).read_bytes())
            entry = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "FAST": fast,
                     "reason": reevaluate or "first preregistered evaluation", "identity": fingerprint(identity),
                     "status": "features_being_read"}
            ledger.append(entry)
            write_json(ledger_path, ledger)
            encoding_progress(base, "holdout START " + entry["reason"])
            train, labels, test, truth = holdout_load(fast)
            predictions, failures = holdout_predictions(train, labels, test, truth, variant,
                                                        lambda message: encoding_progress(base, message))
            write_csv(base / "predictions.csv", predictions)
            write_json(base / "predictions.meta.json", {"identity": identity, "status": "complete",
                       "sha256": sha256_file(base / "predictions.csv"), "failures": failures})
            entry["status"] = "predictions_saved"
            write_json(ledger_path, ledger)
            state, predictions, meta = holdout_state(base, identity, fast, variant)
            require(state == "valid", "Saved holdout predictions failed validation")
        else:
            print("Holdout: reusing the saved predictions; no model was refitted.", flush=True)
        tables = holdout_tables(predictions, variant)
        payloads = phase4c_publish(base, fast, tables, supersede)
        completion = {"status": "complete", "stage": "holdout", "FAST": fast, "identity": identity,
                      "population": "smoke_stand_in" if fast else "holdout", "results": payloads,
                      "predictions_sha256": meta["sha256"], "failed_roles": meta["failures"],
                      "evaluated_now": evaluate, "ledger_entries": len(ledger),
                      "seconds": time.perf_counter() - started}
        write_json(base / "completion.json", completion)
        encoding_progress(base, f"holdout COMPLETE evaluated_now={evaluate} seconds={completion['seconds']:.1f}")
    return dict(tables, completion=completion)


def verify_holdout(fast=False):
    """Recompute metrics and bootstrap from saved predictions; no refit, no features."""
    phase4c_gate(fast)
    configuration, variant = holdout_frozen(fast)
    base = phase4c_base(fast, "holdout")
    identity = holdout_identity(fast, configuration, variant)
    state, predictions, meta = holdout_state(base, identity, fast, variant)
    if state == "absent" and not fast and holdout_official_exists():
        return holdout_present_official()
    require(state == "valid", "Holdout evidence is " + state)
    completion = json.loads((base / "completion.json").read_text())
    require(completion["identity"] == identity and completion["predictions_sha256"] == meta["sha256"], "Holdout completion")
    tables = holdout_tables(predictions, variant)
    phase4c_check_published(base, fast, completion, tables)
    print(f"PHASE4C_VERIFY_PASS stage=holdout mode={'smoke' if fast else 'full'} no_refits=True", flush=True)
    return dict(tables, completion=completion)


def ensure_holdout(fast=False):
    """Notebook entry point. It never performs the first real holdout evaluation."""
    if fast:
        try:
            return verify_holdout(True)
        except (OSError, KeyError, ValueError):
            return run_holdout(True)
    base = phase4c_base(False, "holdout")
    require((base / "predictions.csv").is_file() or holdout_official_exists(),
            "The holdout has not been evaluated. Run: scripts/phase4c.py holdout")
    if (base / "predictions.csv").is_file() and not (base / "completion.json").is_file():
        return run_holdout(False)
    return verify_holdout(False)


def phase4c_status(fast=False):
    """Cache status without fitting anything."""
    mode = "smoke" if fast else "full"
    for stage in ("imbalance", "final", "ablation"):
        base = phase4c_base(fast, stage)
        try:
            plan = phase4c_stage(stage, fast)
        except (OSError, KeyError, ValueError) as error:
            print(f"{stage} [{mode}]: waiting for the previous stage ({error})", flush=True)
            continue
        valid = sum(phase4c_unit_read(base, item) is not None for item in plan["plan"])
        print(f"{stage} [{mode}]: valid_units={valid}/{len(plan['plan'])} "
              f"completion={(base / 'completion.json').is_file()}", flush=True)
    base = phase4c_base(fast, "holdout")
    official = "" if fast else f" official_results={holdout_official_exists()}"
    print(f"holdout [{mode}]: predictions={(base / 'predictions.csv').is_file()} "
          f"completion={(base / 'completion.json').is_file()}{official}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--outlier", action="store_true", help="Section 4.4 only")
    parser.add_argument("--scaling", action="store_true", help="Section 4.5 only; explicit --smoke or --full")
    parser.add_argument("--selection", action="store_true", help="Section 4.7 only; --smoke or --full")
    parser.add_argument("--encoding", action="store_true", help="Section 4.6 only; explicit --smoke or --full")
    parser.add_argument("--status", action="store_true", help="Section 4.6 cache status; no model fits")
    parser.add_argument("--test-encoding", action="store_true", help="Isolated Section 4.6 targeted/smoke verification")
    parser.add_argument("--smoke", action="store_true", help="Provisional 2,000-row Phase 4 experiment")
    arguments = parser.parse_args()
    if arguments.selection:
        if arguments.smoke == arguments.full or arguments.encoding or arguments.scaling or arguments.outlier:
            parser.error('--selection requires exactly one of --smoke or --full and no other section')
        if arguments.status: selection_status(arguments.smoke)
        elif arguments.verify: verify_selection(arguments.smoke)
        else: run_selection(arguments.smoke)
        sys.exit(0)
    if arguments.test_encoding:
        run_encoding_verification()
        sys.exit(0)
    if arguments.encoding:
        if arguments.smoke == arguments.full or arguments.scaling or arguments.outlier:
            parser.error("--encoding requires exactly one of --smoke or --full and no other section")
        if arguments.status:
            encoding_status(arguments.smoke)
        elif arguments.verify:
            verify_encoding_results(arguments.smoke)
        else:
            run_encoding_review(arguments.smoke)
        sys.exit(0)
    if arguments.status:
        parser.error("--status requires --encoding")
    if arguments.smoke and not arguments.scaling:
        parser.error("--smoke is supported with --scaling; no full experiment was started")
    if arguments.scaling and arguments.outlier:
        parser.error("Choose one checkpoint: --scaling or --outlier")
    if arguments.scaling:
        if arguments.smoke == arguments.full:
            parser.error("--scaling requires exactly one of --smoke or --full")
        if arguments.verify:
            run_scaling_verification() if arguments.smoke else validate_saved_scaling(fast=False)
        else:
            run_scaling_review(fast=arguments.smoke)
    elif arguments.outlier and arguments.verify:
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
