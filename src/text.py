"""Text helpers for the IMDb data: Section 5.1 exploratory analysis (Design V3.6).

Only the development split (the official training set) is read. The holdout is
never opened here. `python -m src.text verify` recomputes the Section 5.1 tables
and compares them with the saved results.
"""
import argparse
import hashlib
import html
import json
import os
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import nltk
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from src import config

LABELS = {0: "negative", 1: "positive"}
SMOKE_DOCS = 2000
TTR_TOKENS = 100_000
TTR_REPEATS = 20
ZIPF_RANKS = (1, 1000)
TABLES = ("length", "length_tests", "top50", "ttr", "zipf")
PENDING_MARKER = "pending the full run"

# NLTK data, pinned to one nltk_data commit and to the archive checksums.
# Gate G-04 approved by the student on 2026-12-05 for both resources: this commit
# and the SHA-256 values below. Limitation: the values were recorded from the first
# download and are not confirmed by an independent source; matching them shows only
# that the files are unchanged since then.
NLTK_DIR = config.RAW_DIR / "nltk_data"
NLTK_COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
NLTK_RESOURCES = {
    "tokenizers/punkt_tab": {
        "archive_sha256": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
        "files": {
            "punkt_tab/english/collocations.tab": "8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf",
            "punkt_tab/english/sent_starters.txt": "f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac",
            "punkt_tab/english/abbrev_types.txt": "92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779",
            "punkt_tab/english/ortho_context.tab": "4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c",
        },
    },
    "corpora/stopwords": {
        "archive_sha256": "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
        "files": {"stopwords/english": "f6d005956f407dbc6ea32e5ff0c7e8e6f71488d3239b9023efdc7fc139d6375b"},
    },
}

# Normalisation rules shared with Section 5.2. Section 5.1 uses steps 1 and 2 only.
NORM_RULES = {"html_tag": r"</?[a-z][a-z0-9]*(?:\s[^<>]*)?/?>"}
_HTML_TAG = re.compile(NORM_RULES["html_tag"], re.IGNORECASE)


def s1_lower(text):
    return text.lower()


def s2_html(text):
    """Unescape entities, then replace each guarded tag span with a space."""
    return _HTML_TAG.sub(" ", html.unescape(text))


def text_mode():
    mode = os.environ.get("DM_TEXT_MODE", "full")
    if mode not in ("full", "smoke"):
        raise ValueError(f"DM_TEXT_MODE must be 'full' or 'smoke', got {mode!r}")
    return mode


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def ensure_nltk_resources():
    """Fetch missing pinned NLTK data, verify checksums and put it first on the path."""
    for name, spec in NLTK_RESOURCES.items():
        folder = NLTK_DIR / name.split("/")[0]
        if not all((folder / f).is_file() for f in spec["files"]):
            url = f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_COMMIT}/packages/{name}.zip"
            with urllib.request.urlopen(url) as response:
                payload = response.read()
            if _sha256(payload) != spec["archive_sha256"]:
                raise RuntimeError(f"NLTK archive checksum mismatch: {name}")
            folder.mkdir(parents=True, exist_ok=True)
            archive = folder / (name.split("/")[1] + ".zip")
            archive.write_bytes(payload)
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(folder)
        for f, digest in spec["files"].items():
            if _sha256((folder / f).read_bytes()) != digest:
                raise RuntimeError(f"NLTK file checksum mismatch: {f}")
    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))


def english_stopwords():
    ensure_nltk_resources()
    path = NLTK_DIR / "corpora" / "stopwords" / "english"
    return frozenset(path.read_text(encoding="utf-8").split())


def _development_valid(path):
    key = "data/processed/full/imdb_development.csv"
    return path.is_file() and _sha256(path.read_bytes().replace(b"\r\n", b"\n")) == \
        config.PHASE4_PHASE2_CANONICAL_HASHES[key]


def load_development(mode="full"):
    """Accepted Phase 2 IMDb development rows in `source_row_id` order."""
    path = config.PROCESSED_DIR / "full" / "imdb_development.csv"
    if not _development_valid(path):
        # Fresh clone or damaged file: use the approved preparation and recovery.
        from src.tabular import validate_phase2_inputs
        validate_phase2_inputs()
    if not _development_valid(path):
        raise RuntimeError("IMDb development data differs from the accepted Phase 2 content")
    frame = pd.read_csv(path).sort_values("source_row_id").reset_index(drop=True)
    assert len(frame) == 24904 and frame.source_row_id.is_unique
    assert frame.label.value_counts().to_dict() == {1: 12472, 0: 12432}
    assert frame.text.str.strip().ne("").all()
    if mode == "smoke":
        keep = np.random.default_rng(config.SEED).choice(len(frame), SMOKE_DOCS, replace=False)
        frame = frame.iloc[np.sort(keep)].reset_index(drop=True)
    return frame


def add_lengths(frame):
    """Word and character counts of the raw review text."""
    return frame.assign(words=frame.text.str.split().str.len(), chars=frame.text.str.len())


def length_summary(frame):
    rows = []
    for label in LABELS:
        for measure in ("words", "chars"):
            x = frame.loc[frame.label == label, measure].to_numpy()
            q1, median, q3, p95 = np.percentile(x, [25, 50, 75, 95])
            rows.append({"label": label, "measure": measure, "n": len(x), "mean": x.mean(),
                         "median": median, "q1": q1, "q3": q3, "p95": p95})
    return pd.DataFrame(rows)


def length_tests(frame):
    """Two-sided Mann-Whitney U, positive reviews first, BH over the two measures."""
    rows = []
    for measure in ("words", "chars"):
        positive = frame.loc[frame.label == 1, measure]
        negative = frame.loc[frame.label == 0, measure]
        test = mannwhitneyu(positive, negative, alternative="two-sided", method="asymptotic")
        n1, n2 = len(positive), len(negative)
        rows.append({"measure": measure, "group1": "positive", "n1": n1, "n2": n2,
                     "U1": test.statistic, "p_raw": test.pvalue,
                     "r_rb": 2 * test.statistic / (n1 * n2) - 1})
    table = pd.DataFrame(rows)
    table.insert(6, "p_bh", multipletests(table.p_raw, method="fdr_bh")[1])
    return table


def eda_tokens(text):
    """EDA token stream: lowercase, remove HTML, NLTK word tokens, alphabetic only."""
    return [t for t in nltk.word_tokenize(s2_html(s1_lower(text))) if t.isalpha()]


def tokenize(texts):
    ensure_nltk_resources()
    return [eda_tokens(text) for text in texts]


def ranked(counter):
    """Deterministic order: descending count, then token."""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))


def class_counts(tokens, labels, exclude=frozenset()):
    counts = {label: Counter() for label in LABELS}
    for document, label in zip(tokens, labels):
        counts[int(label)].update(t for t in document if t not in exclude)
    return counts


def top_words(counts, k=50):
    rows = []
    for label, counter in counts.items():
        total = sum(counter.values())
        for rank, (token, count) in enumerate(ranked(counter)[:k], 1):
            rows.append({"label": label, "rank": rank, "token": token, "count": count,
                         "rel_freq": count / total})
    return pd.DataFrame(rows)


def draw_wordcloud(freqs, ax, max_words=100):
    """Greedy matplotlib word cloud; `freqs` is already in rank order.

    Font size is 10 + 50*sqrt(f/f_max). A word is skipped if 300 random
    positions all overlap an earlier word. Returns the number of words drawn.
    """
    rng = np.random.default_rng(config.SEED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    renderer = ax.figure.canvas.get_renderer()
    area = ax.get_window_extent(renderer)
    placed = []
    words = freqs[:max_words]
    largest = words[0][1]
    colors = ("#1f4e79", "#9c3d2e", "#2e6b3c", "#5b3f7a", "#444444")
    for number, (word, frequency) in enumerate(words):
        artist = ax.text(0.5, 0.5, word, fontsize=10 + 50 * np.sqrt(frequency / largest),
                         ha="center", va="center", color=colors[number % len(colors)])
        box = artist.get_window_extent(renderer)
        half_w, half_h = box.width / area.width / 2, box.height / area.height / 2
        for _ in range(300):
            x = rng.uniform(half_w, 1 - half_w)
            y = rng.uniform(half_h, 1 - half_h)
            candidate = (x - half_w, y - half_h, x + half_w, y + half_h)
            if all(candidate[2] <= b[0] or candidate[0] >= b[2] or
                   candidate[3] <= b[1] or candidate[1] >= b[3] for b in placed):
                artist.set_position((x, y))
                placed.append(candidate)
                break
        else:
            artist.remove()
    return len(placed)


def type_token_ratios(tokens, labels, size=TTR_TOKENS, repeats=TTR_REPEATS):
    """Whole-class TTR, and the mean TTR of `repeats` samples of exactly `size` tokens.

    Each sample shuffles the class's documents and takes the first `size` tokens.
    """
    rows = []
    for label in LABELS:
        documents = [d for d, y in zip(tokens, labels) if y == label]
        total = sum(map(len, documents))
        types = len(set().union(*documents))
        rows.append({"label": label, "scope": "full", "n_tokens": total, "n_types": float(types),
                     "ttr": types / total, "ttr_sd": np.nan, "R": 1})
        if total < size:
            raise ValueError(f"Class {label} has fewer than {size} tokens")
        rng = np.random.default_rng(config.SEED)
        sample_types = []
        for _ in range(repeats):
            sample = []
            for index in rng.permutation(len(documents)):
                sample.extend(documents[index])
                if len(sample) >= size:
                    break
            sample_types.append(len(set(sample[:size])))
        ratios = np.asarray(sample_types) / size
        rows.append({"label": label, "scope": "fixed_size", "n_tokens": size,
                     "n_types": float(np.mean(sample_types)), "ttr": ratios.mean(),
                     "ttr_sd": ratios.std(ddof=1), "R": repeats})
    return pd.DataFrame(rows)


def zipf_fit(counter, ranks=ZIPF_RANKS):
    """OLS of log frequency on log rank. Returns the summary row and all frequencies."""
    frequencies = np.array([count for _, count in ranked(counter)], dtype=float)
    low, high = ranks[0], min(ranks[1], len(frequencies))
    x = np.log(np.arange(low, high + 1))
    y = np.log(frequencies[low - 1:high])
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    r2 = 1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum()
    table = pd.DataFrame([{"rank_min": low, "rank_max": high, "n_types": len(frequencies),
                           "n_tokens": int(frequencies.sum()), "slope": slope,
                           "intercept": intercept, "r2": r2}])
    return table, frequencies


def compute_eda(mode="full"):
    """All Section 5.1 tables, built with the same functions as Notebook 03."""
    frame = add_lengths(load_development(mode))
    tokens = tokenize(frame.text)
    corpus = Counter(t for document in tokens for t in document)
    return {"length": length_summary(frame), "length_tests": length_tests(frame),
            "top50": top_words(class_counts(tokens, frame.label, english_stopwords())),
            "ttr": type_token_ratios(tokens, frame.label), "zipf": zipf_fit(corpus)[0]}


def results_dir(mode):
    """Full results go to `results/`; smoke output stays in its own cache folder."""
    return config.RESULTS_DIR if mode == "full" else config.PROCESSED_DIR / "fast" / "phase5"


def _csv_bytes(table):
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def save_table(name, table, mode):
    assert name in TABLES
    path = results_dir(mode) / f"text_eda_{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(_csv_bytes(table))
    os.replace(temporary, path)
    return path


def verify_eda(mode="full"):
    """Recompute every table and compare it with the saved CSV; check Notebook 03."""
    failures = []
    for name, table in compute_eda(mode).items():
        path = results_dir(mode) / f"text_eda_{name}.csv"
        same = path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") == _csv_bytes(table)
        print(f"{'PASS' if same else 'FAIL'}  {path.relative_to(config.ROOT).as_posix()}")
        if not same:
            failures.append(name)
    if mode == "full":
        notebook = json.loads((config.ROOT / "book" / "03_EDA_text.ipynb").read_text(encoding="utf-8"))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        counts = [c.get("execution_count") for c in code]
        first = "".join("".join(o.get("text", [])) for o in code[0].get("outputs", []))
        checks = {
            "notebook executed sequentially": counts == list(range(1, len(code) + 1)),
            "notebook has no error output": not any(o.get("output_type") == "error"
                                                    for c in code for o in c.get("outputs", [])),
            "first output is FAST=False": "FAST=False" in first.splitlines(),
        }
        for label, passed in checks.items():
            print(f"{'PASS' if passed else 'FAIL'}  {label}")
            if not passed:
                failures.append(label)
        if any(PENDING_MARKER in "".join(c["source"]) for c in notebook["cells"]
               if c["cell_type"] == "markdown"):
            print("NOTE  Notebook 03 still has measured findings to be written")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.text")
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    arguments = parser.parse_args(argv)
    return 1 if verify_eda(arguments.mode) else 0


if __name__ == "__main__":
    sys.exit(main())
