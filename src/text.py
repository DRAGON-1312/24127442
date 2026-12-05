"""Text helpers for the IMDb data (Design V3.6): Sections 5.1-5.7.

Everything is computed and fitted on the development split (the official training
set). The holdout is read by one function only, for the descriptive
out-of-vocabulary benchmark of Section 5.3. `python -m src.text verify
[--section 5.2-5.3|5.4-5.5|5.6-5.7]` checks and recomputes development results and compares them with the
saved files; it never opens the holdout. For Sections 5.6-5.7,
`bench` freezes the CPU profile and `run` trains or resumes the saved artifacts.
"""
import argparse
import hashlib
import html
import json
import os
import platform
import re
import sys
import time
import unicodedata
import urllib.request
import warnings
import zipfile
from collections import Counter
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import nltk
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score, silhouette_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize as normalize_rows
from sklearn.svm import LinearSVC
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
# wordnet and averaged_perceptron_tagger_eng: download from the same commit approved
# by the student under G-04 on 2026-12-05, with the same limitation.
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
    "corpora/wordnet": {
        "archive_sha256": "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
        "files": {
            "wordnet/LICENSE": "7731175a77952e259390b496fab905e57118b8d19ad3a8383c67eee724ff443f",
            "wordnet/README": "adad8d28ddea1db05b67ba1ac23506b025d29e0bcbf23bb35dde346089d8808d",
            "wordnet/adj.exc": "8824cc24bbedd797b9702316b27f07cd4c2b76b629539f0a1276f03926758016",
            "wordnet/adv.exc": "e7291461b629abfe63301bbe1998cee09fd575ed7107abd7ea9763adb05bf0a8",
            "wordnet/citation.bib": "cd931cfe73536463c1decce60005a55d6b0c605fc7c5f89aaff7a38b5aedfa79",
            "wordnet/cntlist.rev": "a198580b8f705fa02797bba8b13e5cbe4a9f9f40cb1697e774c7fc6a5865b035",
            "wordnet/data.adj": "f24b635368be441501c9b8001e9271fd3b30b203f00d91e332979e6f8fe35646",
            "wordnet/data.adv": "e66dbbda0e0359e41b7f225bff71dd0c263dc7c66c1b61abc9ba334973d92979",
            "wordnet/data.noun": "489f145e0f68877c0be5bd0eb4117adaaac52f38f6204eb8d85dbe2158b614cc",
            "wordnet/data.verb": "29cc96ed80c9f47d94fe75e332a9df80f4b1c737205f92d2f433d63c6da2ab51",
            "wordnet/index.adj": "42f58dda2c7cff66eb8fa55ba62e0a873a9b3f43c878e8201108f5dab6dcff28",
            "wordnet/index.adv": "6f5465ed5758fe9c8a2f7ec17b1300f3aa875756c70ff7cba162f7e71bcf88ea",
            "wordnet/index.noun": "a490d99d93d017bf4822fe2f0ffa51fd73911ce271dc7535fade21f8814b5a04",
            "wordnet/index.sense": "68b3a468cddfd8e92134b9b0624339a02a1b837159243c297c5f138a3d618392",
            "wordnet/index.verb": "c7c79b558d787f1e31c6f8b3eeadb8fcbb26a64545ecc1241e21d9b61f95ee8e",
            "wordnet/lexnames": "4767e2a1c6e68c1a93aa6b7c4ef7ebe9a815b50d7d5aac2788696f2cf3633bf1",
            "wordnet/noun.exc": "2b5d675c380b39ecf595af9fa9d4e7feb1d58c643b0bff08c40ed5bfe41fab7a",
            "wordnet/verb.exc": "dbbcf9a601b2d77e934e413b91d90e88ec7f933a8b77cfc00602a923b891b42c",
        },
    },
    "taggers/averaged_perceptron_tagger_eng": {
        "archive_sha256": "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
        "files": {
            "averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.classes.json": "d152ffa69d45b8357276341a3d592c6c025911d52ec0d9068d4f382560dd48b6",
            "averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.tagdict.json": "4c713731cb06727736962bc8cd94ad919217a040e76691059af99bc0c2c9c246",
            "averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.weights.json": "789e8e35f6fac656d9b7eccea29ba4e8a137cbb5b525dd31f39e4291a9e80832",
        },
    },
}

# Normalisation rules of Section 5.2. Section 5.1 uses steps 1 and 2 only.
# The rating pattern was approved by the student (gate G-09, 2026-12-05).
NORM_RULES = {
    "html_tag": r"</?[a-z][a-z0-9]*(?:\s[^<>]*)?/?>",
    "url": r"https?://\S+|www\.\S+",
    "mention": r"(?<!\w)@[a-z_]\w*",
    "hashtag": r"(?<!\w)#[a-z_]\w*",
    "apostrophes": "\u2019\u2018\u00b4\u2032`",
    "rating": r"(?<![\w.\-])(\d{1,2}(?:\.\d+)?)\s*/\s*10(?![\w/]|\.\d)",
    "number": r"\b\d+\b",
    "disallowed": r"[^a-z0-9_' !?]",
    "loose_apostrophe": r"(?<![a-z])'|'(?![a-z])",
}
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


# ---------------------------------------------------------------- Section 5.2

_URL = re.compile(NORM_RULES["url"])
_MENTION = re.compile(NORM_RULES["mention"])
_HASHTAG = re.compile(NORM_RULES["hashtag"])
_APOSTROPHES = str.maketrans({c: "'" for c in NORM_RULES["apostrophes"]})
_RATING = re.compile(NORM_RULES["rating"])
_NUMBER = re.compile(NORM_RULES["number"])
_DISALLOWED = re.compile(NORM_RULES["disallowed"])
_LOOSE_APOSTROPHE = re.compile(NORM_RULES["loose_apostrophe"])


def s3_url(text):
    return _URL.sub(" ", text)


def s4_social(text):
    return _HASHTAG.sub(" ", _MENTION.sub(" ", text))


def fold_characters(text):
    """Straight apostrophes, then NFKD with combining marks dropped."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_APOSTROPHES))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _rating_token(match):
    value = float(match[1])
    return f" rating_{int(value)} " if value <= 10 else match[0]


def s5_special(text):
    """Keep ratings as tokens; remove other numbers and special characters."""
    text = _RATING.sub(_rating_token, fold_characters(text))
    text = _DISALLOWED.sub(" ", _NUMBER.sub(" ", text))
    return _LOOSE_APOSTROPHE.sub(" ", text)


def s6_space(text):
    return " ".join(text.split())


NORM_STEPS = (("S1 lowercase", s1_lower), ("S2 HTML", s2_html), ("S3 URL", s3_url),
              ("S4 mention/hashtag", s4_social), ("S5 special/number", s5_special),
              ("S6 whitespace", s6_space))


def normalize_steps(text):
    """The six intermediate strings S1..S6 of one review."""
    outputs = []
    for _, step in NORM_STEPS:
        text = step(text)
        outputs.append(text)
    return outputs


def normalize(text):
    return normalize_steps(text)[-1]


def _step_row(name, documents, previous, previous_vocabulary):
    words = np.array([len(d.split()) for d in documents])
    vocabulary = len({w for d in documents for w in d.split()})
    return {"step": name, "vocab_size": vocabulary,
            "pct_change_prev": 100 * (vocabulary / previous_vocabulary - 1) if previous_vocabulary else np.nan,
            "n_tokens": int(words.sum()), "mean_words": words.mean(), "median_words": np.median(words),
            "p95_words": np.percentile(words, 95), "mean_chars": np.mean([len(d) for d in documents]),
            "docs_changed": sum(a != b for a, b in zip(previous, documents)),
            "chars_delta_signed": sum(map(len, documents)) - sum(map(len, previous)),
            "empty_docs": int((words == 0).sum())}, words


def normalization_report(frame):
    """Per-step statistics, match counts, word lengths per step and the final texts.

    Vocabulary means distinct whitespace-separated pieces. Stops, listing the row
    IDs, if any review is empty after the last step.
    """
    current = frame.text.tolist()
    row, words = _step_row("S0 raw", current, current, None)
    rows, lengths, inputs = [row], {"S0 raw": words}, {}
    for name, step in NORM_STEPS:
        inputs[name] = current
        output = [step(d) for d in current]
        row, words = _step_row(name, output, current, rows[-1]["vocab_size"])
        rows.append(row)
        lengths[name] = words
        current = output
    table = pd.DataFrame(rows)
    table.insert(3, "pct_change_raw", 100 * (table.vocab_size / table.vocab_size.iloc[0] - 1))
    empty = frame.source_row_id[lengths["S6 whitespace"] == 0].tolist()
    if empty:
        raise ValueError(f"Empty after normalisation, source_row_id: {empty}")

    tags = [m[0] for d in inputs["S2 HTML"] for m in _HTML_TAG.finditer(html.unescape(d))]
    social = inputs["S4 mention/hashtag"]
    folded = [fold_characters(d) for d in inputs["S5 special/number"]]
    rated = np.array([any(float(m[1]) <= 10 for m in _RATING.finditer(d)) for d in folded])
    diagnostics = {
        "html_tag_spans": len(tags),
        "html_distinct_tag_names": len({re.match(r"</?([a-z0-9]+)", t)[1] for t in tags}),
        "html_longest_span_chars": max(map(len, tags), default=0),
        "url_matches": sum(len(_URL.findall(d)) for d in inputs["S3 URL"]),
        "mention_matches": sum(len(_MENTION.findall(d)) for d in social),
        "hashtag_matches": sum(len(_HASHTAG.findall(d)) for d in social),
        "docs_with_folded_characters": sum(a != b for a, b in zip(inputs["S5 special/number"], folded)),
        "rating_tokens": sum(float(m[1]) <= 10 for d in folded for m in _RATING.finditer(d)),
        "standalone_numbers_removed": sum(len(_NUMBER.findall(_RATING.sub(_rating_token, d))) for d in folded),
    }
    for label, name in LABELS.items():
        diagnostics[f"docs_with_rating_{name}"] = int(rated[frame.label.to_numpy() == label].sum())
    return table, pd.DataFrame(diagnostics.items(), columns=["diagnostic", "value"]), lengths, current


# ---------------------------------------------------------------- Section 5.3

BPE_VOCAB = 8000
STRATEGIES = (("word", "S6"), ("word_df5", "S6"), ("sentence", "paragraphs, case and punctuation"),
              ("character", "S6"), ("bpe", "S6"))
_PARAGRAPH = re.compile(r"(?:<br\s*/?>\s*)+", re.IGNORECASE)


def split_paragraphs(text):
    return [p for p in _PARAGRAPH.split(html.unescape(text)) if p.strip()]


def sentences(text):
    """NLTK sentences of one raw review: split paragraphs, drop tags, keep case."""
    return [s for p in split_paragraphs(text) for s in nltk.sent_tokenize(s6_space(s2_html(p)))]


def train_bpe(texts):
    """HuggingFace BPE (gate G-02: approved by the student on 2026-12-05).

    Trained twice; vocabulary and merges must be identical.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    def once():
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(vocab_size=BPE_VOCAB, min_frequency=0,
                                      special_tokens=["[UNK]"], show_progress=False)
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return tokenizer

    first, second = once(), once()
    one, two = (json.loads(t.to_str())["model"] for t in (first, second))
    if one["vocab"] != two["vocab"] or one["merges"] != two["merges"]:
        raise RuntimeError("BPE training is not reproducible")
    merges_sha256 = _sha256(json.dumps(one["merges"], ensure_ascii=False).encode("utf-8"))
    return first, merges_sha256


def bpe_encode(tokenizer, texts, batch=1000):
    """Token lists, number of Whitespace pre-tokens and number of split pre-tokens."""
    documents, pre_tokens, split = [], 0, 0
    for start in range(0, len(texts), batch):
        for encoding in tokenizer.encode_batch(texts[start:start + batch]):
            documents.append(encoding.tokens)
            pieces = Counter(encoding.word_ids)
            pre_tokens += len(pieces)
            split += sum(n > 1 for n in pieces.values())
    return documents, pre_tokens, split


def profile(documents):
    """Unit counts and sequence length per document (a string is a character sequence)."""
    counts = Counter()
    for document in documents:
        counts.update(document)
    return counts, np.array([len(d) for d in documents])


def oov_rates(counts, vocabulary):
    """Share of tokens, and of distinct types, that are not in the vocabulary."""
    unseen = [t for t in counts if t not in vocabulary]
    return sum(counts[t] for t in unseen) / sum(counts.values()), len(unseen) / len(counts)


def _length_stats(lengths, suffix):
    return {f"mean_len_{suffix}": lengths.mean(), f"median_len_{suffix}": np.median(lengths),
            f"p95_len_{suffix}": np.percentile(lengths, 95)}


def _tokenize_all(raw_texts, normalised, tokenizer):
    word = [nltk.word_tokenize(d) for d in normalised]
    bpe, pre_tokens, split = bpe_encode(tokenizer, normalised)
    documents = {"word": word, "word_df5": word, "sentence": [sentences(d) for d in raw_texts],
                 "character": normalised, "bpe": bpe}
    return documents, pre_tokens, split


def tokenization_dev(raw_texts, normalised, mode):
    """Fix every tokenizer vocabulary on development and save the BPE model."""
    ensure_nltk_resources()
    tokenizer, merges_sha256 = train_bpe(normalised)
    folder = config.PROCESSED_DIR / ("full" if mode == "full" else "fast") / "phase5"
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(folder / "bpe_tokenizer.json"))
    documents = _tokenize_all(list(raw_texts), normalised, tokenizer)[0]
    vocabulary, lengths = {}, {}
    for name, docs in documents.items():
        counts, lengths[name] = profile(docs)
        vocabulary[name] = set(counts)
    frequency = Counter(t for d in documents["word"] for t in set(d))
    vocabulary["word_df5"] = {t for t, n in frequency.items() if n >= 5}
    vocabulary["bpe"] = set(tokenizer.get_vocab()) - {"[UNK]"}
    sizes = {name: len(v) for name, v in vocabulary.items()}
    sizes["bpe"] = tokenizer.get_vocab_size()
    return {"tokenizer": tokenizer, "merges_sha256": merges_sha256, "vocabulary": vocabulary,
            "sizes": sizes, "lengths": lengths}


def load_holdout_texts(development, mode):
    """Holdout review texts, without labels, for the Section 5.3 OOV benchmark only.

    Smoke mode never opens the holdout: it uses 500 development reviews that are
    not in the 2,000-review sample, as a stand-in.
    """
    if mode == "smoke":
        full = load_development("full")
        rest = full[~full.source_row_id.isin(development.source_row_id)]
        return rest.text.iloc[:500].tolist()
    key = "data/processed/full/imdb_holdout.csv"
    path = config.ROOT / key
    if not path.is_file() or _sha256(path.read_bytes().replace(b"\r\n", b"\n")) != \
            config.PHASE4_PHASE2_CANONICAL_HASHES[key]:
        raise RuntimeError("IMDb holdout data differs from the accepted Phase 2 content")
    return pd.read_csv(path, usecols=["source_row_id", "text"]).sort_values("source_row_id").text.tolist()


def tokenization_benchmark(dev, holdout_texts, mode):
    """Vocabulary, OOV and sequence lengths of every strategy. Fits nothing."""
    normalised = [normalize(t) for t in holdout_texts]
    documents, pre_tokens, split = _tokenize_all(holdout_texts, normalised, dev["tokenizer"])
    notes = {"word": "all development types", "word_df5": "types in at least 5 development reviews",
             "sentence": "unit property: whole sentences rarely repeat",
             "character": "closed alphabet after normalisation", "bpe": "OOV means [UNK]"}
    rows = []
    for name, input_text in STRATEGIES:
        counts, lengths = profile(documents[name])
        oov_token, oov_type = oov_rates(counts, dev["vocabulary"][name])
        rows.append({"strategy": name, "input_text": input_text,
                     "vocab_threshold": "df>=5" if name == "word_df5" else "count>=1",
                     "vocab_size_dev": dev["sizes"][name], "oov_token": oov_token, "oov_type": oov_type,
                     **_length_stats(dev["lengths"][name], "dev"), **_length_stats(lengths, "hold"),
                     "fertility": sum(counts.values()) / pre_tokens if name == "bpe" else np.nan,
                     "pct_split": 100 * split / pre_tokens if name == "bpe" else np.nan,
                     "uses_holdout": mode == "full", "note": notes[name]})
    return pd.DataFrame(rows)


def save_result(name, table, mode):
    """Save a Section 5.2/5.3 table (`name` without extension)."""
    path = results_dir(mode) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(_csv_bytes(table))
    os.replace(temporary, path)
    return path


def _report(label, passed, failures):
    print(f"{'PASS' if passed else 'FAIL'}  {label}")
    if not passed:
        failures.append(label)


def check_notebook(name, failures):
    """Sequential execution, no error output and FAST=False first (full mode)."""
    notebook = json.loads((config.ROOT / "book" / name).read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    counts = [c.get("execution_count") for c in code]
    first = "".join("".join(o.get("text", [])) for o in code[0].get("outputs", []))
    _report(f"{name} executed sequentially", counts == list(range(1, len(code) + 1)), failures)
    _report(f"{name} has no error output", not any(o.get("output_type") == "error"
                                                   for c in code for o in c.get("outputs", [])), failures)
    _report(f"{name} first output is FAST=False", "FAST=False" in first.splitlines(), failures)
    if any(PENDING_MARKER in "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"):
        print(f"NOTE  {name} still has measured findings to be written")


def verify_pipeline(mode="full"):
    """Recompute Section 5.2 and the development side of 5.3; never opens the holdout."""
    failures = []
    frame = load_development(mode)
    steps, diagnostics, _, normalised = normalization_report(frame)
    for name, table in (("text_norm_steps", steps), ("text_norm_diagnostics", diagnostics)):
        path = results_dir(mode) / f"{name}.csv"
        _report(f"{name}.csv matches a recomputation",
                path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") == _csv_bytes(table), failures)
    dev = tokenization_dev(frame.text, normalised, mode)
    path = results_dir(mode) / "text_tokenization.csv"
    if not path.is_file():
        _report("text_tokenization.csv exists", False, failures)
    else:
        saved = pd.read_csv(path).set_index("strategy")
        same = list(saved.index) == [name for name, _ in STRATEGIES]
        if same:
            for name, _ in STRATEGIES:
                expected = {"vocab_size_dev": dev["sizes"][name], **_length_stats(dev["lengths"][name], "dev")}
                same &= all(np.isclose(saved.loc[name, k], v) for k, v in expected.items())
        _report("text_tokenization.csv development columns match", bool(same), failures)
        rates = saved[["oov_token", "oov_type"]].to_numpy()
        _report("OOV rates are present and within [0, 1]", bool(((rates >= 0) & (rates <= 1)).all()), failures)
        _report("holdout flag matches the mode", bool((saved.uses_holdout == (mode == "full")).all()), failures)
    if mode == "full":
        check_notebook("04_preprocessing_text.ipynb", failures)
    return failures


# ---------------------------------------------------------------- Section 5.4

STOP_ORDER = ("none", "nltk_keep_neg", "nltk")  # simplest first, fixed before the experiments
LEXICAL_ORDER = ("none", "porter", "snowball", "wordnet_pos")
TOLERANCE = 0.005  # absolute F1-macro difference from the best candidate
CLITICS = frozenset({"'d", "'ll", "'m", "'re", "'s", "'ve", "n't", "sha", "wo"})
_KEPT_MODALS = frozenset({"could", "might", "must", "need", "would"})
_BARE_NEGATIONS = ("aren couldn didn doesn don hadn hasn haven isn mightn mustn needn shan "
                   "shouldn wasn weren won wouldn").split()


def stopword_sets():
    """The three variants of Section 5.4 (negator handling confirmed by the student).

    `nltk` is the tokenizer-adapted NLTK set: the pinned English list plus the
    pieces that `word_tokenize` makes from its entries with an apostrophe.
    """
    listed = english_stopwords()
    pieces = {t for w in sorted(listed) if "'" in w for t in nltk.word_tokenize(w)}
    added = pieces - listed - _KEPT_MODALS
    if added != CLITICS:
        raise RuntimeError(f"Unexpected tokenizer pieces: {sorted(added)}")
    adapted = frozenset(listed | added)
    negators = ({"no", "not", "nor", "never", "n't"} | set(_BARE_NEGATIONS)
                | {w for w in listed if w.endswith("n't")})
    return {"none": frozenset(), "nltk_keep_neg": frozenset(adapted - negators), "nltk": adapted}


def word_tokens(normalised):
    ensure_nltk_resources()
    return [nltk.word_tokenize(d) for d in normalised]


def remove_words(tokens, stop):
    return [" ".join(t for t in document if t not in stop) for document in tokens]


def _document_frequency(streams):
    return Counter(t for d in streams for t in set(d.split()))


def stopword_vocabulary(tokens, sets):
    total = sum(map(len, tokens))
    rows = []
    for name in STOP_ORDER:
        streams = remove_words(tokens, sets[name])
        frequency = _document_frequency(streams)
        n = sum(len(d.split()) for d in streams)
        rows.append({"variant": name, "stop_entries": len(sets[name]), "n_tokens": n,
                     "share_tokens_removed": 1 - n / total, "n_types": len(frequency),
                     "n_types_df5": sum(v >= 5 for v in frequency.values())})
    return pd.DataFrame(rows)


def _vectorizer(kind, **options):
    return kind(tokenizer=str.split, token_pattern=None, lowercase=False, preprocessor=None, **options)


def word_label_mi(tokens, labels):
    """Mutual information (nats) of the presence of every word (df >= 5) with the label."""
    vectorizer = _vectorizer(CountVectorizer, binary=True, min_df=5)
    matrix = vectorizer.fit_transform(remove_words(tokens, frozenset()))
    mi = mutual_info_classif(matrix, labels, discrete_features=True, random_state=config.SEED)
    frequency = np.asarray(matrix.sum(axis=0)).ravel()
    return pd.DataFrame({"token": vectorizer.get_feature_names_out(), "mi": mi, "df_dev": frequency})


def mi_tables(mi, sets):
    """Mean MI before and after removal, and the removed words and negators."""
    total = mi.mi.sum()
    rows = []
    for name in STOP_ORDER:
        removed = mi.token.isin(sets[name])
        kept = mi[~removed]
        rows.append({"variant": name, "n_features": len(kept), "mean_mi": kept.mi.mean(),
                     "median_mi": kept.mi.median(), "n_removed": int(removed.sum()),
                     "mean_mi_removed": mi.mi[removed].mean() if removed.any() else np.nan,
                     "share_of_total_mi_removed": mi.mi[removed].sum() / total})
    ranked_mi = mi.sort_values(["mi", "token"], ascending=[False, True]).reset_index(drop=True)
    ranked_mi["rank_in_none"] = ranked_mi.index + 1
    top = ranked_mi[ranked_mi.token.isin(sets["nltk"])].head(15).assign(group="top removed by nltk")
    negators = ranked_mi[ranked_mi.token.isin(["no", "not", "nor", "never", "n't"])].assign(group="negator")
    return pd.DataFrame(rows), pd.concat([top, negators], ignore_index=True)


def load_folds(frame):
    """Accepted Phase 2 validation fold of every row of `frame`."""
    key = "data/processed/imdb_cv_folds.csv"
    path = config.ROOT / key
    if _sha256(path.read_bytes().replace(b"\r\n", b"\n")) != config.PHASE4_PHASE2_CANONICAL_HASHES[key]:
        raise RuntimeError("IMDb fold manifest differs from the accepted Phase 2 content")
    folds = pd.read_csv(path).set_index("source_row_id").validation_fold
    return folds.loc[frame.source_row_id].to_numpy()


def make_model(name):
    if name == "nb":
        return Pipeline([("vectorizer", _vectorizer(CountVectorizer, min_df=5)),
                         ("classifier", MultinomialNB(alpha=1.0))])
    return Pipeline([("vectorizer", _vectorizer(TfidfVectorizer, min_df=5)),
                     ("classifier", LogisticRegression(max_iter=2000, random_state=config.SEED))])


def cross_validate(streams, labels, folds, models):
    """5-fold F1-macro; every vocabulary and IDF is fitted on the training folds only."""
    data, labels = np.asarray(streams, dtype=object), np.asarray(labels)
    rows = []
    for name in models:
        for fold in np.unique(folds):
            train, test = folds != fold, folds == fold
            model = make_model(name).fit(data[train], labels[train])
            rows.append({"model": name, "fold": int(fold),
                         "f1_macro": f1_score(labels[test], model.predict(data[test]), average="macro"),
                         "n_features": len(model["vectorizer"].vocabulary_)})
    return pd.DataFrame(rows)


def add_paired_difference(cv):
    """Fold-wise F1 difference from the `none` candidate of the same model."""
    baseline = cv[cv.candidate == "none"].set_index(["model", "fold"]).f1_macro
    keys = pd.MultiIndex.from_frame(cv[["model", "fold"]])
    return cv.assign(delta_vs_none=cv.f1_macro.to_numpy() - baseline.loc[keys].to_numpy())


def stopword_cv(tokens, labels, folds, sets):
    parts = [cross_validate(remove_words(tokens, sets[name]), labels, folds, ("nb", "lr"))
             .assign(candidate=name) for name in STOP_ORDER]
    return add_paired_difference(pd.concat(parts, ignore_index=True))


def select_candidate(cv, order):
    """Logistic Regression rule: simplest candidate within 0.005 of the best mean."""
    scores = cv[cv.model == "lr"].groupby("candidate").f1_macro
    table = pd.DataFrame({"candidate": order, "simplicity_rank": range(1, len(order) + 1),
                          "mean_f1": [scores.get_group(c).mean() for c in order],
                          "std_f1": [scores.get_group(c).std() for c in order]})
    table["accepted"] = table.mean_f1.max() - table.mean_f1 <= TOLERANCE
    table["selected"] = table.index == table.index[table.accepted][0]
    return table


# ---------------------------------------------------------------- Section 5.5

_ALPHABETIC = re.compile(r"[a-z]+")
_COARSE_ORDER = ("a", "n", "r", "v")


def coarse_tag(tag):
    return {"J": "a", "V": "v", "R": "r"}.get(tag[:1], "n")


def pos_tags(tokens):
    """Coarse WordNet tags from the full token sequence of each review."""
    ensure_nltk_resources()
    from nltk.tag.perceptron import PerceptronTagger
    tagger = PerceptronTagger(lang="eng")
    return [[coarse_tag(tag) for _, tag in tagger.tag(document)] for document in tokens]


def lexical_functions():
    """Cached `f(word, tag)` per method; only alphabetic tokens are ever changed."""
    ensure_nltk_resources()
    porter = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
    snowball = SnowballStemmer("english")
    lemmatizer = WordNetLemmatizer()
    functions = {"porter": lambda w, t: porter.stem(w), "snowball": lambda w, t: snowball.stem(w),
                 "wordnet_pos": lemmatizer.lemmatize}

    def cached(function):
        memory = {}

        def apply(word, tag):
            if (word, tag) not in memory:
                memory[word, tag] = function(word, tag) if _ALPHABETIC.fullmatch(word) else word
            return memory[word, tag]
        return apply

    return {name: cached(f) for name, f in functions.items()}


def pair_counts(tokens, tags, stop):
    """Counts of (token, tag) after stop-word removal."""
    return Counter((w, t) for document, tag in zip(tokens, tags)
                   for w, t in zip(document, tag) if w not in stop)


def lexical_streams(tokens, tags, stop, functions):
    """One token stream per method; the methods are alternatives, not chained."""
    streams = {"none": remove_words(tokens, stop)}
    for name, function in functions.items():
        streams[name] = [" ".join(function(w, t) for w, t in zip(document, tag) if w not in stop)
                         for document, tag in zip(tokens, tags)]
    return streams


def collision_tables(pairs, functions):
    """Conflation over alphabetic types seen at least twice."""
    frequency, tag_counts = Counter(), {}
    for (word, tag), n in pairs.items():
        if _ALPHABETIC.fullmatch(word):
            frequency[word] += n
            tag_counts.setdefault(word, Counter())[tag] += n
    words = sorted(w for w, n in frequency.items() if n >= 2)
    usual = {w: min(_COARSE_ORDER, key=lambda t: (-tag_counts[w][t], _COARSE_ORDER.index(t))) for w in words}
    total = sum(frequency[w] for w in words)
    changed_total = sum(pairs.values())
    summary, groups = [], []
    for name, function in functions.items():
        members = {}
        for w in words:
            members.setdefault(function(w, usual[w]), []).append(w)
        merged = [g for g in members.values() if len(g) >= 2]
        ambiguity = np.nan
        if name == "wordnet_pos":
            ambiguity = np.mean([len({function(w, t) for t in tag_counts[w]}) > 1 for w in words])
        summary.append({"method": name, "n_types": len(words), "n_roots": len(members),
                        "collision_share": sum(map(len, merged)) / len(words),
                        "reduction_rate": 1 - len(members) / len(words),
                        "token_weighted_collision": sum(frequency[w] for g in merged for w in g) / total,
                        "share_tokens_changed": sum(n for (w, t), n in pairs.items()
                                                    if function(w, t) != w) / changed_total,
                        "ambiguity_rate": ambiguity, "max_group_size": max(map(len, members.values()))})
        largest = sorted(members.items(), key=lambda kv: (-len(kv[1]), -sum(frequency[w] for w in kv[1]), kv[0]))
        for rank, (root, group) in enumerate(largest[:10], 1):
            groups.append({"method": name, "rank": rank, "root": root, "group_size": len(group),
                           "members": ";".join(group)})
    return pd.DataFrame(summary), pd.DataFrame(groups)


def lexical_cv(streams, labels, folds, stop_variant, stop_scores):
    """LR per method. `none` is the Section 5.4 run of the same stream and is reused."""
    baseline = stop_scores[(stop_scores.candidate == stop_variant) & (stop_scores.model == "lr")]
    parts = [baseline[["model", "fold", "f1_macro", "n_features"]].assign(candidate="none")]
    parts += [cross_validate(streams[name], labels, folds, ("lr",)).assign(candidate=name)
              for name in LEXICAL_ORDER[1:]]
    return add_paired_difference(pd.concat(parts, ignore_index=True)).assign(stop_variant=stop_variant)


def verify_lexical(mode="full"):
    """Recompute the stop-word vocabulary and MI; check CV tables and selections.

    Classifiers and POS tags are not recomputed. The holdout is never opened.
    """
    failures = []
    folder = results_dir(mode)
    frame = load_development(mode)
    tokens = word_tokens([normalize(t) for t in frame.text])
    sets = stopword_sets()
    summary = mi_tables(word_label_mi(tokens, frame.label), sets)[0]
    for name, table in (("text_stopwords_vocab", stopword_vocabulary(tokens, sets)),
                        ("text_stopwords_mi", summary)):
        path = folder / f"{name}.csv"
        same = path.is_file()
        if same:
            saved = pd.read_csv(path)
            same = list(saved.variant) == list(table.variant) and np.allclose(
                saved[table.columns[1:]], table[table.columns[1:]], equal_nan=True)
        _report(f"{name}.csv matches a recomputation", bool(same), failures)
    for prefix, order, models in (("text_stopwords", STOP_ORDER, 2), ("text_lexical", LEXICAL_ORDER, 1)):
        cv_path, selection_path = folder / f"{prefix}_cv.csv", folder / f"{prefix}_selection.csv"
        if not (cv_path.is_file() and selection_path.is_file()):
            _report(f"{prefix} CV and selection files exist", False, failures)
            continue
        cv, selection = pd.read_csv(cv_path), pd.read_csv(selection_path)
        _report(f"{prefix}_cv.csv has 5 finite folds per candidate and model",
                len(cv) == 5 * len(order) * models and bool(cv.f1_macro.between(0, 1).all())
                and bool((cv.groupby(["candidate", "model"]).fold.nunique() == 5).all()), failures)
        expected = select_candidate(cv, order)
        _report(f"{prefix}_selection.csv follows the rule",
                list(selection.candidate) == list(order)
                and list(selection.selected) == list(expected.selected)
                and np.allclose(selection.mean_f1, expected.mean_f1), failures)
    collision = folder / "text_lexical_collision.csv"
    _report("text_lexical_collision.csv lists the three methods",
            collision.is_file() and list(pd.read_csv(collision).method) == list(LEXICAL_ORDER[1:]), failures)
    if mode == "full" and not failures:
        chosen = pd.read_csv(folder / "text_stopwords_selection.csv").query("selected").candidate.item()
        _report("Section 5.5 uses the selected stop-word variant",
                bool((pd.read_csv(folder / "text_lexical_cv.csv").stop_variant == chosen).all()), failures)
    if mode == "full":
        check_notebook("04_preprocessing_text.ipynb", failures)
    return failures


# ---------------------------------------------------------------- Section 5.6

W2V = {"dim": 100, "window": 5, "negatives": 5, "min_count": 5, "subsample": 1e-3, "epochs": 3,
       "batch": 4096, "lr": 0.003, "buffer": 2 ** 20}
RNG_PURPOSES = ("init", "subsample", "documents", "pairs", "negatives", "sample", "cosine")
REPRESENTATIONS = ("bow", "tfidf_1_1", "tfidf_1_2", "tfidf_1_3", "word2vec")
SAMPLE_DOCS = 3000
PAIR_COUNTS = (("same_neg", 1000), ("same_pos", 1000), ("different", 2000))
THREAD_PROFILES = (1, 8, 16)
BENCH_DOCS = 2000
NEIGHBOUR_WORDS = ("good", "bad", "boring", "actor", "movie", "not")


def stream_rng(purpose, seed=config.SEED):
    """A separate random stream for every purpose (gate G-11, approved 2026-12-05)."""
    return np.random.default_rng([seed, RNG_PURPOSES.index(purpose)])


def phase_dir(mode):
    return config.PROCESSED_DIR / ("full" if mode == "full" else "fast") / "phase5"


def log_progress(mode, message):
    line = f"{time.strftime('%H:%M:%S')}  {message}"
    print(line, flush=True)
    if mode is not None:
        phase_dir(mode).mkdir(parents=True, exist_ok=True)
        with open(phase_dir(mode) / "progress.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def corpus_sha256(tokens):
    return _sha256("\n".join(" ".join(d) for d in tokens).encode("utf-8"))


def w2v_corpus(tokens, min_count=W2V["min_count"]):
    """Vocabulary by (-count, word), and every review as ids of in-vocabulary words."""
    counts = Counter(t for document in tokens for t in document)
    words = [w for w, n in ranked(counts) if n >= min_count]
    index = {w: i for i, w in enumerate(words)}
    documents = [np.array([index[t] for t in d if t in index], dtype=np.int64) for d in tokens]
    return words, np.array([counts[w] for w in words], dtype=np.int64), documents


def keep_probability(counts, threshold=W2V["subsample"]):
    """Subsampling: an occurrence of w is kept with probability min(1, sqrt(t / f(w)))."""
    return np.minimum(1.0, np.sqrt(threshold / (counts / counts.sum())))


def negative_cdf(counts):
    weights = counts.astype(float) ** 0.75
    return np.cumsum(weights) / weights.sum()


def draw_negatives(cdf, shape, rng):
    return np.minimum(np.searchsorted(cdf, rng.random(shape), side="right"), len(cdf) - 1)


def window_pairs(ids, document, window=W2V["window"]):
    """All (centre, context) pairs at distance <= window inside the same review."""
    centres, contexts = [], []
    for distance in range(1, window + 1):
        same = document[:-distance] == document[distance:]
        left, right = ids[:-distance][same], ids[distance:][same]
        centres += [left, right]
        contexts += [right, left]
    return np.concatenate(centres), np.concatenate(contexts)


def pair_batches(documents, keep, rngs, batch=W2V["batch"], buffer=W2V["buffer"], chunk=500):
    """One epoch of shuffled pair batches: (centres, contexts, share of reviews read, tokens kept).

    Reviews are visited in random order; pairs are shuffled in a bounded buffer.
    """
    order = rngs["documents"].permutation(len(documents))
    centres, contexts, size, kept = [], [], 0, 0
    for start in range(0, len(order), chunk):
        part = [documents[i] for i in order[start:start + chunk]]
        ids = np.concatenate(part)
        document = np.repeat(np.arange(len(part)), [len(d) for d in part])
        mask = rngs["subsample"].random(len(ids)) < keep[ids]
        kept += int(mask.sum())
        a, b = window_pairs(ids[mask], document[mask])
        centres.append(a)
        contexts.append(b)
        size += len(a)
        last = start + chunk >= len(order)
        while size >= buffer or (last and size):
            a, b = np.concatenate(centres), np.concatenate(contexts)
            take = min(buffer, len(a))
            shuffled = rngs["pairs"].permutation(take)
            whole = take if (last and take == len(a)) else take - take % batch
            for first in range(0, whole, batch):
                rows = shuffled[first:min(first + batch, whole)]
                yield a[rows], b[rows], min(1.0, (start + chunk) / len(order)), kept
            rest = shuffled[whole:]
            centres = [np.concatenate([a[rest], a[take:]])]
            contexts = [np.concatenate([b[rest], b[take:]])]
            size = len(centres[0])
            if size < batch and not last:
                break


def _atomic_torch_save(payload, path):
    import torch
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train_word2vec(tokens, threads=1, epochs=W2V["epochs"], seed=config.SEED, checkpoint=None,
                   stop_after=None, max_batches=None, mode=None, **overrides):
    """Skip-gram with negative sampling (own implementation in PyTorch, CPU).

    A checkpoint is written after every epoch; calling again with the same
    arguments continues from it and gives the same result as one uninterrupted run.
    """
    import torch
    settings = {**W2V, **overrides}
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    words, counts, documents = w2v_corpus(tokens, settings["min_count"])
    keep, cdf = keep_probability(counts, settings["subsample"]), negative_cdf(counts)
    rngs = {name: stream_rng(name, seed) for name in ("init", "subsample", "documents", "pairs", "negatives")}
    dim = settings["dim"]
    inputs = torch.nn.Embedding(len(words), dim, sparse=True)
    outputs = torch.nn.Embedding(len(words), dim, sparse=True)
    with torch.no_grad():
        start_values = rngs["init"].uniform(-0.5 / dim, 0.5 / dim, (len(words), dim))
        inputs.weight.copy_(torch.from_numpy(start_values.astype(np.float32)))
        outputs.weight.zero_()
    optimizer = torch.optim.SparseAdam([inputs.weight, outputs.weight], lr=settings["lr"])
    history, done = [], 0
    key = _sha256(json.dumps([settings, threads, epochs, seed, corpus_sha256(tokens)]).encode())
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, weights_only=True)
        if state["key"] == key:
            with torch.no_grad():
                inputs.weight.copy_(state["inputs"])
                outputs.weight.copy_(state["outputs"])
            optimizer.load_state_dict(state["optimizer"])
            for name, rng_state in state["rngs"].items():
                rngs[name].bit_generator.state = rng_state
            history, done = state["history"], state["epoch"]
            log_progress(mode, f"word2vec: resumed after epoch {done}")
    for epoch in range(done + 1, (stop_after or epochs) + 1):
        started = time.perf_counter()
        total_loss, n_pairs, hits, kept, step = 0.0, 0, 0, 0, 0
        for centres, contexts, share, kept in pair_batches(documents, keep, rngs, settings["batch"],
                                                           settings["buffer"]):
            negatives = draw_negatives(cdf, (len(centres), settings["negatives"]), rngs["negatives"])
            hits += int((negatives == contexts[:, None]).sum())
            vectors = inputs(torch.from_numpy(centres))
            positive = (vectors * outputs(torch.from_numpy(contexts))).sum(1)
            noise = torch.bmm(outputs(torch.from_numpy(negatives)), vectors.unsqueeze(2)).squeeze(2)
            loss = -(torch.nn.functional.logsigmoid(positive)
                     + torch.nn.functional.logsigmoid(-noise).sum(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(centres)
            n_pairs += len(centres)
            step += 1
            if mode is not None and step % 1000 == 0:
                seconds = time.perf_counter() - started
                log_progress(mode, f"word2vec epoch {epoch}/{epochs}: {share:.0%} of reviews, "
                                   f"{n_pairs / seconds:,.0f} pairs/s, mean loss {total_loss / n_pairs:.4f}, "
                                   f"about {seconds / share * (1 - share) / 60:.1f} min left in epoch")
            if max_batches and step >= max_batches:
                break
        history.append({"epoch": epoch, "vocab_size": len(words),
                        "tokens_kept_share": kept / int(counts.sum()), "n_pairs": n_pairs,
                        "accidental_hits": hits, "mean_loss": total_loss / n_pairs,
                        "train_seconds": time.perf_counter() - started})
        if mode is not None:
            log_progress(mode, f"word2vec epoch {epoch}/{epochs} finished: mean loss "
                               f"{history[-1]['mean_loss']:.4f}, {history[-1]['train_seconds']:.0f} s")
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            _atomic_torch_save({"key": key, "epoch": epoch, "inputs": inputs.weight.detach().clone(),
                                "outputs": outputs.weight.detach().clone(),
                                "optimizer": optimizer.state_dict(),
                                "rngs": {n: r.bit_generator.state for n, r in rngs.items()},
                                "history": history}, checkpoint)
    return {"words": words, "counts": counts, "vectors": inputs.weight.detach().numpy().copy(),
            "history": pd.DataFrame(history)}


def document_vectors(tokens, words, vectors):
    """Mean vector of the in-vocabulary tokens of each review; zero if there is none."""
    index = {w: i for i, w in enumerate(words)}
    result = np.zeros((len(tokens), vectors.shape[1]))
    for row, document in enumerate(tokens):
        ids = [index[t] for t in document if t in index]
        if ids:
            result[row] = vectors[ids].mean(axis=0, dtype=np.float64)
    return result


def nearest_words(words, vectors, queries=NEIGHBOUR_WORDS, k=8):
    unit = normalize_rows(vectors.astype(np.float64))
    index = {w: i for i, w in enumerate(words)}
    rows = []
    for query in queries:
        if query not in index:
            continue
        similarity = unit @ unit[index[query]]
        order = [i for i in np.argsort(-similarity, kind="stable") if i != index[query]][:k]
        rows += [{"word": query, "rank": r, "neighbour": words[i], "cosine": similarity[i]}
                 for r, i in enumerate(order, 1)]
    return pd.DataFrame(rows)


def sparse_matrix(name, streams):
    """BoW or TF-IDF with n-grams 1..n (min_df=5), fitted on `streams`."""
    if name == "bow":
        vectorizer = _vectorizer(CountVectorizer, min_df=5, dtype=np.float64)
    else:
        n = int(name.rsplit("_", 1)[1])
        vectorizer = _vectorizer(TfidfVectorizer, min_df=5, ngram_range=(1, n), dtype=np.float64)
    return vectorizer, vectorizer.fit_transform(streams)


def matrix_statistics(matrix):
    if sparse.issparse(matrix):
        nnz = int(matrix.count_nonzero())
        zero_rows = np.asarray((matrix != 0).sum(axis=1)).ravel() == 0
        size = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    else:
        nnz = int(np.count_nonzero(matrix))
        zero_rows = ~(matrix != 0).any(axis=1)
        size = matrix.nbytes
    return {"dimension": matrix.shape[1], "nnz": nnz,
            "sparsity": 1 - nnz / (matrix.shape[0] * matrix.shape[1]), "matrix_mb": size / 1e6}, zero_rows


def draw_pairs(labels, eligible, rng, counts=PAIR_COUNTS):
    """Distinct unordered pairs of eligible rows for each pair type."""
    groups = {y: eligible[labels[eligible] == y] for y in (0, 1)}
    rows = []
    for name, n in counts:
        first, second = {"same_neg": (0, 0), "same_pos": (1, 1), "different": (0, 1)}[name]
        a, b = groups[first], groups[second]
        possible = len(a) * (len(a) - 1) // 2 if first == second else len(a) * len(b)
        if possible < n:
            raise ValueError(f"Not enough eligible pairs for {name}: {possible} < {n}")
        chosen = set()
        while len(chosen) < n:
            i, j = int(rng.choice(a)), int(rng.choice(b))
            if i != j:
                chosen.add((min(i, j), max(i, j)))
        rows += [(name, i, j) for i, j in sorted(chosen)]
    return pd.DataFrame(rows, columns=["pair_type", "i", "j"])


def pair_cosines(matrix, pairs):
    unit = normalize_rows(matrix)
    a, b = unit[pairs.i.to_numpy()], unit[pairs.j.to_numpy()]
    product = a.multiply(b) if sparse.issparse(a) else a * b
    return np.asarray(product.sum(axis=1)).ravel()


def tsne_2d(matrix):
    """t-SNE of L2-normalised rows after reduction to 50 components."""
    unit = normalize_rows(matrix)
    if sparse.issparse(unit):
        reduced = TruncatedSVD(n_components=50, random_state=config.SEED).fit_transform(unit)
    else:
        reduced = PCA(n_components=50, random_state=config.SEED).fit_transform(unit)
    return TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=1000,
                random_state=config.SEED).fit_transform(reduced)


def describe_representations(frame, tokens, docvec, mode):
    labels = frame.label.to_numpy()
    streams = remove_words(tokens, frozenset())
    matrices, rows, zero = {}, {}, np.zeros(len(frame), dtype=bool)
    for name in REPRESENTATIONS:
        log_progress(mode, f"representations: building {name}")
        matrices[name] = docvec if name == "word2vec" else sparse_matrix(name, streams)[1]
        rows[name], empty = matrix_statistics(matrices[name])
        rows[name]["n_zero_dev"] = int(empty.sum())
        zero |= empty
    eligible = np.flatnonzero(~zero)
    pairs = draw_pairs(labels, eligible, stream_rng("cosine"))
    sample = np.sort(stream_rng("sample").choice(eligible, min(SAMPLE_DOCS, len(eligible)), replace=False))
    cosines, points = [], []
    for name, matrix in matrices.items():
        log_progress(mode, f"representations: cosine, silhouette and t-SNE for {name}")
        values = pair_cosines(matrix, pairs)
        same = values[(pairs.pair_type != "different").to_numpy()]
        different = values[(pairs.pair_type == "different").to_numpy()]
        rows[name].update({
            "n_common": len(eligible), "cos_same_mean": same.mean(), "cos_same_sd": same.std(ddof=1),
            "cos_same_median": np.median(same), "cos_diff_mean": different.mean(),
            "cos_diff_sd": different.std(ddof=1), "cos_diff_median": np.median(different),
            "cos_gap": same.mean() - different.mean(),
            "label_silhouette": silhouette_score(matrix[sample], labels[sample], metric="cosine")})
        cosines.append(pd.DataFrame({"representation": name, "pair_type": pairs.pair_type, "cosine": values}))
        xy = tsne_2d(matrix[sample])
        points.append(pd.DataFrame({"representation": name, "source_row_id": frame.source_row_id.to_numpy()[sample],
                                    "label": labels[sample], "x": xy[:, 0], "y": xy[:, 1]}))
    table = pd.DataFrame([{"representation": name, **rows[name]} for name in REPRESENTATIONS])
    ids = pd.DataFrame({"source_row_id": frame.source_row_id.to_numpy()[sample]})
    return table, pd.concat(cosines, ignore_index=True), pd.concat(points, ignore_index=True), ids


# ------------------------------------------------------------ resumable stages

def _file_sha256(path):
    payload = path.read_bytes()
    return _sha256(payload.replace(b"\r\n", b"\n") if path.suffix == ".csv" else payload)


def _stage(mode, name, key, outputs, build):
    """Run `build` unless this stage already finished for the same inputs.

    `outputs` are the files it must create; their hashes are kept in a manifest.
    """
    manifest_path = phase_dir(mode) / "vector_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    entry = manifest.get(name)
    if entry and entry["key"] == key and all(
            p.is_file() and _file_sha256(p) == entry["files"].get(p.name) for p in outputs):
        log_progress(mode, f"{name}: reused saved results")
        return
    log_progress(mode, f"{name}: started")
    started = time.perf_counter()
    build()
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    manifest[name] = {"key": key, "files": {p.name: _file_sha256(p) for p in outputs},
                      "seconds": time.perf_counter() - started}
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=1))
    os.replace(temporary, manifest_path)
    log_progress(mode, f"{name}: finished in {time.perf_counter() - started:.0f} s")


def _key(*parts):
    return _sha256(json.dumps(parts).encode("utf-8"))


def check_selected_stream(mode):
    """Sections 5.6-5.7 use the stream chosen in 5.4-5.5, which is `none` for both."""
    if mode != "full":
        return
    for name in ("text_stopwords_selection", "text_lexical_selection"):
        table = pd.read_csv(results_dir(mode) / f"{name}.csv")
        if table.candidate[table.selected].tolist() != ["none"]:
            raise RuntimeError(f"{name}.csv no longer selects `none`; update the input stream first")


def chosen_threads(component, mode):
    """Thread profile frozen by `python -m src.text bench`; smoke runs use one thread."""
    if mode != "full":
        return 1
    path = results_dir(mode) / "text_benchmark.csv"
    if not path.is_file():
        raise RuntimeError("Run `python -m src.text bench` first (benchmark profile not frozen)")
    table = pd.read_csv(path)
    return int(table[(table.component == component) & table.chosen].threads.iloc[0])


def build_vectors(frame, tokens, mode="full"):
    """Section 5.6: train or reuse Word2Vec, then describe every representation."""
    check_selected_stream(mode)
    folder, results = phase_dir(mode), results_dir(mode)
    folder.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    threads = chosen_threads("word2vec", mode)
    corpus = corpus_sha256(tokens)
    vectors_path, vocab_path = folder / "w2v_full_vectors.npy", folder / "w2v_full_vocab.csv"
    docvec_path = folder / "docvec_w2v_full.npy"
    w2v_outputs = [vectors_path, vocab_path, docvec_path, results / "text_w2v_training.csv",
                   results / "text_w2v_neighbours.csv"]

    def build_w2v():
        model = train_word2vec(tokens, threads=threads, checkpoint=folder / "w2v_full.pt", mode=mode)
        np.save(vectors_path, model["vectors"])
        pd.DataFrame({"word": model["words"], "count": model["counts"]}).to_csv(
            vocab_path, index=False, lineterminator="\n")
        np.save(docvec_path, document_vectors(tokens, model["words"], model["vectors"]))
        save_result("text_w2v_training", model["history"].assign(threads=threads), mode)
        save_result("text_w2v_neighbours", nearest_words(model["words"], model["vectors"]), mode)

    w2v_key = _key("w2v", W2V, threads, config.SEED, corpus)
    _stage(mode, "word2vec", w2v_key, w2v_outputs, build_w2v)

    names = ("text_repr_describe", "text_repr_cosines", "text_repr_tsne", "text_repr_sample")
    describe_outputs = [results / f"{n}.csv" for n in names]

    def build_description():
        tables = describe_representations(frame, tokens, np.load(docvec_path), mode)
        for name, table in zip(names, tables):
            save_result(name, table, mode)

    _stage(mode, "representations", _key("describe", w2v_key, _file_sha256(docvec_path)),
           describe_outputs, build_description)
    loaded = {n: pd.read_csv(results / f"{n}.csv", keep_default_na=False, na_values=[""])
              for n in names + ("text_w2v_training", "text_w2v_neighbours")}
    return loaded


# ---------------------------------------------------------------- Section 5.7

# Gate G-03 (library) and G-05 (revision and files) approved by the student on
# 2026-12-05. The weights hash equals the value published on the model hub; the
# small files were checked against the published Git SHA-1 before these SHA-256
# values were recorded.
ST_ID = "sentence-transformers/all-MiniLM-L6-v2"
ST_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ST_FILES = {
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "README.md": "dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
ST_DIR = config.RAW_DIR / "models" / "all-MiniLM-L6-v2" / ST_REVISION
ST_MAX_TOKENS = 256
ST_CHUNK = 1024
ST_EXAMPLES = (
    ("same meaning, different words", "The movie was wonderful.", "A truly great film."),
    ("same meaning, different words", "The acting is terrible.", "The performances are awful."),
    ("negation", "The movie was good.", "The movie was not good."),
    ("unrelated", "The movie was wonderful.", "My train arrived late."),
)


def st_input(text):
    """Model input: HTML removed and spaces collapsed; case and punctuation kept."""
    return s6_space(s2_html(text))


def ensure_st_model():
    for name, digest in ST_FILES.items():
        path = ST_DIR / name
        if not path.is_file():
            url = f"https://huggingface.co/{ST_ID}/resolve/{ST_REVISION}/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "generic-client"})
            with urllib.request.urlopen(request) as response:
                payload = response.read()
            if _sha256(payload) != digest:
                raise RuntimeError(f"Model file checksum mismatch: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        if _sha256(path.read_bytes()) != digest:
            raise RuntimeError(f"Model file checksum mismatch: {name}")
    return ST_DIR


def load_st_model():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(ensure_st_model()), device="cpu")
    model.max_seq_length = ST_MAX_TOKENS
    assert [type(m).__name__ for m in model] == ["Transformer", "Pooling", "Normalize"]
    assert model.get_sentence_embedding_dimension() == 384
    model.eval()
    return model


def st_encode(model, texts):
    return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def wordpiece_lengths(model, texts):
    """Untruncated word-piece counts, special tokens included."""
    lengths = []
    for start in range(0, len(texts), 1000):
        encoded = model.tokenizer(list(texts[start:start + 1000]), truncation=False, verbose=False)
        lengths += [len(ids) for ids in encoded["input_ids"]]
    return np.array(lengths)


def truncation_table(lengths, labels):
    rows = []
    for name, mask in [("all", labels >= 0)] + [(v, labels == k) for k, v in LABELS.items()]:
        part = lengths[mask]
        cut = part > ST_MAX_TOKENS
        rows.append({"label": name, "n_docs": len(part), "wordpiece_mean": part.mean(),
                     "wordpiece_median": np.median(part), "wordpiece_p95": np.percentile(part, 95),
                     "n_truncated": int(cut.sum()), "share_truncated": cut.mean(),
                     "share_wordpieces_lost": np.maximum(part - ST_MAX_TOKENS, 0).sum() / part.sum(),
                     "model_id": ST_ID, "revision": ST_REVISION})
    return pd.DataFrame(rows)


def kmeans_comparison(representations, labels):
    """2-means on unit rows of the same reviews for each representation."""
    quality, contingency = [], []
    for name, matrix in representations.items():
        unit = normalize_rows(matrix)
        clusters = KMeans(n_clusters=2, n_init=10, random_state=config.SEED).fit_predict(unit)
        quality.append({"representation": name, "n_features": unit.shape[1], "n_docs": unit.shape[0],
                        "cluster_silhouette": silhouette_score(unit, clusters, metric="cosine"),
                        "label_silhouette": silhouette_score(unit, labels, metric="cosine")})
        contingency += [{"representation": name, "cluster": c, "label": y,
                         "count": int(((clusters == c) & (labels == y)).sum())} for c in (0, 1) for y in (0, 1)]
    return pd.DataFrame(quality), pd.DataFrame(contingency)


def svm_cv(streams, embeddings, labels, folds, mode=None):
    """Linear SVM 5-fold F1-macro; TF-IDF is fitted on training folds only."""
    data, labels = np.asarray(streams, dtype=object), np.asarray(labels)
    rows = []
    for name in ("tfidf_1_2", "sentence_transformer"):
        for fold in np.unique(folds):
            train, test = folds != fold, folds == fold
            classifier = LinearSVC(C=1.0, dual="auto", max_iter=1000, random_state=config.SEED)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                if name == "tfidf_1_2":
                    vectorizer, fitted = sparse_matrix(name, data[train])
                    classifier.fit(fitted, labels[train])
                    predicted = classifier.predict(vectorizer.transform(data[test]))
                else:
                    classifier.fit(embeddings[train], labels[train])
                    predicted = classifier.predict(embeddings[test])
            rows.append({"representation": name, "fold": int(fold),
                         "f1_macro": f1_score(labels[test], predicted, average="macro"),
                         "n_features": classifier.coef_.shape[1],
                         "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)})
            log_progress(mode, f"linear SVM {name} fold {fold}: F1 {rows[-1]['f1_macro']:.4f}")
    return pd.DataFrame(rows)


def example_similarities(model, tfidf):
    """Cosine of hand-written sentence pairs under both representations (illustration only)."""
    kind = [e[0] for e in ST_EXAMPLES]
    first, second = [e[1] for e in ST_EXAMPLES], [e[2] for e in ST_EXAMPLES]

    def words(texts):
        return tfidf.transform(remove_words(word_tokens([normalize(t) for t in texts]), frozenset()))

    sparse_cosine = np.asarray(words(first).multiply(words(second)).sum(axis=1)).ravel()
    dense_cosine = (st_encode(model, first) * st_encode(model, second)).sum(axis=1)
    return pd.DataFrame({"kind": kind, "sentence_a": first, "sentence_b": second,
                         "cosine_tfidf_1_2": sparse_cosine, "cosine_sentence_transformer": dense_cosine})


def build_sentence_transformer(frame, tokens, mode="full"):
    """Section 5.7: encode once (resumable), then K-Means and linear SVM comparisons."""
    check_selected_stream(mode)
    folder, results = phase_dir(mode), results_dir(mode)
    folder.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    inputs = [st_input(t) for t in frame.text]
    input_key = _key("st", ST_REVISION, ST_MAX_TOKENS, _sha256("\n".join(inputs).encode("utf-8")))
    embeddings_path = folder / "st_dev.npy"

    def build_embeddings():
        import torch
        torch.set_num_threads(chosen_threads("sentence_transformer", mode))
        model = load_st_model()
        chunks = folder / f"st_chunks_{input_key[:12]}"
        chunks.mkdir(exist_ok=True)
        parts, started, fresh = [], time.perf_counter(), 0
        for number, start in enumerate(range(0, len(inputs), ST_CHUNK)):
            path = chunks / f"chunk_{number:04d}.npy"
            if not path.is_file():
                values = st_encode(model, inputs[start:start + ST_CHUNK])
                temporary = path.with_suffix(".tmp.npy")
                np.save(temporary, values)
                os.replace(temporary, path)
                fresh += len(values)
                done = min(start + ST_CHUNK, len(inputs))
                rate = fresh / (time.perf_counter() - started)
                log_progress(mode, f"encoding: {done:,}/{len(inputs):,} reviews, {rate:.0f} per s, "
                                   f"about {(len(inputs) - done) / rate / 60:.1f} min left")
            parts.append(np.load(path))
        embeddings = np.concatenate(parts)
        norms = np.linalg.norm(embeddings, axis=1)
        assert len(embeddings) == len(inputs) and np.abs(norms - 1).max() < 1e-5
        np.save(embeddings_path, embeddings)
        save_result("text_st_encoding", truncation_table(wordpiece_lengths(model, inputs),
                                                         frame.label.to_numpy()), mode)

    _stage(mode, "st_encoding", input_key, [embeddings_path, results / "text_st_encoding.csv"], build_embeddings)

    names = ("text_st_cluster", "text_st_contingency", "text_st_cv", "text_st_examples")
    sample_ids = pd.read_csv(results / "text_repr_sample.csv").source_row_id
    compare_key = _key("compare", input_key, corpus_sha256(tokens), sample_ids.tolist())

    def build_comparison():
        embeddings = np.load(embeddings_path)
        streams = remove_words(tokens, frozenset())
        labels = frame.label.to_numpy()
        sample = np.flatnonzero(frame.source_row_id.isin(sample_ids).to_numpy())
        tfidf, matrix = sparse_matrix("tfidf_1_2", streams)
        log_progress(mode, "k-means on TF-IDF(1,2) and sentence embeddings")
        quality, contingency = kmeans_comparison(
            {"tfidf_1_2": matrix[sample], "sentence_transformer": embeddings[sample].astype(np.float64)},
            labels[sample])
        cv = svm_cv(streams, embeddings.astype(np.float64), labels, load_folds(frame), mode)
        examples = example_similarities(load_st_model(), tfidf)
        for name, table in zip(names, (quality, contingency, cv, examples)):
            save_result(name, table, mode)

    _stage(mode, "st_comparison", compare_key, [results / f"{n}.csv" for n in names], build_comparison)
    return {n: pd.read_csv(results / f"{n}.csv") for n in names + ("text_st_encoding",)}


# ------------------------------------------------------- benchmark and checks

def benchmark(mode="full"):
    """Approved Word2Vec profile rule (gate G-07, 2026-12-05) and run-time estimates.

    First 2,000 development reviews, one epoch, two runs per CPU thread profile;
    a profile passes only if both runs give identical vectors; the fastest
    passing profile is frozen, else one thread. No official artifact is trained.
    """
    import torch
    frame = load_development("full")
    started = time.perf_counter()
    tokens = word_tokens([normalize(t) for t in frame.text])
    tokenise_seconds = time.perf_counter() - started
    rows = []
    for threads in THREAD_PROFILES:
        runs, seconds, pairs = [], [], []
        for _ in range(2):
            start = time.perf_counter()
            model = train_word2vec(tokens[:BENCH_DOCS], threads=threads, epochs=1)
            seconds.append(time.perf_counter() - start)
            runs.append(model["vectors"])
            pairs.append(int(model["history"].n_pairs.iloc[0]))
        rows.append({"component": "word2vec", "threads": threads, "run1_seconds": seconds[0],
                     "run2_seconds": seconds[1], "units_per_second": 2 * pairs[0] / sum(seconds),
                     "identical": bool(np.array_equal(*runs))})
        print(rows[-1], flush=True)
    passing = [r for r in rows if r["identical"]]
    chosen = max(passing, key=lambda r: r["units_per_second"])["threads"] if passing else 1

    words, counts, documents = w2v_corpus(tokens)
    rngs = {name: stream_rng(name) for name in ("documents", "subsample", "pairs")}
    full_pairs = sum(len(c) for c, *_ in pair_batches(documents, keep_probability(counts), rngs))
    probe = train_word2vec(tokens, threads=chosen, epochs=1, max_batches=500)["history"].iloc[0]
    probe_rate = probe.n_pairs / probe.train_seconds

    sample = [st_input(t) for t in frame.text.sample(256, random_state=config.SEED)]
    model = load_st_model()
    st_encode(model, sample[:64])
    st_rows = []
    for threads in THREAD_PROFILES:
        torch.set_num_threads(threads)
        start = time.perf_counter()
        st_encode(model, sample)
        seconds = time.perf_counter() - start
        st_rows.append({"component": "sentence_transformer", "threads": threads, "run1_seconds": seconds,
                        "units_per_second": len(sample) / seconds})
        print(st_rows[-1], flush=True)
    st_best = max(st_rows, key=lambda r: r["units_per_second"])
    table = pd.DataFrame(rows + st_rows)
    table["chosen"] = [((r.component == "word2vec" and r.threads == chosen)
                        or (r.component == "sentence_transformer" and r.threads == st_best["threads"]))
                       for r in table.itertuples()]
    estimate = pd.DataFrame([
        {"component": "word2vec training (3 epochs)", "units": 3 * full_pairs, "units_per_second": probe_rate,
         "estimated_minutes": 3 * full_pairs / probe_rate / 60},
        {"component": "sentence encoding", "units": len(frame), "units_per_second": st_best["units_per_second"],
         "estimated_minutes": len(frame) / st_best["units_per_second"] / 60},
        {"component": "normalise and word-tokenise", "units": len(frame),
         "units_per_second": len(frame) / tokenise_seconds, "estimated_minutes": tokenise_seconds / 60}])
    table["torch"] = torch.__version__
    table["processor"] = platform.processor()
    save_result("text_benchmark", table, mode)
    save_result("text_runtime_estimate", estimate, mode)
    print(table.drop(columns=["torch", "processor"]).to_string(index=False))
    print(estimate.to_string(index=False))
    print(f"Frozen profile: word2vec {chosen} thread(s), sentence encoding {st_best['threads']} thread(s)")


def run_vector_sections(section, mode="full"):
    frame = load_development(mode)
    log_progress(mode, f"Section {section}: normalising and tokenising {len(frame):,} reviews")
    tokens = word_tokens([normalize(t) for t in frame.text])
    if section in ("5.6", "all"):
        build_vectors(frame, tokens, mode)
    if section in ("5.7", "all"):
        build_sentence_transformer(frame, tokens, mode)


def verify_vectors(mode="full"):
    """Recompute sizes and sparsity, check saved comparisons. Trains and encodes nothing."""
    failures = []
    results, folder = results_dir(mode), phase_dir(mode)
    names = ("text_w2v_training", "text_w2v_neighbours", "text_repr_describe", "text_repr_cosines",
             "text_repr_tsne", "text_repr_sample", "text_st_encoding", "text_st_cluster",
             "text_st_contingency", "text_st_cv", "text_st_examples")
    missing = [n for n in names if not (results / f"{n}.csv").is_file()]
    _report(f"all {len(names)} result files exist {missing if missing else ''}", not missing, failures)
    if missing:
        return failures
    manifest = json.loads((folder / "vector_manifest.json").read_text())
    for stage, entry in manifest.items():
        paths = [(results / f) if (results / f).is_file() else folder / f for f in entry["files"]]
        _report(f"stage {stage}: saved files match the manifest",
                all(p.is_file() and _file_sha256(p) == entry["files"][p.name] for p in paths), failures)
    frame = load_development(mode)
    streams = remove_words(word_tokens([normalize(t) for t in frame.text]), frozenset())
    saved = pd.read_csv(results / "text_repr_describe.csv").set_index("representation")
    for name in REPRESENTATIONS:
        matrix = np.load(folder / "docvec_w2v_full.npy") if name == "word2vec" else sparse_matrix(name, streams)[1]
        values, empty = matrix_statistics(matrix)
        _report(f"{name}: dimension, sparsity and zero rows recomputed",
                values["dimension"] == saved.dimension[name] and np.isclose(values["sparsity"], saved.sparsity[name])
                and int(empty.sum()) == saved.n_zero_dev[name], failures)
    cosines = pd.read_csv(results / "text_repr_cosines.csv")
    gap = {n: p[p.pair_type != "different"].cosine.mean() - p[p.pair_type == "different"].cosine.mean()
           for n, p in cosines.groupby("representation")}
    _report("cosine gaps match the saved pairs", all(np.isclose(gap[n], saved.cos_gap[n]) for n in gap), failures)
    cv = pd.read_csv(results / "text_st_cv.csv")
    _report("linear SVM has 5 finite folds per representation",
            len(cv) == 10 and bool(cv.f1_macro.between(0, 1).all()), failures)
    contingency = pd.read_csv(results / "text_st_contingency.csv").groupby("representation")["count"].sum()
    n_sample = len(pd.read_csv(results / "text_repr_sample.csv"))
    _report("cluster tables cover the common sample", bool((contingency == n_sample).all()), failures)
    if mode == "full":
        history = pd.read_csv(results / "text_w2v_training.csv")
        _report("word2vec finished all epochs", history.epoch.tolist() == list(range(1, W2V["epochs"] + 1)), failures)
        _report("word2vec used the frozen thread profile",
                bool((history.threads == chosen_threads("word2vec", mode)).all()), failures)
        check_notebook("04_preprocessing_text.ipynb", failures)
    return failures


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
        check_notebook("03_EDA_text.ipynb", failures)
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.text")
    parser.add_argument("command", choices=["verify", "bench", "run"])
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--section", choices=["5.1", "5.2-5.3", "5.4-5.5", "5.6-5.7", "5.6", "5.7", "all"], default="5.1")
    arguments = parser.parse_args(argv)
    if arguments.command == "bench":
        benchmark(arguments.mode)
        return 0
    if arguments.command == "run":
        if arguments.section not in ("5.6", "5.7", "all"):
            parser.error("run needs --section 5.6, 5.7 or all")
        run_vector_sections(arguments.section, arguments.mode)
        return 0
    checks = {"5.1": verify_eda, "5.2-5.3": verify_pipeline, "5.4-5.5": verify_lexical,
              "5.6-5.7": verify_vectors}
    if arguments.section not in checks:
        parser.error("verify needs --section 5.1, 5.2-5.3, 5.4-5.5 or 5.6-5.7")
    return 1 if checks[arguments.section](arguments.mode) else 0


if __name__ == "__main__":
    sys.exit(main())
