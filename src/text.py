"""Text helpers for the IMDb data (Design V3.6): Sections 5.1-5.3.

Everything is computed and fitted on the development split (the official training
set). The holdout is read by one function only, for the descriptive
out-of-vocabulary benchmark of Section 5.3. `python -m src.text verify
[--section 5.2-5.3]` recomputes development results and compares them with the
saved files; it never opens the holdout.
"""
import argparse
import hashlib
import html
import json
import os
import re
import sys
import unicodedata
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
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--section", choices=["5.1", "5.2-5.3"], default="5.1")
    arguments = parser.parse_args(argv)
    verify = verify_eda if arguments.section == "5.1" else verify_pipeline
    return 1 if verify(arguments.mode) else 0


if __name__ == "__main__":
    sys.exit(main())
