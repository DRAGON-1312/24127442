"""Targeted checks for Sections 5.6-5.7. Run: python -m unittest tests.test_text_vectors"""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from src import text

SMALL = {"dim": 16, "batch": 64, "buffer": 512, "min_count": 1, "subsample": 1.0}


def toy_corpus(n=300):
    rng = np.random.default_rng(0)
    groups = (["cat", "dog", "pet", "fur"], ["car", "road", "wheel", "fuel"])
    return [list(rng.choice(groups[i % 2], 12)) for i in range(n)]


class Word2VecTests(unittest.TestCase):
    def test_pairs_stay_inside_a_review(self):
        centres, contexts = text.window_pairs(np.arange(6), np.array([0, 0, 0, 1, 1, 1]), window=5)
        self.assertEqual(len(centres), 12)
        self.assertTrue(all((a < 3) == (b < 3) and a != b for a, b in zip(centres, contexts)))

    def test_batches_cover_every_pair_once(self):
        documents = [np.arange(i * 10, i * 10 + 10) for i in range(30)]
        rngs = {n: text.stream_rng(n) for n in ("documents", "subsample", "pairs")}
        batches = list(text.pair_batches(documents, np.ones(300), rngs, batch=64, buffer=256, chunk=7))
        got = Counter((int(a), int(b)) for c, d, *_ in batches for a, b in zip(c, d))
        ids = np.concatenate(documents)
        a, b = text.window_pairs(ids, np.repeat(np.arange(30), 10))
        self.assertEqual(got, Counter(zip(a.tolist(), b.tolist())))
        self.assertTrue(all(len(c) <= 64 for c, *_ in batches))

    def test_subsampling_and_noise_distribution(self):
        counts = np.array([9000, 900, 100])
        keep = text.keep_probability(counts, 0.01)
        np.testing.assert_allclose(keep, [np.sqrt(0.01 / 0.9), np.sqrt(0.01 / 0.09), 1.0])
        draws = text.draw_negatives(text.negative_cdf(counts), 1_000_000, np.random.default_rng(1))
        expected = counts ** 0.75 / (counts ** 0.75).sum()
        np.testing.assert_allclose(np.bincount(draws, minlength=3) / 1e6, expected, atol=0.002)

    def test_deterministic_resumable_and_learns_structure(self):
        corpus = toy_corpus()
        first = text.train_word2vec(corpus, epochs=3, **SMALL)
        again = text.train_word2vec(corpus, epochs=3, **SMALL)
        np.testing.assert_array_equal(first["vectors"], again["vectors"])
        other = text.train_word2vec(corpus, epochs=3, seed=7, **SMALL)
        self.assertFalse(np.array_equal(first["vectors"], other["vectors"]))
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "w2v.pt"
            text.train_word2vec(corpus, epochs=3, stop_after=1, checkpoint=checkpoint, **SMALL)
            resumed = text.train_word2vec(corpus, epochs=3, checkpoint=checkpoint, **SMALL)
        np.testing.assert_array_equal(first["vectors"], resumed["vectors"])
        unit = text.normalize_rows(first["vectors"])
        index = {w: i for i, w in enumerate(first["words"])}
        self.assertGreater(unit[index["cat"]] @ unit[index["dog"]], unit[index["cat"]] @ unit[index["car"]])

    def test_document_vectors(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = text.document_vectors([["a", "b"], ["zzz"]], ["a", "b"], vectors)
        np.testing.assert_allclose(result, [[0.5, 0.5], [0.0, 0.0]])


class RepresentationTests(unittest.TestCase):
    def test_tfidf_formula_ngrams_and_zero_rows(self):
        streams = ["a b"] * 5 + ["a c"] * 5 + ["z"]
        vectorizer, matrix = text.sparse_matrix("tfidf_1_2", streams)
        self.assertEqual(set(vectorizer.vocabulary_), {"a", "b", "c", "a b", "a c"})
        self.assertAlmostEqual(vectorizer.idf_[vectorizer.vocabulary_["b"]], np.log(12 / 6) + 1)
        values, empty = text.matrix_statistics(matrix)
        self.assertEqual((values["dimension"], values["nnz"], int(empty.sum())), (5, 30, 1))
        self.assertAlmostEqual(values["sparsity"], 1 - 30 / 55)

    def test_pairs_are_distinct_and_typed(self):
        labels = np.array([0, 1] * 30)
        pairs = text.draw_pairs(labels, np.arange(60), np.random.default_rng(0),
                                (("same_neg", 50), ("same_pos", 50), ("different", 100)))
        self.assertFalse(pairs.duplicated(["i", "j"]).any())
        self.assertTrue((pairs.i < pairs.j).all())
        same = labels[pairs.i] == labels[pairs.j]
        np.testing.assert_array_equal(same, (pairs.pair_type != "different").to_numpy())
        np.testing.assert_allclose(text.pair_cosines(np.eye(60), pairs), 0)


class SentenceTransformerTests(unittest.TestCase):
    def test_pinned_model(self):
        model = text.load_st_model()
        long = "good film " * 400
        batch = text.st_encode(model, ["A fine film.", long])
        alone = text.st_encode(model, ["A fine film."])
        np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(batch[0], alone[0], atol=1e-5)
        lengths = text.wordpiece_lengths(model, ["A fine film.", long])
        self.assertEqual(lengths.tolist(), [len(model.tokenizer("A fine film.")["input_ids"]), 802])
        row = text.truncation_table(lengths, np.array([0, 1])).iloc[0]
        self.assertEqual((row.n_truncated, row.share_truncated), (1, 0.5))
        self.assertEqual(text.st_input("A<br />B  c!"), "A B c!")


if __name__ == "__main__":
    unittest.main()
