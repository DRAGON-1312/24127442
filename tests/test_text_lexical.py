"""Targeted checks for Sections 5.4-5.5. Run: python -m unittest tests.test_text_lexical"""
import unittest

import numpy as np
import pandas as pd

from src import text


class StopWordTests(unittest.TestCase):
    def test_contraction_table(self):
        sets = text.stopword_sets()
        self.assertTrue({"n't", "'s", "wo", "sha"} <= sets["nltk"])
        self.assertFalse({"could", "would", "might", "must", "need"} & sets["nltk"])
        table = {"this isn't good": ("n't good", "good"), "not bad": ("not bad", "bad"),
                 "can't": ("ca n't", "ca"), "won't": ("n't", ""), "shan't": ("n't", ""), "cannot": ("not", "")}
        tokens = text.word_tokens(list(table))
        self.assertEqual(text.remove_words(tokens, sets["nltk_keep_neg"]), [v[0] for v in table.values()])
        self.assertEqual(text.remove_words(tokens, sets["nltk"]), [v[1] for v in table.values()])

    def test_vectorizer_keeps_every_token(self):
        vectorizer = text.make_model("nb")["vectorizer"].set_params(min_df=1)
        matrix = vectorizer.fit_transform(["it is n't good rating_8 ! a"])
        self.assertEqual(set(vectorizer.vocabulary_), {"!", "a", "good", "is", "it", "n't", "rating_8"})
        self.assertEqual(matrix.sum(), 7)

    def test_mi_of_kept_words_is_unchanged_by_removal(self):
        tokens = [["good", "the"], ["bad", "the"]] * 10
        labels = [1, 0] * 10
        mi = text.word_label_mi(tokens, labels).set_index("token").mi
        direct = text.word_label_mi([[w for w in d if w != "the"] for d in tokens], labels).set_index("token").mi
        np.testing.assert_allclose(mi.loc[direct.index], direct, atol=1e-12)
        self.assertAlmostEqual(mi["good"], np.log(2))
        self.assertAlmostEqual(mi["the"], 0.0)

    def test_folds_and_selection_rule(self):
        frame = text.load_development("smoke")
        folds = text.load_folds(frame)
        self.assertEqual((len(folds), len(set(folds))), (len(frame), 5))
        cv = pd.DataFrame([{"candidate": c, "model": "lr", "fold": f, "f1_macro": v}
                           for c, v in (("none", 0.80), ("nltk_keep_neg", 0.8865), ("nltk", 0.89))
                           for f in range(5)])
        table = text.select_candidate(cv, text.STOP_ORDER)
        self.assertEqual(table.accepted.tolist(), [False, True, True])
        self.assertEqual(table.candidate[table.selected].tolist(), ["nltk_keep_neg"])


class LexicalTests(unittest.TestCase):
    def test_stemmers_and_lemmatizer(self):
        f = text.lexical_functions()
        self.assertEqual((f["porter"]("news", "n"), f["porter"]("dying", "v")), ("new", "dy"))
        self.assertEqual((f["snowball"]("dying", "v"), f["snowball"]("generously", "r")), ("die", "generous"))
        for word, tag, lemma in (("was", "v", "be"), ("better", "a", "good"), ("films", "n", "film")):
            self.assertEqual(f["wordnet_pos"](word, tag), lemma)
        for method in f.values():
            for token in ("n't", "'s", "rating_8", "80s", "!"):
                self.assertEqual(method(token, "n"), token)

    def test_tags_align_with_tokens(self):
        tokens = text.word_tokens(["the films were running fast !", ""])
        tags = text.pos_tags(tokens)
        self.assertEqual([len(t) for t in tags], [len(d) for d in tokens])
        self.assertTrue(set(tags[0]) <= {"a", "n", "r", "v"})

    def test_collision_example(self):
        mapping = {"runs": "run", "running": "run"}
        pairs = {(w, "v"): 2 for w in ("run", "runs", "running", "ran")}
        summary = text.collision_tables(pairs, {"toy": lambda w, t: mapping.get(w, w)})[0].iloc[0]
        self.assertEqual((summary.collision_share, summary.reduction_rate), (0.75, 0.5))
        self.assertEqual(summary.share_tokens_changed, 0.5)


if __name__ == "__main__":
    unittest.main()
