"""Targeted checks for Sections 5.2-5.3. Run: python -m unittest tests.test_text_pipeline"""
import sys
import unittest
from collections import Counter

import nltk
import pandas as pd

from src import text


class NormalizationTests(unittest.TestCase):
    def test_design_examples(self):
        self.assertIn("rating_8", text.normalize("I give it 8/10!!"))
        self.assertIn("isn't", text.normalize("It isn't good"))
        self.assertNotIn("br", text.normalize("a<br />b<BR/>c &lt;br /&gt;d").split())
        kept = text.normalize("I'd give it <3 stars. Honestly great.<br />Next").split()
        self.assertTrue({"stars", "honestly"} <= set(kept))
        self.assertTrue({"b", "c"} <= set(text.normalize("a < b and c > d").split()))

    def test_rating_boundaries(self):
        accepted = {"8.5/10": "rating_8", "08/10": "rating_8", "7 / 10": "rating_7",
                    "0/10": "rating_0", "10/10": "rating_10", "a solid 7/10.": "a solid rating_7"}
        for source, expected in accepted.items():
            self.assertEqual(text.normalize(source), expected, source)
        for source in ("10.5/10", "11/10", "-3/10", "7/10/2005", "1/10th", "v2.7/10", "7/10.5", "7-8/10"):
            self.assertNotIn("rating_", text.normalize(source), source)

    def test_characters_and_social_markers(self):
        self.assertIn("n't", nltk_tokens("It isn’t good"))
        self.assertEqual(text.normalize("café"), "cafe")
        self.assertIn("#1", text.normalize_steps("the #1 movie")[3])
        self.assertIn("john@gmail.com", text.normalize_steps("john@gmail.com")[3])
        self.assertEqual(text.normalize("#oscars @bob see www.a.com http://b.org/x now"), "see now")
        self.assertEqual(text.normalize("'Great' acting, director's cut"), "great acting director's cut")
        self.assertRegex(text.normalize("© — 100% \"wow\"?! 中"), r"^[a-z0-9_' !?]*$")

    def test_empty_result_stops_with_row_ids(self):
        frame = pd.DataFrame({"source_row_id": [7, 9], "text": ["fine", "123 ..."], "label": [0, 1]})
        with self.assertRaisesRegex(ValueError, r"\[9\]"):
            text.normalization_report(frame)


def nltk_tokens(source):
    text.ensure_nltk_resources()
    return nltk.word_tokenize(text.normalize(source))


class TokenizationTests(unittest.TestCase):
    def test_paragraphs_and_sentences(self):
        self.assertEqual(text.split_paragraphs("A<br /><br />B. C"), ["A", "B. C"])
        text.ensure_nltk_resources()
        self.assertEqual(text.sentences("It Rocks!<BR/>&lt;br /&gt;See it. Now."),
                         ["It Rocks!", "See it.", "Now."])

    def test_oov_counts_tokens_and_types(self):
        self.assertEqual(text.oov_rates(Counter({"a": 3, "b": 1}), {"a"}), (0.25, 0.5))
        counts, lengths = text.profile(["ab b", "a"])
        self.assertEqual((counts[" "], counts["b"], lengths.tolist()), (1, 2, [4, 1]))

    def test_bpe_is_reproducible_and_counts_splits(self):
        corpus = ["low lower lowest"] * 5
        tokenizer, digest = text.train_bpe(corpus)
        self.assertEqual(digest, text.train_bpe(corpus)[1])
        self.assertIn("[UNK]", tokenizer.get_vocab())
        self.assertLessEqual(tokenizer.get_vocab_size(), text.BPE_VOCAB)
        documents, pre_tokens, split = text.bpe_encode(tokenizer, ["low zzz"])
        self.assertEqual(pre_tokens, 2)
        self.assertIn("[UNK]", documents[0])
        self.assertLessEqual(split, pre_tokens)

    def test_smoke_never_opens_the_holdout(self):
        opened = []

        def hook(event, arguments):
            if event == "open":
                name = str(arguments[0]).replace("\\", "/")
                if name.endswith(("imdb_holdout.csv", "/test.csv")):
                    opened.append(name)

        sys.addaudithook(hook)
        frame = text.load_development("smoke")
        stand_in = text.load_holdout_texts(frame, "smoke")
        self.assertEqual(len(stand_in), 500)
        self.assertFalse(set(stand_in) & set(frame.text))
        self.assertEqual(opened, [])


if __name__ == "__main__":
    unittest.main()
