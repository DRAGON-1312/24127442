"""Targeted checks for Section 5.1. Run: python -m unittest tests.test_text_eda"""
import unittest

import numpy as np
import pandas as pd

from src import text


class TextEdaTests(unittest.TestCase):
    def test_html_step(self):
        self.assertEqual(text.s2_html(text.s1_lower("A<br /><BR/>b")).split(), ["a", "b"])
        self.assertEqual(text.s2_html("x &lt;br /&gt; y").split(), ["x", "y"])
        self.assertIn("<3", text.s2_html("i give it <3 stars"))

    def test_mann_whitney_convention(self):
        frame = pd.DataFrame({"label": [1] * 4 + [0] * 3,
                              "words": [5, 6, 7, 3, 1, 3, 4], "chars": [9, 8, 7, 6, 1, 2, 3]})
        table = text.length_tests(frame).set_index("measure")
        x, y = np.array([5, 6, 7, 3]), np.array([1, 3, 4])
        expected = sum((a > b) + 0.5 * (a == b) for a in x for b in y)
        self.assertEqual(table.loc["words", "U1"], expected)
        self.assertEqual(table.loc["chars", "r_rb"], 1.0)  # every positive value is larger

    def test_ranking_ties_and_stop_words(self):
        counts = text.class_counts([["b", "a", "the", "b", "a"], ["c"]], [0, 1], {"the"})
        table = text.top_words(counts)
        self.assertEqual(table.loc[table.label == 0, "token"].tolist(), ["a", "b"])
        self.assertEqual(table.loc[table.label == 0, "rel_freq"].tolist(), [0.5, 0.5])

    def test_fixed_size_ttr(self):
        tokens = [["a", "b"], ["a", "c"], ["d", "d"], ["d", "d"]]
        table = text.type_token_ratios(tokens, [0, 0, 1, 1], size=4, repeats=3)
        fixed = table[table.scope == "fixed_size"].set_index("label")
        self.assertEqual(fixed.loc[0, "ttr"], 0.75)
        self.assertEqual(fixed.loc[1, "ttr"], 0.25)
        pd.testing.assert_frame_equal(table, text.type_token_ratios(tokens, [0, 0, 1, 1], size=4, repeats=3))

    def test_zipf_recovers_exact_power_law(self):
        counts = {f"w{r:02d}": 2520 // r for r in range(1, 11)}  # exact integers: f = 2520 / r
        row = text.zipf_fit(counts)[0].iloc[0]
        self.assertAlmostEqual(row.slope, -1.0, places=10)
        self.assertAlmostEqual(row.r2, 1.0, places=10)

    def test_tokens_from_pinned_resources(self):
        text.ensure_nltk_resources()
        self.assertEqual(text.eda_tokens("It isn't GOOD,<br />8/10!"), ["it", "is", "good"])
        self.assertTrue({"no", "not", "the"} <= text.english_stopwords())

    def test_development_only(self):
        opened = []

        def hook(event, arguments):
            if event == "open" and "imdb_" in str(arguments[0]):
                opened.append(str(arguments[0]))

        import sys
        sys.addaudithook(hook)
        frame = text.load_development("smoke")
        self.assertEqual(len(frame), text.SMOKE_DOCS)
        self.assertFalse([p for p in opened if "holdout" in p or p.endswith("test.csv")])
        self.assertTrue(frame.source_row_id.is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
