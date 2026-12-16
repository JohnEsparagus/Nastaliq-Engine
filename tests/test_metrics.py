import unittest

from src.metrics import cer, levenshtein, wer


class TestLevenshtein(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(levenshtein("کیا", "کیا"), 0)

    def test_one_of_each_edit(self):
        self.assertEqual(levenshtein("abc", "abd"), 1)
        self.assertEqual(levenshtein("abc", "ab"), 1)
        self.assertEqual(levenshtein("ab", "abc"), 1)

    def test_empty(self):
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("abc", ""), 3)

    def test_classic(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)


class TestCER(unittest.TestCase):
    def test_perfect_and_empty(self):
        self.assertEqual(cer(["ab", "cd"], ["ab", "cd"]), 0.0)
        self.assertEqual(cer(["", ""], ["ab", "cd"]), 1.0)

    def test_weighted_by_reference_length(self):
        self.assertAlmostEqual(cer(["abcd", "x"], ["abcd", "y"]), 1 / 5)


class TestWER(unittest.TestCase):
    def test_word_edits(self):
        self.assertEqual(wer(["one three extra"], ["one two three"]), 2 / 3)

    def test_weighted_by_reference_words(self):
        self.assertEqual(wer(["one two three", "wrong"], ["one two three", "four"]), 1 / 4)

    def test_whitespace_and_empty_prediction(self):
        self.assertEqual(wer(["one  two"], ["one two"]), 0)
        self.assertEqual(wer([""], ["one two"]), 1)

    def test_insertions_can_exceed_one(self):
        self.assertEqual(wer(["one two three four"], ["one"]), 3)


if __name__ == "__main__":
    unittest.main()
