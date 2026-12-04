import unittest

from nanovllm.engine.ngram import lookup_ngram


class NGramTest(unittest.TestCase):
    def test_prefers_longer_match(self):
        self.assertEqual(lookup_ngram([5, 1, 2, 7, 1, 2, 9, 5, 1, 2], 2), [7, 1])

    def test_no_history_match_returns_empty(self):
        self.assertEqual(lookup_ngram([1, 2, 3, 4], 2), [])


if __name__ == "__main__":
    unittest.main()
