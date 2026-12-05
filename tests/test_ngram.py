import unittest

from nanovllm.engine.ngram import NGramIndex, lookup_ngram, lookup_ngram_paths


class NGramTest(unittest.TestCase):
    def test_incremental_index_matches_scan_after_appends(self):
        ids = [1, 2, 3, 5, 1, 2, 3, 6, 1, 2, 3, 5, 1, 2, 3, 4, 1, 2, 3]
        index = NGramIndex()
        for end in (3, 4, 8, 11, 13, 19):
            expected = lookup_ngram_paths(ids[:end], 3, max_paths=4)
            self.assertEqual(index.lookup(ids[:end], 3, max_paths=4), expected)
    def test_prefers_longer_match(self):
        self.assertEqual(lookup_ngram([5, 1, 2, 7, 1, 2, 9, 5, 1, 2], 2), [7, 1])

    def test_no_history_match_returns_empty(self):
        self.assertEqual(lookup_ngram([1, 2, 3, 4], 2), [])


if __name__ == "__main__":
    unittest.main()
