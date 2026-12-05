import unittest

import torch

from nanovllm.layers.sparse_kv import quest_pages, summarize_pages, window_table


class SparseKVTest(unittest.TestCase):
    def test_window_retains_first_and_most_recent_pages(self):
        self.assertEqual(window_table([7, 1, 4, 8, 5], 3), [7, 8, 5])
        self.assertEqual(window_table([8, 2], 3), [8, 2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_quest_uses_page_bounds_and_keeps_ragged_tail(self):
        keys = torch.zeros((6, 32, 2, 16), device="cuda")
        keys[3, :, :, 0] = 50
        keys[1, :, :, 0] = -40
        bounds = torch.full((2, 6, 2, 16), float("nan"), device="cuda")
        end_slots = torch.tensor([31, 63, 95, 127, 159, -1, 166], device="cuda", dtype=torch.int32)
        summarize_pages(keys, end_slots, bounds[0], bounds[1])
        self.assertTrue(torch.all(bounds[:, 5].isnan()))

        query = torch.zeros((2, 4, 16), device="cuda")
        query[:, :, 0] = 1.0
        tables = torch.tensor([[0, 1, 3, 4, 5], [3, 5, -1, -1, -1]], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([133, 37], device="cuda", dtype=torch.int32)
        selection, retained = quest_pages(query, tables, lengths, bounds[0], bounds[1], 32, 3)
        self.assertEqual(selection.tolist(), [[0, 3, 5], [3, 5, -1]])
        self.assertEqual(retained.tolist(), [69, 37])
        full_table, full_lengths = quest_pages(query, tables, lengths, bounds[0], bounds[1], 32, 5)
        self.assertIs(full_table, tables)
        self.assertIs(full_lengths, lengths)


if __name__ == "__main__":
    unittest.main()
