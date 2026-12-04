import unittest
from math import ceil
from unittest.mock import patch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


class SpeculativeCacheTest(unittest.TestCase):
    def test_rollback_releases_only_unused_reserved_blocks(self):
        with patch.object(Sequence, "block_size", 4):
            seq = Sequence([1, 2, 3, 4, 5])
            manager = BlockManager(num_blocks=4, block_size=4)
            manager.allocate(seq, num_cached_blocks=0)
            seq.num_scheduled_tokens = 4
            manager.hash_blocks(seq)
            seq.num_scheduled_tokens = 0
            seq.num_cached_tokens = 4
            original_blocks = list(seq.block_table)
            prefix_hashes = dict(manager.hash_to_block_id)

            self.assertTrue(manager.reserve(seq, token_count=15))
            self.assertEqual(len(seq.block_table), ceil(15 / 4))
            self.assertEqual(len(manager.free_block_ids), 0)
            self.assertEqual(manager.hash_to_block_id, prefix_hashes)

            manager.trim_reserved(seq, token_count=6)
            self.assertEqual(seq.block_table, original_blocks)
            self.assertEqual(len(manager.free_block_ids), 2)
            self.assertEqual(manager.hash_to_block_id, prefix_hashes)
            with self.assertRaises(ValueError):
                manager.trim_reserved(seq, token_count=3)

            manager.deallocate(seq)
            self.assertEqual(len(manager.free_block_ids), 4)

    def test_reservation_failure_preserves_block_table(self):
        with patch.object(Sequence, "block_size", 4):
            seq = Sequence([1, 2, 3, 4, 5])
            manager = BlockManager(num_blocks=3, block_size=4)
            manager.allocate(seq, num_cached_blocks=0)
            blocks = list(seq.block_table)
            free_blocks = list(manager.free_block_ids)
            self.assertFalse(manager.reserve(seq, token_count=13))
            self.assertEqual(seq.block_table, blocks)
            self.assertEqual(list(manager.free_block_ids), free_blocks)


if __name__ == "__main__":
    unittest.main()
