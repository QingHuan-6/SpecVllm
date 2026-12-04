import unittest

import torch

from nanovllm.engine.speculative_tree import TokenTree, sample_tree


class SpeculativeTreeTest(unittest.TestCase):
    def test_branch_attention_uses_only_ancestors(self):
        tree = TokenTree.build(0, [[1, 2], [1, 3], [4]], max_nodes=8)
        self.assertEqual(tree.parents, [-1, 0, 1, 1, 0])
        self.assertEqual(tree.depths, [0, 1, 2, 2, 1])
        self.assertEqual(tree.attention_mask(2)[3].tolist(), [True, True, True, True, False, True, False])

    def test_greedy_follows_selected_branch_and_caches_only_visited_nodes(self):
        tree = TokenTree.build(0, [[1, 2], [1, 3], [4]], max_nodes=8)
        logits = torch.nn.functional.one_hot(torch.tensor([1, 3, 0, 2, 0]), 5)
        sample = sample_tree(tree, logits, temperature=0)
        self.assertEqual(sample.token_ids, [1, 3, 2])
        self.assertEqual(sample.cache_nodes, [0, 1, 3])
        self.assertEqual(sample.accepted_tokens, 2)

    def test_sampling_uses_the_target_distribution_in_and_outside_the_tree(self):
        tree = TokenTree.build(0, [[1], [2]], max_nodes=8)
        expected = torch.tensor([0.15, 0.35, 0.50])
        logits = torch.stack((expected.log(), expected.log(), expected.log()))
        generator = torch.Generator().manual_seed(47)
        counts = torch.zeros(3)
        for _ in range(4000):
            sample = sample_tree(tree, logits, temperature=1, generator=generator)
            counts[sample.token_ids[0]] += 1
        torch.testing.assert_close(counts / counts.sum(), expected, atol=0.025, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
