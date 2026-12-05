import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from nanovllm.engine.speculative_tree import TokenTree
from nanovllm.layers.reference_attention import CannPagedAttention, ReferenceAttention
from nanovllm.utils.context import TreeContext, reset_context, set_context


class ReferenceAttentionTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(82)
        self.attention = ReferenceAttention(4, 8, 8**-0.5, 2)
        self.attention.k_cache = torch.zeros(4, 4, 2, 8)
        self.attention.v_cache = torch.zeros_like(self.attention.k_cache)
        self.addCleanup(reset_context)

    def random(self, tokens):
        q = torch.randn(tokens, 4, 8, generator=self.gen)
        k = torch.randn(tokens, 2, 8, generator=self.gen)
        v = torch.randn(tokens, 2, 8, generator=self.gen)
        return q, k, v

    def expected(self, q, k, v, mask):
        result = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.repeat_interleave(2, dim=1).transpose(0, 1),
            v.repeat_interleave(2, dim=1).transpose(0, 1), attn_mask=mask,
        )
        return result.transpose(0, 1)

    def test_chunked_prefill_and_verification_read_physical_pages(self):
        q, k, v = self.random(7)
        table = torch.tensor([[3, 1]], dtype=torch.int32)
        set_context(True, torch.tensor([0, 4]), torch.tensor([0, 4]), slot_mapping=torch.arange(12, 16))
        torch.testing.assert_close(self.attention(q[:4], k[:4], v[:4]),
                                   self.expected(q[:4], k[:4], v[:4], torch.ones(4, 4).bool().tril()))
        set_context(True, torch.tensor([0, 1]), torch.tensor([0, 5]), slot_mapping=torch.tensor([4]), block_tables=table)
        torch.testing.assert_close(self.attention(q[4:5], k[4:5], v[4:5]),
                                   self.expected(q[4:5], k[:5], v[:5], torch.ones(1, 5).bool()))
        set_context(False, slot_mapping=torch.tensor([5, 6]), context_lens=torch.tensor([7]),
                    block_tables=table, decode_query_len=2)
        mask = torch.arange(7)[None, :] <= torch.tensor([5, 6])[:, None]
        torch.testing.assert_close(self.attention(q[5:], k[5:], v[5:]), self.expected(q[5:], k, v, mask))

    def test_tree_does_not_write_unselected_branches(self):
        _, prefix_k, prefix_v = self.random(3)
        self.attention.write_cache(prefix_k, prefix_v, torch.tensor([8, 9, 10]))
        tree = TokenTree.build(4, [[5], [6]], max_nodes=3)
        context = TreeContext(torch.tensor([2]), 3, tree.attention_mask(3))
        q, k, v = self.random(len(tree.token_ids))
        set_context(False, tree=context)
        before = self.attention.k_cache.clone()
        torch.testing.assert_close(
            self.attention(q, k, v), self.expected(q, torch.cat((prefix_k, k)), torch.cat((prefix_v, v)), context.mask),
        )
        self.assertTrue(self.attention.k_cache.equal(before))
        keys, values, write_back = context.updates[0]
        write_back(keys[[0, 2]], values[[0, 2]], torch.tensor([11, 12]))
        torch.testing.assert_close(self.attention.k_cache.flatten(0, 1)[[11, 12]], k[[0, 2]])

    def test_cann_paged_decode_uses_existing_cache_storage(self):
        q, k, v = self.random(5)
        cann = CannPagedAttention(4, 8, 8**-0.5, 2)
        cann.k_cache, cann.v_cache = self.attention.k_cache, self.attention.v_cache
        cann.write_cache(k, v, torch.tensor([12, 13, 14, 15, 0]))
        tables = torch.tensor([[3, 0], [3, -1]], dtype=torch.int32)

        def kernel(query, keys, values, **kwargs):
            self.assertEqual(query.shape, (2, 1, 32))
            self.assertEqual(keys.shape, (4, 4, 16))
            self.assertEqual(keys.data_ptr(), cann.k_cache.data_ptr())
            self.assertEqual(values.data_ptr(), cann.v_cache.data_ptr())
            self.assertEqual(kwargs["actual_seq_lengths"], [5, 4])
            self.assertEqual(kwargs["num_key_value_heads"], 2)
            self.assertEqual(kwargs["block_table"].tolist(), [[3, 0], [3, 0]])
            return query

        stub = SimpleNamespace(npu_incre_flash_attention=kernel)
        with patch.dict(sys.modules, {"torch_npu": stub}):
            self.assertTrue(cann.decode(q[:2], tables, torch.tensor([5, 4]), 1).equal(q[:2]))


if __name__ == "__main__":
    unittest.main()
