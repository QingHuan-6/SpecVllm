import unittest

import torch
import torch.nn.functional as F

from nanovllm.layers.quantized_kv import KV_STORAGE_DTYPES, paged_attention, read_quantized, storage_width, store_quantized


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class QuantizedKVTest(unittest.TestCase):
    def test_split_kernel_matches_dequantized_reference(self):
        heads, queries, dim, page = 2, 4, 128, 256
        block_table = torch.tensor([[2, 0], [1, 0], [0, 0]], dtype=torch.int32, device="cuda")
        cache_lengths = torch.tensor([263, 27, 0], dtype=torch.int32, device="cuda")
        q = torch.randn(6, queries, dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(page * 3, heads, dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        slots = torch.arange(page * 3, dtype=torch.int32, device="cuda")
        for cache_format, storage_dtype in KV_STORAGE_DTYPES.items():
            with self.subTest(cache_format=cache_format):
                shape = (3, page, heads, storage_width(dim, cache_format))
                key_cache = torch.empty(shape, device="cuda", dtype=storage_dtype)
                value_cache = torch.empty_like(key_cache)
                key_scale = torch.empty(shape[:-1], device="cuda")
                value_scale = torch.empty_like(key_scale)
                store_quantized(k, v, key_cache, value_cache, key_scale, value_scale, slots, cache_format)
                expected = torch.zeros_like(q)
                for row in range(4):
                    seq = row // 2
                    end = int(cache_lengths[seq]) - (1 - row % 2)
                    ids = torch.arange(end, device="cuda")
                    addressed = block_table[seq, ids // page].long() * page + ids % page
                    keys = read_quantized(key_cache, key_scale, addressed, cache_format, torch.float32)
                    values = read_quantized(value_cache, value_scale, addressed, cache_format, torch.float32)
                    out = F.scaled_dot_product_attention(
                        q[row].float().view(1, queries, 1, dim),
                        keys.transpose(0, 1)[None], values.transpose(0, 1)[None], enable_gqa=True,
                    )
                    expected[row] = out.view(queries, dim)
                for splits in (4, 16, 32):
                    with self.subTest(splits=splits):
                        actual = paged_attention(
                            q, key_cache, value_cache, key_scale, value_scale, block_table,
                            cache_lengths, query_len=2, scale=dim ** -0.5, cache_format=cache_format, splits=splits,
                        )
                        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.012)


if __name__ == "__main__":
    unittest.main()
