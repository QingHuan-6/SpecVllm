import unittest

import torch
import torch.nn.functional as F

from nanovllm.layers.fused import qk_norm_rope, silu_and_mul
from nanovllm.layers.rotary_embedding import apply_rotary_emb, RotaryEmbedding


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedTest(unittest.TestCase):
    def test_qk_and_cache_match_unfused_projection(self):
        rng = torch.Generator(device="cuda").manual_seed(73)
        dim = 128
        positions = torch.tensor([0, 8, 16], device="cuda")
        slots = torch.tensor([3, -1, 2], dtype=torch.int32, device="cuda")
        rope = RotaryEmbedding(dim, dim, 17, 1000000.0).cuda()
        cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                qkv = torch.randn((3, 8, dim), device="cuda", dtype=dtype, generator=rng)
                q, k, v = qkv.split((4, 2, 2), dim=1)
                q_norm = torch.rand((dim,), device="cuda", dtype=dtype, generator=rng)
                k_norm = torch.rand((dim,), device="cuda", dtype=dtype, generator=rng)
                cache = torch.zeros((2, 4, 2, dim), dtype=dtype, device="cuda")

                def reference(x, weight):
                    data = x.float()
                    normalized = data * (data.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
                    return apply_rotary_emb(normalized.to(dtype) * weight, cos, sin)

                expected_q, expected_k = reference(q, q_norm), reference(k, k_norm)
                q_out, k_out = qk_norm_rope(q, k, v, q_norm, k_norm, positions, rope.cos_sin_cache,
                                           1e-6, (cache[0], cache[1], slots))
                torch.testing.assert_close(q_out, expected_q, atol=0.003, rtol=0.004)
                torch.testing.assert_close(k_out, expected_k, atol=0.003, rtol=0.004)
                torch.testing.assert_close(cache[0, [3, 2]], k_out[[0, 2]], atol=0, rtol=0)
                torch.testing.assert_close(cache[1, [3, 2]], v[[0, 2]], atol=0, rtol=0)
                self.assertEqual(cache[:, :2].count_nonzero().item(), 0)

    def test_mlp_activation_handles_partial_tiles(self):
        inputs = torch.linspace(-5, 5, 3 * 2240, dtype=torch.bfloat16, device="cuda").reshape(3, -1)
        gates, up = inputs.chunk(2, dim=-1)
        torch.testing.assert_close(silu_and_mul(inputs), F.silu(gates) * up, atol=0.006, rtol=0.008)


if __name__ == "__main__":
    unittest.main()
