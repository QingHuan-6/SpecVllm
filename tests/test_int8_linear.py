import unittest

import torch

from nanovllm.layers.int8_linear import dynamic_int8_linear
from nanovllm.layers.quantized_linear import quantize_weights


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Int8LinearTest(unittest.TestCase):
    def test_tensor_core_matmul_matches_integer_reference(self):
        rng = torch.Generator().manual_seed(17)
        weights = torch.randn((69, 84), generator=rng)
        weights[0].zero_()
        packed, column_scales = quantize_weights(weights, "cuda")
        for row_count in (1, 19):
            with self.subTest(rows=row_count):
                x = torch.randn((row_count, 84), generator=rng).to(torch.bfloat16)
                row_scales = (x.float().abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
                integer_rows = (x.float() / row_scales + 0.5).floor().clamp(-127, 127)
                integer_output = integer_rows @ packed.cpu().float().T
                expected = (integer_output * row_scales * column_scales.cpu().T).to(x.dtype)
                torch.testing.assert_close(dynamic_int8_linear(x.cuda(), packed, column_scales).cpu(),
                                           expected, atol=0.025, rtol=0.008)


if __name__ == "__main__":
    unittest.main()
