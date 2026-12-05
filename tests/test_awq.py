from importlib.util import find_spec
import unittest

import torch
from torch import nn

from nanovllm.layers.quantized_linear import AWQConfig, AWQWeights


@unittest.skipUnless(torch.cuda.is_available() and find_spec("vllm"), "CUDA and vLLM required")
class AWQTest(unittest.TestCase):
    def test_packed_projections_match_dequantized_gemm(self):
        generator = torch.Generator(device="cuda").manual_seed(123)
        linear = nn.Module()
        linear.tp_size = 1
        old_dtype = torch.get_default_dtype()
        old_device = torch.get_default_device()
        try:
            torch.set_default_dtype(torch.float16)
            torch.set_default_device("cuda")
            awq = AWQWeights(linear, AWQConfig(32), 128, 96)
        finally:
            torch.set_default_device(old_device)
            torch.set_default_dtype(old_dtype)

        awq.set_partitions((64, 32))
        weights = torch.randint(0, 16, (128, 96), device="cuda", generator=generator)
        zeros = torch.randint(0, 16, (4, 96), device="cuda", generator=generator)
        scales = (torch.rand((4, 96), device="cuda", generator=generator) / 32).half()
        shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device="cuda")
        for target, source in ((linear.qweight, weights), (linear.qzeros, zeros), (linear.scales, scales)):
            if target.dtype == torch.int32:
                source = (source.reshape(source.shape[0], -1, 8) << shifts).sum(-1).int()
            span = 8 if target.dtype == torch.int32 else 64
            awq.load_weight(target, source[:, :span], 0)
            awq.load_weight(target, source[:, span:], 1)

        dense = ((weights - zeros.repeat_interleave(32, dim=0)) * scales.repeat_interleave(32, dim=0)).half()
        for rows in (3, 256):
            with self.subTest(rows=rows):
                x = torch.randn((rows, 128), device="cuda", dtype=torch.float16, generator=generator)
                torch.testing.assert_close(awq.project(linear, x, None), x @ dense, atol=0.008, rtol=0.006)


if __name__ == "__main__":
    unittest.main()
