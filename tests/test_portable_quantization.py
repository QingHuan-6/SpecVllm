import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.layers.quantized_linear import AWQConfig, AWQWeights, ascend_int8_linear, unpack_awq
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding


class PortableQuantizationTest(unittest.TestCase):
    def test_cann_fusions_preserve_tensor_shapes(self):
        def rotary(x, cos, sin):
            self.assertEqual(cos.shape, (1, 3, 1, 8))
            first, second = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-second, first), dim=-1) * sin

        def rms(x, weight, epsilon):
            rstd = (x.square().mean(-1, keepdim=True) + epsilon).rsqrt()
            return x * rstd * weight, rstd

        def add_rms(x, residual, weight, epsilon):
            summed = x + residual
            return (*rms(summed, weight, epsilon), summed)

        def swiglu(x, dim):
            gate, up = x.chunk(2, dim=dim)
            return torch.nn.functional.silu(gate) * up

        fake = SimpleNamespace(npu_rotary_mul=rotary, npu_rms_norm=rms, npu_add_rms_norm=add_rms, npu_swiglu=swiglu)
        inp = torch.arange(48, dtype=torch.float32).reshape(3, 2, 8) / 16
        residual = torch.ones_like(inp)
        norm = RMSNorm(8, compiled=False, cann=True)
        embedding = RotaryEmbedding(8, 8, 16, 10000, compiled=False, cann=True)
        positions = torch.tensor([1, 4, 6])
        activation = SiluAndMul(compiled=False, cann=True)
        with patch.dict(sys.modules, {"torch_npu": fake}):
            expected = norm.add_rms_reference(inp, residual)
            for actual, value in zip(norm(inp, residual), expected, strict=True):
                torch.testing.assert_close(actual, value)
            for actual, value in zip(embedding(positions, inp, inp[:, :1]), embedding.rotate(positions, inp, inp[:, :1]), strict=True):
                torch.testing.assert_close(actual, value)
            torch.testing.assert_close(activation(inp), activation.activate(inp))

    def test_cann_awq_repacking_preserves_affine_dequantization(self):
        linear = torch.nn.Module()
        linear.tp_size = 1
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            awq = AWQWeights(linear, AWQConfig(64, cann=True), 128, 16)
        finally:
            torch.set_default_dtype(previous)
        shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int64)
        values = torch.arange(128 * 16).reshape(128, 16) % 16
        zeros = torch.arange(2 * 16).reshape(2, 16).mul(7) % 16
        linear.qweight.data.copy_((values.view(128, 2, 8) << shifts).sum(dim=-1).int())
        linear.qzeros.data.copy_((zeros.view(2, 2, 8) << shifts).sum(dim=-1).int())
        linear.scales.data.fill_(0.25)

        def convert(signed):
            self.assertTrue(signed.equal(values.int() - 8))
            return signed

        def gemm(rows, signed, scales, offsets, *, antiquant_group_size):
            self.assertEqual(antiquant_group_size, 64)
            dense = (signed + offsets.repeat_interleave(64, dim=0)) * scales.repeat_interleave(64, dim=0)
            return rows @ dense

        fake = SimpleNamespace(npu_convert_weight_to_int4pack=convert, npu_weight_quant_batchmatmul=gemm)
        inputs = torch.randn((2, 128), dtype=torch.float16)
        expected = inputs @ ((values - zeros.repeat_interleave(64, dim=0)) * 0.25).half()
        with patch.dict(sys.modules, {"torch_npu": fake}):
            awq.prepare_cann(linear)
            torch.testing.assert_close(awq.project(linear, inputs, None), expected, rtol=0, atol=0)

    def test_awq_group_layout_recovers_expected_weights(self):
        shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int64)
        values = torch.arange(32).reshape(4, 8) % 16
        zeros = torch.tensor([[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]])
        scales = torch.tensor([[0.5] * 8, [0.25] * 8], dtype=torch.float16)
        weights = (values << shifts).sum(-1, keepdim=True).to(torch.int32)
        packed_zeros = (zeros << shifts).sum(-1, keepdim=True).to(torch.int32)
        expected = (values - zeros.repeat_interleave(2, dim=0)) * scales.repeat_interleave(2, dim=0)
        torch.testing.assert_close(unpack_awq(weights, packed_zeros, scales, 2), expected)

    def test_cann_wrapper_supplies_transposed_weights_and_row_scales(self):
        inputs = torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3)
        weights = torch.arange(-6, 6, dtype=torch.int8).reshape(4, 3)
        scales = torch.tensor([[0.25], [0.5], [1.0], [2.0]])

        def dynamic_quant(rows):
            self.assertEqual(rows.shape, (4, 3))
            return rows.to(torch.int8), torch.tensor([0.5, 1.0, 2.0, 4.0])

        def quant_matmul(rows, weight, scale, *, pertoken_scale, output_dtype):
            self.assertEqual(weight.shape, (3, 4))
            self.assertEqual(scale.shape, (4,))
            self.assertEqual(pertoken_scale.shape, (4,))
            return ((rows.float() @ weight.float()) * scale * pertoken_scale[:, None]).to(output_dtype)

        fake_npu = SimpleNamespace(npu_dynamic_quant=dynamic_quant, npu_quant_matmul=quant_matmul)
        with patch.dict(sys.modules, {"torch_npu": fake_npu}):
            result = ascend_int8_linear(inputs, weights, scales, None)
        expected = ((inputs.float().view(4, 3) @ weights.float().T) * scales.flatten()
                    * torch.tensor([0.5, 1.0, 2.0, 4.0])[:, None]).reshape(2, 2, 4).bfloat16()
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
