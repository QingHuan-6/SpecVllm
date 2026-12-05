import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.layers.quantized_linear import ascend_int8_linear, unpack_awq


class PortableQuantizationTest(unittest.TestCase):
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
