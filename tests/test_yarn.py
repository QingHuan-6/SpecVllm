import unittest

import torch
from transformers import Qwen3Config
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from nanovllm.layers.rotary_embedding import RotaryEmbedding, YarnScaling


class YarnTest(unittest.TestCase):
    def test_qwen3_rotation_coefficients_at_long_positions(self):
        scaling = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        config = Qwen3Config(rope_scaling=scaling, rope_theta=1000000.0, head_dim=128,
                             max_position_embeddings=131072)
        reference, multiplier = ROPE_INIT_FUNCTIONS["yarn"](config, torch.device("cpu"))
        yarn = YarnScaling.from_config(scaling, config.max_position_embeddings)
        embedding = RotaryEmbedding(128, 128, 40960, 1000000.0, yarn)
        indices = torch.tensor([0, 1, 32767, 32768, 40959])
        phases = indices.float().unsqueeze(-1) * reference
        expected = torch.cat((phases.cos(), phases.sin()), dim=-1) * multiplier
        torch.testing.assert_close(embedding.cos_sin_cache[indices, 0], expected)


if __name__ == "__main__":
    unittest.main()
