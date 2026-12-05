import unittest
from unittest.mock import patch

from nanovllm.utils.loader import load_mixed_awq


class MixedAwqLoaderTest(unittest.TestCase):
    def test_retained_layer_includes_its_normalization_parameters(self):
        names = [
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.1.input_layernorm.weight",
            "model.layers.1.post_attention_layernorm.weight",
            "model.layers.10.self_attn.q_proj.qweight",
            "model.embed_tokens.weight",
        ]
        loaded = {}

        def load(model, path, include):
            loaded[path] = [name for name in names if include(name)]

        with patch("nanovllm.utils.loader.load_model", side_effect=load):
            load_mixed_awq(None, "awq", "dense", (1,))
        self.assertEqual(loaded["dense"], names[:3])
        self.assertEqual(loaded["awq"], names[3:])


if __name__ == "__main__":
    unittest.main()
