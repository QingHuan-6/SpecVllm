import unittest

import torch

try:
    import xgrammar
except ImportError:
    xgrammar = None

from nanovllm.engine.structured import conforming_prefix, mask_logits, mask_verification_logits


@unittest.skipIf(xgrammar is None, "xgrammar extra is unavailable")
class StructuredDecodingTest(unittest.TestCase):
    def setUp(self):
        tokens = ["{", "}", '"value"', ":", "1", "2", "<eos>", "x"]
        info = xgrammar.TokenizerInfo(tokens, stop_token_ids=[6])
        compiler = xgrammar.GrammarCompiler(info)
        schema = {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        }
        self.matcher = xgrammar.GrammarMatcher(compiler.compile_json_schema(schema))

    def test_masks_only_constrained_rows(self):
        logits = torch.zeros(2, 8)
        mask_logits(logits, [self.matcher, None])
        self.assertTrue(torch.isfinite(logits[0, 0]))
        self.assertFalse(torch.isfinite(logits[0, 7]))
        self.assertTrue(torch.isfinite(logits[1]).all())

    def test_verifier_masks_each_row_without_advancing_master_grammar(self):
        tokens = [0, 2, 3, 4, 1]
        logits = torch.zeros(len(tokens) + 1, 8)
        mask_verification_logits(logits, self.matcher, tokens)
        for row, token_id in enumerate(tokens):
            self.assertTrue(torch.isfinite(logits[row, token_id]))
        self.assertTrue(torch.isfinite(logits[-1, 6]))
        self.assertFalse(torch.isfinite(logits[-1, 0]))
        self.assertEqual(conforming_prefix(self.matcher, [0, 7, 2]), [0])
        self.assertTrue(self.matcher.accept_token(0))


if __name__ == "__main__":
    unittest.main()
