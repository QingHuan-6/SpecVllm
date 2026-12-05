from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from nanovllm import LLM, SamplingParams
from nanovllm.utils.device import DeviceRuntime


class ReferenceEngineTest(unittest.TestCase):
    def test_checkpoint_to_speculative_output_with_portable_operators(self):
        torch.manual_seed(5)
        vocabulary = {"<bos>": 0, "<eos>": 1, "<unk>": 2}
        vocabulary.update({f"t{i}": i for i in range(3, 64)})
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<unk>")),
            bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
        )
        hf_config = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                bos_token_id=0, eos_token_id=1, max_position_embeddings=512, dtype=torch.float32)
        reference = Qwen3ForCausalLM(hf_config).eval()
        prompt = [4, 5, 6, 11, 14, 16, 19]
        expected = prompt.copy()
        with torch.inference_mode():
            for _ in range(10):
                logits = reference(torch.tensor([expected]), use_cache=False).logits
                expected.append(int(logits[0, -1].argmax()))

        # CPU 验证正常入口、分块、提交和回收，不需要驱动或真实显存统计。
        metrics = SimpleNamespace(
            synchronize=lambda: None, empty_cache=lambda: None, reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0, memory_allocated=lambda: 0, mem_get_info=lambda: (2**20, 2**20),
        )
        runtime = DeviceRuntime(torch.device("cpu"), metrics, "gloo")
        with TemporaryDirectory() as directory:
            model = Path(directory)
            reference.save_pretrained(model)
            tokenizer.save_pretrained(model)
            with (patch("nanovllm.engine.model_runner.open_device", return_value=runtime),
                  patch("torch.distributed.init_process_group"), patch("torch.distributed.destroy_process_group"),
                  patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.get_world_size", return_value=1)):
                engine = LLM(str(model), backend="ascend", draft_model=str(model), num_speculative_tokens=3,
                             max_model_len=32, max_num_seqs=4, max_num_batched_tokens=4, max_kv_cache_blocks=4)
                try:
                    sampling = SamplingParams(max_tokens=10, temperature=0, ignore_eos=True)
                    output = engine.generate([prompt], sampling, use_tqdm=False)[0]
                    self.assertEqual(output["token_ids"], expected[len(prompt):])
                    self.assertGreater(engine.speculative_decoder.stats.verified_requests, 0)
                finally:
                    engine.exit()


if __name__ == "__main__":
    unittest.main()
