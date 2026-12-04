import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.speculative_decoder import SpeculativeDecoder
from nanovllm.sampling_params import SamplingParams


class FakeRunner:
    def __init__(self, predict, num_blocks=16):
        self.predict = predict
        self.config = SimpleNamespace(
            num_kvcache_blocks=num_blocks, kvcache_block_size=4, max_model_len=64,
            max_num_batched_tokens=16, max_num_seqs=4, eos=3, scheduling_policy="prefill",
        )
        self.verification_batches = []

    def run_prefill_logits(self, seqs, *, all_positions=False):
        offsets = []
        for seq in seqs:
            positions = range(seq.num_cached_tokens, seq.num_cached_tokens + seq.num_scheduled_tokens)
            offsets.extend(positions if all_positions else [positions[-1]])
        if all_positions:
            self.verification_batches.append(len(seqs))
        return torch.nn.functional.one_hot(torch.tensor([self.predict(i) for i in offsets]), 8)

    def run(self, seqs, is_prefill):
        return [self.predict(len(seq) - 1) for seq in seqs]

    def run_decode_logits(self, seqs):
        return torch.nn.functional.one_hot(torch.tensor(self.run(seqs, False)), 8)

    def run_verification_logits(self, seqs):
        return self.run_prefill_logits(seqs, all_positions=True)


class SpeculativeDecoderTest(unittest.TestCase):
    def prepare(self, target, num_seqs=1):
        scheduler = Scheduler(target.config)
        sequences = [
            Sequence([6, 6, 7], SamplingParams(temperature=0, max_tokens=8))
            for _ in range(num_seqs)
        ]
        for seq in sequences:
            scheduler.add(seq)
        scheduled, prefill = scheduler.schedule()
        self.assertTrue(prefill)
        scheduler.postprocess(scheduled, target.run(scheduled, prefill), prefill)
        return scheduler, sequences

    def decode(self, decoder, scheduler, target):
        scheduled, prefill = scheduler.schedule()
        self.assertFalse(prefill)
        return decoder.decode(scheduled, target, scheduler)

    def test_batch_verifies_once_and_discards_rejected_suffix(self):
        with patch.object(Sequence, "block_size", 4):
            target = FakeRunner(lambda pos: max(pos - 2, 0))
            drafter = FakeRunner(lambda pos: 5 if pos == 4 else max(pos - 2, 0))
            decoder = SpeculativeDecoder(drafter, num_speculative_tokens=3)
            scheduler, sequences = self.prepare(target, num_seqs=2)

            self.assertEqual(self.decode(decoder, scheduler, target), 4)
            self.assertEqual(target.verification_batches, [2])
            self.assertEqual(decoder.stats.proposed_tokens, 6)
            self.assertEqual(decoder.stats.accepted_tokens, 2)
            for seq in sequences:
                self.assertEqual(seq.completion_token_ids, [0, 1, 2])
                self.assertEqual(seq.num_cached_tokens, 5)
                self.assertEqual(decoder.states[seq.seq_id].token_ids, seq.token_ids)

            self.assertEqual(self.decode(decoder, scheduler, target), 2)
            self.assertTrue(all(seq.is_finished for seq in sequences))
            self.assertTrue(all(seq.completion_token_ids == [0, 1, 2, 3] for seq in sequences))
            self.assertFalse(decoder.states)
            self.assertEqual(len(decoder.blocks.free_block_ids), drafter.config.num_kvcache_blocks)

    def test_no_extra_target_block_uses_autoregressive_step(self):
        with patch.object(Sequence, "block_size", 4):
            target = FakeRunner(lambda pos: 1, num_blocks=1)
            decoder = SpeculativeDecoder(FakeRunner(lambda pos: 1), num_speculative_tokens=3)
            scheduler, (seq,) = self.prepare(target)

            self.assertEqual(self.decode(decoder, scheduler, target), 1)
            self.assertEqual(decoder.stats.fallback_tokens, 1)
            self.assertEqual(seq.completion_token_ids, [1, 1])
            self.assertEqual(seq.num_cached_tokens, 4)
            self.assertFalse(decoder.states)

    def test_adaptive_fallback_can_resume_from_committed_draft_cache(self):
        with patch.object(Sequence, "block_size", 4):
            target = FakeRunner(lambda pos: 1)
            decoder = SpeculativeDecoder(FakeRunner(lambda pos: 1), num_speculative_tokens=2, adaptive=True)
            scheduler, (seq,) = self.prepare(target)

            with patch.object(decoder.policy, "choose", side_effect=[2, 0, 2]):
                self.assertEqual(self.decode(decoder, scheduler, target), 3)
                retained = decoder.states[seq.seq_id].num_cached_tokens
                self.assertEqual(self.decode(decoder, scheduler, target), 1)
                self.assertEqual(decoder.states[seq.seq_id].num_cached_tokens, retained)
                self.assertEqual(decoder.states[seq.seq_id].token_ids, seq.token_ids)
                self.assertEqual(self.decode(decoder, scheduler, target), 3)

            self.assertTrue(seq.is_finished)
            self.assertEqual(seq.completion_token_ids, [1] * 8)
            self.assertEqual(decoder.stats.disabled_rounds, 1)
            self.assertFalse(decoder.states)

    def test_ngram_proposes_without_a_draft_model(self):
        with patch.object(Sequence, "block_size", 4):
            target = FakeRunner(lambda pos: 1)
            decoder = SpeculativeDecoder(None, num_speculative_tokens=3)
            scheduler = Scheduler(target.config)
            seq = Sequence([1] * 5, SamplingParams(temperature=0, max_tokens=8))
            scheduler.add(seq)
            scheduled, prefill = scheduler.schedule()
            scheduler.postprocess(scheduled, target.run(scheduled, prefill), prefill)

            self.assertEqual(self.decode(decoder, scheduler, target), 2)
            self.assertEqual(decoder.stats.proposed_tokens, 1)
            self.assertEqual(decoder.stats.accepted_tokens, 1)
            self.assertEqual(seq.completion_token_ids, [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
