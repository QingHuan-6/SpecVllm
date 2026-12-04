import unittest

import torch

from nanovllm.engine.speculative import SpeculativeSample, verify_greedy, verify_sample


class SpeculativeSamplerTest(unittest.TestCase):
    def test_greedy_stops_at_first_difference(self):
        target = torch.tensor([[0, 5], [5, 0], [0, 5]])
        self.assertEqual(verify_greedy(target, torch.tensor([1, 1])), SpeculativeSample([1, 0], 1))

    def test_stochastic_accepts_all_and_samples_bonus(self):
        target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(
            verify_sample(target, target[:-1], torch.tensor([0, 1])),
            SpeculativeSample([0, 1, 0], 2),
        )

    def test_stochastic_discards_suffix_after_rejection(self):
        target = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        draft = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        self.assertEqual(verify_sample(target, draft, torch.tensor([0, 1, 1])), SpeculativeSample([0, 0], 1))

    def test_first_token_matches_target_distribution(self):
        target = torch.tensor([[0.15, 0.35, 0.50], [0.0, 1.0, 0.0]])
        draft = torch.tensor([[0.70, 0.20, 0.10]])
        generator = torch.Generator().manual_seed(29)
        proposals = torch.multinomial(draft[0], 4000, replacement=True, generator=generator)
        counts = torch.zeros(3)
        for proposal in proposals:
            result = verify_sample(target, draft, proposal.view(1), generator)
            counts[result.token_ids[0]] += 1
        torch.testing.assert_close(counts / counts.sum(), target[0], atol=0.025, rtol=0.0)

    def test_deterministic_ngram_draft_preserves_target_distribution(self):
        target = torch.tensor([[0.15, 0.35, 0.50], [1.0, 0.0, 0.0]])
        generator = torch.Generator().manual_seed(31)
        proposal = torch.tensor([0])
        counts = torch.zeros(3)
        for _ in range(4000):
            result = verify_sample(target, None, proposal, generator)
            counts[result.token_ids[0]] += 1
        torch.testing.assert_close(counts / counts.sum(), target[0], atol=0.025, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
