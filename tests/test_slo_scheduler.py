import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.slo_policy import SLOPolicy


class SLOPolicyTest(unittest.TestCase):
    def test_admits_short_prefill_before_idle_decode_slack_expires(self):
        policy = SLOPolicy(ttft_ms=500, tpot_ms=50, block_size=4, prefer_admission=True)
        request = Sequence([1] * 12)
        request.arrival_time = 0.505
        active = Sequence([2, 3])
        active.last_output_time = 0.5
        policy.observe(True, 1, 10, 0.010)
        policy.observe(False, 1, 1, 0.008)
        prefer_prefill, _ = policy.choose(deque([request]), deque([active]), 64, 0.510)
        self.assertTrue(prefer_prefill)

    def test_decode_deadline_caps_the_next_prefill_chunk(self):
        policy = SLOPolicy(ttft_ms=500, tpot_ms=50, block_size=4)
        waiting = Sequence([1] * 30)
        waiting.arrival_time = 0.4
        running = Sequence([2, 3])
        running.last_output_time = 0.5
        policy.observe(True, 1, 10, 0.010)
        policy.observe(False, 1, 1, 0.003)
        prefer_prefill, budget = policy.choose(deque([waiting]), deque([running]), 32, 0.54)
        self.assertFalse(prefer_prefill)
        self.assertEqual(budget, 4)

    def test_overdue_stages_alternate(self):
        policy = SLOPolicy(ttft_ms=100, tpot_ms=50, block_size=4)
        waiting = deque([Sequence([1])])
        running = deque([Sequence([2])])
        self.assertTrue(policy.choose(waiting, running, 16, 1.0)[0])
        policy.observe(True, 1, 1, 0.005)
        self.assertFalse(policy.choose(waiting, running, 16, 1.0)[0])

    def test_preempted_request_uses_its_next_output_deadline(self):
        policy = SLOPolicy(ttft_ms=500, tpot_ms=50, block_size=4)
        waiting = Sequence([1, 2])
        waiting.arrival_time = 0.0
        waiting.first_output_time = 0.2
        waiting.last_output_time = 0.35
        self.assertAlmostEqual(policy.waiting_deadline(waiting), 0.4)


class SchedulerPriorityTest(unittest.TestCase):
    def test_short_prefill_policy_periodically_serves_oldest_request(self):
        config = SimpleNamespace(
            max_num_seqs=1, max_num_batched_tokens=32, eos=-1, kvcache_block_size=4,
            num_kvcache_blocks=32, scheduling_policy="mixed_short", ttft_slo_ms=500, tpot_slo_ms=50,
        )
        with patch.object(Sequence, "block_size", 4):
            for turn, choose_short in ((0, True), (7, False)):
                scheduler = Scheduler(config)
                old = Sequence([1] * 20)
                short = Sequence([2] * 3)
                short.arrival_time = 0.3
                scheduler.mixed_prefill_turns = turn
                scheduler.waiting.extend((old, short))
                with patch("nanovllm.engine.scheduler.perf_counter", return_value=0.4):
                    sequences, prefill = scheduler.schedule()
                self.assertTrue(prefill)
                self.assertEqual(sequences, [short] if choose_short else [old])

    def check_next_stage(self, policy, expected_prefill):
        config = SimpleNamespace(
            max_num_seqs=4, max_num_batched_tokens=16, eos=-1, kvcache_block_size=4,
            num_kvcache_blocks=32, scheduling_policy=policy, ttft_slo_ms=500, tpot_slo_ms=50,
        )
        with patch.object(Sequence, "block_size", 4):
            scheduler = Scheduler(config)
            first = Sequence([1, 2])
            scheduler.add(first)
            scheduled, prefill = scheduler.schedule()
            self.assertTrue(prefill)
            scheduler.postprocess(scheduled, [3], prefill)
            self.assertIsNotNone(first.first_output_time)

            second = Sequence([4, 5])
            scheduler.add(second)
            scheduled, prefill = scheduler.schedule()
            self.assertEqual(prefill, expected_prefill)
            expected = [first, second] if policy == "mixed" else [second] if expected_prefill else [first]
            self.assertEqual(scheduled, expected)
            if policy == "mixed":
                scheduler.postprocess(scheduled, [6, 7], prefill)
                self.assertEqual(first.completion_token_ids, [3, 6])
                self.assertEqual(second.completion_token_ids, [7])

    def test_prefill_priority(self):
        self.check_next_stage("prefill", True)

    def test_decode_priority(self):
        self.check_next_stage("decode", False)

    def test_mixed_batch_commits_both_phases(self):
        self.check_next_stage("mixed", True)


if __name__ == "__main__":
    unittest.main()
