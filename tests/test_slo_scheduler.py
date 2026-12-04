import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.slo_policy import SLOPolicy


class SLOPolicyTest(unittest.TestCase):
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
            self.assertEqual(scheduled, [second] if expected_prefill else [first])

    def test_prefill_priority(self):
        self.check_next_stage("prefill", True)

    def test_decode_priority(self):
        self.check_next_stage("decode", False)


if __name__ == "__main__":
    unittest.main()
