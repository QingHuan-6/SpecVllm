import unittest

from nanovllm.engine.draft_policy import AdaptiveDraftPolicy


class AdaptiveDraftPolicyTest(unittest.TestCase):
    def test_calibration_probes_then_chooses_lowest_cost_per_token(self):
        policy = AdaptiveDraftPolicy(4)
        profile = policy.profile(1, 512)
        for k, seconds, emitted in ((0, 0.010, 1), (1, 0.015, 2), (2, 0.018, 3), (4, 0.022, 5)):
            self.assertEqual(policy.choose(profile, 4), k)
            policy.observe(profile, k, seconds, emitted, 1, [(k, k)] if k else [])
        self.assertEqual(policy.choose(profile, 4), 4)
        self.assertEqual(profile.accepted_prefix[4], 1.0)

    def test_low_acceptance_disables_draft_and_later_probes(self):
        policy = AdaptiveDraftPolicy(2, probe_interval=5)
        profile = policy.profile(4, 2048)
        for k in (0, 1, 2):
            self.assertEqual(policy.choose(profile, 2), k)
            policy.observe(profile, k, 0.01 * (1 + k), 4, 4, [(k, 0)] * 4 if k else [])
        self.assertEqual(policy.choose(profile, 2), 0)
        self.assertEqual(policy.choose(profile, 2), 0)
        for _ in range(4):
            self.assertEqual(policy.choose(profile, 2), 0)
        self.assertEqual(policy.choose(profile, 2), 1)
        self.assertEqual(profile.accepted_prefix[1], 0.0)


if __name__ == "__main__":
    unittest.main()
