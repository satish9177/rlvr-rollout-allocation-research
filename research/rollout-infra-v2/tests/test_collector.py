import unittest

from collector import ARMS, Prompt, collect
from rollout_policy import Response


class ScriptedRollouts:
    def __init__(self, rewards, length=1, version=3):
        self.rewards = {i: iter(values) for i, values in enumerate(rewards)}
        self.length = length
        self.version = version
        self.taken = 0
        self.calls = []

    def take(self, count):
        ids = range(self.taken, self.taken + count)
        self.taken += count
        return [Prompt(str(i), 'Level 5', '#### 1', (i,)) for i in ids]

    def generate(self, prompts, index):
        assert index == len(self.calls)
        self.calls.append([p[0] for p in prompts])
        return [Response((42,) * self.length, str(next(self.rewards[p[0]])), False,
                         (-1.0,) * self.length, self.version) for p in prompts]

    def collect(self, arm, budget, max_new_tokens=1, batch_size=32, **kwargs):
        return collect(arm, self, self.generate, lambda text, answer: int(text), budget=budget,
                       max_new_tokens=max_new_tokens, batch_size=batch_size, policy_version=3, **kwargs)


class CollectorTests(unittest.TestCase):
    def test_dapo_overflow_is_used_in_one_policy_version(self):
        source = ScriptedRollouts([[0, 1, 0, 1]] * 6)
        groups, stats = source.collect('dapo_ds_grpo', 24, target=4, wave_size=6, batch_size=5)
        self.assertEqual([g.prompt.id for g in groups], list(map(str, range(6))))
        self.assertEqual({r.policy_version for g in groups for r in g.responses}, {3})
        self.assertEqual((stats.generated_tokens, stats.generated_rollouts, stats.generation_calls), (24, 24, 5))
        self.assertEqual(stats.discarded_groups, 0)

    def test_sara_completes_third_round_after_target_is_already_met(self):
        source = ScriptedRollouts([[0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1]])
        groups, stats = source.collect('sara_n23_grpo', 12, target=1, wave_size=3)
        self.assertEqual([g.prompt.id for g in groups], ['0', '1'])
        self.assertEqual(source.calls, [[0, 0, 1, 1, 2, 2], [0, 0, 1, 2], [1]])
        self.assertTrue(all(len(g.responses) == 4 and g.mixed for g in groups))
        self.assertEqual((stats.generated_tokens, stats.abandoned_prompts), (11, 1))

    def test_all_arms_admit_only_guaranteed_complete_groups_at_boundary(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                source = ScriptedRollouts([])
                groups, stats = source.collect(arm, 3936, max_new_tokens=2048)
                self.assertEqual((groups, source.taken, stats.generation_calls), ([], 0, 0))
                groups, stats = source.collect(arm, 7, max_new_tokens=2)
                self.assertEqual((groups, source.taken, stats.generated_tokens), ([], 0, 0))
                exact = ScriptedRollouts([[0, 0, 1, 0]], length=2)
                groups, stats = exact.collect(arm, 8, max_new_tokens=2)
                self.assertEqual((len(groups), exact.taken, stats.generated_tokens), (1, 1, 8))
                smaller_wave = ScriptedRollouts([[0, 1, 0, 0]] * 2, length=2)
                groups, stats = smaller_wave.collect(arm, 17, max_new_tokens=2)
                self.assertEqual((len(groups), smaller_wave.taken, stats.generated_tokens), (2, 2, 16))

    def test_dapo_reuses_unused_reservation_and_charges_homogeneous_groups(self):
        source = ScriptedRollouts([[0, 0, 0, 0], [0, 1, 0, 1]])
        groups, stats = source.collect('dapo_ds_grpo', 12, max_new_tokens=2, target=1, wave_size=1)
        self.assertEqual([group.prompt.id for group in groups], ['1'])
        self.assertEqual((stats.generated_tokens, stats.discarded_groups, stats.generation_calls), (8, 1, 2))

    def test_sara_charges_all_homogeneous_prefixes_and_stops(self):
        source = ScriptedRollouts([[0, 0, 0], [1, 1, 1]], length=2)
        groups, stats = source.collect('sara_n23_grpo', 16, max_new_tokens=2, wave_size=2)
        self.assertEqual(groups, [])
        self.assertEqual((stats.generated_tokens, stats.abandoned_prompts, source.taken), (12, 2, 2))

    def test_fixed_keeps_homogeneous_groups(self):
        source = ScriptedRollouts([[0] * 4, [1] * 4])
        groups, stats = source.collect('fixed_grpo', 8)
        self.assertEqual(len(groups), 2)
        self.assertFalse(any(group.mixed for group in groups))
        self.assertEqual((stats.generated_tokens, stats.discarded_groups), (8, 0))

    def test_rejects_backend_overrun_and_wrong_policy_version(self):
        with self.assertRaisesRegex(RuntimeError, 'reserved token cap'):
            ScriptedRollouts([[0] * 4], length=2).collect('fixed_grpo', 4)
        with self.assertRaisesRegex(RuntimeError, 'current behavior-policy'):
            ScriptedRollouts([[0] * 4], version=2).collect('fixed_grpo', 4)
