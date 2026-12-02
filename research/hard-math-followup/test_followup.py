"""Unit tests for the follow-up causal replay engine and length-cap evaluator."""
import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path('research/hard-math-followup').resolve()))
from replay_extended import ALL_METHODS, beta_mixed_prob, hora_marginal_hit, replay_extended


def make_synthetic_bank(n_prompts=16):
    bank, refs = {}, {}
    for i in range(n_prompts):
        pid = f'p{i:03d}'
        refs[pid] = '#### 10'
        bank[pid] = {}
        # Mix of all-pass, all-fail, and mixed with varying lengths
        pattern = [1, 0, 1, 0] if i % 3 == 0 else ([1, 1, 1, 1] if i % 3 == 1 else [0, 0, 0, 0])
        base_len = 80 + (i % 5) * 150
        for s in range(4):
            ans = '#### 10' if pattern[s] else '#### 99'
            bank[pid][s] = {
                'prompt_id': pid,
                'sample_index': s,
                'seed': i * 10 + s,
                'text': ans,
                'generated_tokens': base_len + s * 10,
                'truncated': False,
            }
    return bank, refs


class FollowupTests(unittest.TestCase):
    def test_strict_causality_under_unseen_perturbation(self):
        bank, refs = make_synthetic_bank(16)
        for method in ALL_METHODS:
            res1, ev1 = replay_extended(bank, refs, method, seed=3, group_size=4, rollout_budget=24, pilot_prompts=8, length_cap=2048)
            seen = {(e['prompt_id'], e['sample_index']) for e in ev1}
            mutated = copy.deepcopy(bank)
            for pid, grp in mutated.items():
                for s, item in grp.items():
                    if (pid, s) not in seen:
                        item['text'] = '#### 10' if item['text'] == '#### 99' else '#### 99'
                        item['generated_tokens'] = 1999
            res2, ev2 = replay_extended(mutated, refs, method, seed=3, group_size=4, rollout_budget=24, pilot_prompts=8, length_cap=2048)
            self.assertEqual(ev1, ev2, f'causality leak in {method}')
            self.assertEqual(res1['informative_groups'], res2['informative_groups'])
            self.assertEqual(res1['generated_tokens'], res2['generated_tokens'])

    def test_token_budget_crossing_charged_no_peeking(self):
        bank, refs = make_synthetic_bank(16)
        for method in ALL_METHODS:
            res, ev = replay_extended(bank, refs, method, seed=1, group_size=4, token_budget=2500, pilot_prompts=6, length_cap=2048)
            self.assertEqual(res['generated_tokens'], sum(e['generated_tokens'] for e in ev))
            if not res['exhausted_before_budget']:
                self.assertGreaterEqual(res['generated_tokens'], 2500)
                self.assertLess(res['generated_tokens'] - ev[-1]['generated_tokens'], 2500)
                self.assertEqual(res['token_overshoot'], res['generated_tokens'] - 2500)

    def test_beta_mixed_prob_matches_sara_closed_form(self):
        # Uniform Beta(1,1), homogeneous prefix of length n in group of size k:
        # SARA closed form: p_eff = (k - n) / (k + 1)
        self.assertAlmostEqual(beta_mixed_prob([0, 0], 4), 2.0 / 5.0, places=9)
        self.assertAlmostEqual(beta_mixed_prob([1, 1], 4), 2.0 / 5.0, places=9)
        self.assertAlmostEqual(beta_mixed_prob([0, 0, 0], 4), 1.0 / 5.0, places=9)
        self.assertAlmostEqual(beta_mixed_prob([0, 1], 4), 1.0, places=9)

    def test_hora_marginal_hit_decreases_monotonically(self):
        vals = [hora_marginal_hit(1.0, 3.0, l) for l in range(4)]
        self.assertTrue(all(vals[i] > vals[i + 1] > 0 for i in range(len(vals) - 1)))
        self.assertAlmostEqual(vals[0], 0.25, places=9)


if __name__ == '__main__':
    unittest.main()
