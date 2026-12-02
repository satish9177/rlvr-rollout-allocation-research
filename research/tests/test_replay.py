import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from replay import replay
from verifier import parse_number, response_number, verify


def fixture():
    bank, refs = {}, {}
    for i in range(8):
        pid = f'prompt-{i}'
        refs[pid] = 'Reasoning\n#### 1'
        # Mixed, all-wrong, all-correct and late-mixed groups.
        outcomes = ([1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1])[i % 4]
        bank[pid] = {j: {'prompt_id': pid, 'sample_index': j, 'text': f'#### {r}',
                         'generated_tokens': 10 + 3 * i + j, 'truncated': j == 3}
                     for j, r in enumerate(outcomes)}
    return bank, refs


class VerifierTests(unittest.TestCase):
    def test_exact_and_markers(self):
        self.assertEqual(str(parse_number('1,200.50')), '2401/2')
        self.assertEqual(str(parse_number('-3/2')), '-3/2')
        self.assertIsNone(parse_number('1,23'))
        self.assertIsNone(parse_number('1/0'))
        self.assertIsNone(response_number('I computed 17 and 4.'))
        self.assertEqual(verify('Reason.\n#### 1,200.50', '#### 1200.5'), 1)
        self.assertEqual(verify('Reason. \\boxed{4}', '#### 4'), 1)
        self.assertEqual(verify('#### 4\nAnswer: unknown', '#### 4'), 1)

    def test_last_parseable_explicit_answer(self):
        self.assertEqual(response_number('\\boxed{95}\n#### #### 95'), 95)
        self.assertEqual(response_number('\\boxed{30}\n#### (Note: revised format)'), 30)
        self.assertEqual(response_number('\\boxed{30}\n#### 31'), 31)
        self.assertEqual(response_number('#### 31\n\\boxed{30}'), 30)
        self.assertIsNone(response_number('I calculated 30.\n#### (Note: unknown)'))
        self.assertIsNone(response_number('#### #### not a number'))


class ReplayTests(unittest.TestCase):
    def test_matched_rollouts_accounting_and_repeatability(self):
        bank, refs = fixture()
        for method in ('fixed', 'random_commit', 'pilot_commit', 'cost_commit', 'dapo_filter', 'early_stop'):
            a, events = replay(bank, refs, method, 5, 4, rollout_budget=12, pilot_prompts=4)
            b, events2 = replay(bank, refs, method, 5, 4, rollout_budget=12, pilot_prompts=4)
            self.assertEqual(events, events2)
            self.assertEqual(a['budget_rollouts'], 12)
            self.assertEqual(a['generated_tokens'], sum(e['generated_tokens'] for e in events))
            self.assertEqual(a['complete_groups'], a['informative_groups'] + a['zero_advantage_groups'])
            self.assertEqual(a['truncated_rollouts'], sum(e['truncated'] for e in events))
            self.assertFalse(a['exhausted_before_budget'])

    def test_posterior_and_pilot_variance_have_identical_ranking(self):
        bank, refs = fixture()
        for seed in range(10):
            _, variance_events = replay(bank, refs, 'pilot_commit', seed, 4, rollout_budget=12, pilot_prompts=4)
            _, posterior_events = replay(bank, refs, 'posterior_commit', seed, 4, rollout_budget=12, pilot_prompts=4)
            self.assertEqual(variance_events, posterior_events)

    def test_filter_does_not_remove_cost(self):
        bank, refs = fixture()
        fixed, fe = replay(bank, refs, 'fixed', 1, 4, rollout_budget=12)
        filtered, de = replay(bank, refs, 'dapo_filter', 1, 4, rollout_budget=12)
        self.assertEqual(fe, de)
        self.assertEqual(filtered['accepted_groups'], filtered['informative_groups'])
        self.assertEqual(filtered['generated_tokens'], fixed['generated_tokens'])

    def test_future_outcomes_and_lengths_do_not_change_decisions(self):
        bank, refs = fixture()
        for method in ('random_commit', 'pilot_commit', 'cost_commit', 'early_stop'):
            _, events = replay(bank, refs, method, 7, 4, rollout_budget=12, pilot_prompts=4)
            selected = {(e['prompt_id'], e['sample_index']) for e in events}
            modified = copy.deepcopy(bank)
            for pid, items in modified.items():
                for idx, row in items.items():
                    if (pid, idx) not in selected:
                        row['text'] = '#### 1' if row['text'] == '#### 0' else '#### 0'
                        row['generated_tokens'] = 9999
            _, changed = replay(modified, refs, method, 7, 4, rollout_budget=12, pilot_prompts=4)
            self.assertEqual(events, changed)

    def test_token_crossing_is_charged_not_peeked(self):
        bank, refs = fixture()
        result, events = replay(bank, refs, 'cost_commit', 9, 4, token_budget=70, pilot_prompts=4)
        self.assertGreaterEqual(result['generated_tokens'], 70)
        self.assertLess(sum(e['generated_tokens'] for e in events[:-1]), 70)
        self.assertEqual(result['token_overshoot'], result['generated_tokens'] - 70)

    def test_exhaustion_is_explicit(self):
        bank, refs = fixture()
        result, _ = replay(bank, refs, 'fixed', 1, 4, rollout_budget=999)
        self.assertTrue(result['exhausted_before_budget'])
        self.assertEqual(result['budget_rollouts'], 32)


if __name__ == '__main__':
    unittest.main()
