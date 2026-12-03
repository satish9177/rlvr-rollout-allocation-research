"""Replay prior real vLLM response tuples; these are CPU mechanics tests only."""
from collections import defaultdict
import json
from pathlib import Path
import unittest

from benchmark import assess
from policy import Request, Result, Schedule, run
from workload import HERE
from common import load_json


FIXTURE = Path(__file__).resolve().parents[5] / 'qualia-phase2a/results/vllm-fp16/full/requests.jsonl'


class Replay:
    def __init__(self, responses, reverse=False):
        self.responses = responses
        self.active = {}
        self.reverse = reverse
        self.admissions = []

    def submit(self, request):
        assert request not in self.active
        self.admissions.append(request)
        self.active[request] = len(self.responses[request].ids)

    def step(self):
        for key in self.active:
            self.active[key] -= 1
        done = sorted((key for key, value in self.active.items() if not value), reverse=self.reverse)
        for key in done:
            del self.active[key]
        return [(key, self.responses[key]) for key in done]


def expected_steps(results):
    rewards = [r.reward for r in results]
    return 4 if len(set(rewards[:3])) == 2 else 3


class TestScheduling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        by_group = defaultdict(dict)
        with FIXTURE.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['profile'] != 'sample-256-b32' or row['trial'] != 0 or row['stage'] != 'measure':
                    continue
                by_group[row['question_id']][row['draw']] = Result(tuple(row['token_ids']), row['reward'],
                                                                  row['finish'] == 'length', row['parsed'])
        cls.groups = [[values[i] for i in range(4)] for values in by_group.values()]
        cls.bank = {Request(i, j): r for i, values in enumerate(cls.groups) for j, r in enumerate(values)}
        assert len(cls.groups) >= 8 and all(0 < len(r.ids) <= 256 for r in cls.bank.values())

    def test_exact_policy_and_responses_across_finish_order(self):
        rounds = []
        for method, reverse in (('round', False), ('event', False), ('event', True)):
            state = Schedule(method, len(self.groups), 100000, 256, width=8)
            replay = Replay(self.bank, reverse)
            info = run(state, replay)
            asked = {Request(i, j) for i, group in enumerate(self.groups) for j in range(expected_steps(group))}
            self.assertEqual(asked, set(replay.admissions))
            self.assertEqual(len(asked), info['requests'])
            self.assertEqual(info['generated_tokens'], sum(len(self.bank[item].ids) for item in asked))
            self.assertEqual(info['abandoned'], sum(expected_steps(g) for g in self.groups if expected_steps(g) < 4))
            rounds.append([g.results for g in state.groups])
        self.assertEqual(rounds[0], rounds[1])
        self.assertEqual(rounds[0], rounds[2])

    def test_fixed_and_dapo_are_identical_except_funding(self):
        outputs = [run(Schedule(method, len(self.groups), 100000, 256, width=8), Replay(self.bank))
                   for method in ('fixed', 'dapo')]
        self.assertEqual(outputs[0]['requests'], len(self.bank))
        for metric in ('requests', 'generated_tokens', 'mixed_groups', 'abandoned'):
            self.assertEqual(outputs[0][metric], outputs[1][metric])
        self.assertEqual(outputs[0]['funded_groups'], len(self.groups))
        self.assertEqual(outputs[1]['funded_groups'], outputs[1]['mixed_groups'])

    def test_budget_no_overshoot_and_paid_partial_groups(self):
        for method in ('round', 'event', 'fixed', 'dapo'):
            with self.subTest(method=method):
                budget = 2049
                state = Schedule(method, len(self.groups), budget, 256, width=8)
                with self.assertRaises(ValueError):
                    state.admit()
                    state.metrics()
                state = Schedule(method, len(self.groups), budget, 256, width=8)
                replay = Replay(self.bank)
                info = run(state, replay)
                self.assertLessEqual(info['generated_tokens'], budget)
                self.assertLess(info['unused_tokens'], 256)
                self.assertEqual(info['requests'], len(replay.admissions))
                self.assertEqual(len({x for x in replay.admissions}), info['requests'])
                self.assertEqual(info['generated_tokens'], sum(len(self.bank[x].ids) for x in replay.admissions))

    def test_event_refills_while_round_waits(self):
        for method in ('round', 'event'):
            state = Schedule(method, len(self.groups), 100000, 256, width=8)
            initial = state.admit()
            self.assertEqual(len(initial), 8)
            group0 = initial[:2]
            for key in group0:
                state.finish(key, self.bank[key])
            next_wave = state.admit()
            self.assertEqual(bool(next_wave), method == 'event')
            self.assertTrue(state.pending)


class TestGate(unittest.TestCase):
    def test_pair_requires_quality_coverage_and_both_thresholds(self):
        plan = load_json(HERE / 'plan.json')
        round_row = dict(method='round', mixed_groups=20, mixed_per_100k=50.0,
                         process_seconds=10.0, generated_tokens=40000)
        event_row = dict(round_row, method='event', process_seconds=8.0)
        same_responses = dict(common_keys=128, token_agreement=1.0, reward_agreement=1.0)
        self.assertTrue(assess(plan, [round_row, event_row], same_responses)['pair_pass'])
        for changed in (dict(process_seconds=8.01), dict(mixed_per_100k=53.0),
                        dict(mixed_groups=9), dict(generated_tokens=37999)):
            report = assess(plan, [round_row, dict(event_row, **changed)], same_responses)
            self.assertFalse(report['pair_pass'], changed)
        self.assertFalse(assess(plan, [round_row, event_row], dict(same_responses, common_keys=63))['pair_pass'])
        sparse = dict(round_row, mixed_groups=0, mixed_per_100k=0.0)
        self.assertIsNone(assess(plan, [sparse, event_row], same_responses)['yield_ratio'])


if __name__ == '__main__':
    unittest.main()
