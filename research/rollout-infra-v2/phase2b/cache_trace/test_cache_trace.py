"""CPU contract checks. Every response fixture is from the real round archive."""
from copy import deepcopy
import unittest

from benchmark_trace import ORDER, expected_ledger, run_trace, workload_groups
from frozen_trace import ARCHIVE, load_trace
from common import digest, load_json
from policy import Result


class ArchiveClock:
    def __init__(self, groups, saved):
        self.groups, self.saved = groups, saved
        self.clock = 0
        self.pending, self.ledger = {}, {}
        self.submissions = []
        self.peak = 0

    def submit(self, request):
        row = self.groups[request.group]['requests'][request.sample]
        key = row['key']
        assert key not in self.ledger and key not in self.pending
        if request.sample >= 2:
            assert all(self.groups[request.group]['requests'][i]['key'] in self.ledger for i in range(2))
        saved = self.saved[key]
        self.pending[key] = (self.clock + len(saved['ids']), request, saved)
        self.submissions.append((key, self.clock))
        self.peak = max(self.peak, len(self.pending))

    def step(self):
        self.clock = min(tick for tick, _, _ in self.pending.values())
        results = []
        for key, (tick, request, saved) in list(self.pending.items()):
            if tick == self.clock:
                ids = tuple(saved['ids'])
                self.ledger[key] = {'prompt_sha256': digest(self.groups[request.group]['prompt_ids']),
                                    'length': len(ids), 'reward': saved['reward']}
                results.append((request, Result(ids, saved['reward'], cached=saved['cached'])))
                del self.pending[key]
        return results


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = load_trace()
        cls.saved = load_json(ARCHIVE)

    def test_trace_reconciles_original_accounting(self):
        trace = self.trace
        framed = trace['groups'] + trace['excluded_budget_tail']
        requests = {r['key']: r for g in framed for r in g['requests']}
        self.assertEqual(requests.keys(), self.saved['responses'].keys())
        self.assertEqual(sum(r['length'] for r in requests.values()), self.saved['metrics']['generated_tokens'])
        self.assertEqual(sum(g['decision'] == 'complete_mixed' for g in trace['groups']),
                         self.saved['metrics']['mixed_groups'])
        self.assertEqual(sum(g['decision'] == 'abandon_at_n3' for g in trace['groups']),
                         sum(len(g['requests']) == 3 for g in trace['groups']))
        self.assertTrue(all(len(g['requests']) < 3 for g in trace['excluded_budget_tail']))

    def test_schedules_replay_same_work_with_different_timing(self):
        for mode in ('smoke', 'full'):
            with self.subTest(mode=mode):
                groups = workload_groups(self.trace, mode)
                round_engine, event_engine = (ArchiveClock(groups, self.saved['responses']) for _ in range(2))
                for method, engine in [('round', round_engine), ('event', event_engine)]:
                    metrics = run_trace(groups, self.trace, method, engine)
                    self.assertEqual(engine.ledger, expected_ledger(groups))
                    self.assertEqual(metrics['cache_hit_requests'], 0)
                    self.assertLessEqual(engine.peak, self.trace['width'])
                self.assertNotEqual(round_engine.submissions, event_engine.submissions)

    def test_altered_archived_label_is_rejected(self):
        groups = workload_groups(self.trace, 'smoke')
        responses = deepcopy(self.saved['responses'])
        row = responses[groups[0]['requests'][2]['key']]
        row['reward'] = 1 - row['reward']
        with self.assertRaises((RuntimeError, KeyError)):
            run_trace(groups, self.trace, 'round', ArchiveClock(groups, responses))

    def test_all_four_arms_appear_in_each_interleaved_repeat(self):
        for _, blocks in ORDER:
            cells = {(method, cache) for cache, methods in blocks for method in methods}
            self.assertEqual(cells, {(method, cache) for method in ('round', 'event') for cache in (True, False)})
        self.assertEqual(len({seed for seed, _ in ORDER}), len(ORDER))


if __name__ == '__main__':
    unittest.main()
