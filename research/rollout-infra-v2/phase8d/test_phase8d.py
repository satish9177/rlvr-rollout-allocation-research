"""Phase 8D CPU tests: frozen bank and order, workload loading, and the analysis decision rules."""

import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(HERE), str(V2 / 'phase5c')]
sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location('phase8d_analyze', HERE / 'analyze.py')
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

import numpy as np  # noqa: E402

BANK, WORKLOAD = HERE / 'bank_c_v2_heldout4.json', HERE / 'workload_c_v2_heldout4.json'
OLD_BANK, OLD_WORKLOAD = V2 / 'phase7c/bank_c_v2_heldout3.json', V2 / 'phase7c/workload_c_v2_heldout3.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class Freeze(unittest.TestCase):
    def test_bank_is_fresh_and_training_unchanged(self):
        bank, old, audit = read(BANK), read(OLD_BANK), read(HERE / 'freeze_audit.json')
        self.assertEqual(len(bank['banks']['held_out']), 96)
        for key in ('training', 'training_extension', 'calibration', 'families'):
            self.assertEqual(bank[key], old[key])
        for key in ('development', 'training'):
            self.assertEqual(bank['banks'][key], old['banks'][key])
        self.assertFalse({r['question'] for r in bank['banks']['held_out']} & {r['question'] for r in old['banks']['held_out']})
        self.assertIn('phase7c/bank_c_v2_heldout3.json', [r['bank'] for r in bank['retired_held_out']])
        self.assertFalse(audit['exact_overlap'] or audit['normalized_overlap'] or audit['seed_collisions'])

    def test_order_is_deterministic_and_balanced(self):
        plan = analyze.order_of()
        self.assertEqual(plan, read(HERE / 'order.json'))
        self.assertEqual([e['seed'] for e in plan], list(analyze.SEEDS))
        self.assertEqual(sum(e['arms'][0] == 'batched' for e in plan), 3)
        self.assertTrue(all(sorted(e['arms']) == ['batched', 'graph'] for e in plan))
        self.assertEqual(len(analyze.expected_order()), 12)

    def test_workload_loads_with_all_six_schedules_unchanged(self):
        import run
        new, old = run.workload(WORKLOAD), run.workload(OLD_WORKLOAD)
        for seed in analyze.SEEDS:
            self.assertEqual(new['schedules'][str(seed)], old['schedules'][str(seed)])
        self.assertEqual(len(new['held_out']), 96)
        # Held-out IDs are positional (family-level-index) in every bank; freshness is about the questions.
        self.assertFalse({t['question'] for t in new['held_out'].values()}
                         & {t['question'] for t in old['held_out'].values()})


class Decision(unittest.TestCase):
    def test_margin_rule(self):
        self.assertEqual(analyze.p7c.verdict(-.02, .01), 'non-inferior')
        self.assertEqual(analyze.p7c.verdict(-.05, .01), 'inconclusive')
        self.assertEqual(analyze.p7c.verdict(-.08, -.04), 'inferior')
        self.assertEqual(analyze.MARGIN, -.03)
        self.assertEqual(analyze.BOOTSTRAP_SEED, 88231)

    def test_identical_arms_give_a_degenerate_zero_interval(self):
        prompts = [f'p{i}' for i in range(8)]
        table = {('greedy', p, 0): dict(correct=i % 2 == 0, stratum=i % 2, family='f') for i, p in enumerate(prompts)}
        original = analyze.p6b.matrix
        analyze.p6b.matrix = lambda tables, mode, ps: np.array([[t[(mode, p, 0)]['correct'] for p in ps]
                                                                for t in tables], dtype=float)
        try:
            tables = {(arm, s): table for s in (1, 2) for arm in ('batched', 'graph')}
            out = analyze.compare(tables, (1, 2), 'greedy', prompts, [i % 2 for i in range(8)])
        finally:
            analyze.p6b.matrix = original
        self.assertEqual(out['estimate_pp'], 0)
        self.assertEqual(out['joint_95'], [0, 0])
        self.assertTrue(out['degenerate'])
        self.assertEqual(out['verdict'], 'non-inferior')

    def test_graph_arm_requires_graph_training_rows_and_batched_qualification(self):
        class Fake:
            def __init__(self, train, qual):
                self.train, self.qual = train, qual
                self.iterations = [dict(memory=dict(peak_reserved=1))]

            def training_rows(self):
                return [dict(backend=self.train)]

            def qualification_rows(self):
                return [dict(backend=self.qual)]
        original = (analyze.p7c.correctness, analyze.p8c.lifecycle)
        analyze.p7c.correctness = lambda run, backend, seed: (dict(backend_tag=True), {})
        analyze.p8c.lifecycle = lambda run: (dict(no_recapture=True), {})
        try:
            good = analyze.correctness(Fake('graph', 'batched'), 'graph', 84121)[0]
            bad = analyze.correctness(Fake('graph', 'graph'), 'graph', 84121)[0]
        finally:
            analyze.p7c.correctness, analyze.p8c.lifecycle = original
        self.assertTrue(good['backend_tag'] and good['graph_no_recapture'] and good['memory'])
        self.assertFalse(bad['backend_tag'])


if __name__ == '__main__':
    unittest.main()
