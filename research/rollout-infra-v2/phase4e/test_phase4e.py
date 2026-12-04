import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from design import CAP, LIMIT, plan, reserve, validate_manifest, waves

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'phase4b'))
from contract import Admission, Policy, validate_records

MANIFEST = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))


class Phase4ETests(unittest.TestCase):
    def test_frozen_caps_widths_disjoint_seeds_and_probe(self):
        validate_manifest(MANIFEST)
        tokens = {item['id']: [i] for i, item in enumerate(MANIFEST['qualification'] + MANIFEST['training'])}
        expected = dict(preflight=16, training=32, postflight=16)
        seeds = set()
        for lane, count in expected.items():
            planned = list(plan(MANIFEST, lane, tokens))
            self.assertEqual(len(planned), count)
            self.assertEqual(sum(len(r) for _, r in waves(planned)), count)
            for _, _, request in planned:
                self.assertNotIn(request['seed'], seeds)
                seeds.add(request['seed'])
        self.assertEqual(sum(expected.values()) * CAP, LIMIT)
        prior = json.loads((HERE.parent / 'phase4d/learning_manifest.json').read_text(encoding='utf-8'))
        questions = {row['question'] for bank in prior['banks'].values() for row in bank}
        self.assertTrue(questions.isdisjoint(row['question'] for row in
                                             MANIFEST['training'] + MANIFEST['qualification']))

    def test_budget_admits_exact_boundary_and_rejects_next_wave(self):
        reserve(LIMIT - CAP*4, 4)
        with self.assertRaises(RuntimeError):
            reserve(LIMIT - CAP*4 + 1, 4)

    def test_cap_eos_counts_in_score_coverage(self):
        p = Policy(0, 'base', 'adapter')
        expected = {'r': dict(prompt_ids=[1], seed=2)}
        row = dict(expected['r'], request_id='r', policy=p.receipt(), generated_ids=[3]*(CAP-1)+[9],
                   finish_reason='length')
        row.update({name: [-.8]*CAP for name in ('engine_logp', 'behavior_logp', 'raw_logp')})
        validate_records([row], p, expected, [9], cap=CAP)
        with self.assertRaises(ValueError):
            validate_records([dict(row, raw_logp=[-.8]*(CAP-1))], p, expected, [9], cap=CAP)

    def test_stale_identity_is_rejected_on_fresh_engine(self):
        state = Admission()
        p0 = Policy(0, 'base', 'zero')
        p1 = Policy(1, 'base', 'trained')
        state.activate(p1)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            state.submit('r', p0)
        self.assertEqual(state.pending, set())

    def test_failed_preflight_blocks_both_reward_and_optimizer_entry_points(self):
        from integrate import Run

        with TemporaryDirectory() as directory:
            run = Run.__new__(Run)
            run.root = Path(directory)
            stage = run.root / 'pre-score'
            stage.mkdir()
            (stage / 'result.json').write_text('{"passed":false}', encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'Required gate failed: pre-score'):
                run.generate('training')
            with self.assertRaisesRegex(RuntimeError, 'Required gate failed: pre-score'):
                run.update()


if __name__ == '__main__':
    unittest.main()
