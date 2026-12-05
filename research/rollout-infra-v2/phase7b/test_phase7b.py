"""CPU tests for Phase 7B: base fingerprint, smoke manifest, correctness gates and divergence analysis."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(HERE), str(V2 / 'phase5c')]

import torch  # noqa: E402

import analyze  # noqa: E402
import make_eval_smoke  # noqa: E402
from freeze_hf_bank import derived_seed  # noqa: E402

BASE = '0' * 64


def policy(version):
    return dict(version=version, base=BASE, adapter=f'{version:064x}')


def row(version, seed, tokens=(5, 6), logp=(-.1, -.2), capture=1e-6, teacher=1e-5):
    return dict(seed=seed, prompt_ids=[1, 2], generated_ids=list(tokens), truncated=False,
                behavior_logp=list(logp), phase1_logp=list(logp), policy=policy(version), reward=1, advantage=0.,
                forward_logp=list(logp), capture=dict(passed=capture <= 1e-5, max_abs_diff=capture, mean_abs_diff=capture),
                numerics=dict(passed=teacher <= 1e-4, max_abs_diff=teacher, mean_abs_diff=teacher))


def fake_run(updates=2, groups=3, token_shift=None):
    """A receipt-only run: group 0 homogeneous, then one update per group."""
    run = analyze.Run.__new__(analyze.Run)
    run.home = Path('/nonexistent')
    run.groups, run.updates, version = [], [], 0
    for g in range(groups):
        tokens = (5, 6) if token_shift is None or g < token_shift else (5, 7)
        run.groups.append(dict(group=g, task=dict(id=f't{g}'), mixed=g > 0, policy=policy(version),
                               generation_s=1., forward_s=.1, reward_s=0., generated=8,
                               rows=[row(version, 100 * g + i, tokens) for i in range(4)]))
        if g > 0 and version < updates:
            version += 1
            run.updates.append(dict(group=g, source=policy(version - 1), target=policy(version), optimizer_sha256='x',
                                    gradient_l2_preclip=1., parameter_delta_l2=.01))
    run.version = version
    run.v0 = policy(0)
    run.checkpoints = {v: dict(policy=policy(v)) for v in range(1, version + 1)}
    run.qualified = {v: dict(passed=True, policy=policy(v),
                             rows=[row(v, derived_seed('qualification', analyze.SEED, v, i)) for i in range(4)])
                     for v in range(version + 1)}
    run.result = dict(status='update_target_reached', state=dict(version=version, elapsed_s=10.),
                      base_fingerprint=dict(start='a', end='a', unchanged=True))
    run.iterations = []
    return run


class Fingerprint(unittest.TestCase):
    def setUp(self):
        sys.argv = sys.argv[:1]
        import run as runner
        self.fingerprint = runner.base_fingerprint
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        self.adapter = [torch.nn.Parameter(torch.zeros(2, 4))]
        self.model.register_parameter('lora', self.adapter[0])

    def test_ignores_adapter_and_detects_base_change(self):
        before = self.fingerprint(self.model, self.adapter)
        with torch.no_grad():
            self.adapter[0].add_(1.)
        self.assertEqual(before, self.fingerprint(self.model, self.adapter))
        with torch.no_grad():
            self.model[0].weight[0, 0] += 1e-7
        self.assertNotEqual(before, self.fingerprint(self.model, self.adapter))


class SmokeManifest(unittest.TestCase):
    def test_development_only_with_partial_chunks(self):
        source = json.loads(make_eval_smoke.SOURCE_BANK.read_text(encoding='utf-8'))
        bank = make_eval_smoke.build(source)
        development = {r['id']: r for r in source['banks']['development']}
        held = {r['id'] for r in source['banks']['held_out']} | {r['question'] for r in source['banks']['held_out']}
        self.assertTrue(all(development[r['id']] == r and r['question'] not in held for r in bank['banks']['held_out']))
        self.assertNotIn('retired_held_out', bank)
        self.assertEqual(bank['banks']['development'], source['banks']['development'])
        self.assertEqual(bank['training'], source['training'])
        plan = analyze.plan(bank)
        greedy = [p for p in plan if p[0] == 'greedy']
        sampled = [p for p in plan if p[0] == 'sampled']
        self.assertEqual((len(greedy) % 8, len(sampled) % 8), (6, 6))
        self.assertEqual(len({p[2] for p in plan}), len(plan))
        self.assertEqual(plan, greedy + sampled)

    def test_committed_files_match_builder(self):
        source = json.loads(make_eval_smoke.SOURCE_BANK.read_text(encoding='utf-8'))
        committed = json.loads(make_eval_smoke.BANK.read_text(encoding='utf-8'))
        self.assertEqual(committed, make_eval_smoke.build(source))
        workload = json.loads(make_eval_smoke.WORKLOAD.read_text(encoding='utf-8'))
        import hashlib
        self.assertEqual(workload['bank_sha256'], hashlib.sha256(make_eval_smoke.BANK.read_bytes()).hexdigest())


class Gates(unittest.TestCase):
    def gates(self, run):
        old = analyze.UPDATES
        analyze.UPDATES = run.version
        try:
            return analyze.correctness(run, 'hf-serial')[0]
        finally:
            analyze.UPDATES = old

    def test_clean_run_passes_receipt_gates(self):
        gates = self.gates(fake_run())
        for name in ('capture', 'teacher', 'backend_tag', 'fresh_qualification', 'no_stale_policy',
                     'finite_updates', 'frozen_base_unchanged', 'groups_are_complete'):
            self.assertTrue(gates[name], name)
        self.assertFalse(gates['published_and_read_back'])  # no files behind a receipt-only run

    def test_stale_row_fails(self):
        run = fake_run()
        run.groups[2]['rows'][1]['policy'] = policy(0)
        self.assertFalse(self.gates(run)['no_stale_policy'])

    def test_gate_thresholds_are_inclusive_and_strict(self):
        run = fake_run()
        run.groups[1]['rows'][0] = row(0, 1, capture=1e-5, teacher=1e-4)
        gates = self.gates(run)
        self.assertTrue(gates['capture'] and gates['teacher'])
        run.groups[1]['rows'][0] = row(0, 1, capture=1.1e-5)
        self.assertFalse(self.gates(run)['capture'])
        run.groups[1]['rows'][0] = row(0, 1, teacher=1.01e-4)
        self.assertFalse(self.gates(run)['teacher'])

    def test_wrong_qualification_seed_or_policy_fails(self):
        run = fake_run()
        run.qualified[1]['rows'][2]['seed'] += 1
        self.assertFalse(self.gates(run)['fresh_qualification'])
        run = fake_run()
        run.qualified[2]['policy'] = policy(1)
        self.assertFalse(self.gates(run)['fresh_qualification'])

    def test_base_change_and_nonfinite_update_fail(self):
        run = fake_run()
        run.result['base_fingerprint'] = dict(start='a', end='b', unchanged=False)
        self.assertFalse(self.gates(run)['frozen_base_unchanged'])
        run = fake_run()
        run.updates[0]['gradient_l2_preclip'] = float('nan')
        self.assertFalse(self.gates(run)['finite_updates'])

    def test_backend_tag(self):
        run = fake_run()
        for g in run.groups:
            for r in g['rows']:
                r['backend'] = 'batched'
        self.assertFalse(self.gates(run)['backend_tag'])


class Divergence(unittest.TestCase):
    def test_identical_runs(self):
        a, b = fake_run(), fake_run()
        a.version = b.version = 0  # no published files to compare
        d = analyze.divergence(a, b)
        self.assertIsNone(d['first_token_divergence'])
        self.assertIsNone(d['first_logp_difference'])
        self.assertIsNone(d['first_update_target_difference'])
        self.assertEqual(d['token_identical_prefix_groups'], 3)

    def test_first_token_and_logp_difference_located(self):
        a, b = fake_run(), fake_run(token_shift=2)
        b.groups[1]['rows'][3]['behavior_logp'] = [-.1, -.2000001]
        b.updates[1]['target'] = dict(policy(2), adapter='f' * 64)
        a.version = b.version = 0
        d = analyze.divergence(a, b)
        self.assertEqual(d['first_token_divergence'], dict(position=2, group=2, row=0, step=1,
                                                           serial_policy_version=1, batched_policy_version=1))
        self.assertEqual(d['first_logp_difference'], dict(position=1, group=1))
        self.assertEqual(d['first_update_target_difference'], 2)
        self.assertAlmostEqual(d['max_behavior_logp_difference_in_identical_prefix'], 1e-7, places=12)
        self.assertEqual(d['matched_prefix_generation']['groups'], 2)


class Smoke(unittest.TestCase):
    def test_order_seed_grading_and_receipts(self):
        bank = make_eval_smoke.build(json.loads(make_eval_smoke.SOURCE_BANK.read_text(encoding='utf-8')))
        heldout = json.loads(make_eval_smoke.SOURCE_BANK.read_text(encoding='utf-8'))
        import arithmetic_v2
        development = {r['id']: r for r in bank['banks']['development']}
        with tempfile.TemporaryDirectory() as temporary:
            dirs = {}
            for label, backend in (('serial', None), ('batched', 'batched')):
                home = Path(temporary) / label
                home.mkdir()
                tokens = 0
                for name in ('control', 'x-v024'):
                    rows, draws = [], []
                    for mode, ident, seed, index in analyze.plan(bank):
                        task = development[ident]
                        text = str(task['answer_numerator']) if task['answer_denominator'] == 1 else 'none'
                        grading = analyze.asdict(arithmetic_v2.grade(text, analyze.Fraction(
                            task['answer_numerator'], task['answer_denominator'])))
                        draw = dict(request_id=f'{name}/{mode}/{ident}/{index}', seed=seed, prompt_ids=[1],
                                    generated_ids=[7, 8], text=text)
                        if mode == 'sampled':
                            draw['capture'] = dict(passed=True, max_abs_diff=1e-6)
                        if backend:
                            draw['backend'] = backend
                        draws.append(draw)
                        rows.append(dict(mode=mode, id=ident, draw=index, text=text, tokens=2, grading=grading))
                        tokens += 2
                    (home / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
                    (home / f'{name}.draws.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in draws))
                    (home / f'{name}.json').write_text(json.dumps(dict(seconds=2. if backend else 6.)))
                (home / 'zero_adapter_check.json').write_text('{}')
                (home / 'result.json').write_text(json.dumps(dict(status='evaluated', targets=['control', 'x-v024'],
                                                                  held_out_tokens=tokens)))
                dirs[label] = home
            report = analyze.smoke(dirs['serial'], dirs['batched'], bank, heldout, arithmetic_v2.grade)
            self.assertTrue(report['passed'], report)
            self.assertEqual(report['comparison']['speedup'], 3.)
            # Swapping two sampled requests breaks ordering and seed handling.
            path = dirs['batched'] / 'x-v024.draws.jsonl'
            draws = path.read_text().splitlines()
            draws[-1], draws[-2] = draws[-2], draws[-1]
            path.write_text('\n'.join(draws) + '\n')
            broken = analyze.smoke(dirs['serial'], dirs['batched'], bank, heldout, arithmetic_v2.grade)
            self.assertFalse(broken['arms']['batched']['order'] or broken['arms']['batched']['seeds'])
            self.assertFalse(broken['passed'])

    def test_heldout_material_is_rejected(self):
        source = json.loads(make_eval_smoke.SOURCE_BANK.read_text(encoding='utf-8'))
        bank = make_eval_smoke.build(source)
        bad = copy.deepcopy(bank)
        bad['banks']['held_out'][0] = source['banks']['held_out'][0]
        with tempfile.TemporaryDirectory() as temporary:
            for label in ('serial', 'batched'):
                (Path(temporary) / label).mkdir()
                (Path(temporary) / label / 'result.json').write_text(json.dumps(
                    dict(status='evaluated', targets=[], held_out_tokens=0)))
                (Path(temporary) / label / 'zero_adapter_check.json').write_text('{}')
            report = analyze.smoke(Path(temporary) / 'serial', Path(temporary) / 'batched', bad, source,
                                   lambda *a: None)
        self.assertFalse(report['development_only'])
        self.assertFalse(report['passed'])


if __name__ == '__main__':
    unittest.main()
