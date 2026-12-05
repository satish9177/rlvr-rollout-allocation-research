"""CPU tests for Phase 7C: schedule generator, frozen bank and freshness, seed handling and admission inheritance in
run.py, the per-run gates with extension seeds, divergence additions, evaluation integrity and the decision rule."""

import argparse
import copy
from dataclasses import asdict
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(HERE), str(V2 / 'phase5c')]
sys.argv = sys.argv[:1]
# Loading the analysis first puts the phase directories it needs on the path.
spec = importlib.util.spec_from_file_location('phase7c_analyze', HERE / 'analyze.py')
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

import schedules  # noqa: E402
from freeze_banks import easy  # noqa: E402
from freeze_hf_bank import derived_seed  # noqa: E402
import arithmetic_v2  # noqa: E402


HISTORICAL = (84121, 84143, 84163)
BANK = HERE / 'bank_c_v2_heldout3.json'
WORKLOAD = HERE / 'workload_c_v2_heldout3.json'
PRIOR_BANKS = ('phase5a/hf_arithmetic_bank_v3.json', 'phase4d/learning_manifest.json',
               'phase4d/learning_manifest_answer_v2.json', 'phase5c/bank_b_v2.json', 'phase5c/bank_c_easy_v1.json',
               'phase5d/bank_c_v2.json', 'phase6a/bank_c_v2_heldout2.json', 'phase7b/bank_eval_smoke.json')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def material(value, questions, seeds, key=None):
    if isinstance(value, dict):
        for k, v in value.items():
            material(v, questions, seeds, k)
    elif isinstance(value, list):
        for v in value:
            material(v, questions, seeds, key)
    elif key == 'question':
        questions.add(value)
    elif key in ('seed', 'seeds') and isinstance(value, int):
        seeds.add(value)


class Schedules(unittest.TestCase):
    def test_generator_reproduces_the_historical_schedules(self):
        for name in ('phase5c/bank_c_easy_v1.json', 'phase6a/bank_c_v2_heldout2.json'):
            bank = read(V2 / name)
            for s in HISTORICAL:
                self.assertEqual(schedules.training_schedule('phase5c-easy-v1', s, bank['banks']['training'],
                                                             bank['families']), bank['training'][str(s)])

    def test_frozen_extension_is_valid_and_tampering_is_rejected(self):
        bank = read(BANK)
        self.assertEqual(schedules.extension_errors(bank, HISTORICAL), [])
        ext = bank['training_extension']
        self.assertEqual(len(ext['seeds']), 3)
        for s in ext['seeds']:
            rows = ext['schedules'][str(s)]
            self.assertEqual(sorted(r['id'] for r in rows), sorted(r['id'] for r in bank['banks']['training']))
            self.assertNotEqual(rows, bank['training']['84121'])
        swapped = copy.deepcopy(bank)
        rows = swapped['training_extension']['schedules'][str(ext['seeds'][0])]
        rows[0], rows[1] = rows[1], rows[0]
        self.assertTrue(schedules.extension_errors(swapped, HISTORICAL))
        reused = copy.deepcopy(bank)
        reused['training_extension']['seeds'][0] = 84121
        self.assertTrue(schedules.extension_errors(reused, HISTORICAL))
        moved = copy.deepcopy(bank)
        moved['banks']['training'][0]['question'] += ' '
        moved['banks']['training'][0]['id'] = 'training-other'
        self.assertTrue(schedules.extension_errors(moved, HISTORICAL))


class FrozenBank(unittest.TestCase):
    def setUp(self):
        self.bank, self.base = read(BANK), read(V2 / 'phase6a/bank_c_v2_heldout2.json')

    def test_unchanged_inputs(self):
        for key in ('families', 'calibration', 'training'):
            self.assertEqual(self.bank[key], self.base[key])
        for key in ('development', 'training'):
            self.assertEqual(self.bank['banks'][key], self.base['banks'][key])
        workload, old = read(WORKLOAD), read(V2 / 'phase6a/workload_c_v2_heldout2.json')
        for key in ('verifier', 'verifier_source', 'suffix', 'suffix_source', 'caps', 'admission', 'unchanged'):
            self.assertEqual(workload[key], old[key])

    def test_fresh_held_out_from_the_same_generator(self):
        held = self.bank['banks']['held_out']
        self.assertEqual(len(held), 96)
        for f in self.bank['families']:
            for level in (1, 2):
                self.assertEqual(sum((r['family'], r['level']) == (f, level) for r in held), 12)
        for r in held:
            made = [easy(f"phase7c-heldout3-{r['id']}-{attempt}", r['family'], r['level']) for attempt in range(5)]
            self.assertIn((r['question'], Fraction(r['answer_numerator'], r['answer_denominator'])), made)
        questions, seeds = set(), set()
        for name in PRIOR_BANKS:
            material(read(V2 / name), questions, seeds)
        mine = {r['question'] for r in held}
        self.assertEqual(len(mine), 96)
        self.assertFalse(mine & questions)
        self.assertFalse({' '.join(q.split()).casefold() for q in mine}
                         & {' '.join(q.split()).casefold() for q in questions})
        fresh = ({r['seed'] for r in self.bank['evaluation']['greedy']}
                 | {s for r in self.bank['evaluation']['sampled'] for s in r['seeds']}
                 | {s for rows in self.bank['training_extension']['schedules'].values() for r in rows for s in r['seeds']})
        self.assertFalse(fresh & seeds)
        self.assertEqual(len(self.bank['evaluation']['greedy']), 96)
        self.assertEqual(sum(len(r['seeds']) for r in self.bank['evaluation']['sampled']), 64)

    def test_audit_matches_the_frozen_files(self):
        audit = read(HERE / 'freeze_audit.json')
        import run as runner
        self.assertEqual(audit['bank_sha256'], runner.file_sha(BANK))
        self.assertEqual(audit['workload_sha256'], runner.file_sha(WORKLOAD))
        self.assertEqual(read(WORKLOAD)['bank_sha256'], runner.file_sha(BANK))
        for key in ('exact_overlap', 'normalized_overlap', 'seed_collisions', 'extension_errors'):
            self.assertEqual(audit[key], [])


class SeedHandling(unittest.TestCase):
    def setUp(self):
        import run as runner
        self.runner = runner

    def test_historical_schedules_unchanged_and_extension_loaded(self):
        new = self.runner.workload(WORKLOAD)
        old = self.runner.workload(V2 / 'phase6a/workload_c_v2_heldout2.json')
        for s in HISTORICAL:
            self.assertEqual(new['schedules'][str(s)], old['schedules'][str(s)])
        for key in ('development', 'training', 'calibration', 'families', 'instruction', 'verifier'):
            self.assertEqual(new[key], old[key])
        self.assertEqual(set(old['schedules']), {str(s) for s in HISTORICAL})
        self.assertEqual(set(new['schedules']) - set(old['schedules']),
                         {str(s) for s in read(BANK)['training_extension']['seeds']})

    def test_admission_inheritance_is_checked_not_bypassed(self):
        confirmed = V2 / 'phase5d/workload_c_v2.json'
        self.assertTrue(self.runner.admission_equivalent(confirmed, WORKLOAD))
        bank = read(BANK)
        with tempfile.TemporaryDirectory() as tmp:
            for label, edit in (('extension', lambda b: b['training_extension']['schedules'][
                                    str(b['training_extension']['seeds'][0])].reverse()),
                                ('historical', lambda b: b['training']['84121'].reverse()),
                                ('development', lambda b: b['banks']['development'].pop())):
                tampered = copy.deepcopy(bank)
                edit(tampered)
                path = Path(tmp) / f'{label}.json'
                path.write_text(json.dumps(tampered), encoding='utf-8')
                workload = dict(read(WORKLOAD), bank=str(path), bank_sha256=self.runner.file_sha(path))
                wpath = Path(tmp) / f'workload-{label}.json'
                wpath.write_text(json.dumps(workload), encoding='utf-8')
                self.assertFalse(self.runner.admission_equivalent(confirmed, wpath), label)
                if label == 'extension':
                    with self.assertRaises(ValueError):
                        self.runner.workload(wpath)

    def test_unknown_seed_is_refused_before_any_model_load(self):
        args = argparse.Namespace(seed=12345, workload=WORKLOAD, rollout_backend='hf-serial', allocation='fixed4')
        with self.assertRaisesRegex(ValueError, 'No frozen training schedule'):
            self.runner.train(args)


# ---------------------------------------------------------------- analysis

BASE = '0' * 64


def policy(version, tag=''):
    return dict(version=version, base=BASE, adapter=f'{tag}{version:062x}'.rjust(64, '0'))


def row(version, seed, tokens=(5, 6), logp=(-.1, -.2), reward=1, tag=''):
    return dict(seed=seed, prompt_ids=[1, 2], generated_ids=list(tokens), truncated=False, behavior_logp=list(logp),
                phase1_logp=list(logp), policy=policy(version, tag), reward=reward, advantage=0., forward_logp=list(logp),
                capture=dict(passed=True, max_abs_diff=1e-6, mean_abs_diff=1e-7),
                numerics=dict(passed=True, max_abs_diff=1e-5, mean_abs_diff=1e-6))


def fake_run(seed, updates=24, reward_flip=None, qual_logp_shift=None, tag=''):
    run = analyze.p7b.Run.__new__(analyze.p7b.Run)
    run.home = Path('/nonexistent')
    run.groups, run.updates, version = [], [], 0
    for g in range(updates + 1):
        rewards = [0, 1, 1, 1] if reward_flip is None or g < reward_flip else [1, 1, 1, 1]
        run.groups.append(dict(group=g, task=dict(id=f't{g}'), mixed=g > 0, policy=policy(version, tag),
                               generation_s=1., forward_s=.1, reward_s=0., generated=8,
                               rows=[row(version, 100 * g + i, reward=rewards[i], tag=tag) for i in range(4)]))
        if g > 0:
            version += 1
            run.updates.append(dict(group=g, source=policy(version - 1, tag), target=policy(version, tag),
                                    optimizer_sha256='x', gradient_l2_preclip=1., parameter_delta_l2=.01))
    run.version = version
    run.v0 = policy(0)
    run.checkpoints = {v: dict(policy=policy(v, tag)) for v in range(1, version + 1)}
    shift = lambda v: -.1 if qual_logp_shift is None or v < qual_logp_shift else -.1000001  # noqa: E731
    run.qualified = {v: dict(passed=True, policy=policy(v, tag) if v else policy(0),
                             rows=[row(v, derived_seed('qualification', seed, v, i), logp=(shift(v), -.2), tag=tag)
                                   for i in range(4)])
                     for v in range(version + 1)}
    for i in range(4):
        run.qualified[0]['rows'][i]['policy'] = policy(0)
    run.result = dict(status='update_target_reached', state=dict(version=version, elapsed_s=10.),
                      base_fingerprint=dict(start='a', end='a', unchanged=True))
    run.iterations = []
    return run


class Gates(unittest.TestCase):
    def test_qualification_seeds_follow_the_run_seed(self):
        run = fake_run(91578)
        gates, _ = analyze.correctness(run, 'hf-serial', 91578)
        self.assertTrue(gates['fresh_qualification'])
        self.assertEqual(analyze.p7b.SEED, 84121)
        gates, _ = analyze.correctness(run, 'hf-serial', 84121)
        self.assertFalse(gates['fresh_qualification'])

    def test_divergence_additions(self):
        serial = fake_run(91578)
        batched = fake_run(91578, reward_flip=3, qual_logp_shift=5, tag='b')
        import unittest.mock as mock
        with mock.patch.object(analyze.p7b, 'effective_delta', lambda path: []):
            out = analyze.divergence(serial, batched)
        self.assertEqual(out['first_reward_difference']['position'], 3)
        self.assertEqual(out['first_qualification_probability_difference'], 5)
        self.assertEqual(out['first_adapter_difference'], 1)
        self.assertEqual(out['groups_token_identical'], 25)


def tables(diffs, prompts, strata):
    """Synthetic outcome tables: serial all correct on even prompts; batched shifted per seed by `diffs`."""
    out = {}
    for s, flips in diffs.items():
        for arm in ('serial', 'batched'):
            t = {}
            for j, p in enumerate(prompts):
                base = int(j % 2 == 0)
                correct = base if arm == 'serial' else (1 - base if j in flips else base)
                t[('greedy', p, 0)] = dict(correct=correct, status='parsed', stratum=strata[j], family=strata[j][:-2])
            out[arm, s] = t
    return out


class Decision(unittest.TestCase):
    prompts = [f'p{j:02}' for j in range(32)]
    strata = [f'f{j % 4}-{1 + j % 2}' for j in range(32)]

    def test_rule(self):
        self.assertEqual(analyze.verdict(-.029, .01), 'non-inferior')
        self.assertEqual(analyze.verdict(-.031, .01), 'inconclusive')
        self.assertEqual(analyze.verdict(-.09, -.031), 'inferior')

    def test_identical_arms_are_non_inferior_with_a_zero_interval(self):
        t = tables({s: set() for s in range(6)}, self.prompts, self.strata)
        r = analyze.compare(t, tuple(range(6)), 'greedy', self.prompts, self.strata)
        self.assertEqual((r['estimate_pp'], r['joint_95'], r['verdict']), (0., [0., 0.], 'non-inferior'))

    def test_large_loss_is_inferior_and_noise_is_inconclusive(self):
        losses = {s: set(range(0, 32, 2)) for s in range(6)}  # batched loses every even prompt: -50 pp
        r = analyze.compare(tables(losses, self.prompts, self.strata), tuple(range(6)), 'greedy', self.prompts,
                            self.strata)
        self.assertEqual(r['verdict'], 'inferior')
        # Three wins and three losses per seed: zero estimate, interval wider than the margin.
        noisy = {s: {(2 * s + k) % 32 for k in range(6)} for s in range(6)}
        r = analyze.compare(tables(noisy, self.prompts, self.strata), tuple(range(6)), 'greedy', self.prompts,
                            self.strata)
        self.assertEqual(r['verdict'], 'inconclusive')
        again = analyze.compare(tables(noisy, self.prompts, self.strata), tuple(range(6)), 'greedy', self.prompts,
                                self.strata)
        self.assertEqual(r, again)


class EvaluationIntegrity(unittest.TestCase):
    def build(self, home, bank, runs, seeds, backend='hf-serial', bad_seed=False):
        plan = analyze.p7b.plan(bank)
        held = {r['id']: r for r in bank['banks']['held_out']}
        targets = ['control'] + [f'{arm}-{s}-v024' for s in seeds for arm in ('serial', 'batched')]
        tokens = 0
        for name in targets:
            rows, draws = [], []
            for k, (mode, ident, seed, index) in enumerate(plan):
                task = held[ident]
                text = f"Answer: {task['answer_numerator']}"
                grading = asdict(arithmetic_v2.grade(text, Fraction(task['answer_numerator'], task['answer_denominator'])))
                rows.append(dict(target=name, mode=mode, id=ident, draw=index, family=task['family'],
                                 level=task['level'], text=text, tokens=2, truncated=False, grading=grading))
                draws.append(dict(request_id=f'{name}/{mode}/{ident}/{index}', seed=seed + int(bad_seed and k == 0),
                                  text=text, generated_ids=[1, 2], backend=backend,
                                  capture=dict(passed=True, max_abs_diff=1e-6)))
                tokens += 2
            for suffix, items in (('jsonl', rows), ('draws.jsonl', draws)):
                (home / f'{name}.{suffix}').write_text(''.join(json.dumps(x) + '\n' for x in items))
            version = 0 if name == 'control' else 24
            pol = policy(0) if name == 'control' else runs[name[:-5]].checkpoints[24]['policy']
            (home / f'{name}.json').write_text(json.dumps(dict(policy=pol, version=version)))
        (home / 'result.json').write_text(json.dumps(dict(status='evaluated', targets=targets, held_out_tokens=tokens)))
        (home / 'zero_adapter_check.json').write_text(json.dumps(dict(
            control=policy(0), initial=[dict(run=t, policy=policy(0), identical_to_control=True) for t in targets[1:]])))

    def test_passes_and_detects_faults(self):
        bank = dict(banks=dict(held_out=[dict(id='h1', family='addsub', level=1, answer_numerator=3, answer_denominator=1),
                                         dict(id='h2', family='word', level=2, answer_numerator=5, answer_denominator=1)]),
                    evaluation=dict(greedy=[dict(id='h1', seed=11), dict(id='h2', seed=12)],
                                    sampled=[dict(id='h1', seeds=[21, 22])]))
        seeds = (91578,)
        runs = {f'{arm}-91578': fake_run(91578, tag=arm[0]) for arm in ('serial', 'batched')}
        for kwargs, key in (({}, None), (dict(backend='batched'), 'serial_evaluator'), (dict(bad_seed=True), 'seeds')):
            with tempfile.TemporaryDirectory() as tmp:
                self.build(Path(tmp), bank, runs, seeds, **kwargs)
                report = analyze.evaluation_integrity(tmp, bank, arithmetic_v2.grade, runs, seeds)
                self.assertEqual(report['passed'], key is None, kwargs)
                if key:
                    self.assertFalse(report[key])


if __name__ == '__main__':
    unittest.main(verbosity=2)
