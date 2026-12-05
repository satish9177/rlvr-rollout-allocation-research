"""Phase 7B analysis: gates, measurements and divergence for the bounded serial-vs-batched fixed4 comparison,
plus the development-only evaluation-integration smoke. Reads receipts only; CPU is enough.

Usage: python analyze.py RUNS --archive PHASE6B_FIXED4_84121 --archive-timing archive_timing.json
                         --phase7a-decision decision.json --smoke-bank bank_eval_smoke.json
                         --heldout-bank bank_c_v2_heldout2.json --out phase7b.json
Exit 0: every gate passed. Exit 47: at least one gate failed (the report is still written).
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase4b'), str(V2 / 'phase3'), str(V2 / 'phase4d'),
                str(V2 / 'phase5a')]

CAPTURE, TEACHER = 1e-5, 1e-4
UPDATES, MAX_GROUPS, GROUP, SEED = 24, 96, 4, 84121
TIMING_RATIO = .75
FIELDS = ('seed', 'prompt_ids', 'generated_ids', 'truncated', 'behavior_logp', 'phase1_logp', 'policy', 'reward',
          'advantage', 'forward_logp')
COMPONENTS = ('generation_s', 'teacher_forward_s', 'update_s', 'publication_s', 'post_qualification_s', 'reward_s')


def lines(path):
    path = Path(path)
    if not path.exists() and Path(str(path) + '.gz').exists():
        path = Path(str(path) + '.gz')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def quantiles(values):
    values = sorted(values)
    if not values:
        return None
    pick = lambda q: values[min(len(values) - 1, int(q * (len(values) - 1) + .5))]  # noqa: E731
    return dict(n=len(values), p50=pick(.5), p90=pick(.9), p99=pick(.99), max=values[-1], mean=mean(values))


class Run:
    """Receipts of one train run directory."""

    def __init__(self, home):
        self.home = Path(home)
        self.groups = lines(self.home / 'groups.jsonl')
        self.updates = lines(self.home / 'updates.jsonl')
        self.iterations = lines(self.home / 'iterations.jsonl')
        self.result = read(self.home / 'result.json')
        self.version = self.result['state']['version']
        self.checkpoints = {v: read(self.home / f'checkpoint-{v:03}.json') for v in range(1, self.version + 1)}
        self.qualified = {v: read(self.home / f'qualified-v{v:03}.json') for v in range(self.version + 1)}
        self.v0 = read(self.home / 'policies/v000/policy.json')['policy']

    def policy(self, version):
        return self.v0 if version == 0 else self.checkpoints[version]['policy']

    def training_rows(self):
        return [r for g in self.groups for r in g['rows']]

    def qualification_rows(self):
        return [r for q in self.qualified.values() for r in q['rows']]


# ---------------------------------------------------------------- gates

def correctness(run, backend):
    """Every historical gate on one arm, from its receipts (and the published files)."""
    import adapter8
    from freeze_hf_bank import derived_seed
    rows = run.training_rows() + run.qualification_rows()
    base = run.v0['base']
    gates = {}
    gates['capture'] = all(r['capture']['passed'] and r['capture']['max_abs_diff'] <= CAPTURE
                           and r['capture']['mean_abs_diff'] <= CAPTURE for r in rows)
    gates['teacher'] = all(r['numerics']['passed'] and r['numerics']['max_abs_diff'] <= TEACHER
                           and r['numerics']['mean_abs_diff'] <= TEACHER for r in rows)
    gates['backend_tag'] = all(r.get('backend', 'hf-serial') == backend for r in rows)
    # Published and read back: the files hash to the receipt, which matches the checkpoint and the update target.
    published = []
    for v in range(run.version + 1):
        try:
            policy = adapter8.inspect(run.home / f'policies/v{v:03}', base)
            published.append(policy.receipt() == run.policy(v)
                             and (v == 0 or run.updates[v - 1]['target'] == run.policy(v)))
        except (ValueError, FileNotFoundError):
            published.append(False)
    gates['published_and_read_back'] = all(published) and len(published) == UPDATES + 1
    # Fresh qualification after every update, on the new policy, with the frozen qualification seeds.
    gates['fresh_qualification'] = len(run.qualified) == UPDATES + 1 and all(
        q['passed'] and q['policy'] == run.policy(v) and len(q['rows']) == GROUP
        and all(r['policy'] == run.policy(v) and r['seed'] == derived_seed('qualification', SEED, v, i)
                for i, r in enumerate(q['rows']))
        for v, q in run.qualified.items())
    # No stale-policy responses: every training row was drawn by the policy current at its group.
    version, stale = 0, 0
    update_groups = {u['group'] for u in run.updates}
    for g in run.groups:
        current = run.policy(version)
        stale += sum(r['policy'] != current for r in g['rows']) + int(g['policy'] != current)
        if g['group'] in update_groups:
            version += 1
    gates['no_stale_policy'] = stale == 0 and version == run.version
    gates['finite_updates'] = all(isfinite(u['gradient_l2_preclip']) and u['gradient_l2_preclip'] > 0
                                  and isfinite(u['parameter_delta_l2']) and u['parameter_delta_l2'] > 0
                                  for u in run.updates)
    fingerprint = run.result.get('base_fingerprint') or {}
    gates['frozen_base_unchanged'] = (bool(fingerprint.get('unchanged'))
                                      and all(r['policy']['base'] == base for r in rows))
    gates['updates_within_budget'] = (run.result['status'] == 'update_target_reached' and run.version == UPDATES
                                      and len(run.updates) == UPDATES and len(run.groups) <= MAX_GROUPS)
    gates['groups_are_complete'] = all(len(g['rows']) == GROUP and len({r['seed'] for r in g['rows']}) == GROUP
                                       for g in run.groups)
    return gates, dict(stale_rows=stale, base=base, base_fingerprint=fingerprint)


def optimizer_steps(home, version):
    import torch
    state = torch.load(Path(home) / f'optimizer/v{version:03}.pt', map_location='cpu')['state']
    return sorted({int(s['step'].item()) for s in state.values()})


def reproduction(run, archive):
    """The fresh serial control must equal the archived Phase 6B run of the same seed bit for bit."""
    import torch
    from safetensors.torch import load_file
    archive = Path(archive)
    old = Run.__new__(Run)
    old.home = archive
    old.groups, old.updates = lines(archive / 'groups.jsonl'), lines(archive / 'updates.jsonl')
    report = dict(groups=len(run.groups), archived_groups=len(old.groups))
    report['groups_identical'] = len(run.groups) == len(old.groups) and all(
        a['group'] == b['group'] and a['mixed'] == b['mixed'] and a['task']['id'] == b['task']['id']
        and all(x[f] == y[f] for x, y in zip(a['rows'], b['rows'], strict=True) for f in FIELDS)
        for a, b in zip(run.groups, old.groups))
    report['updates_identical'] = len(run.updates) == len(old.updates) and all(
        a['group'] == b['group'] and a['source'] == b['source'] and a['target'] == b['target']
        and a['optimizer_sha256'] == b['optimizer_sha256']
        and a['gradient_l2_preclip'] == b['gradient_l2_preclip'] and a['parameter_delta_l2'] == b['parameter_delta_l2']
        for a, b in zip(run.updates, old.updates))
    report['checkpoints_identical'] = all(
        run.checkpoints[v]['policy'] == read(archive / f'checkpoint-{v:03}.json')['policy'] for v in range(1, UPDATES + 1))
    report['qualification_identical'] = all(
        all(x[f] == y[f] for x, y in zip(run.qualified[v]['rows'], read(archive / f'qualified-v{v:03}.json')['rows'],
                                         strict=True)
            for f in ('seed', 'generated_ids', 'behavior_logp', 'phase1_logp', 'forward_logp', 'policy'))
        for v in range(UPDATES + 1))
    tensors = {}
    for path in sorted((archive / 'policies').glob('v*')):
        x, y = load_file(run.home / 'policies' / path.name / 'adapter_model.safetensors'), \
            load_file(path / 'adapter_model.safetensors')
        tensors[path.name] = x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    report['adapter_tensors_identical'] = tensors
    moments = {}
    for path in sorted((archive / 'optimizer').glob('v*.pt')):
        x = torch.load(run.home / 'optimizer' / path.name, map_location='cpu')['state']
        y = torch.load(path, map_location='cpu')['state']
        moments[path.stem] = x.keys() == y.keys() and all(
            torch.equal(x[k][m], y[k][m]) for k in x for m in ('step', 'exp_avg', 'exp_avg_sq'))
    report['optimizer_states_identical'] = moments
    report['passed'] = (report['groups_identical'] and report['updates_identical'] and report['checkpoints_identical']
                        and report['qualification_identical'] and bool(tensors) and all(tensors.values())
                        and bool(moments) and all(moments.values()))
    return report


# ---------------------------------------------------------------- measurements

def components(run):
    updates = [i['update'] for i in run.iterations if i.get('update')]
    return dict(
        generation_s=sum(g['generation_s'] for g in run.groups),
        teacher_forward_s=sum(g['forward_s'] for g in run.groups),
        update_s=sum(u['autograd_forward_s'] + u['backward_s'] + u['optimizer_s'] for u in updates),
        autograd_forward_s=sum(u['autograd_forward_s'] for u in updates),
        backward_s=sum(u['backward_s'] for u in updates),
        optimizer_s=sum(u['optimizer_s'] for u in updates),
        publication_s=sum(u['publication_and_reload_s'] for u in updates),
        post_qualification_s=sum(u['post_qualification_s'] for u in updates),
        reward_s=sum(g['reward_s'] for g in run.groups))


def measurements(run):
    parts = components(run)
    loop = sum(i['iteration_s'] for i in run.iterations)
    tokens = sum(g['generated'] for g in run.groups)
    q_tokens = sum(len(r['generated_ids']) for r in run.qualification_rows())
    rows = run.training_rows() + run.qualification_rows()
    capture = [r['capture']['max_abs_diff'] for r in rows]
    teacher = [r['numerics']['max_abs_diff'] for r in rows]
    teacher_mean = [r['numerics']['mean_abs_diff'] for r in rows]
    return dict(
        loop_s=loop, elapsed_s=run.result['state']['elapsed_s'], startup_s=run.result['state']['elapsed_s'] - loop,
        components=parts, shares={k: v / loop for k, v in parts.items()},
        groups=len(run.groups), informative=sum(g['mixed'] for g in run.groups),
        homogeneous=sum(not g['mixed'] for g in run.groups), responses=sum(len(g['rows']) for g in run.groups),
        train_tokens=tokens, qualification_tokens=q_tokens, updates=len(run.updates),
        optimizer_steps=optimizer_steps(run.home, run.version),
        generation_tokens_per_s=tokens / parts['generation_s'],
        qualification_tokens_per_s=sum(len(r['generated_ids']) for v, q in run.qualified.items() if v
                                       for r in q['rows']) / parts['post_qualification_s'],
        teacher_tokens_per_s=tokens / parts['teacher_forward_s'],
        peak_allocated=max(i['memory']['peak_allocated'] for i in run.iterations),
        peak_reserved=max(i['memory']['peak_reserved'] for i in run.iterations),
        gradient_l2_preclip=[u['gradient_l2_preclip'] for u in run.updates],
        parameter_delta_l2=[u['parameter_delta_l2'] for u in run.updates],
        numerics=dict(
            capture_max=quantiles(capture), teacher_max=quantiles(teacher), teacher_mean=quantiles(teacher_mean),
            closest_margin=dict(capture=CAPTURE - max(capture), capture_fraction_of_gate=max(capture) / CAPTURE,
                                teacher=TEACHER - max(teacher), teacher_fraction_of_gate=max(teacher) / TEACHER,
                                teacher_mean_fraction_of_gate=max(teacher_mean) / TEACHER),
            rows=len(rows)))


def effective_delta(path):
    """Per-module LoRA weight change B @ A (alpha / r = 1) of one published adapter."""
    import adapter8
    from safetensors.torch import load_file
    state = load_file(Path(path) / 'adapter_model.safetensors')
    return [state[adapter8.KEYS[2 * i + 1]] @ state[adapter8.KEYS[2 * i]] for i in range(len(adapter8.MODULES))]


def divergence(serial, batched):
    """Where the batched trajectory first departs from the serial one, and how far the policies drift apart."""
    import torch
    out = dict(first_token_divergence=None, first_logp_difference=None, first_decision_difference=None,
               first_task_difference=None)
    matched, max_logp_before = [], 0.
    for position, (a, b) in enumerate(zip(serial.groups, batched.groups)):
        if out['first_task_difference'] is None and a['task']['id'] != b['task']['id']:
            out['first_task_difference'] = dict(position=position, group=a['group'])
        if [r['seed'] for r in a['rows']] != [r['seed'] for r in b['rows']]:
            out.setdefault('seed_mismatch', position)
        same_tokens = [r['generated_ids'] for r in a['rows']] == [r['generated_ids'] for r in b['rows']]
        if out['first_token_divergence'] is None:
            if same_tokens:
                matched.append(position)
                max_logp_before = max([max_logp_before] + [abs(p - q) for x, y in zip(a['rows'], b['rows'])
                                                           for p, q in zip(x['behavior_logp'], y['behavior_logp'])])
            else:
                row = next(i for i, (x, y) in enumerate(zip(a['rows'], b['rows']))
                           if x['generated_ids'] != y['generated_ids'])
                x, y = a['rows'][row]['generated_ids'], b['rows'][row]['generated_ids']
                step = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
                out['first_token_divergence'] = dict(position=position, group=a['group'], row=row, step=step,
                                                     serial_policy_version=a['policy']['version'],
                                                     batched_policy_version=b['policy']['version'])
        if out['first_logp_difference'] is None and any(
                x['behavior_logp'] != y['behavior_logp'] for x, y in zip(a['rows'], b['rows'])):
            out['first_logp_difference'] = dict(position=position, group=a['group'])
        if out['first_decision_difference'] is None and a['mixed'] != b['mixed']:
            out['first_decision_difference'] = dict(position=position, group=a['group'])
    out['groups_compared'] = min(len(serial.groups), len(batched.groups))
    out['token_identical_prefix_groups'] = len(matched)
    out['max_behavior_logp_difference_in_identical_prefix'] = max_logp_before
    out['first_update_target_difference'] = next(
        (i + 1 for i, (a, b) in enumerate(zip(serial.updates, batched.updates)) if a['target'] != b['target']), None)
    out['update_groups_equal'] = [u['group'] for u in serial.updates] == [u['group'] for u in batched.updates]
    out['first_qualification_token_difference'] = next(
        (v for v in range(min(serial.version, batched.version) + 1)
         if [r['generated_ids'] for r in serial.qualified[v]['rows']]
         != [r['generated_ids'] for r in batched.qualified[v]['rows']]), None)
    drift = []
    for v in range(1, min(serial.version, batched.version) + 1):
        s = effective_delta(serial.home / f'policies/v{v:03}')
        b = effective_delta(batched.home / f'policies/v{v:03}')
        difference = sum(float(torch.linalg.norm(x - y)) ** 2 for x, y in zip(s, b)) ** .5
        size = sum(float(torch.linalg.norm(x)) ** 2 for x in s) ** .5
        drift.append(dict(version=v, delta_w_difference=difference, serial_delta_w=size,
                          relative=difference / size if size else None))
    out['policy_drift'] = drift
    # Controlled in situ: groups whose requests and tokens are identical in both arms.
    out['matched_prefix_generation'] = dict(
        groups=len(matched),
        serial_s=sum(serial.groups[p]['generation_s'] for p in matched),
        batched_s=sum(batched.groups[p]['generation_s'] for p in matched))
    if matched:
        m = out['matched_prefix_generation']
        m['speedup'] = m['serial_s'] / m['batched_s']
    return out


# ---------------------------------------------------------------- board and campaign windows

def windows(path):
    starts, out = {}, {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == 'start':
            starts[parts[0]] = datetime.fromisoformat(parts[2].replace('Z', '+00:00'))
        elif len(parts) == 3 and parts[1].startswith('exit='):
            out[parts[0]] = dict(start=starts[parts[0]], stop=datetime.fromisoformat(parts[2].replace('Z', '+00:00')),
                                 exit=int(parts[1][5:]))
    return out


def board(path, spans):
    samples = []
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        try:
            when = datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
            samples.append((when, int(parts[1]), int(parts[4])))
        except (ValueError, IndexError):
            continue
    out = {}
    for name, span in spans.items():
        inside = [s for s in samples if span['start'] <= s[0] <= span['stop']]
        if inside:
            out[name] = dict(samples=len(inside), mean_utilization=mean(s[2] for s in inside),
                             median_utilization=median(s[2] for s in inside), max_used_mib=max(s[1] for s in inside))
    return out


# ---------------------------------------------------------------- evaluation-integration smoke

def plan(bank):
    greedy, sampled = bank['evaluation']['greedy'], bank['evaluation']['sampled']
    return ([('greedy', r['id'], r['seed'], 0) for r in greedy]
            + [('sampled', r['id'], s, d) for r in sampled for d, s in enumerate(r['seeds'])])


def smoke(serial_dir, batched_dir, bank, heldout_bank, grade):
    serial_dir, batched_dir = Path(serial_dir), Path(batched_dir)
    held = heldout_bank['banks']['held_out']
    forbidden = {r['id'] for r in held} | {r['question'] for r in held}
    development = {r['id']: r for r in bank['banks']['development']}
    report = dict(development_only=all(r['id'] not in forbidden and r['question'] not in forbidden
                                       and development.get(r['id']) == r for r in bank['banks']['held_out'])
                  and all(e[1] in development for e in plan(bank)))
    expected = plan(bank)
    arms = {}
    for label, home in (('serial', serial_dir), ('batched', batched_dir)):
        result = read(home / 'result.json')
        targets = result['targets']
        arm = dict(status=result['status'], targets=targets, receipts=True, order=True, seeds=True, grading=True,
                   capture=True, backend=True, requests=0, held_out_tokens=result['held_out_tokens'],
                   seconds={})
        tokens = 0
        for name in targets:
            receipt_ok = (home / f'{name}.json').exists() and (home / f'{name}.draws.jsonl').exists()
            rows, draws = lines(home / f'{name}.jsonl'), lines(home / f'{name}.draws.jsonl')
            arm['receipts'] &= receipt_ok and len(rows) == len(draws) == len(expected)
            arm['order'] &= [(r['mode'], r['id'], r['draw']) for r in rows] == [(m, i, d) for m, i, _, d in expected]
            arm['order'] &= [d['request_id'] for d in draws] == [f'{name}/{m}/{i}/{d}' for m, i, _, d in expected]
            arm['seeds'] &= [d['seed'] for d in draws] == [s for _, _, s, _ in expected]
            for row, draw in zip(rows, draws):
                task = development[row['id']]
                regraded = grade(draw['text'], Fraction(task['answer_numerator'], task['answer_denominator']))
                arm['grading'] &= (row['text'] == draw['text'] and row['tokens'] == len(draw['generated_ids'])
                                   and row['grading'] == asdict(regraded))
                if row['mode'] == 'sampled':
                    arm['capture'] &= draw['capture']['passed'] and draw['capture']['max_abs_diff'] <= CAPTURE
                arm['backend'] &= draw.get('backend', 'hf-serial') == label.replace('serial', 'hf-serial')
                tokens += len(draw['generated_ids'])
            arm['requests'] += len(rows)
            arm['seconds'][name] = read(home / f'{name}.json')['seconds']
        arm['tokens'] = tokens
        arm['ledger_matches'] = tokens == result['held_out_tokens']
        arm['zero_adapter_check'] = (home / 'zero_adapter_check.json').exists()
        arms[label] = arm
    report['arms'] = arms
    comparison = dict(greedy_identical=0, greedy_total=0, sampled_identical=0, sampled_total=0,
                      grading_identical=0, prompts_identical=True)
    for name in arms['serial']['targets']:
        for a, b in zip(lines(serial_dir / f'{name}.draws.jsonl'), lines(batched_dir / f'{name}.draws.jsonl')):
            mode = a['request_id'].split('/')[1]
            comparison[f'{mode}_total'] += 1
            comparison[f'{mode}_identical'] += a['generated_ids'] == b['generated_ids']
            comparison['prompts_identical'] &= a['prompt_ids'] == b['prompt_ids']
        for a, b in zip(lines(serial_dir / f'{name}.jsonl'), lines(batched_dir / f'{name}.jsonl')):
            comparison['grading_identical'] += a['grading'] == b['grading']
    comparison['seconds_serial'] = sum(arms['serial']['seconds'].values())
    comparison['seconds_batched'] = sum(arms['batched']['seconds'].values())
    comparison['speedup'] = ratio(comparison['seconds_serial'], comparison['seconds_batched'])
    report['comparison'] = comparison
    report['passed'] = (report['development_only'] and arms['serial']['targets'] == arms['batched']['targets']
                        and comparison['prompts_identical']
                        and all(a['status'] == 'evaluated' and a['receipts'] and a['order'] and a['seeds']
                                and a['grading'] and a['capture'] and a['backend'] and a['ledger_matches']
                                and a['zero_adapter_check'] for a in arms.values()))
    return report


# ---------------------------------------------------------------- main

def ratio(a, b):
    return a / b if b else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--archive-timing', type=Path, required=True)
    parser.add_argument('--phase7a-decision', type=Path, required=True)
    parser.add_argument('--smoke-bank', type=Path, required=True)
    parser.add_argument('--heldout-bank', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import arithmetic_v2
    serial, batched = Run(args.runs / 'serial'), Run(args.runs / 'batched')
    archived_loop = read(args.archive_timing)['training']['runs'][f'fixed4-{SEED}']['loop_s']
    gates = {}
    serial_gates, serial_info = correctness(serial, 'hf-serial')
    batched_gates, batched_info = correctness(batched, 'batched')
    gates.update({f'serial.{k}': v for k, v in serial_gates.items()})
    gates.update({f'batched.{k}': v for k, v in batched_gates.items()})
    repro = reproduction(serial, args.archive)
    gates['serial.reproduces_phase6b'] = repro['passed']
    m = dict(serial=measurements(serial), batched=measurements(batched))
    gates['timing.archived'] = m['batched']['loop_s'] <= TIMING_RATIO * archived_loop
    gates['timing.same_session'] = m['batched']['loop_s'] <= TIMING_RATIO * m['serial']['loop_s']
    spans = windows(args.runs / 'campaign.txt')
    smoke_report = smoke(args.runs / 'eval-serial', args.runs / 'eval-batched', read(args.smoke_bank),
                         read(args.heldout_bank), arithmetic_v2.grade)
    gates['evaluation_smoke'] = smoke_report['passed']
    s, b = m['serial'], m['batched']
    speedups = dict(
        rollout_generation=ratio(s['components']['generation_s'], b['components']['generation_s']),
        rollout_generation_per_token=ratio(b['generation_tokens_per_s'], s['generation_tokens_per_s']),
        qualification=ratio(s['components']['post_qualification_s'], b['components']['post_qualification_s']),
        teacher_forward=ratio(s['components']['teacher_forward_s'], b['components']['teacher_forward_s']),
        update=ratio(s['components']['update_s'], b['components']['update_s']),
        publication=ratio(s['components']['publication_s'], b['components']['publication_s']),
        training_loop=ratio(s['loop_s'], b['loop_s']),
        process_wall=ratio((spans['serial']['stop'] - spans['serial']['start']).total_seconds(),
                           (spans['batched']['stop'] - spans['batched']['start']).total_seconds()),
        loop_vs_archived_serial=ratio(archived_loop, b['loop_s']))
    controlled = read(args.phase7a_decision)['decisions']
    report = dict(
        gates=gates, passed=all(gates.values()),
        decision=dict(bounded_fixed4_training='QUALIFIED' if all(gates.values()) else 'NOT QUALIFIED',
                      blockers=[k for k, v in gates.items() if not v]),
        timing=dict(archived_serial_loop_s=archived_loop, fresh_serial_loop_s=s['loop_s'], batched_loop_s=b['loop_s'],
                    limit_archived_s=TIMING_RATIO * archived_loop, limit_same_session_s=TIMING_RATIO * s['loop_s'],
                    batched_over_archived=b['loop_s'] / archived_loop, batched_over_fresh=b['loop_s'] / s['loop_s'],
                    fresh_serial_over_archived=s['loop_s'] / archived_loop),
        realized_speedups=speedups,
        controlled_phase7a_speedups=dict(fixed4_rollout=controlled['fixed4_rollout']['speedups'],
                                         qualification=controlled['qualification']['speedups']),
        process_wall_s={k: (v['stop'] - v['start']).total_seconds() for k, v in spans.items()},
        campaign_exits={k: v['exit'] for k, v in spans.items()},
        measurements=m, reproduction=repro, divergence=divergence(serial, batched),
        info=dict(serial=serial_info, batched=batched_info),
        board=board(args.runs / 'board.csv', spans), evaluation_smoke=smoke_report)
    args.out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(gates=gates, decision=report['decision'], timing=report['timing'], speedups=speedups,
                          divergence={k: v for k, v in report['divergence'].items() if k != 'policy_drift'},
                          smoke=smoke_report['comparison']), indent=1, default=str))
    return 0 if report['passed'] else 47


if __name__ == '__main__':
    sys.exit(main())
