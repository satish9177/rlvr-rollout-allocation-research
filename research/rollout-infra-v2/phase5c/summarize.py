"""CPU summary of a Phase 5C run: gates, costs, curves and the locked held-out comparison."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

SEEDS = (84121, 84143, 84163)
REPLICATES, BOOTSTRAP_SEED = 10_000, 84517


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def outcomes(path):
    table = {}
    for r in rows(path):
        table[(r['mode'], r['id'], r['draw'])] = dict(
            correct=int(r['grading']['correct']), parsed=r['grading']['status'] == 'parsed',
            compliant=bool(r['grading']['compliant']), truncated=bool(r['truncated']), tokens=r['tokens'],
            stratum=(r['family'], r['level']), status=r['grading']['status'])
    return table


def bootstrap(control, endpoints, mode, seeds_axis, rng):
    keys = sorted(k for k in control if k[0] == mode)
    prompts = sorted({k[1] for k in keys})
    strata = defaultdict(list)
    for p in prompts:
        strata[next(control[k]['stratum'] for k in keys if k[1] == p)].append(p)
    # diff[s, p] = endpoint minus control, averaged over a prompt's draws.
    diff = np.array([[np.mean([endpoints[s][k]['correct'] - control[k]['correct'] for k in keys if k[1] == p])
                      for p in prompts] for s in range(len(endpoints))])
    index = {p: i for i, p in enumerate(prompts)}
    groups = [np.array([index[p] for p in members]) for members in strata.values()]
    estimates = np.empty(REPLICATES)
    for b in range(REPLICATES):
        chosen = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        seeds = rng.integers(0, len(endpoints), len(endpoints)) if seeds_axis else np.arange(len(endpoints))
        estimates[b] = diff[seeds][:, chosen].mean()
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return dict(estimate=float(diff.mean()), lower=float(lo), upper=float(hi),
                per_seed=[float(x) for x in diff.mean(axis=1)], prompts=len(prompts))


def transitions(control, endpoint, mode):
    counts = defaultdict(int)
    for k, before in control.items():
        if k[0] != mode:
            continue
        after = endpoint[k]
        if before['parsed'] and after['parsed']:
            counts['both_parseable'] += 1
            counts['wrong_to_correct'] += int(not before['correct'] and after['correct'])
            counts['correct_to_wrong'] += int(before['correct'] and not after['correct'])
        counts['newly_parseable_correct'] += int(not before['parsed'] and after['correct'])
        counts['lost_parse_was_correct'] += int(before['correct'] and not after['parsed'])
    counts['net_parseable'] = counts['wrong_to_correct'] - counts['correct_to_wrong']
    return dict(counts)


def describe(table, mode):
    selected = [v for k, v in table.items() if k[0] == mode]
    return dict(n=len(selected), correct=sum(v['correct'] for v in selected), parsed=sum(v['parsed'] for v in selected),
                strict_format=sum(v['compliant'] for v in selected), truncated=sum(v['truncated'] for v in selected),
                unresolved=sum(v['status'] != 'parsed' for v in selected), tokens=sum(v['tokens'] for v in selected),
                statuses=dict(sorted({s: sum(v['status'] == s for v in selected) for s in
                                      {v['status'] for v in selected}}.items())))


def training(run, seed):
    home = run / f'train-{seed}'
    groups = rows(home / 'groups.jsonl')
    updates = rows(home / 'updates.jsonl') if (home / 'updates.jsonl').exists() else []
    iterations = rows(home / 'iterations.jsonl')
    quals = [load(p) for p in sorted(home.glob('qualified-v*.json'))]
    train_err = max(r['numerics']['max_abs_diff'] for g in groups for r in g['rows'])
    qual_err = max(r['numerics']['max_abs_diff'] for q in quals for r in q['rows'])
    seconds = iterations[-1]['state']['elapsed_s']
    tokens = sum(g['generated'] for g in groups)
    informative = sum(g['mixed'] for g in groups)
    return dict(seed=seed, groups=len(groups), informative=informative, updates=len(updates),
                qualified_versions=len(quals) - 1, train_tokens=tokens,
                reward_mean=float(np.mean([r['reward'] for g in groups for r in g['rows']])),
                informative_per_1000_tokens=1000 * informative / tokens, informative_per_minute=60 * informative / seconds,
                elapsed_s=seconds, max_train_forward_error=train_err, max_qualification_error=qual_err,
                max_capture_error=max(r['capture']['max_abs_diff'] for g in groups for r in g['rows']),
                gradient_l2_preclip=[u['gradient_l2_preclip'] for u in updates],
                parameter_delta_l2=[u['parameter_delta_l2'] for u in updates],
                peak_allocated_gib=max(i['memory']['peak_allocated'] for i in iterations) / 2**30,
                min_free_gib=min(i['memory']['free'] for i in iterations) / 2**30)


def first(run, *names):
    """The first existing path among the pipeline layout and the per-job layout."""
    return next((run / n for n in names if (run / n).exists()), run / names[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run = args.run
    summary = dict(run=run.name)
    for name, files in (('screen', ('screen/screen.json',)),
                        ('confirm', ('confirm/calibration.json', 'd-confirm/calibration/calibration.json'))):
        path = first(run, *files)
        if path.exists():
            data = load(path)
            summary[name] = {k: data[k] for k in data if k not in ('prompts', 'policy', 'prefix_checks')}
            if name == 'confirm':
                checks = data['prefix_checks']
                summary[name]['prefix_checks'] = dict(n=len(checks), all_equal=all(c['equal_ids'] for c in checks),
                                                      max_logp_diff=max(c['max_logp_diff'] for c in checks))
    for kind in ('v0', 'synthetic'):
        path = first(run, f'qualify-{kind}/qualification.json', f'd-qualify/qualify-{kind}/qualification.json')
        if path.exists():
            q = load(path)
            summary[f'qualify_{kind}'] = dict(passed=q['passed'], trainable=q['trainable'],
                                              max_logp_change=q['max_logp_change'],
                                              max_forward_error=max(r['numerics']['max_abs_diff'] for r in q['rows']),
                                              warmup=q['warmup'])
    if (run / 'train-84121/pilot_gate.json').exists():
        summary['pilot_gate'] = load(run / 'train-84121/pilot_gate.json')
    summary['training'] = [training(run, s) for s in SEEDS if (run / f'train-{s}/groups.jsonl').exists()]
    evaluation = first(run, 'evaluate', 'evaluate-d/evaluate')
    if (evaluation / 'result.json').exists():
        result = load(evaluation / 'result.json')
        control = outcomes(evaluation / 'control.jsonl')
        names = [result['endpoints'][str(s)] for s in SEEDS]
        ends = [outcomes(evaluation / f'{n}.jsonl') for n in names]
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        held = dict(endpoints=names, zero_adapter=load(evaluation / 'zero_adapter_check.json'),
                    control={m: describe(control, m) for m in ('greedy', 'sampled')},
                    trained={n: {m: describe(e, m) for m in ('greedy', 'sampled')} for n, e in zip(names, ends)})
        for mode in ('greedy', 'sampled'):
            held[f'{mode}_joint'] = bootstrap(control, ends, mode, True, rng)
            held[f'{mode}_prompt_only'] = bootstrap(control, ends, mode, False, rng)
            held[f'{mode}_transitions'] = {n: transitions(control, e, mode) for n, e in zip(names, ends)}
        net = sum(t['net_parseable'] for mode in ('greedy', 'sampled') for t in held[f'{mode}_transitions'].values())
        criteria = dict(greedy_gain_at_least_5pp=held['greedy_joint']['estimate'] >= .05,
                        greedy_lower_bound_positive=held['greedy_joint']['lower'] > 0,
                        sampled_change_nonnegative=held['sampled_joint']['estimate'] >= 0,
                        net_parseable_wrong_to_correct_positive=net > 0)
        held['criteria'] = dict(criteria, net_parseable_wrong_to_correct=net, passed=all(criteria.values()))
        curve = defaultdict(lambda: [0, 0])
        for r in rows(evaluation / 'curve.jsonl'):
            curve[r['target']][0] += int(r['grading']['correct'])
            curve[r['target']][1] += 1
        held['development_curve'] = {k: f'{a}/{b}' for k, (a, b) in sorted(curve.items())}
        held['tokens'] = dict(curve=result['curve_tokens'], held_out=result['held_out_tokens'])
        summary['held_out'] = held
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
