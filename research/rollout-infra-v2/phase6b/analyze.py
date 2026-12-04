"""Phase 6B analysis: training receipts, endpoint costs, held-out outcomes and the frozen P1/P2 decisions."""

import argparse
from collections import Counter, defaultdict
from glob import glob
import gzip
import json
from pathlib import Path

import numpy as np

import decide

HERE = Path(__file__).resolve().parent
ARMS = ('fixed4', 'until_mixed', 'cellskip3')
CANDIDATES = ('until_mixed', 'cellskip3')
SEEDS = (84121, 84143, 84163)


def jsonl(pattern):
    paths = glob(str(pattern) + '*')
    if not paths:
        return []
    path, = paths
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def training(home):
    home = Path(home)
    groups, updates, iterations = (jsonl(home / f'{n}.jsonl') for n in ('groups', 'updates', 'iterations'))
    skips = jsonl(home / 'skips.jsonl')
    result = json.loads((home / 'result.json').read_text(encoding='utf-8'))
    # Iteration seconds through the group that produced each version (loop time excludes startup and v0 qualification).
    loop, elapsed, by_version = 0., {}, {0: 0.}
    for it in iterations:
        loop += it['iteration_s']
        if it['update']:
            by_version[it['state']['version']] = loop
    kinds = Counter()
    tokens = Counter()
    for g in groups:
        k = sum(r['reward'] for r in g['rows'])
        n = len(g['rows'])
        kind = 'mixed' if g['mixed'] else 'homogeneous_correct' if k == n else 'homogeneous_incorrect'
        kinds[kind] += 1
        tokens[kind] += g['generated']
    quals = {}
    for p in sorted(home.glob('qualified-v*.json')):
        q = json.loads(p.read_text(encoding='utf-8'))
        quals[q['policy']['version']] = dict(tokens=sum(len(r['generated_ids']) for r in q['rows']), passed=q['passed'],
                                             max_error=max(r['numerics']['max_abs_diff'] for r in q['rows']))
    cells = Counter(f"{g['task']['family']}-{g['task']['level']}" for g in groups)
    skipped_cells = Counter(s['cell'] for s in skips)
    state = result['state']
    return dict(
        status=result['status'], versions=state['version'], groups=len(groups), skipped=len(skips),
        outcomes=dict(kinds), tokens_by_outcome=dict(tokens), group_sizes=dict(sorted(Counter(g.get('group_size', 4) for g in groups).items())),
        training_tokens=state['train_tokens'], qualification_tokens=state['qualification_tokens'],
        total_tokens=state['train_tokens'] + state['qualification_tokens'],
        qualification_versions=len(quals), qualification_all_passed=all(q['passed'] for q in quals.values()),
        max_qualification_error=max(q['max_error'] for q in quals.values()),
        max_train_forward_error=max(r['numerics']['max_abs_diff'] for g in groups for r in g['rows']),
        max_capture_error=max(r['capture']['max_abs_diff'] for g in groups for r in g['rows']),
        loop_s=loop, elapsed_s=state['elapsed_s'], loop_s_by_version=by_version,
        time_components=dict(generation_s=sum(g['generation_s'] for g in groups), forward_s=sum(g['forward_s'] for g in groups),
                             update_s=sum(u['autograd_forward_s'] + u['backward_s'] + u['optimizer_s'] for u in updates),
                             publication_s=sum(u['publication_and_reload_s'] for u in updates),
                             post_qualification_s=sum(it['update']['post_qualification_s'] for it in iterations if it['update'])),
        gradient_l2=[u['gradient_l2_preclip'] for u in updates], parameter_delta_l2=[u['parameter_delta_l2'] for u in updates],
        update_group_sizes=dict(sorted(Counter(u.get('group_size', 4) for u in updates).items())),
        cell_visits=dict(sorted(cells.items())), cell_skips=dict(sorted(skipped_cells.items())))


def outcomes(path):
    table = {}
    for r in jsonl(path):
        table[(r['mode'], r['id'], r['draw'])] = dict(correct=int(r['grading']['correct']), status=r['grading']['status'],
                                                      stratum=f"{r['family']}-{r['level']}", family=r['family'])
    return table


def matrix(tables, mode, prompts):
    """[targets, prompts] of exact-match rates, draws averaged per prompt."""
    out = []
    for t in tables:
        out.append([np.mean([v['correct'] for k, v in t.items() if k[0] == mode and k[1] == p]) for p in prompts])
    return np.array(out)


def transitions(before, after, mode):
    c = Counter()
    for k, b in before.items():
        if k[0] != mode:
            continue
        a = after[k]
        bp, ap = b['status'] == 'parsed', a['status'] == 'parsed'
        if bp and ap:
            c['math_wrong_to_correct'] += int(not b['correct'] and a['correct'])
            c['math_correct_to_wrong'] += int(b['correct'] and not a['correct'])
        c['parse_gain_correct'] += int(not bp and a['correct'])
        c['parse_loss_was_correct'] += int(b['correct'] and not ap)
    return dict(c)


def accuracy(table, mode, family=None):
    rows = [v for k, v in table.items() if k[0] == mode and (family is None or v['family'] == family)]
    return dict(correct=sum(v['correct'] for v in rows), n=len(rows), parsed=sum(v['status'] == 'parsed' for v in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--replay', type=Path, default=HERE.parent / 'phase6a/replay_results.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    targets = {r['name']: r for r in json.loads(args.targets.read_text(encoding='utf-8'))['runs']}
    train = {(arm, s): training(args.runs / arm / f'train-{s}') for arm in ARMS for s in SEEDS}
    control = outcomes(args.evaluation / 'control.jsonl')
    prompts = sorted({k[1] for k in control if k[0] == 'greedy'})
    sampled_prompts = sorted({k[1] for k in control if k[0] == 'sampled'})
    strata = [next(v['stratum'] for k, v in control.items() if k[1] == p) for p in prompts]
    sampled_strata = [next(v['stratum'] for k, v in control.items() if k[1] == p) for p in sampled_prompts]
    families = sorted({v['family'] for v in control.values()})

    def table(arm, seed, version):
        return outcomes(args.evaluation / f'{arm}-{seed}-v{version:03}.jsonl')

    endpoint = {}
    for arm in ARMS:
        for s in SEEDS:
            t = targets[f'{arm}-{s}']
            cum = {int(k): v for k, v in t['cumulative_tokens'].items()}
            run = train[(arm, s)]
            for label, version in (('E_tok', t['e_tok']), ('E_upd', t['e_upd'] if t['e_upd'] is not None else t['last'])):
                tab = table(arm, s, version)
                endpoint[(arm, s, label)] = dict(
                    version=version, reached_v24=t['e_upd'] is not None, tokens=cum[version],
                    loop_s=run['loop_s_by_version'].get(version, 0.), table=tab,
                    greedy=accuracy(tab, 'greedy'), sampled=accuracy(tab, 'sampled'))
    base_g, base_s = accuracy(control, 'greedy'), accuracy(control, 'sampled')
    report = dict(control=dict(greedy=base_g, sampled=base_s,
                               by_family={f: dict(greedy=accuracy(control, 'greedy', f), sampled=accuracy(control, 'sampled', f))
                                          for f in families}),
                  training={f'{a}-{s}': {k: v for k, v in train[(a, s)].items() if k != 'loop_s_by_version'} for a, s in train},
                  endpoints={}, comparisons={}, efficiency={})
    for (arm, s, label), e in endpoint.items():
        gain_g = (e['greedy']['correct'] - base_g['correct']) / base_g['n']
        gain_s = (e['sampled']['correct'] - base_s['correct']) / base_s['n']
        report['endpoints'][f'{arm}-{s}-{label}'] = dict(
            version=e['version'], reached_v24=e['reached_v24'], tokens=e['tokens'], loop_minutes=e['loop_s'] / 60,
            greedy=e['greedy'], sampled=e['sampled'], greedy_gain_pp=100 * gain_g, sampled_gain_pp=100 * gain_s,
            greedy_gain_pp_per_1k_tokens=100 * gain_g / (e['tokens'] / 1000),
            greedy_gain_pp_per_loop_minute=100 * gain_g / (e['loop_s'] / 60) if e['loop_s'] else None,
            by_family={f: accuracy(e['table'], 'greedy', f) for f in families},
            transitions_vs_control=dict(greedy=transitions(control, e['table'], 'greedy'),
                                        sampled=transitions(control, e['table'], 'sampled')))
    # Paired candidate-minus-fixed4 comparisons and the frozen decisions.
    boot = {}
    for cand in CANDIDATES:
        for label in ('E_tok', 'E_upd'):
            for mode, ps, st in (('greedy', prompts, strata), ('sampled', sampled_prompts, sampled_strata)):
                c = matrix([endpoint[(cand, s, label)]['table'] for s in SEEDS], mode, ps)
                f = matrix([endpoint[('fixed4', s, label)]['table'] for s in SEEDS], mode, ps)
                joint = decide.bootstrap(c - f, st)
                prompt_only = decide.bootstrap(c - f, st, seeds_axis=False)
                boot[(cand, label, mode)] = joint
                report['comparisons'][f'{cand}-vs-fixed4/{label}/{mode}'] = dict(
                    estimate_pp=100 * joint['estimate'], per_seed_pp=[100 * x for x in joint['per_seed']],
                    joint_95=[100 * decide.percentile(joint, 2.5), 100 * decide.percentile(joint, 97.5)],
                    prompt_only_95=[100 * decide.percentile(prompt_only, 2.5), 100 * decide.percentile(prompt_only, 97.5)],
                    p_one_sided=joint['p_one_sided'])
    p1 = decide.holm_p1({c: boot[(c, 'E_tok', 'greedy')] for c in CANDIDATES})
    decisions = {}
    for cand in CANDIDATES:
        p2 = decide.p2([dict(reached_v24=endpoint[(cand, s, 'E_upd')]['reached_v24'],
                             tokens_to_v24=endpoint[(cand, s, 'E_upd')]['tokens'],
                             loop_s_to_v24=endpoint[(cand, s, 'E_upd')]['loop_s']) for s in SEEDS],
                       [dict(reached_v24=endpoint[('fixed4', s, 'E_upd')]['reached_v24'],
                             tokens_to_v24=endpoint[('fixed4', s, 'E_upd')]['tokens'],
                             loop_s_to_v24=endpoint[('fixed4', s, 'E_upd')]['loop_s']) for s in SEEDS],
                       boot[(cand, 'E_upd', 'greedy')])
        p1c = {k: (100 * v if k in ('estimate', 'lower_bound') else v) for k, v in p1[cand].items()}
        p1c['per_seed'] = [100 * x for x in p1[cand]['per_seed']]
        decisions[cand] = dict(P1=p1c, P2={k: (100 * v if k in ('ni_estimate', 'ni_lower_bound') else v)
                                           for k, v in p2.items()},
                               outcome=decide.outcome(p1[cand]['passed'], p2))
    report['decisions'] = decisions
    # Replay prediction versus live training (updates per 1k training tokens and per loop minute).
    replay = json.loads(args.replay.read_text(encoding='utf-8'))['summary']
    for arm in ARMS:
        runs = [train[(arm, s)] for s in SEEDS]
        updates = sum(r['versions'] for r in runs)
        report['efficiency'][arm] = dict(
            live_updates=updates, live_training_tokens=sum(r['training_tokens'] for r in runs),
            live_total_tokens=sum(r['total_tokens'] for r in runs),
            live_updates_per_1k_training_tokens=1000 * updates / sum(r['training_tokens'] for r in runs),
            live_updates_per_1k_total_tokens=1000 * updates / sum(r['total_tokens'] for r in runs),
            live_updates_per_loop_minute=updates / (sum(r['loop_s'] for r in runs) / 60),
            live_informative_per_1k_training_tokens=1000 * sum(r['outcomes'].get('mixed', 0) for r in runs)
            / sum(r['training_tokens'] for r in runs),
            replay_updates_per_1k_training_tokens=replay[arm]['updates_per_1k_training_tokens'],
            replay_updates_per_1k_total_tokens=replay[arm]['updates_per_1k_total_tokens'],
            replay_updates_per_loop_minute=replay[arm]['updates_per_loop_minute'])
    args.out.write_text(json.dumps(report, indent=2, default=float) + '\n', encoding='utf-8')
    print(json.dumps(dict(decisions=decisions, efficiency=report['efficiency'],
                          comparisons=report['comparisons']), indent=1, default=float))


if __name__ == '__main__':
    main()
