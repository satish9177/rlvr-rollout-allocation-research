"""Stage 1: group, token, time and learning utilization of the archived Phase 5D training run."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from archive import SEEDS, held_out, qualification_tokens, stream

HERE = Path(__file__).resolve().parent


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def outcome(group):
    k = sum(d['reward'] for d in group['draws'])
    return 'all_correct' if k == 4 else 'all_incorrect' if k == 0 else f'mixed_{k}of4'


def rate(groups):
    return dict(groups=len(groups), informative=sum(g['mixed'] for g in groups),
                informative_rate=round(sum(g['mixed'] for g in groups) / len(groups), 4) if groups else None,
                mean_reward=round(mean(d['reward'] for g in groups for d in g['draws']), 4) if groups else None)


def lengths(draws):
    values = [d['tokens'] for d in draws]
    return dict(n=len(values), mean=round(mean(values), 2), median=median(values), p90=quantile(values, .9),
                max=max(values), truncated=sum(d['truncated'] for d in draws))


def linear_fit(xs, ys):
    """Least squares y = a*draws + b*tokens through the origin, for per-draw and per-token generation cost."""
    s11 = sum(x[0] * x[0] for x in xs)
    s12 = sum(x[0] * x[1] for x in xs)
    s22 = sum(x[1] * x[1] for x in xs)
    t1 = sum(x[0] * y for x, y in zip(xs, ys))
    t2 = sum(x[1] * y for x, y in zip(xs, ys))
    det = s11 * s22 - s12 * s12
    return (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det


def analyze():
    groups = [g for seed in SEEDS for g in stream(seed)]
    draws = [d for g in groups for d in g['draws']]
    report = dict(groups=len(groups), draws=len(draws), per_seed={})
    for seed in SEEDS:
        mine = [g for g in groups if g['seed'] == seed]
        qual = qualification_tokens(seed)
        report['per_seed'][seed] = dict(
            groups=len(mine), informative=sum(g['mixed'] for g in mine), updates=sum(g['update'] for g in mine),
            training_tokens=sum(d['tokens'] for g in mine for d in g['draws']),
            qualification_tokens=sum(qual.values()), qualification_versions=len(qual))
    patterns = Counter(outcome(g) for g in groups)
    report['outcomes'] = dict(sorted(patterns.items()))
    tokens = defaultdict(int)
    for g in groups:
        kind = outcome(g)
        tokens['homogeneous_correct' if kind == 'all_correct' else 'homogeneous_incorrect'
               if kind == 'all_incorrect' else 'mixed'] += sum(d['tokens'] for d in g['draws'])
    total = sum(tokens.values())
    report['training_tokens'] = dict(tokens, total=total,
                                     homogeneous_share=round((total - tokens['mixed']) / total, 4))
    report['by_family'] = {f: rate([g for g in groups if g['family'] == f]) for f in sorted({g['family'] for g in groups})}
    report['by_family_level'] = {f'{f}-{l}': rate([g for g in groups if (g['family'], g['level']) == (f, l)])
                                 for f in sorted({g['family'] for g in groups}) for l in (1, 2)}
    bins = ((0, 7), (8, 15), (16, 23))
    report['by_policy_version'] = {f'v{a:02}-v{b:02}': rate([g for g in groups if a <= g['version'] <= b]) for a, b in bins}
    report['family_by_version'] = {f: {f'v{a:02}-v{b:02}': rate([g for g in groups if g['family'] == f and a <= g['version'] <= b])
                                       for a, b in bins} for f in report['by_family']}
    report['lengths'] = dict(all=lengths(draws), correct=lengths([d for d in draws if d['reward']]),
                             incorrect=lengths([d for d in draws if not d['reward']]),
                             by_family={f: lengths([d for g in groups if g['family'] == f for d in g['draws']])
                                        for f in report['by_family']})
    # Ordered reward prefixes, which are what a sequential allocator can see.
    prefix = Counter()
    for g in groups:
        r = [d['reward'] for d in g['draws']]
        first2, first3 = len(set(r[:2])) == 1, len(set(r[:3])) == 1
        prefix['first2_equal'] += first2
        prefix['first3_equal'] += first3
        prefix['first3_equal_then_differs'] += first3 and len(set(r)) > 1
        prefix['first2_equal_then_mixed'] += first2 and len(set(r)) > 1
    report['ordered_prefixes'] = dict(prefix)
    report['reward_count_histogram'] = dict(sorted(Counter(sum(d['reward'] for d in g['draws']) for g in groups).items()))
    # Time budget.
    timing = defaultdict(float)
    for g in groups:
        for key, value in g['timing'].items():
            timing[key] += value
    report['time_s'] = {k: round(v, 3) for k, v in sorted(timing.items())}
    a, b = linear_fit([(4, sum(d['tokens'] for d in g['draws'])) for g in groups], [g['timing']['generation_s'] for g in groups])
    report['generation_model'] = dict(seconds_per_draw=round(a, 5), seconds_per_token=round(b, 5),
                                      note='least squares over 169 groups; sequential single-draw HF sampling')
    updates = [g for g in groups if g['update']]
    report['per_update_s'] = {k: round(mean(g['timing'][k] for g in updates), 4)
                              for k in ('autograd_forward_s', 'backward_s', 'optimizer_s', 'publication_s', 'qualification_s')}
    report['per_group_s'] = {k: round(mean(g['timing'][k] for g in groups), 4) for k in ('generation_s', 'reward_s', 'forward_s')}
    report['gradient_l2'] = dict(first8=round(mean(g['gradient_l2'] for g in updates if g['version'] < 8), 4),
                                 last8=round(mean(g['gradient_l2'] for g in updates if g['version'] >= 16), 4))
    # Held-out learning by family (greedy and sampled), known Phase 5D outcomes.
    evaluation = held_out()
    family = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for name, records in evaluation.items():
        for r in records:
            cell = family[r['family']][f"{name}:{r['mode']}"]
            cell[0] += int(r['grading']['correct'])
            cell[1] += 1
    report['held_out_by_family'] = {f: {k: f'{v[0]}/{v[1]}' for k, v in sorted(cells.items())} for f, cells in sorted(family.items())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'archive_analysis.json')
    args = parser.parse_args()
    report = analyze()
    args.out.write_bytes((json.dumps(report, indent=2) + '\n').encode())
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
