#!/usr/bin/env python3
"""Paired allocation-seed differences and prompt-cluster bootstrap, not model retraining."""
import argparse
import json
import random
import statistics
from pathlib import Path

from replay import load_bank, replay


def percentile(sorted_values, p):
    position = (len(sorted_values) - 1) * p
    lo = int(position)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (position - lo) * (sorted_values[hi] - sorted_values[lo])


def difference(bank, refs, seed, args):
    a, _ = replay(bank, refs, 'cost_commit', seed, args.group_size,
                  rollout_budget=args.rollout_budget, pilot_prompts=args.pilot_prompts)
    b, _ = replay(bank, refs, 'pilot_commit', seed, args.group_size,
                  rollout_budget=args.rollout_budget, pilot_prompts=args.pilot_prompts)
    if a['exhausted_before_budget'] or b['exhausted_before_budget']:
        raise ValueError('bank exhausted before matched budget')
    return a['informative_groups'] - b['informative_groups']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank', required=True)
    parser.add_argument('--manifest', default='research/data/gsm8k/manifests.json')
    parser.add_argument('--split', default='validation')
    parser.add_argument('--rollout-budget', type=int, required=True)
    parser.add_argument('--pilot-prompts', type=int, required=True)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--replicates', type=int, default=500)
    parser.add_argument('--bootstrap-seed', type=int, default=2026)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.replicates < 2 or not args.seeds:
        raise ValueError('need at least two bootstrap replicates and one allocation seed')
    bank, refs = load_bank(args.bank, args.manifest, args.split)
    pids = sorted(bank)
    if not pids:
        raise ValueError('empty bank')
    paired = [difference(bank, refs, seed, args) for seed in args.seeds]
    rng = random.Random(args.bootstrap_seed)
    boot = []
    for _ in range(args.replicates):
        # Treat each prompt's entire stream as an indivisible cluster. The same
        # resample is used by both methods and all paired allocation seeds.
        sampled = rng.choices(pids, k=len(pids))
        clone_bank = {f'{i:08d}': bank[p] for i, p in enumerate(sampled)}
        clone_refs = {f'{i:08d}': refs[p] for i, p in enumerate(sampled)}
        boot.append(statistics.mean(difference(clone_bank, clone_refs, seed, args) for seed in args.seeds))
    boot.sort()
    result = {'comparison': 'cost_commit minus pilot_commit', 'metric': 'informative complete groups',
              'paired_seed_differences': dict(zip(map(str, args.seeds), paired)),
              'mean_paired_difference': statistics.mean(paired),
              'seed_range': [min(paired), max(paired)],
              'prompt_cluster_bootstrap_95_percentile': [percentile(boot, 0.025), percentile(boot, 0.975)],
              'prompt_clusters': len(pids), 'replicates': args.replicates, 'bootstrap_seed': args.bootstrap_seed,
              'interpretation': 'conditional on this frozen model, verifier, and rollout bank; seed repeats are not independent model generations'}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
