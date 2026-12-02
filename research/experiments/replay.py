#!/usr/bin/env python3
"""Replay a frozen bank, revealing each verdict only after its rollout is charged."""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from verifier import response_number, verify


def load_bank(bank_path, manifest_path, split):
    manifest = json.loads(Path(manifest_path).read_text())
    references = {x['id']: x['answer'] for x in manifest['splits'][split]}
    bank = {}
    for line in Path(bank_path).read_text().splitlines():
        row = json.loads(line)
        pid = row['prompt_id']
        if pid not in references:
            raise ValueError(f'bank prompt {pid} not in {split} manifest')
        if type(row['sample_index']) is not int or row['sample_index'] < 0:
            raise ValueError('sample_index must be a nonnegative integer')
        if type(row['generated_tokens']) is not int or row['generated_tokens'] < 1:
            raise ValueError('generated_tokens must be a positive integer')
        if not isinstance(row.get('text'), str) or type(row.get('seed')) is not int:
            raise ValueError('each sample requires text and an integer generation seed')
        if type(row.get('truncated')) is not bool:
            raise ValueError('each sample requires boolean truncated')
        group = bank.setdefault(pid, {})
        if row['sample_index'] in group:
            raise ValueError(f'duplicate sample {pid}/{row["sample_index"]}')
        group[row['sample_index']] = row
    for pid, group in bank.items():
        if sorted(group) != list(range(len(group))):
            raise ValueError(f'sample indices must be contiguous for {pid}')
    return bank, references


def replay(bank, references, method, seed, group_size, rollout_budget=None, token_budget=None, pilot_prompts=4):
    if method not in {'fixed', 'random_commit', 'dapo_filter', 'early_stop', 'pilot_commit', 'posterior_commit', 'cost_commit'}:
        raise ValueError('unknown method')
    if (rollout_budget is None) == (token_budget is None):
        raise ValueError('specify exactly one budget')
    if group_size < 3 or (rollout_budget is not None and rollout_budget < 1) or (token_budget is not None and token_budget < 1):
        raise ValueError('budgets must be positive and group_size >= 3')
    rng = random.Random(seed)
    pids = sorted(bank)
    rng.shuffle(pids)
    if pilot_prompts < 1:
        raise ValueError('pilot_prompts must be positive')
    rewards = {p: [] for p in pids}
    observed_lengths = {p: [] for p in pids}
    events = []
    tokens = 0
    start = time.perf_counter()
    cap_reached = lambda: len(events) >= rollout_budget if rollout_budget is not None else tokens >= token_budget

    def take(pid):
        nonlocal tokens
        index = len(rewards[pid])
        if cap_reached() or index not in bank[pid]:
            return False
        item = bank[pid][index]
        reward = verify(item['text'], references[pid])
        rewards[pid].append(reward)
        observed_lengths[pid].append(item['generated_tokens'])
        tokens += item['generated_tokens']
        events.append({'prompt_id': pid, 'sample_index': index, 'reward': reward,
                       'answer_parsed': response_number(item['text']) is not None,
                       'generated_tokens': item['generated_tokens'], 'truncated': item['truncated']})
        return True

    if method in {'fixed', 'dapo_filter', 'early_stop'}:
        for pid in pids:
            while len(rewards[pid]) < group_size and not cap_reached():
                if not take(pid):
                    break
                if method == 'early_stop' and len(rewards[pid]) == 2 and len(set(rewards[pid])) == 1:
                    break
            if cap_reached():
                break
    else:
        # The pilot count is fixed in advance, not estimated from unseen bank
        # outcomes or lengths. All pilot generations are charged to the budget.
        n_pilots = min(len(pids), pilot_prompts)
        screened = pids[:n_pilots]
        for pid in screened:
            while len(rewards[pid]) < 2 and not cap_reached():
                if not take(pid):
                    break
        def score(pid):
            rs = rewards[pid]
            if method == 'random_commit':
                return 0.0
            if method == 'pilot_commit':
                return float(len(set(rs)) > 1)
            if len(set(rs)) > 1:
                mixed_probability = 1.0
            else:
                remaining = group_size - len(rs)
                a, b = 1 + sum(rs), 1 + len(rs) - sum(rs)
                x = a if rs[0] == 1 else b
                mixed_probability = 1.0 - math.prod((x + i) / (a + b + i) for i in range(remaining))
            if method == 'posterior_commit':
                return mixed_probability
            predicted_length = min(512.0, max(8.0, (sum(observed_lengths[pid]) + 64.0) / 3.0))
            return mixed_probability / ((group_size - len(rs)) * predicted_length)
        # Stable sort preserves a random but outcome-independent tie break.
        ranked = sorted([p for p in screened if len(rewards[p]) == 2], key=score, reverse=True)
        for pid in ranked + pids[n_pilots:]:
            while len(rewards[pid]) < group_size and not cap_reached():
                if not take(pid):
                    break
            if cap_reached():
                break
    elapsed = time.perf_counter() - start
    complete = [r for r in rewards.values() if len(r) == group_size]
    informative = sum(len(set(r)) > 1 for r in complete)
    zeros = len(complete) - informative
    incomplete = [r for r in rewards.values() if 0 < len(r) < group_size]
    counts = Counter(len(r) for r in incomplete)
    result = {'method': method, 'seed': seed, 'budget_rollouts': len(events), 'generated_tokens': tokens,
              'informative_groups': informative, 'zero_advantage_groups': zeros,
              'complete_groups': len(complete), 'prompts_covered': sum(bool(r) for r in rewards.values()),
              'replay_elapsed_seconds': elapsed, 'split': '',
              'accepted_groups': informative if method == 'dapo_filter' else len(complete),
              'pilot_prompts_requested': pilot_prompts if method in {'random_commit', 'pilot_commit', 'posterior_commit', 'cost_commit'} else 0,
              'pilot_prompts_completed': sum(len(rewards[p]) >= 2 for p in pids[:pilot_prompts]) if method in {'random_commit', 'pilot_commit', 'posterior_commit', 'cost_commit'} else 0,
              'incomplete_groups': len(incomplete), 'incomplete_sizes': dict(sorted(counts.items())),
              'incomplete_mixed_groups': sum(len(set(r)) > 1 for r in incomplete),
              'truncated_rollouts': sum(e['truncated'] for e in events),
              'unparsed_rollouts': sum(not e['answer_parsed'] for e in events),
              'requested_rollouts': rollout_budget, 'requested_tokens': token_budget,
              'token_overshoot': max(0, tokens - token_budget) if token_budget is not None else 0,
              'exhausted_before_budget': not cap_reached()}
    return result, events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank', required=True)
    parser.add_argument('--manifest', default='research/data/gsm8k/manifests.json')
    parser.add_argument('--split', choices=['train', 'calibration', 'validation', 'test'], default='validation')
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--pilot-prompts', type=int, default=4)
    parser.add_argument('--collection-seconds', type=float, help='actual elapsed seconds for complete bank collection')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    budgets = parser.add_mutually_exclusive_group(required=True)
    budgets.add_argument('--rollout-budget', type=int)
    budgets.add_argument('--token-budget', type=int)
    parser.add_argument('--output', required=True)
    parser.add_argument('--publish', action='store_true', help='write rollout-budget comparison to shared Qualia table')
    args = parser.parse_args()
    if args.publish and args.token_budget is not None:
        parser.error('token-budget views do not fit the shared table schema; omit --publish')
    if args.publish and (args.collection_seconds is None or args.collection_seconds <= 0):
        parser.error('publishing requires actual complete-bank --collection-seconds')
    bank, references = load_bank(args.bank, args.manifest, args.split)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    methods = ['fixed', 'random_commit', 'pilot_commit', 'posterior_commit', 'cost_commit', 'dapo_filter', 'early_stop']
    for seed in args.seeds:
        for method in methods:
            result, events = replay(bank, references, method, seed, args.group_size, args.rollout_budget, args.token_budget, args.pilot_prompts)
            result['split'] = args.split
            result['elapsed_seconds'] = args.collection_seconds
            result['bank_sha256'] = hashlib.sha256(Path(args.bank).read_bytes()).hexdigest()
            result['manifest_sha256'] = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
            result['group_size'] = args.group_size
            results.append(result)
            (output / f'{method}-seed{seed}-events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
            print(json.dumps(result), flush=True)
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    if args.publish:
        if any(r['exhausted_before_budget'] for r in results):
            raise RuntimeError('bank exhausted; refusing to publish unmatched comparison')
        import asyncio
        import qualia
        async def publish():
            columns = ['method', 'seed', 'budget_rollouts', 'generated_tokens', 'informative_groups',
                       'zero_advantage_groups', 'complete_groups', 'prompts_covered', 'elapsed_seconds', 'split']
            rows = [{k: r[k] for k in columns} for r in results]
            ids = [f'{r["method"]}-{r["seed"]}-{r["budget_rollouts"]}' for r in results]
            receipt = await qualia.table('rlvr-allocation-2026').write(rows, row_ids=ids)
            print('table receipt:', receipt)
        asyncio.run(publish())


if __name__ == '__main__':
    main()
