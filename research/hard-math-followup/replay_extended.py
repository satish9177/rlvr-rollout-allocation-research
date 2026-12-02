#!/usr/bin/env python3
"""Causal extended-baseline replay engine for frozen RLVR allocation banks.

Strictly causal: no method inspects unseen responses, rewards, or token lengths.
All pilot, abandoned, and budget-crossing tokens are charged.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

ALL_METHODS = [
    'fixed',
    'dapo_filter',
    'random_commit',
    'pilot_commit_proxy',
    'pilot_commit_faithful',
    'posterior_commit',
    'cost_commit_frozen',
    'cost_commit_online',
    'sara_tau45',
    'sara_tau35',
    'sara_cost_seq',
    'hora_hit',
]


def load_bank(bank_path, manifest_path, split):
    manifest = json.loads(Path(manifest_path).read_text())
    references = {x['id']: x['answer'] for x in manifest['splits'][split]}
    bank = {}
    for line in Path(bank_path).read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        pid = row['prompt_id']
        if pid not in references:
            raise ValueError(f'bank prompt {pid} not in {split} manifest')
        group = bank.setdefault(pid, {})
        if row['sample_index'] in group:
            raise ValueError(f'duplicate sample {pid}/{row["sample_index"]}')
        group[row['sample_index']] = row
    for pid, group in bank.items():
        if sorted(group) != list(range(len(group))):
            raise ValueError(f'non-contiguous sample_index for {pid}')
    return bank, references


def beta_mixed_prob(rewards_list, group_size, alpha0=1.0, beta0=1.0):
    if len(set(rewards_list)) > 1:
        return 1.0
    remaining = group_size - len(rewards_list)
    if remaining <= 0:
        return 0.0
    s = sum(rewards_list)
    n = len(rewards_list)
    a = alpha0 + s
    b = beta0 + (n - s)
    x = a if s == n else b
    prob_same = math.prod((x + i) / (a + b + i) for i in range(remaining))
    return 1.0 - prob_same


def hora_marginal_hit(a, b, extra_so_far):
    """Marginal Beta-Binomial hit utility M_i(l) = B(a+1, b+l) / B(a, b)."""
    # M(0) = a / (a + b); M(l+1) = M(l) * (b + l) / (a + b + l + 1)
    m = a / (a + b)
    for l in range(extra_so_far):
        m *= (b + l) / (a + b + l + 1)
    return m


def replay_extended(
    bank,
    references,
    method,
    seed,
    group_size=4,
    rollout_budget=None,
    token_budget=None,
    pilot_prompts=20,
    length_cap=2048,
):
    if method not in ALL_METHODS:
        raise ValueError(f'unknown method: {method}')
    if (rollout_budget is None) == (token_budget is None):
        raise ValueError('specify exactly one budget')
    rng = random.Random(seed)
    pids = sorted(bank)
    rng.shuffle(pids)

    rewards = {p: [] for p in pids}
    observed_lengths = {p: [] for p in pids}
    events = []
    tokens = 0
    t0 = time.perf_counter()

    def cap_reached():
        if rollout_budget is not None:
            return len(events) >= rollout_budget
        return tokens >= token_budget

    def take(pid):
        nonlocal tokens
        idx = len(rewards[pid])
        if cap_reached() or idx not in bank[pid]:
            return False
        item = bank[pid][idx]
        reward = verify(item['text'], references[pid])
        rewards[pid].append(reward)
        observed_lengths[pid].append(int(item['generated_tokens']))
        tokens += int(item['generated_tokens'])
        events.append({
            'prompt_id': pid,
            'sample_index': idx,
            'reward': reward,
            'answer_parsed': response_number(item['text']) is not None,
            'generated_tokens': int(item['generated_tokens']),
            'truncated': bool(item['truncated']),
        })
        return True

    if method in {'fixed', 'dapo_filter'}:
        for pid in pids:
            while len(rewards[pid]) < group_size and not cap_reached():
                if not take(pid):
                    break
            if cap_reached():
                break

    elif method in {'pilot_commit_faithful', 'sara_tau45', 'sara_tau35'}:
        tau_low = 0.45 if method in {'pilot_commit_faithful', 'sara_tau45'} else 0.35
        for pid in pids:
            # Initial probe n0 = 2
            while len(rewards[pid]) < 2 and not cap_reached():
                if not take(pid):
                    break
            if cap_reached() or len(rewards[pid]) < 2:
                break
            # Sequential commit / abandon / continue
            while len(rewards[pid]) < group_size and not cap_reached():
                p_eff = beta_mixed_prob(rewards[pid], group_size)
                if len(set(rewards[pid])) > 1:
                    # Commit remaining rollouts for mixed group
                    while len(rewards[pid]) < group_size and not cap_reached():
                        if not take(pid):
                            break
                    break
                if p_eff < tau_low:
                    # Abandon saturated prefix; budget flows to fresh prompts
                    break
                # Continue by 1 rollout
                if not take(pid):
                    break
            if cap_reached():
                break

    elif method == 'sara_cost_seq':
        # Two-stage SARA with cost-normalized continuation priority on screened pool,
        # abandoning homogeneous pilots below tau_low=0.45 and reallocating to fresh prompts.
        n_pilots = min(len(pids), pilot_prompts)
        screened = pids[:n_pilots]
        for pid in screened:
            while len(rewards[pid]) < 2 and not cap_reached():
                if not take(pid):
                    break
        # Commit mixed screened prompts ordered by 1 / predicted_remaining_tokens
        mixed_screened = [p for p in screened if len(rewards[p]) == 2 and len(set(rewards[p])) > 1]
        def pred_rem(pid):
            pl = min(float(length_cap), max(8.0, (sum(observed_lengths[pid]) + 64.0) / 3.0))
            return (group_size - len(rewards[pid])) * pl
        mixed_screened.sort(key=pred_rem)
        for pid in mixed_screened:
            while len(rewards[pid]) < group_size and not cap_reached():
                if not take(pid):
                    break
            if cap_reached():
                break
        # Reallocate freed budget to fresh prompts using SARA tau=0.45
        for pid in pids[n_pilots:]:
            while len(rewards[pid]) < 2 and not cap_reached():
                if not take(pid):
                    break
            if cap_reached() or len(rewards[pid]) < 2:
                break
            if len(set(rewards[pid])) > 1:
                while len(rewards[pid]) < group_size and not cap_reached():
                    if not take(pid):
                        break
            if cap_reached():
                break

    elif method == 'hora_hit':
        # Phase A: 2 pilots on screened pool; Phase B: greedy marginal Beta(1,1) hit utility
        n_pilots = min(len(pids), pilot_prompts)
        screened = pids[:n_pilots]
        for pid in screened:
            while len(rewards[pid]) < 2 and not cap_reached():
                if not take(pid):
                    break
        extra = {pid: 0 for pid in screened}
        post = {pid: (1.0 + sum(rewards[pid]), 1.0 + len(rewards[pid]) - sum(rewards[pid])) for pid in screened}
        while not cap_reached():
            eligible = [pid for pid in screened if len(rewards[pid]) < group_size]
            if not eligible:
                break
            best_pid = max(eligible, key=lambda p: hora_marginal_hit(post[p][0], post[p][1], extra[p]))
            if not take(best_pid):
                break
            extra[best_pid] += 1
        # If budget remains beyond screened pool, continue on fresh prompts
        for pid in pids[n_pilots:]:
            while len(rewards[pid]) < group_size and not cap_reached():
                if not take(pid):
                    break
            if cap_reached():
                break

    else:
        # Pilot-and-commit family on screened pool
        n_pilots = min(len(pids), pilot_prompts)
        screened = pids[:n_pilots]
        for pid in screened:
            while len(rewards[pid]) < 2 and not cap_reached():
                if not take(pid):
                    break
        all_pilot_lens = [l for p in screened for l in observed_lengths[p]]
        running_mean = statistics.mean(all_pilot_lens) if all_pilot_lens else 64.0

        def score(pid):
            rs = rewards[pid]
            if method == 'random_commit':
                return 0.0
            if method == 'pilot_commit_proxy':
                return float(len(set(rs)) > 1)
            u = beta_mixed_prob(rs, group_size)
            if method == 'posterior_commit':
                return u
            pseudo = 64.0 if method == 'cost_commit_frozen' else running_mean
            pred_len = min(float(length_cap), max(8.0, (sum(observed_lengths[pid]) + pseudo) / 3.0))
            return u / ((group_size - len(rs)) * pred_len)

        ranked = sorted([p for p in screened if len(rewards[p]) == 2], key=score, reverse=True)
        for pid in ranked + pids[n_pilots:]:
            while len(rewards[pid]) < group_size and not cap_reached():
                if not take(pid):
                    break
            if cap_reached():
                break

    elapsed = time.perf_counter() - t0
    complete_pids = [p for p, r in rewards.items() if len(r) == group_size]
    informative_pids = [p for p in complete_pids if len(set(rewards[p])) > 1]
    zero_pids = [p for p in complete_pids if len(set(rewards[p])) == 1]
    incomplete_pids = [p for p, r in rewards.items() if 0 < len(r) < group_size]
    counts = Counter(len(rewards[p]) for p in incomplete_pids)

    # Full-bank difficulty diagnostic (reported as diagnostic only, never used by selector)
    bank_corr = {p: sum(verify(item['text'], references[p]) for item in bank[p].values()) for p in bank}
    hard_le1_complete = sum(bank_corr[p] <= 1 for p in complete_pids)
    hard_le2_complete = sum(bank_corr[p] <= 2 for p in complete_pids)

    return {
        'method': method,
        'seed': seed,
        'budget_rollouts': len(events),
        'generated_tokens': tokens,
        'informative_groups': len(informative_pids),
        'groups_per_1000_tokens': 1000.0 * len(informative_pids) / tokens if tokens > 0 else 0.0,
        'zero_advantage_groups': len(zero_pids),
        'complete_groups': len(complete_pids),
        'prompts_covered': sum(bool(r) for r in rewards.values()),
        'hard_le1_complete': hard_le1_complete,
        'hard_le2_complete': hard_le2_complete,
        'accepted_groups': len(informative_pids) if method == 'dapo_filter' else len(complete_pids),
        'incomplete_groups': len(incomplete_pids),
        'incomplete_sizes': dict(sorted(counts.items())),
        'incomplete_mixed_groups': sum(len(set(rewards[p])) > 1 for p in incomplete_pids),
        'truncated_rollouts': sum(e['truncated'] for e in events),
        'unparsed_rollouts': sum(not e['answer_parsed'] for e in events),
        'requested_rollouts': rollout_budget,
        'requested_tokens': token_budget,
        'token_overshoot': max(0, tokens - token_budget) if token_budget is not None else 0,
        'exhausted_before_budget': not cap_reached(),
        'replay_elapsed_seconds': elapsed,
    }, events


def run_suite(bank, references, seeds, group_size, pilot_prompts, length_cap, rollout_budget=None, token_budget=None):
    rows = []
    for seed in seeds:
        for method in ALL_METHODS:
            res, _ = replay_extended(
                bank, references, method, seed, group_size,
                rollout_budget=rollout_budget, token_budget=token_budget,
                pilot_prompts=pilot_prompts, length_cap=length_cap,
            )
            rows.append(res)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--pilot-prompts', type=int, default=20)
    parser.add_argument('--length-cap', type=int, default=2048)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    budgets = parser.add_mutually_exclusive_group(required=True)
    budgets.add_argument('--rollout-budget', type=int)
    budgets.add_argument('--token-budget', type=int)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    bank, refs = load_bank(args.bank, args.manifest, args.split)
    rows = run_suite(
        bank, refs, args.seeds, args.group_size, args.pilot_prompts, args.length_cap,
        rollout_budget=args.rollout_budget, token_budget=args.token_budget,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(f'Wrote {len(rows)} replay rows to {out / "results.json"}', flush=True)


if __name__ == '__main__':
    main()
