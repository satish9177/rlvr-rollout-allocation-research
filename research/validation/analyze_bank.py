#!/usr/bin/env python3
"""Validate a completed frozen bank, run predeclared replays, and capture results.

The harder-prompt diagnostic uses full-bank per-question success after collection;
it is diagnostic only and is never available to the replay decisions. Allocation
seeds reuse one bank and are not independent model replications.
"""
import asyncio
import hashlib
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import qualia

sys.path.insert(0, str(Path('research/experiments').resolve()))
from replay import load_bank
from verifier import response_number, verify

ROOT = Path('research/validation/main')
MANIFEST = Path('research/data/gsm8k/manifests.json')
METHODS = ['fixed', 'random_commit', 'pilot_commit', 'posterior_commit', 'cost_commit', 'dapo_filter', 'early_stop']
SEEDS = list(range(10))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main():
    metadata = json.loads((ROOT / 'metadata.json').read_text())
    bank_path = ROOT / 'bank.jsonl'
    rows = read_jsonl(bank_path)
    if not metadata['collection_completed'] or metadata['status'] != 'complete':
        raise RuntimeError('collection is incomplete: no allocation analysis')
    assert len(rows) == 400 and hashlib.sha256(bank_path.read_bytes()).hexdigest() == metadata['bank_sha256']
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == metadata['fixed']['manifest_sha256']
    assert set(metadata['fixed']['prompt_ids']).isdisjoint(metadata['fixed']['excluded_prompt_ids'])
    bank, refs = load_bank(bank_path, MANIFEST, 'validation')
    assert len(bank) == 100 and all(set(group) == set(range(4)) for group in bank.values())
    assert all(len(r['token_ids']) == r['generated_tokens'] for r in rows)
    parsed = [response_number(r['text']) is not None for r in rows]
    correct = [verify(r['text'], refs[r['prompt_id']]) for r in rows]
    assert all(r['parsed'] == p and int(r['correct']) == c for r, p, c in zip(rows, parsed, correct))
    util = read_jsonl(ROOT / 'gpu_utilization.jsonl')
    hard = {pid for pid, group in bank.items() if sum(verify(x['text'], refs[pid]) for x in group.values()) <= 1}
    quality = {'split': 'validation', 'num_prompts': len(bank), 'num_samples': len(rows),
               'num_parsed': sum(parsed), 'num_correct': sum(correct), 'num_truncated': sum(r['truncated'] for r in rows),
               'generated_tokens': sum(r['generated_tokens'] for r in rows), 'num_hard_prompts': len(hard),
               'generation_seconds': float(metadata['generation_seconds']), 'process_elapsed_seconds': float(metadata['process_elapsed_seconds']),
               'process_elapsed_cost_estimate_usd': float(metadata['process_elapsed_cost_estimate_usd']),
               'peak_allocated_vram_gib': float(metadata['peak_allocated_vram_gib']),
               'gpu_utilization_mean_percent': float(statistics.mean(r['gpu_utilization_percent'] for r in util)),
               'gpu_utilization_max_percent': max(r['gpu_utilization_percent'] for r in util),
               'gpu_utilization_samples': len(util), 'bank_sha256': metadata['bank_sha256']}
    receipt = asyncio.run(qualia.table('rlvr-validation-quality-2026', title='Frozen validation bank quality').write([quality], row_ids=['T-6ad1ed89b975:quality']))
    print('QUALITY_TABLE_RECEIPT', receipt, flush=True)
    (ROOT / 'quality.json').write_text(json.dumps(quality, indent=2) + '\n')
    if quality['num_truncated'] > 200 or quality['num_parsed'] < 200:
        raise RuntimeError('quality stop: more than half of final bank truncated or unparseable')
    shared = ['python', 'research/experiments/replay.py', '--bank', str(bank_path), '--pilot-prompts', '50', '--seeds', *map(str, SEEDS), '--collection-seconds', str(metadata['process_elapsed_seconds'])]
    subprocess.run(shared + ['--rollout-budget', '150', '--output', str(ROOT / 'rollout-replay'), '--publish'], check=True)
    subprocess.run(shared + ['--token-budget', '24000', '--output', str(ROOT / 'token-replay')], check=True)
    subprocess.run(['python', 'research/experiments/uncertainty.py', '--bank', str(bank_path), '--rollout-budget', '150', '--pilot-prompts', '50', '--seeds', *map(str, SEEDS), '--replicates', '500', '--output', str(ROOT / 'paired-uncertainty.json')], check=True)
    diagnostics = []
    for view, folder in [('rollout', 'rollout-replay'), ('token', 'token-replay')]:
        replay_root = ROOT / folder
        results = json.loads((replay_root / 'results.json').read_text())
        assert len(results) == len(METHODS) * len(SEEDS)
        for result in results:
            events = read_jsonl(replay_root / f"{result['method']}-seed{result['seed']}-events.jsonl")
            assert len(events) == result['budget_rollouts'] and sum(e['generated_tokens'] for e in events) == result['generated_tokens']
            covered = {e['prompt_id'] for e in events}
            diagnostics.append({'view': view, 'method': result['method'], 'seed': result['seed'], 'charged_rollouts': result['budget_rollouts'],
                                'generated_tokens': result['generated_tokens'], 'informative_groups': result['informative_groups'],
                                'groups_per_1000_tokens': 1000.0 * result['informative_groups'] / result['generated_tokens'],
                                'complete_groups': result['complete_groups'], 'zero_advantage_groups': result['zero_advantage_groups'],
                                'incomplete_groups': result['incomplete_groups'], 'incomplete_mixed_groups': result['incomplete_mixed_groups'],
                                'prompts_covered': result['prompts_covered'], 'hard_prompts_covered': len(covered & hard),
                                'truncated_rollouts': result['truncated_rollouts'], 'unparsed_rollouts': result['unparsed_rollouts'],
                                'token_overshoot': result['token_overshoot'], 'exhausted_before_budget': result['exhausted_before_budget']})
    receipt = asyncio.run(qualia.table('rlvr-validation-diagnostics-2026', title='Frozen validation replay diagnostics').write(diagnostics, row_ids=[f"{x['view']}:{x['method']}:{x['seed']}" for x in diagnostics]))
    print('DIAGNOSTICS_TABLE_RECEIPT', receipt, flush=True)
    (ROOT / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    paired = []
    lookup = {(x['view'], x['method'], x['seed']): x for x in diagnostics}
    for seed in SEEDS:
        c, p = lookup['rollout', 'cost_commit', seed], lookup['rollout', 'pilot_commit', seed]
        paired.append({'seed': seed, 'cost_efficiency': c['groups_per_1000_tokens'], 'pilot_efficiency': p['groups_per_1000_tokens'],
                       'difference': c['groups_per_1000_tokens'] - p['groups_per_1000_tokens'],
                       'hard_coverage_difference': c['hard_prompts_covered'] - p['hard_prompts_covered']})
    mean_cost = statistics.mean(x['cost_efficiency'] for x in paired)
    mean_pilot = statistics.mean(x['pilot_efficiency'] for x in paired)
    summary = {'cost_mean_groups_per_1000': mean_cost, 'pilot_mean_groups_per_1000': mean_pilot,
               'relative_improvement': mean_cost / mean_pilot - 1 if mean_pilot else None,
               'cost_higher_seeds': sum(x['difference'] > 0 for x in paired), 'paired': paired,
               'hard_prompt_definition': 'at most 1/4 verified successes in the complete bank; post-hoc diagnostic',
               'coverage_gate': 'requires interpretation; no numerical materiality threshold was prespecified',
               'seed_uncertainty': 'allocation seeds share one bank and are not independent generations'}
    (ROOT / 'comparison-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
