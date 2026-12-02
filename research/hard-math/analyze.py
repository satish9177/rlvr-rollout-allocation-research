#!/usr/bin/env python3
"""Replay full or wall-capped MATH bank; only complete prompt groups are eligible."""
import asyncio
import hashlib
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path('research/hard-math')
MAIN = ROOT / 'main'
MANIFEST = ROOT / 'manifest.json'
SEEDS = list(range(10))


def main():
    metadata = json.loads((MAIN / 'metadata.json').read_text())
    quality = json.loads((MAIN / 'quality.json').read_text())
    if metadata['status'] not in {'complete', 'wall_cap'}:
        raise RuntimeError('collection did not finish or reach its prescribed wall cap')
    if quality['truncated_count'] > quality['sample_count'] / 2 or quality['parsed_count'] < quality['sample_count'] / 2:
        raise RuntimeError('main-bank quality failed; no policy comparison')
    original = [json.loads(line) for line in (MAIN / 'bank.jsonl').read_text().splitlines() if line]
    groups = defaultdict(list)
    for row in original:
        groups[row['prompt_id']].append(row)
    keep = {pid for pid, rows in groups.items() if sorted(x['sample_index'] for x in rows) == list(range(4))}
    if len(keep) < 50:
        raise RuntimeError(f'only {len(keep)} completed prompt groups; at least 50 required')
    filtered = [row for row in original if row['prompt_id'] in keep]
    bank_path = MAIN / 'complete-groups-bank.jsonl'
    bank_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in filtered))
    bank_hash = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    args = ['python', 'research/experiments/replay.py', '--manifest', str(MANIFEST), '--split', 'validation', '--bank', str(bank_path), '--pilot-prompts', '50', '--seeds', *map(str, SEEDS), '--collection-seconds', str(metadata['process_elapsed_seconds'])]
    subprocess.run(args + ['--rollout-budget', '150', '--output', str(MAIN / 'rollout-replay')], check=True)
    subprocess.run(args + ['--token-budget', '24000', '--output', str(MAIN / 'token-replay')], check=True)
    subprocess.run(['python', 'research/experiments/uncertainty.py', '--manifest', str(MANIFEST), '--split', 'validation', '--bank', str(bank_path), '--rollout-budget', '150', '--pilot-prompts', '50', '--seeds', *map(str, SEEDS), '--replicates', '300', '--output', str(MAIN / 'paired-uncertainty.json')], check=True)
    rollout = json.loads((MAIN / 'rollout-replay/results.json').read_text())
    token = json.loads((MAIN / 'token-replay/results.json').read_text())
    assert len(rollout) == len(token) == 70
    if any(r['exhausted_before_budget'] for r in rollout):
        raise RuntimeError('bank exhausted before required matched rollout budget')
    selected_columns = ['method', 'seed', 'budget_rollouts', 'generated_tokens', 'informative_groups', 'zero_advantage_groups', 'complete_groups', 'prompts_covered', 'elapsed_seconds', 'split']
    common = [{key: r[key] for key in selected_columns} for r in rollout]
    receipt = asyncio.run(qualia.table('rlvr-hard-math-2026', title='Hard-math allocation replay').write(common, row_ids=[f"hard-{r['method']}-{r['seed']}-{r['budget_rollouts']}" for r in rollout]))
    print('COMPARISON_TABLE_RECEIPT', receipt, flush=True)
    diagnostics = []
    for view, values in [('rollout', rollout), ('token', token)]:
        for row in tqdm(values, desc=f'{view} diagnostics'):
            diagnostics.append({'view': view, 'method': row['method'], 'seed': row['seed'], 'charged_rollouts': row['budget_rollouts'],
                                'generated_tokens': row['generated_tokens'], 'informative_groups': row['informative_groups'],
                                'groups_per_1000_tokens': 1000.0 * row['informative_groups'] / row['generated_tokens'],
                                'zero_advantage_groups': row['zero_advantage_groups'], 'complete_groups': row['complete_groups'],
                                'incomplete_groups': row['incomplete_groups'], 'incomplete_mixed_groups': row['incomplete_mixed_groups'],
                                'prompts_covered': row['prompts_covered'], 'truncated_rollouts': row['truncated_rollouts'],
                                'unparsed_rollouts': row['unparsed_rollouts'], 'token_overshoot': row['token_overshoot'],
                                'exhausted_before_budget': row['exhausted_before_budget']})
    receipt = asyncio.run(qualia.table('rlvr-hard-math-diagnostics-2026', title='Hard-math replay diagnostics').write(diagnostics, row_ids=[f"hard-{r['view']}-{r['method']}-{r['seed']}" for r in diagnostics]))
    print('DIAGNOSTICS_TABLE_RECEIPT', receipt, flush=True)
    grouped = defaultdict(list)
    for row in diagnostics:
        grouped[row['view'], row['method']].append(row)
    summary = []
    for (view, method), group in sorted(grouped.items()):
        summary.append({'view': view, 'method': method, 'seed_count': len(group),
                        'mean_groups_per_1000_tokens': statistics.mean(r['groups_per_1000_tokens'] for r in group),
                        'mean_informative_groups': statistics.mean(r['informative_groups'] for r in group),
                        'mean_generated_tokens': statistics.mean(r['generated_tokens'] for r in group),
                        'mean_complete_groups': statistics.mean(r['complete_groups'] for r in group),
                        'mean_zero_advantage_groups': statistics.mean(r['zero_advantage_groups'] for r in group),
                        'mean_incomplete_groups': statistics.mean(r['incomplete_groups'] for r in group),
                        'mean_prompts_covered': statistics.mean(r['prompts_covered'] for r in group),
                        'mean_truncated_rollouts': statistics.mean(r['truncated_rollouts'] for r in group),
                        'mean_overshoot_tokens': statistics.mean(r['token_overshoot'] for r in group),
                        'exhausted_seed_count': sum(r['exhausted_before_budget'] for r in group)})
    receipt = asyncio.run(qualia.table('rlvr-hard-math-summary-2026', title='Hard-math allocation summary').write(summary, row_ids=[f"hard-{r['view']}-{r['method']}" for r in summary]))
    print('SUMMARY_TABLE_RECEIPT', receipt, flush=True)
    lookup = {(x['view'], x['method'], x['seed']): x for x in diagnostics}
    cost = statistics.mean(lookup['rollout', 'cost_commit', s]['groups_per_1000_tokens'] for s in SEEDS)
    pilot = statistics.mean(lookup['rollout', 'pilot_commit', s]['groups_per_1000_tokens'] for s in SEEDS)
    bootstrap = json.loads((MAIN / 'paired-uncertainty.json').read_text())
    paired = {'cost_mean_efficiency': cost, 'pilot_mean_efficiency': pilot,
              'cost_higher_seeds': sum(lookup['rollout', 'cost_commit', s]['groups_per_1000_tokens'] > lookup['rollout', 'pilot_commit', s]['groups_per_1000_tokens'] for s in SEEDS),
              'seed_count': len(SEEDS), 'mean_group_difference': float(bootstrap['mean_paired_difference']),
              'bootstrap_group_difference_lower': float(bootstrap['prompt_cluster_bootstrap_95_percentile'][0]),
              'bootstrap_group_difference_upper': float(bootstrap['prompt_cluster_bootstrap_95_percentile'][1]),
              'bootstrap_replicates': bootstrap['replicates'], 'complete_prompt_count': len(keep),
              'partial_samples_excluded': len(original) - len(filtered), 'complete_bank_sha256': bank_hash}
    receipt = asyncio.run(qualia.table('rlvr-hard-math-paired-2026', title='Hard-math paired comparison').write([paired], row_ids=['hard-cost-vs-pilot']))
    print('PAIRED_TABLE_RECEIPT', receipt, flush=True)
    (MAIN / 'analysis-summary.json').write_text(json.dumps({'paired': paired, 'summary': summary}, indent=2) + '\n')
    print('PAIRED', json.dumps(paired, indent=2), flush=True)


if __name__ == '__main__':
    main()
