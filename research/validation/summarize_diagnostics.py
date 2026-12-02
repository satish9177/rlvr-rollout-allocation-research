"""Summarize captured replay rows and recover the saved bootstrap artifact."""
import asyncio
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import qualia
sys.path.insert(0, str(Path('research/experiments').resolve()))
from replay import load_bank
from verifier import verify

ROOT = Path('research/validation/main')


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


async def main():
    snapshot = await qualia.table('rlvr-validation-diagnostics-2026').read()
    diagnostics = snapshot['rows']
    bank, refs = load_bank(ROOT / 'bank.jsonl', Path('research/data/gsm8k/manifests.json'), 'validation')
    hard = {pid for pid, group in bank.items() if sum(verify(x['text'], refs[pid]) for x in group.values()) <= 1}
    grouped = defaultdict(list)
    for row in diagnostics:
        replay_dir = 'rollout-replay' if row['view'] == 'rollout' else 'token-replay'
        events = read_jsonl(ROOT / replay_dir / f"{row['method']}-seed{row['seed']}-events.jsonl")
        complete = {pid for pid, n in Counter(e['prompt_id'] for e in events).items() if n == 4}
        entry = dict(row)
        entry['hard_completed'] = len(complete & hard)
        grouped[row['view'], row['method']].append(entry)
    summaries = []
    for (view, method), group in sorted(grouped.items()):
        assert len(group) == 10
        summaries.append({'view': view, 'method': method, 'num_allocation_seeds': len(group),
                          'mean_groups_per_1000_tokens': statistics.mean(x['groups_per_1000_tokens'] for x in group),
                          'mean_informative_groups': statistics.mean(x['informative_groups'] for x in group),
                          'mean_tokens': statistics.mean(x['generated_tokens'] for x in group),
                          'mean_zero_advantage_groups': statistics.mean(x['zero_advantage_groups'] for x in group),
                          'mean_complete_groups': statistics.mean(x['complete_groups'] for x in group),
                          'mean_incomplete_groups': statistics.mean(x['incomplete_groups'] for x in group),
                          'mean_prompts_covered': statistics.mean(x['prompts_covered'] for x in group),
                          'mean_hard_prompts_covered': statistics.mean(x['hard_prompts_covered'] for x in group),
                          'mean_hard_prompts_completed': statistics.mean(x['hard_completed'] for x in group),
                          'mean_overshoot_tokens': statistics.mean(x['token_overshoot'] for x in group),
                          'num_exhausted_seeds': sum(x['exhausted_before_budget'] for x in group)})
    receipt = await qualia.table('rlvr-validation-summary-2026', title='Validation allocation comparison summary').write(summaries, row_ids=[f"{x['view']}:{x['method']}" for x in summaries])
    print('SUMMARY_TABLE_RECEIPT', receipt, flush=True)
    lookup = {(row['view'], row['method'], row['seed']): row for row in diagnostics}
    by_summary = {(row['view'], row['method']): row for row in summaries}
    cost = by_summary['rollout', 'cost_commit']
    pilot = by_summary['rollout', 'pilot_commit']
    boot = json.loads((ROOT / 'paired-uncertainty.json').read_text())
    comparison = {'rollout_relative_efficiency_gain': cost['mean_groups_per_1000_tokens'] / pilot['mean_groups_per_1000_tokens'] - 1,
                  'rollout_cost_mean_efficiency': cost['mean_groups_per_1000_tokens'],
                  'rollout_pilot_mean_efficiency': pilot['mean_groups_per_1000_tokens'],
                  'rollout_cost_higher_seed_count': sum(lookup['rollout', 'cost_commit', s]['groups_per_1000_tokens'] > lookup['rollout', 'pilot_commit', s]['groups_per_1000_tokens'] for s in range(10)),
                  'allocation_seed_count': 10, 'rollout_mean_group_difference': boot['mean_paired_difference'],
                  'bootstrap_group_difference_lower': boot['prompt_cluster_bootstrap_95_percentile'][0],
                  'bootstrap_group_difference_upper': boot['prompt_cluster_bootstrap_95_percentile'][1],
                  'bootstrap_replicates': boot['replicates'],
                  'token_cost_mean_efficiency': by_summary['token', 'cost_commit']['mean_groups_per_1000_tokens'],
                  'token_pilot_mean_efficiency': by_summary['token', 'pilot_commit']['mean_groups_per_1000_tokens'],
                  'cost_hard_completed_mean': cost['mean_hard_prompts_completed'],
                  'pilot_hard_completed_mean': pilot['mean_hard_prompts_completed']}
    receipt = await qualia.table('rlvr-validation-paired-2026', title='Paired validation allocation comparison').write([comparison], row_ids=['cost-vs-pilot'])
    print('PAIRED_TABLE_RECEIPT', receipt, flush=True)
    (ROOT / 'comparison-table.json').write_text(json.dumps({'comparison': comparison, 'summaries': summaries}, indent=2) + '\n')
    print('COMPARISON', json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
