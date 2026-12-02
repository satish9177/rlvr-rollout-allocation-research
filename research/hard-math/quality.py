"""Recover quality measurements from a completed or wall-capped bank."""
import argparse
import asyncio
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import qualia
sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', required=True)
    args = parser.parse_args()
    root = Path(args.directory)
    meta = json.loads((root / 'metadata.json').read_text())
    rows = [json.loads(line) for line in (root / 'bank.jsonl').read_text().splitlines() if line]
    manifest = json.loads(Path('research/hard-math/manifest.json').read_text())
    refs = {r['id']: r['answer'] for r in manifest['splits'][meta['fixed']['split']]}
    assert hashlib.sha256((root / 'bank.jsonl').read_bytes()).hexdigest() == meta['bank_sha256']
    assert len(rows) == meta['completed_samples'] and len({(r['prompt_id'], r['sample_index']) for r in rows}) == len(rows)
    assert all(r['prompt_id'] in refs and len(r['token_ids']) == r['generated_tokens'] for r in rows)
    assert all(r['parsed'] == (response_number(r['text']) is not None) and int(r['correct']) == verify(r['text'], refs[r['prompt_id']]) for r in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['prompt_id']].append(row)
    full = [g for g in groups.values() if len(g) == 4]
    util = [json.loads(line) for line in (root / 'gpu_utilization.jsonl').read_text().splitlines() if line]
    sample_counts = Counter(len(g) for g in groups.values())
    quality = {'split': meta['fixed']['split'], 'status': meta['status'], 'prompt_count': len(groups), 'sample_count': len(rows),
               'complete_prompt_count': len(full), 'incomplete_prompt_count': len(groups) - len(full),
               'parsed_count': sum(r['parsed'] for r in rows), 'truncated_count': sum(r['truncated'] for r in rows),
               'unparsed_truncated_count': sum(not r['parsed'] and r['truncated'] for r in rows),
               'correct_count': sum(r['correct'] for r in rows), 'total_generated_tokens': sum(r['generated_tokens'] for r in rows),
               'correct_zero_groups': sum(sum(r['correct'] for r in g) == 0 for g in full),
               'correct_four_groups': sum(sum(r['correct'] for r in g) == 4 for g in full),
               'mixed_groups': sum(0 < sum(r['correct'] for r in g) < 4 for g in full),
               'process_elapsed_seconds': float(meta['process_elapsed_seconds']),
               'process_elapsed_cost_estimate_usd': float(meta['process_elapsed_cost_estimate_usd']),
               'peak_allocated_vram_gib': float(meta['peak_allocated_vram_gib']),
               'gpu_utilization_mean_percent': float(statistics.mean(x['gpu_utilization_percent'] for x in util)),
               'bank_sha256': meta['bank_sha256']}
    receipt = asyncio.run(qualia.table('rlvr-hard-math-quality-2026', title='Hard-math bank quality').write([quality], row_ids=[f"T-319de8795bb4:{meta['fixed']['split']}"]))
    (root / 'quality.json').write_text(json.dumps(quality, indent=2) + '\n')
    print('QUALITY', json.dumps(quality, indent=2), flush=True)
    print('TABLE_RECEIPT', receipt, flush=True)


if __name__ == '__main__':
    main()
