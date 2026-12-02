#!/usr/bin/env python3
"""Summarize per-prompt outcomes from the saved hard-math smoke bank."""
import asyncio
import json
import statistics
from collections import defaultdict
from pathlib import Path

import qualia


def main():
    root = Path('research/hard-math')
    manifest = json.loads((root / 'manifest.json').read_text())
    meta_by_id = {row['id']: row for row in manifest['splits']['smoke']}
    rows = [json.loads(line) for line in (root / 'smoke/bank.jsonl').read_text().splitlines() if line]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['prompt_id']].append(row)
    records = []
    row_ids = []
    for prompt in manifest['splits']['smoke']:
        pid = prompt['id']
        samples = sorted(grouped[pid], key=lambda item: item['sample_index'])
        tokens = [int(item['generated_tokens']) for item in samples]
        records.append({
            'prompt_id_prefix': pid[:12],
            'level': str(prompt['level']),
            'subject': str(prompt['type']),
            'samples': len(samples),
            'parsed_count': sum(int(item['parsed']) for item in samples),
            'truncated_count': sum(int(item['truncated']) for item in samples),
            'correct_count': sum(int(item['correct']) for item in samples),
            'min_tokens': min(tokens),
            'max_tokens': max(tokens),
            'mean_tokens': float(statistics.mean(tokens)),
        })
        row_ids.append(f'smoke:{pid[:12]}')
    receipt = asyncio.run(
        qualia.table(
            'rlvr-hard-math-smoke-prompts-2026',
            title='Hard-math smoke per-prompt outcomes',
        ).write(records, row_ids=row_ids)
    )
    (root / 'smoke/per-prompt-summary.json').write_text(json.dumps(records, indent=2) + '\n')
    print('PER_PROMPT', json.dumps(records, indent=2), flush=True)
    print('TABLE_RECEIPT', receipt, flush=True)


if __name__ == '__main__':
    main()
