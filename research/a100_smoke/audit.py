"""Audit persisted smoke outputs without repeating GPU inference."""
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

import qualia

ROOT = Path('research/a100_smoke')


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def key(row):
    return row['prompt_id'], row['sample_index']


def compare(label, left, right):
    left_map = {key(row): row for row in left}
    right_map = {key(row): row for row in right}
    common = left_map.keys() & right_map.keys()
    fields = ('text', 'generated_tokens', 'seed', 'truncated')
    return {'comparison': label, 'common_samples': len(common),
            'text_and_count_matches': sum(all(left_map[k][f] == right_map[k][f] for f in ('text', 'generated_tokens')) for k in common),
            'all_fields_match': sum(all(left_map[k][f] == right_map[k][f] for f in fields) for k in common),
            'seed_matches': sum(left_map[k]['seed'] == right_map[k]['seed'] for k in common),
            'truncated_left': sum(left_map[k]['truncated'] for k in common),
            'truncated_right': sum(right_map[k]['truncated'] for k in common)}


def main():
    all_rows = load(ROOT / 'full-length.jsonl')
    by_mode = {mode: [r for r in all_rows if r['mode'] == mode] for mode in ('serial', 'batch4', 'batch4_repeat')}
    previous = [r for r in load(ROOT / 'smoke-one.jsonl') if r['mode'] == 'serial']
    assert all(len({key(r) for r in rows}) == len(rows) for rows in by_mode.values())
    records = [compare('batch4_vs_serial', by_mode['batch4'], by_mode['serial']),
               compare('batch4_repeat_vs_batch4', by_mode['batch4_repeat'], by_mode['batch4']),
               compare('prior_serial_vs_serial', previous, by_mode['serial'])]
    metadata = json.loads((ROOT / 'full-length_metadata.json').read_text())
    assert hashlib.sha256((ROOT / 'full-length.jsonl').read_bytes()).hexdigest() == metadata['raw_bank_sha256']
    assert all(r['generated_tokens'] > 0 and r['generated_tokens'] <= 512 for r in all_rows)
    assert all(r['seed'] == int.from_bytes(hashlib.sha256(f"{r['prompt_id']}:{r['sample_index']}:2026".encode()).digest()[:4], 'big') for r in all_rows)
    for mode, rows in by_mode.items():
        meta = next(r for r in metadata['rows'] if r['mode'] == mode)
        assert sum(r['generated_tokens'] for r in rows) == meta['generated_tokens']
        assert sum(r['truncated'] for r in rows) == meta['num_truncated']
        assert len(rows) == meta['num_samples']
        assert set(Counter(r['prompt_id'] for r in rows).values()) == {4}
    receipt = asyncio.run(qualia.table('rlvr-a100-smoke-audit-2026', title='A100 sampling reproducibility audit').write(records, row_ids=[f"T-b505ea7b50e5:{r['comparison']}" for r in records]))
    (ROOT / 'audit-summary.json').write_text(json.dumps(records, indent=2) + '\n')
    print('AUDIT', json.dumps(records, indent=2))
    print('TABLE_RECEIPT', receipt)


if __name__ == '__main__':
    main()
