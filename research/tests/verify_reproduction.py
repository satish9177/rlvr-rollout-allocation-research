#!/usr/bin/env python3
"""Compare saved and independently rerun replay artifacts; ignore wall timing."""
import argparse
import asyncio
import json
from pathlib import Path

import qualia


def load(path):
    return json.loads(Path(path).read_text())


def normalized(rows):
    return [{key: value for key, value in row.items()
             if key not in {'elapsed_seconds', 'replay_elapsed_seconds'}} for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    root = Path('research')
    original = root / 'validation/main'
    regenerated = root / 'reproduction'
    pairs = [('rollout', original / 'rollout-replay/results.json', regenerated / 'rollout/results.json'),
             ('token', original / 'token-replay/results.json', regenerated / 'token/results.json')]
    records = []
    for view, original_file, regenerated_file in pairs:
        original_rows, regenerated_rows = load(original_file), load(regenerated_file)
        records.append({'view': view, 'original_rows': len(original_rows),
                        'rerun_rows': len(regenerated_rows),
                        'matches_ignoring_wall_time': normalized(original_rows) == normalized(regenerated_rows)})
    bootstrap_matches = load(original / 'paired-uncertainty.json') == load(regenerated / 'paired-uncertainty.json')
    for record in records:
        record['bootstrap_matches'] = bootstrap_matches
        print(record, flush=True)
    if not all(row['matches_ignoring_wall_time'] and row['bootstrap_matches'] for row in records):
        raise AssertionError('replayed output differs from the original')
    if args.publish:
        table = qualia.table('rlvr-reproduction-check-2026', title='Replay reproducibility checks')
        receipt = asyncio.run(table.write(records, row_ids=[row['view'] for row in records]))
        print('TABLE_RECEIPT', receipt, flush=True)


if __name__ == '__main__':
    main()
