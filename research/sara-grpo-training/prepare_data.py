#!/usr/bin/env python3
"""Build strictly disjoint untouched 500-train / 100-eval MATH Level 3-5 split."""
import asyncio
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import qualia

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import reference_number

PRIOR_MANIFEST = Path('research/hard-math/manifest.json')
SOURCE_DIR = Path('research/hard-math/source')
OUT_DIR = Path('research/sara-grpo-training')
SUBJECTS = [
    'algebra', 'counting_and_probability', 'geometry',
    'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus',
]
LEVELS = {'Level 3', 'Level 4', 'Level 5'}
BOX = re.compile(r'\\boxed\s*\{([^{}]*)\}')
MARKER = re.compile(r'\\boxed\b')
INTEGER = re.compile(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)')


def answer_from_solution(solution):
    matches = list(BOX.finditer(solution))
    if len(MARKER.findall(solution)) != 1 or len(matches) != 1:
        return None
    content = matches[0].group(1).strip()
    if not INTEGER.fullmatch(content):
        return None
    return str(int(content.replace(',', '')))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prior = json.loads(PRIOR_MANIFEST.read_text())
    prior_ids = {r['id'] for r in prior['splits']['smoke']} | {r['id'] for r in prior['splits']['validation']}
    assert len(prior_ids) == 108

    frames = [pd.read_parquet(SOURCE_DIR / s / 'train-00000-of-00001.parquet') for s in SUBJECTS]
    rows = pd.concat(frames, ignore_index=True).to_dict('records')
    for row in rows:
        row['id'] = hashlib.sha256(row['problem'].strip().encode()).hexdigest()
    counts = Counter(row['id'] for row in rows)

    eligible = []
    for row in rows:
        ans = answer_from_solution(row['solution'])
        if row['level'] not in LEVELS or ans is None or counts[row['id']] != 1:
            continue
        assert reference_number(f'#### {ans}') == int(ans)
        eligible.append({
            'id': row['id'],
            'question': row['problem'].strip(),
            'answer': f'#### {ans}',
            'level': row['level'],
            'type': row['type'],
        })
    eligible.sort(key=lambda r: r['id'])
    assert len(eligible) == 3317

    fresh = [r for r in eligible if r['id'] not in prior_ids]
    assert len(fresh) == 3317 - 108
    train_pool = fresh[:500]
    eval_set = fresh[500:600]

    train_ids = {r['id'] for r in train_pool}
    eval_ids = {r['id'] for r in eval_set}
    assert len(train_ids) == 500 and len(eval_ids) == 100
    assert not (train_ids & eval_ids)
    assert not (train_ids & prior_ids)
    assert not (eval_ids & prior_ids)

    manifest = {
        'source': 'EleutherAI/hendrycks_math',
        'revision': '21a5633873b6a120296cce3e2df9d5550074f4a3',
        'source_split': 'train_only_official_test_untouched',
        'license': 'mit',
        'excluded_prior_count': len(prior_ids),
        'splits': {'train': train_pool, 'eval': eval_set},
    }
    mpath = OUT_DIR / 'manifest.json'
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    msha = hashlib.sha256(mpath.read_bytes()).hexdigest()

    stats = {
        'total_eligible': len(eligible),
        'excluded_prior_prompts': len(prior_ids),
        'train_prompts': len(train_pool),
        'eval_prompts': len(eval_set),
        'train_level3': sum(r['level'] == 'Level 3' for r in train_pool),
        'train_level4': sum(r['level'] == 'Level 4' for r in train_pool),
        'train_level5': sum(r['level'] == 'Level 5' for r in train_pool),
        'eval_level3': sum(r['level'] == 'Level 3' for r in eval_set),
        'eval_level4': sum(r['level'] == 'Level 4' for r in eval_set),
        'eval_level5': sum(r['level'] == 'Level 5' for r in eval_set),
        'overlap_with_prior': 0,
        'manifest_sha256': msha,
    }
    receipt = asyncio.run(
        qualia.table('rlvr-sara-data-2026', title='SARA GRPO fresh disjoint MATH split').write([stats], row_ids=['sara-split-v1'])
    )
    (OUT_DIR / 'data-summary.json').write_text(json.dumps({**stats, 'table_id': receipt['claim_id']}, indent=2) + '\n')
    print('DATA_STATS', json.dumps(stats, indent=2), flush=True)
    print('TABLE_RECEIPT', receipt['claim_id'], flush=True)


if __name__ == '__main__':
    main()
