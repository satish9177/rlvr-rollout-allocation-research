#!/usr/bin/env python3
"""Pin MATH train files and produce the prespecified integer-answer manifest."""
import asyncio
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import qualia
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import reference_number

ROOT = Path('research/hard-math')
POLICY = json.loads((ROOT / 'selection-policy.json').read_text())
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    info = HfApi().dataset_info(POLICY['dataset'], revision=POLICY['revision'])
    if info.sha != POLICY['revision'] or info.card_data.get('license') != 'mit':
        raise ValueError('dataset revision or license mismatch')
    local = ROOT / 'source'
    filenames = ['README.md'] + [f'{subject}/train-00000-of-00001.parquet' for subject in POLICY['subjects']]
    paths = [Path(hf_hub_download(repo_id=POLICY['dataset'], repo_type='dataset', revision=POLICY['revision'], filename=name, local_dir=local)) for name in tqdm(filenames, desc='Dataset train files')]
    source_hashes = {name: sha(path) for name, path in zip(filenames, paths)}
    frames = [pd.read_parquet(path) for path in paths[1:]]
    rows = pd.concat(frames, ignore_index=True).to_dict('records')
    for row in rows:
        row['id'] = hashlib.sha256(row['problem'].strip().encode()).hexdigest()
    counts = Counter(row['id'] for row in rows)
    eligible = []
    for row in rows:
        answer = answer_from_solution(row['solution'])
        if row['level'] not in POLICY['difficulty'] or answer is None or counts[row['id']] != 1:
            continue
        if reference_number(f'#### {answer}') != int(answer):
            raise ValueError('verifier reference roundtrip failed')
        eligible.append({'id': row['id'], 'question': row['problem'].strip(), 'answer': f'#### {answer}', 'level': row['level'], 'type': row['type'], 'source_solution': row['solution']})
    eligible.sort(key=lambda row: row['id'])
    if len(eligible) < 108:
        raise ValueError('insufficient eligible questions')
    smoke, main = eligible[:8], eligible[8:108]
    assert not ({r['id'] for r in smoke} & {r['id'] for r in main})
    manifest = {'source': POLICY['dataset'], 'revision': POLICY['revision'], 'source_split': 'train', 'license': 'mit',
                'selection_policy_sha256': sha(ROOT / 'selection-policy.json'), 'source_sha256': source_hashes,
                'splits': {'smoke': smoke, 'validation': main}}
    manifest_path = ROOT / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    audit = [{'id': row['id'], 'question': row['question'], 'answer': row['answer'], 'solution': row['source_solution']} for row in (smoke[:4] + main[:8])]
    (ROOT / 'reference-audit-sample.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
    stats = {'source': POLICY['dataset'], 'revision': POLICY['revision'], 'split': 'train', 'license': 'mit',
             'train_rows': len(rows), 'unique_question_ids': len(counts), 'duplicate_rows': sum(counts[x] for x in counts if counts[x] > 1),
             'eligible_rows': len(eligible), 'smoke_prompts': len(smoke), 'validation_prompts': len(main),
             'level_3': sum(r['level'] == 'Level 3' for r in main), 'level_4': sum(r['level'] == 'Level 4' for r in main), 'level_5': sum(r['level'] == 'Level 5' for r in main),
             'manifest_sha256': sha(manifest_path), 'selection_policy_sha256': manifest['selection_policy_sha256']}
    receipt = asyncio.run(qualia.table('rlvr-hard-math-data-2026', title='Competition-math selection audit').write([stats], row_ids=['T-319de8795bb4:data']))
    (ROOT / 'data-summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    print('DATA', json.dumps(stats, indent=2), flush=True)
    print('TABLE_RECEIPT', receipt, flush=True)


if __name__ == '__main__':
    main()
