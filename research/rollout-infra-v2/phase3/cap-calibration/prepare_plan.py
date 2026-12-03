#!/usr/bin/env python3
"""Freeze a fresh, outcome-blind MATH integer-answer cap-calibration sample."""
import asyncio
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import qualia

ROOT = Path('phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration')
SOURCE = Path('research/hard-math/source')
OLD_MANIFEST = Path('research/hard-math/manifest.json')
MODEL = Path('qualia-phase2a/inputs/primary')
VERSION = 'phase3-cap-calibration-v1'
SUBJECTS = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus']
INTEGER = re.compile(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)')
BOX = re.compile(r'\\boxed\s*\{([^{}]*)\}')
MARKER = re.compile(r'\\boxed\b')
HASH = re.compile(r'^[0-9a-f]{64}$')
BLOCKLIST_FILES = [
    'research/hard-math/manifest.json', 'research/hard-math/smoke/metadata.json',
    'research/hard-math/smoke/bank.jsonl', 'research/hard-math/resume-pilot/metadata.json',
    'research/hard-math/resume-pilot/bank.jsonl', 'research/sara-grpo-training/manifest.json',
    'research/validation/main/metadata.json', 'research/validation/main/bank.jsonl',
    'research/validation/resume-pilot/metadata.json',
    'research/hard-math-followup/calibrated-study/study_metadata.json',
    'research/hard-math-followup/calibrated-study/calibration_bank.jsonl',
    'research/hard-math-followup/calibrated-study/fresh_eval_bank.jsonl',
    'research/hard-math-followup/length-smoke/metadata.json',
    'research/hard-math-followup/length-smoke/bank_2048.jsonl',
    'research/hard-math-followup/length-smoke/shard_0.jsonl',
    'research/hard-math-followup/length-smoke/shard_1.jsonl',
    'research/hard-math-followup/length-smoke/shard_2.jsonl',
    'research/hard-math-followup/length-smoke/shard_3.jsonl',
    'research/rollout-infra-v2/phase2a/local_evidence/hf-cpu-verified/requests.jsonl',
    'research/rollout-infra-v2/phase2a/local_evidence/hf-cuda-verified/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/hf/full/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/hf/smoke/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/hf-fp16/full/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/hf-fp16/smoke/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/vllm-fp16/full/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/vllm-fp16/smoke/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/vllm-retry-2/full/requests.jsonl',
    'research/rollout-infra-v2/phase2a/qualia_results/vllm-retry-2/smoke/requests.jsonl',
    'qualia-phase2a/inputs/primary-workload.json', 'qualia-phase2a/inputs/control-workload.json',
    'qualia-phase2a/results/phase2b-original/round-20261203.json',
    'qualia-phase2a/results/phase2b-original/event-20261203.json',
    'phase2a-repo/research/rollout-infra-v2/phase2b/scheduler/plan.json',
    'phase2a-repo/research/rollout-infra-v2/phase2b/scheduler/development-workload.json',
    'phase2a-repo/research/rollout-infra-v2/phase2b/replication/plan.json',
    'phase2a-repo/research/rollout-infra-v2/phase2b/cache_trace/frozen-cache-trace.json',
    'phase2a-stage/fp16-audit/run/plan.json', 'phase2a-stage/fp16-audit/run/score_rows.json',
    'v2-stage/replication/plan.json', 'v2-stage/replication/summary.json',
]


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def collect_hashes(value, hashes):
    if isinstance(value, dict):
        for child in value.values():
            collect_hashes(child, hashes)
    elif isinstance(value, list):
        for child in value:
            collect_hashes(child, hashes)
    elif isinstance(value, str) and HASH.fullmatch(value.lower()):
        hashes.add(value.lower())


def answer_from_solution(solution):
    boxes = list(BOX.finditer(solution))
    if len(MARKER.findall(solution)) != 1 or len(boxes) != 1:
        return None
    answer = boxes[0].group(1).strip()
    return str(int(answer.replace(',', ''))) if INTEGER.fullmatch(answer) else None


def main():
    prior = json.loads(OLD_MANIFEST.read_text())
    source_hashes = {'README.md': file_sha(SOURCE / 'README.md')}
    if source_hashes['README.md'] != prior['source_sha256']['README.md']:
        raise ValueError('Pinned MATH dataset README changed')
    if 'license: mit' not in (SOURCE / 'README.md').read_text().lower():
        raise ValueError('Expected MIT dataset license not found')
    frames = []
    for subject in SUBJECTS:
        name = f'{subject}/train-00000-of-00001.parquet'
        path = SOURCE / name
        source_hashes[name] = file_sha(path)
        if source_hashes[name] != prior['source_sha256'][name]:
            raise ValueError(f'Pinned MATH source changed: {name}')
        frames.append(pd.read_parquet(path))
    rows = pd.concat(frames, ignore_index=True).to_dict('records')
    excluded, blocklist_hashes = set(), {}
    for raw_path in BLOCKLIST_FILES:
        path = Path(raw_path)
        if not path.is_file():
            continue
        blocklist_hashes[raw_path] = file_sha(path)
        text = path.read_text()
        try:
            parsed = [json.loads(line) for line in text.splitlines() if line] if path.suffix == '.jsonl' else json.loads(text)
        except json.JSONDecodeError:
            continue
        collect_hashes(parsed, excluded)
    question_counts = Counter(row['problem'].strip() for row in rows)
    eligible = []
    for row in rows:
        question = row['problem'].strip()
        qid = hashlib.sha256(question.encode()).hexdigest()
        answer = answer_from_solution(row['solution'])
        if row['level'] not in {'Level 3', 'Level 4', 'Level 5'} or answer is None or question_counts[question] != 1 or qid in excluded:
            continue
        eligible.append({'id': qid, 'question': question, 'answer': f'#### {answer}', 'level': row['level'], 'type': row['type']})
    key = lambda row: (hashlib.sha256(f'{VERSION}:{row["id"]}'.encode()).hexdigest(), row['id'])
    by_level = {level: sorted((r for r in eligible if r['level'] == level), key=key) for level in ['Level 3', 'Level 4', 'Level 5']}
    if any(len(by_level[level]) < 5 for level in by_level):
        raise ValueError('Not enough unused exact-integer prompts in each level')
    smoke = min((items[0] for items in by_level.values()), key=key)
    calibration = [row for level in ['Level 3', 'Level 4', 'Level 5'] for row in by_level[level][1:5]]
    assert len(calibration) == 12 and Counter(r['level'] for r in calibration) == {'Level 3': 4, 'Level 4': 4, 'Level 5': 4}
    assert len({r['id'] for r in [smoke, *calibration]}) == 13
    assert not ({r['id'] for r in [smoke, *calibration]} & excluded)
    for row in calibration:
        row['sample_seeds'] = [int.from_bytes(hashlib.sha256(f'{row["id"]}:{j}:{VERSION}'.encode()).digest()[:4], 'big') for j in range(4)]
    model_files = sorted(p for p in MODEL.iterdir() if p.is_file() and (p.name.endswith('.safetensors') or p.name in {'config.json', 'generation_config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'}))
    model_hashes = {p.name: file_sha(p) for p in model_files}
    policy = {'version': VERSION, 'dataset': 'EleutherAI/hendrycks_math', 'revision': prior['revision'],
              'source_split': 'train only; official test never accessed', 'answer_filter': 'exactly one literal boxed integer; duplicate stripped questions excluded',
              'exclusions': 'all 64-hex IDs/digests found in the explicit prior-artifact blocklist',
              'selection': 'four prompts per Level 3/4/5 sorted by SHA256(version:id); one separate smoke selected from the first hash-ranked candidate of each level pool',
              'calibration_prompts': 12, 'samples_per_prompt': 4, 'caps': [256, 512, 1024, 2048],
              'analysis': 'one serial 2048-token sampled sequence per prompt/sample seed; shorter-cap outcomes are exact saved-token prefixes, not separate engine invocations',
              'model': 'Qwen/Qwen3-1.7B', 'model_revision': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
              'dtype': 'bfloat16', 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'enable_thinking': False,
              'prompt_prefix': 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n',
              'seed_rule': 'first four bytes, big-endian, SHA256(prompt_id:sample_index:phase3-cap-calibration-v1)'}
    manifest = {'policy': policy, 'source_sha256': source_hashes, 'blocklist_sha256': blocklist_hashes,
                'model_file_sha256': model_hashes, 'smoke': smoke, 'calibration': calibration}
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    summary = {'eligible_unused_count': len(eligible), 'excluded_source_ids': len(excluded),
               'selected_calibration_count': len(calibration), 'selected_smoke_count': 1,
               'level3_count': 4, 'level4_count': 4, 'level5_count': 4,
               'manifest_sha256': file_sha(path), 'source_revision': policy['revision']}
    receipt = asyncio.run(qualia.table('phase3-cap-calibration-plan-2026', title='Phase 3 cap calibration plan').write([summary], row_ids=['phase3-cap-calibration-v1']))
    print(json.dumps(summary, indent=2))
    print('TABLE_RECEIPT', receipt)


if __name__ == '__main__':
    main()
