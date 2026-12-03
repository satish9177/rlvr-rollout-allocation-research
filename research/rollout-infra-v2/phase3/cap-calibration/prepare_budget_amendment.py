#!/usr/bin/env python3
"""Freeze a smaller balanced cap sample after a runtime-only budget pilot."""
import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import qualia

ROOT = Path('phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration')
PARTIAL = Path('qualia-phase2a/results/phase3-cap-calibration/bank.jsonl')
VERSION = 'phase3-cap-calibration-v2-budget-amendment'


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original = json.loads((ROOT / 'manifest.json').read_text())
    partial_rows = [json.loads(line) for line in PARTIAL.read_text().splitlines() if line]
    groups = defaultdict(list)
    for row in partial_rows:
        groups[row['prompt_id']].append(row['sample_index'])
    assert len(partial_rows) == 5 and sum(len(v) == 4 for v in groups.values()) == 1
    used_ids = set(groups)
    candidates = {level: [r for r in original['calibration'] if r['level'] == level and r['id'] not in used_ids]
                  for level in ['Level 3', 'Level 4', 'Level 5']}
    calibration = [row for level in candidates for row in candidates[level][:2]]
    assert Counter(r['level'] for r in calibration) == {'Level 3': 2, 'Level 4': 2, 'Level 5': 2}
    assert not ({r['id'] for r in calibration} & used_ids)
    smoke = next(r for level in candidates for r in candidates[level][2:])
    for row in calibration:
        row.pop('sample_seeds', None)
        row['sample_seeds'] = [int.from_bytes(hashlib.sha256(f'{row["id"]}:{j}:{VERSION}'.encode()).digest()[:4], 'big') for j in range(4)]
    policy = dict(original['policy'])
    policy.update({'version': VERSION, 'calibration_prompts': 6, 'samples_per_prompt': 4,
                   'selection': 'Two hash-ranked prompts per Level 3/4/5 from the original frozen candidate list, excluding every prompt with partial generation; selection remains outcome-blind.',
                   'seed_rule': 'first four bytes, big-endian, SHA256(prompt_id:sample_index:phase3-cap-calibration-v2-budget-amendment)',
                   'budget_amendment': 'After runtime-only monitoring showed the original 12-prompt plan exceeded the active-time budget projection, shrink to six prompts to preserve four responses per prompt and the four-cap prefix protocol; no response correctness or text was inspected.'})
    manifest = {'policy': policy, 'source_sha256': original['source_sha256'],
                'blocklist_sha256': original['blocklist_sha256'], 'model_file_sha256': original['model_file_sha256'],
                'partial_attempt_bank_sha256': file_sha(PARTIAL), 'excluded_partial_prompt_ids': sorted(used_ids),
                'smoke': smoke, 'calibration': calibration}
    path = ROOT / 'manifest-budget-v2.json'
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    summary = {'attempt_id': VERSION, 'selected_prompts': len(calibration), 'level3_count': 2,
               'level4_count': 2, 'level5_count': 2, 'samples_per_prompt': 4, 'cap_count': 4,
               'partial_responses_excluded': len(partial_rows), 'manifest_sha256': file_sha(path),
               'partial_bank_sha256': manifest['partial_attempt_bank_sha256']}
    receipt = asyncio.run(qualia.table('phase3-cap-calibration-amendment-2026', title='Budget-amended cap plan').write([summary], row_ids=[VERSION]))
    print(json.dumps(summary, indent=2))
    print('TABLE_RECEIPT', receipt)


if __name__ == '__main__':
    main()
