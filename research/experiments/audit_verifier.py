#!/usr/bin/env python3
"""Re-score saved L4 smoke with the original and corrected explicit-marker rules."""
import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

import qualia
from verifier import BOX, parse_number, reference_number, response_number


def old_response_number(text):
    # Exact rule used by the original GPU-smoke capture.
    matches = []
    for match in re.finditer(r'(?im)^\s*(?:####|final answer\s*:|answer\s*:)\s*([^\n]*)', text):
        matches.append((match.start(), match.group(1)))
    for match in BOX.finditer(text):
        matches.append((match.start(), match.group(1)))
    return parse_number(max(matches, key=lambda x: x[0])[1]) if matches else None


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true', help='publish the audit row once; row ID must not already exist')
    args = parser.parse_args()
    bank_path = Path('research/gpu_smoke/validation_samples.jsonl')
    manifest_path = Path('research/data/gsm8k/manifests.json')
    metadata_path = Path('research/gpu_smoke/validation_samples_metadata.json')
    manifest = json.loads(manifest_path.read_text())
    references = {row['id']: row['answer'] for row in manifest['splits']['validation']}
    metadata = json.loads(metadata_path.read_text())
    bank_bytes = bank_path.read_bytes()
    rows = [json.loads(line) for line in bank_bytes.decode().splitlines()]
    details = []
    for sample in rows:
        truth = reference_number(references[sample['prompt_id']])
        old = old_response_number(sample['text'])
        new = response_number(sample['text'])
        details.append({'prompt_id': sample['prompt_id'], 'sample_index': sample['sample_index'],
                        'old_answer': str(old) if old is not None else None,
                        'new_answer': str(new) if new is not None else None,
                        'old_correct': old is not None and old == truth,
                        'new_correct': new is not None and new == truth})
    record = {'old_parsed': sum(row['old_answer'] is not None for row in details),
              'new_parsed': sum(row['new_answer'] is not None for row in details),
              'old_correct': sum(row['old_correct'] for row in details),
              'new_correct': sum(row['new_correct'] for row in details),
              'sample_count': len(details),
              'count_changed': sum(row['old_answer'] != row['new_answer'] for row in details)}
    if (record['old_parsed'], record['old_correct'], record['sample_count']) != (metadata['num_parsed'], metadata['num_correct'], metadata['num_samples']):
        raise ValueError('old-rule scores do not reproduce the original smoke capture')
    result = {'bank_sha256': hashlib.sha256(bank_bytes).hexdigest(),
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'counts': record, 'samples': details}
    Path('research/experiments/verifier-audit-smoke.json').write_text(json.dumps(result, indent=2) + '\n')
    print('audit counts:', record)
    if args.publish:
        receipt = await qualia.table('rlvr-verifier-audit-2026', title='Smoke verifier audit').write([record], row_ids=['l4-smoke'])
        print('table receipt:', receipt)


if __name__ == '__main__':
    asyncio.run(main())
