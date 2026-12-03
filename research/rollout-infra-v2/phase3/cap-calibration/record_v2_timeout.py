#!/usr/bin/env python3
"""Finalize metadata and capture diagnostics for an outer-timeout cap run."""
import asyncio
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import qualia

ROOT = Path('qualia-phase2a/results/phase3-cap-calibration-budget-v2-a100')


async def main():
    meta_path, bank_path = ROOT / 'metadata.json', ROOT / 'bank.jsonl'
    metadata = json.loads(meta_path.read_text())
    rows = [json.loads(line) for line in bank_path.read_text().splitlines() if line]
    groups = defaultdict(list)
    for row in rows:
        assert len(row['token_ids']) == row['generated_tokens']
        groups[row['prompt_id']].append(row['sample_index'])
    response_count = len(rows)
    complete_prompt_count = sum(sorted(v) == list(range(4)) for v in groups.values())
    partial_prompt_count = len(groups) - complete_prompt_count
    partial_bank_sha256 = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    process_elapsed_seconds = float(metadata['process_elapsed_seconds'])
    assert response_count == 19 and complete_prompt_count == 4 and partial_prompt_count == 1
    assert not (ROOT / 'cap-rows.jsonl').exists() and 'table_receipt' not in metadata
    metadata.update({'status': 'incomplete_wall_timeout', 'finalized_utc': datetime.now(timezone.utc).isoformat(),
                     'responses_written': response_count, 'complete_prompt_count': complete_prompt_count,
                     'partial_prompt_count': partial_prompt_count, 'partial_bank_sha256': partial_bank_sha256,
                     'termination_reason': '780-second outer timeout; comparison requires 24 responses and 96 cap rows',
                     'cap_table_written': False})
    meta_path.write_text(json.dumps(metadata, indent=2) + '\n')
    v2_cap_response_count = response_count
    v2_cap_complete_prompt_count = complete_prompt_count
    v2_cap_partial_prompt_count = partial_prompt_count
    v2_cap_process_elapsed_seconds = process_elapsed_seconds
    v2_cap_partial_bank_sha256 = partial_bank_sha256
    for name, description in [
        ('v2_cap_response_count', 'Responses durably recorded before the 780-second outer timeout'),
        ('v2_cap_complete_prompt_count', 'Complete four-sample groups in the interrupted budget-amended cap bank'),
        ('v2_cap_partial_prompt_count', 'Prompt groups incomplete at the outer timeout'),
        ('v2_cap_process_elapsed_seconds', 'Last atomic process-time checkpoint before termination'),
        ('v2_cap_partial_bank_sha256', 'SHA-256 of the durable partial v2 cap bank'),
    ]:
        print('EVIDENCE', name, await qualia.add_evidence(name, description=description))
    print('CAP_TABLE_WRITTEN', metadata['cap_table_written'])


if __name__ == '__main__':
    asyncio.run(main())
