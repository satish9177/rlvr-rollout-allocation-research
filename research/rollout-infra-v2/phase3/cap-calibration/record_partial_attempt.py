#!/usr/bin/env python3
"""Capture diagnostics from the interrupted cap attempt without reading answers."""
import asyncio
import json
from pathlib import Path

import qualia

ROOT = Path('qualia-phase2a/results/phase3-cap-calibration')


async def main():
    metadata = json.loads((ROOT / 'metadata.json').read_text())
    partial_response_count = int(metadata['responses_written'])
    complete_prompt_count = int(metadata['complete_prompt_count'])
    partial_process_elapsed_seconds = float(metadata['partial_process_elapsed_seconds'])
    first_prompt_elapsed_seconds = float(metadata['first_prompt_elapsed_seconds'])
    projected_12_prompt_seconds_at_first_prompt_pace = float(metadata['projected_12_prompt_seconds_at_first_prompt_pace'])
    partial_bank_sha256 = str(metadata['partial_bank_sha256'])
    assert metadata['status'] == 'stopped_for_budget_replan'
    for name, description in [
        ('partial_response_count', 'Responses durably saved before budget-driven interruption'),
        ('complete_prompt_count', 'Complete four-response prompt groups in the interrupted bank'),
        ('partial_process_elapsed_seconds', 'Runner process elapsed time recorded before interruption'),
        ('first_prompt_elapsed_seconds', 'Observed time for the first complete four-response prompt'),
        ('projected_12_prompt_seconds_at_first_prompt_pace', 'Simple first-prompt-pace projection for twelve prompts'),
        ('partial_bank_sha256', 'SHA-256 of the interrupted token bank'),
    ]:
        print('EVIDENCE', name, await qualia.add_evidence(name, description=description))


if __name__ == '__main__':
    asyncio.run(main())
