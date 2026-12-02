#!/usr/bin/env python3
"""Integration test: resume a real saved CPU sample without repeating it."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

source = Path('research/experiments/cpu_smoke')
metadata = json.loads((source / 'metadata.json').read_text())
first = (source / 'bank.jsonl').read_text()
with tempfile.TemporaryDirectory() as tmp:
    output = Path(tmp)
    metadata['args']['samples'] = 2
    metadata['args']['output'] = tmp
    metadata['collection_completed'] = False
    (output / 'metadata.json').write_text(json.dumps(metadata))
    (output / 'bank.jsonl').write_text(first)
    command = ['python', 'research/experiments/collect.py', '--output', tmp, '--prompts', '1',
               '--samples', '2', '--max-new-tokens', '8', '--resume']
    env = dict(os.environ, HF_HUB_OFFLINE='1')
    subprocess.run(command, check=True, env=env)
    result = (output / 'bank.jsonl').read_text().splitlines()
    assert len(result) == 2 and result[0] == first.strip()
    assert [json.loads(line)['sample_index'] for line in result] == [0, 1]
    assert json.loads((output / 'metadata.json').read_text())['collection_completed']
    print('Resume integration check passed')
