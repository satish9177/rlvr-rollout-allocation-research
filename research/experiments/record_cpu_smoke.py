#!/usr/bin/env python3
"""Recover the real one-sample CPU smoke from its saved collection artifacts."""
import asyncio
import json
from pathlib import Path
import qualia


async def main():
    folder = Path('research/experiments/cpu_smoke')
    metadata = json.loads((folder / 'metadata.json').read_text())
    bank = [json.loads(line) for line in (folder / 'bank.jsonl').read_text().splitlines()]
    row = {'model': metadata['args']['model'], 'model_revision': metadata['model_commit'],
           'prompts': len({r['prompt_id'] for r in bank}), 'rollouts': len(bank),
           'generated_tokens': sum(r['generated_tokens'] for r in bank),
           'truncated_rollouts': sum(r['truncated'] for r in bank),
           'collection_seconds': float(metadata['collection_seconds']),
           'bank_sha256': metadata['bank_sha256']}
    receipt = await qualia.table('rlvr-cpu-integration-smoke', title='CPU inference smoke').write([row], row_ids=['cpu-smoke'])
    print('table receipt:', receipt)


if __name__ == '__main__':
    asyncio.run(main())
