#!/usr/bin/env python3
"""Record only the valid cache-off smoke rows from the interrupted NVML retry."""
import asyncio
import json
from pathlib import Path

import qualia

SUMMARY = Path('qualia-phase2a/results/cache-trace-nvml-smoke/summary.json')
TABLE = 'v2-cache-trace-nvml-20261203'


async def main():
    summary = json.loads(SUMMARY.read_text())
    assert summary['status'] == 'insufficient_time'
    rows = summary['records']
    assert len(rows) == 2 and {r['method'] for r in rows} == {'round', 'event'}
    assert all(r['cache'] is False and r['parity_pass'] is True for r in rows)
    fields = ['method', 'cache', 'seed', 'generated_tokens', 'process_seconds', 'requests',
              'cached_prompt_tokens', 'cache_hit_requests', 'parity_pass']
    records = [{key: row[key] for key in fields} for row in rows]
    row_ids = [f'{row["method"]}/{str(row["cache"]).lower()}/{row["seed"]}' for row in records]
    receipt = await qualia.table(TABLE, title='NVML cache-trace retry partial').write(records, row_ids=row_ids)
    print('TABLE_RECEIPT', receipt)


if __name__ == '__main__':
    asyncio.run(main())
