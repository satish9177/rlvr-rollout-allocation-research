"""Freeze the Phase 9B memory-pressure workload (the Phase 9A traces are reused unchanged).

32 general chat requests with short prompts and long-response instructions, all arriving at t = 0, cap 128:
  pressure_sampled  sampled generation, EOS ends a request;
  pressure_forced   the same prompts with EOS ignored and exactly 128 output tokens (scheduling diagnostic).
Each request's whole-life reservation is blocks(P + 127) of 16 tokens (about 11 of the 256-block pool), so the
reservation policy can hold about 23 requests where the Phase 9A slot engine holds 8 (512 tokens each): a
meaningful capacity comparison. Under the optimistic policy 32 rows of up to 11 blocks exceed the pool, so
preemption is exercised. Seeds are SHA-256 derived from the namespace.

Usage: python freeze.py --model MODEL_DIR --out phase9b/pressure.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import random

NAMESPACE = 'phase9b-pressure'
CAP, COUNT, TOTAL_BLOCKS, BLOCK = 128, 32, 256, 16
TOPICS = ('how lighthouses are kept running', 'how honeybees build a hive', 'how glaciers carve valleys',
          'how sourdough starters work', 'how to tune a bicycle', 'how coral reefs grow', 'how volcanoes erupt',
          'how migratory birds navigate', 'how public libraries lend books', 'how desert plants store water',
          'how river deltas form', 'how chess openings are chosen', 'how jazz musicians improvise',
          'how solar sails move spacecraft', 'how paper is made by hand', 'how night trains are scheduled',
          'how wind turbines make power', 'how urban gardens are planned', 'how sea otters use tools',
          'how stained glass is made', 'how weather balloons collect data', 'how cave maps are drawn',
          'how harbor cranes unload ships', 'how kites stay in the air', 'how violins are carved',
          'how salt marshes protect coasts', 'how museum archives are organized', 'how fire lookouts watch forests',
          'how ferries keep to time', 'how moss gardens are grown', 'how telescope mirrors are polished',
          'how pottery kilns are fired')
TASK = 'Explain {topic}, step by step, with examples. Write several paragraphs.'


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (NAMESPACE,) + parts)).encode()).digest()[:8], 'big') >> 1


def blocks_for(tokens):
    return -(-tokens // BLOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    topics = list(TOPICS)
    random.Random(seed_of('order')).shuffle(topics)
    requests = []
    for i, topic in enumerate(topics[:COUNT]):
        text = TASK.format(topic=topic)
        ids = tok.apply_chat_template([dict(role='user', content=text)], add_generation_prompt=True, tokenize=True,
                                      enable_thinking=False)
        requests.append(dict(rid=f'p{i:02}', text=text, prompt_ids=ids, max_tokens=CAP, seed=seed_of('sampled', i)))
    reservations = [blocks_for(len(r['prompt_ids']) + CAP - 1) for r in requests]
    audit = dict(requests=len(requests), prompt_tokens=[min(len(r['prompt_ids']) for r in requests),
                                                         max(len(r['prompt_ids']) for r in requests)],
                 reservation_blocks=[min(reservations), max(reservations)],
                 reservation_capacity=TOTAL_BLOCKS // max(reservations), slot_capacity=8,
                 optimistic_full_length_blocks=sum(reservations), pool_blocks=TOTAL_BLOCKS,
                 unique_seeds=len({r['seed'] for r in requests}) == len(requests))
    bench = dict(namespace=NAMESPACE, cap=CAP, requests=requests, audit=audit, traces=dict(
        pressure_sampled=dict(kind='sampled', requests=[dict(rid=r['rid'], arrival=0.) for r in requests]),
        pressure_forced=dict(kind='forced', requests=[dict(rid=r['rid'], arrival=0., max_tokens=CAP)
                                                      for r in requests])))
    if not audit['unique_seeds'] or audit['reservation_capacity'] < 12:
        raise SystemExit(f'Audit failed: {audit}')
    args.out.write_text(json.dumps(bench, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
