"""Freeze the Phase 9A inference benchmark: requests, arrival traces and validation requests.

The prompts are general-purpose chat requests built from fixed templates (no arithmetic, no earlier bank), in
two prompt classes (short instruction; long instruction over a synthetic notes passage) and two response
classes (one sentence; detailed). Token ids are produced with the pinned Qwen3-0.6B tokenizer's chat template
(thinking disabled) and stored, so later runs never re-tokenize. Seeds are SHA-256 derived from the namespace.

Traces (every trace is served identically by every scheduling arm):
  forced_uniform     24 requests at t = 0, EOS ignored, 64 output tokens each       (scheduling diagnostic)
  forced_uneven      24 requests at t = 0, EOS ignored, 18 x 16 and 6 x 192 tokens   (scheduling diagnostic)
  sampled_simultaneous  the 24 sampled requests at t = 0
  sampled_bursty        three bursts of 8 at t = 0, 5, 10 s
  sampled_steady_1 / _2 / _4   Poisson arrivals at 1, 2 and 4 requests/s (fixed exponential gaps)
Sampled requests stop at EOS or their cap (32 for one-sentence requests, 160 for detailed ones).

Usage: python freeze.py --model MODEL_DIR --out phase9a/benchmark.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import random

NAMESPACE = 'phase9a-bench'
SLOTS, LENGTH = 8, 512
TOPICS = ('lighthouses', 'honeybees', 'glaciers', 'tide pools', 'sourdough bread', 'bicycle maintenance',
          'origami', 'coral reefs', 'volcanoes', 'migratory birds', 'public libraries', 'desert plants',
          'river deltas', 'chess openings', 'jazz improvisation', 'solar sails', 'mountain huts', 'paper making',
          'night trains', 'tea ceremonies', 'wind turbines', 'urban gardens', 'sea otters', 'stained glass',
          'weather balloons', 'beekeeping suits', 'cave maps', 'harbor cranes', 'snow tires', 'kite festivals',
          'violin making', 'salt marshes', 'museum archives', 'fire lookouts', 'ferry schedules', 'moss gardens',
          'telescope mirrors', 'bamboo forests', 'pottery kilns', 'arctic foxes')
SHORT_TASK = 'In one sentence, describe {topic}.'
LONG_TASK = ('Write a detailed explanation of {topic} for a curious teenager. Cover how it works, its history '
             'and one surprising fact, in several paragraphs.')
NOTE_SUBJECTS = ('the volunteer crew', 'the north station', 'the small archive', 'the river survey team',
                 'the morning ferry', 'the visiting class', 'the repair workshop', 'the garden committee')
NOTE_EVENTS = ('reported a quiet week with no delays', 'asked for two more ladders and a spare lantern',
               'moved the weekly meeting to the old boathouse', 'catalogued a box of letters from the coast',
               'noticed the east path flooding after rain', 'finished painting the signs near the bridge',
               'requested a longer lunch break during the festival', 'found a nest under the roof tiles')
DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
CAPS = dict(short=32, long=160)


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (NAMESPACE,) + parts)).encode()).digest()[:8], 'big') >> 1


def notes(rng, count):
    return ' '.join(f'Note {k + 1}: On {rng.choice(DAYS)}, {rng.choice(NOTE_SUBJECTS)} {rng.choice(NOTE_EVENTS)}.'
                    for k in range(count))


def message(rng, topic, prompt_class, response_class):
    task = (SHORT_TASK if response_class == 'short' else LONG_TASK).format(topic=topic)
    if prompt_class == 'short':
        return task
    return (f'Here are the coordinator notes from last month.\n\n{notes(rng, 11)}\n\n'
            f'Ignore the notes unless they are relevant. {task}')


def encode(tok, text):
    return tok.apply_chat_template([dict(role='user', content=text)], add_generation_prompt=True, tokenize=True,
                                   enable_thinking=False)


def build(tok):
    rng = random.Random(seed_of('content'))
    topics = list(TOPICS)
    rng.shuffle(topics)
    # 24 sampled requests: 6 of each (prompt class, response class) cell, in a fixed shuffled order.
    cells = [(p, r) for p in ('short', 'long') for r in ('short', 'long')] * 6
    rng.shuffle(cells)
    sampled = []
    for i, (p, r) in enumerate(cells):
        text = message(rng, topics[i], p, r)
        sampled.append(dict(rid=f's{i:02}', prompt_class=p, response_class=r, topic=topics[i], text=text,
                            prompt_ids=encode(tok, text), max_tokens=CAPS[r], seed=seed_of('sampled', i)))
    # 24 forced-length requests: half short and half long prompts (one-sentence task text; EOS is ignored).
    forced = []
    for i in range(24):
        p = 'short' if i % 2 == 0 else 'long'
        text = message(rng, topics[24 + i % 16], p, 'short')
        forced.append(dict(rid=f'f{i:02}', prompt_class=p, text=text, prompt_ids=encode(tok, text),
                           seed=seed_of('forced', i)))
    uneven = [16] * 18 + [192] * 6
    rng.shuffle(uneven)
    traces = dict(
        forced_uniform=dict(kind='forced', requests=[dict(rid=f['rid'], arrival=0., max_tokens=64) for f in forced]),
        forced_uneven=dict(kind='forced', requests=[dict(rid=f['rid'], arrival=0., max_tokens=n)
                                                    for f, n in zip(forced, uneven)]),
        sampled_simultaneous=dict(kind='sampled', requests=[dict(rid=s['rid'], arrival=0.) for s in sampled]),
        sampled_bursty=dict(kind='sampled', requests=[dict(rid=s['rid'], arrival=5. * (i // 8))
                                                      for i, s in enumerate(sampled)]))
    for rate in (1, 2, 4):
        gaps = random.Random(seed_of('poisson', rate))
        t, arrivals = 0., []
        for _ in sampled:
            arrivals.append(round(t, 6))
            t += gaps.expovariate(rate)
        traces[f'sampled_steady_{rate}'] = dict(kind='sampled', offered_rate=rate,
                                                requests=[dict(rid=s['rid'], arrival=a)
                                                          for s, a in zip(sampled, arrivals)])
    # Validation requests (Stage 5): their own namespace, short caps to bound the serial reference cost.
    validation = []
    for i in range(16):
        p = ('short', 'long')[i % 2]
        r = ('short', 'long')[(i // 2) % 2]
        text = message(rng, topics[(i * 3) % len(topics)], p, r)
        validation.append(dict(rid=f'v{i:02}', prompt_class=p, response_class=r, text=text,
                               prompt_ids=encode(tok, text), max_tokens=24 if r == 'short' else 48,
                               seed=seed_of('validation', i)))
    return dict(namespace=NAMESPACE, slots=SLOTS, length=LENGTH, caps=CAPS, sampled=sampled, forced=forced,
                validation=validation, traces=traces)


def audit(bench, v2):
    """Independence from the arithmetic banks: no benchmark text contains any tracked bank question."""
    questions = set()
    for path in sorted(v2.rglob('*.json')):
        if 'evidence' in path.parts:
            continue
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, UnicodeDecodeError):
            continue
        stack = [data]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                if isinstance(x.get('question'), str):
                    questions.add(x['question'])
                stack.extend(x.values())
            elif isinstance(x, list):
                stack.extend(x)
    texts = [r['text'] for r in bench['sampled'] + bench['forced'] + bench['validation']]
    longest = max(len(r['prompt_ids']) for r in bench['sampled'] + bench['forced'] + bench['validation'])
    seeds = [r['seed'] for r in bench['sampled'] + bench['forced'] + bench['validation']]
    return dict(prior_questions=len(questions), overlap=sum(q in t for q in questions for t in texts),
                contains_digits_equation=sum(any(c in t for c in '+*/=') for t in texts),
                unique_seeds=len(set(seeds)) == len(seeds), longest_prompt=longest,
                fits=all(len(r['prompt_ids']) + m <= LENGTH for r in bench['sampled']
                         for m in [r['max_tokens']]) and longest + 192 <= LENGTH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    bench = build(tok)
    bench['audit'] = audit(bench, Path(__file__).resolve().parent.parent)
    if bench['audit']['overlap'] or not bench['audit']['unique_seeds'] or not bench['audit']['fits']:
        raise SystemExit(f'Audit failed: {bench["audit"]}')
    args.out.write_text(json.dumps(bench, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(bench['audit']), {k: len(v['requests']) for k, v in bench['traces'].items()})


if __name__ == '__main__':
    main()
