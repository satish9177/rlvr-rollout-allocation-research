"""Phase 9D workloads (PLAN.md section E).

Historical traces come from phase9c/predict.py `requests` unchanged: the frozen Phase 9A/9B arrivals, prompt
lengths and caps, with the Phase 9B realized output lengths.

Synthetic traces are generated once by `python traces.py --write` into traces.json (frozen before evaluation)
from fixed seeds (SHA-256 of 'phase9d-traces:<name>'). They hold prompt lengths, caps, output lengths and
arrivals only: the simulator needs no token ids.

Usage: python traces.py --write      (regenerate traces.json; refuses to change a frozen file)
       python traces.py --check      (verify traces.json equals the generator output)
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c')]
import blocks as B  # noqa: E402
import predict  # noqa: E402

HISTORICAL = ('sampled_bursty', 'sampled_steady_4', 'sampled_steady_1', 'pressure_sampled')
PRIMARY = ('sampled_bursty', 'sampled_steady_4')
SYNTHETIC = ('hol_long_first', 'hol_short_first', 'mixed_steady_3', 'burst_then_steady', 'pressure_long',
             'load_1_0', 'load_1_5', 'load_2_0')
FROZEN = HERE / 'traces.json'


def rng(name):
    return random.Random(int.from_bytes(hashlib.sha256(f'phase9d-traces:{name}'.encode()).digest()[:8], 'big'))


def poisson(r, rate, n, start=0.):
    t, out = start, []
    for _ in range(n):
        out.append(round(t, 6))
        t += r.expovariate(rate)
    return out


def sampled_pool():
    """The 24 sampled Phase 9A requests: (prompt length, cap, Phase 9B realized output length)."""
    specs, outputs = predict.requests('sampled_bursty')
    return [(s.prompt, s.max_tokens, outputs[s.rid]) for s in sorted(specs, key=lambda s: s.rid)]


def generate():
    traces = {}

    r = rng('hol')
    bursts = []
    for b in range(3):
        longs = [(r.randint(250, 280), r.randint(16, 160)) for _ in range(4)]
        shorts = [(r.randint(20, 40), r.randint(16, 160)) for _ in range(4)]
        bursts.append((5. * b, longs, shorts))
    for name, long_first in (('hol_long_first', True), ('hol_short_first', False)):
        reqs = []
        for b, (t, longs, shorts) in enumerate(bursts):
            for k, (p, o) in enumerate(longs + shorts if long_first else shorts + longs):
                reqs.append(dict(rid=f'h{b}{k}', arrival=t, prompt=p, max_tokens=160, output=o))
        traces[name] = dict(description=('3 bursts of 4 long (250-280) then 4 short (20-40) prompts' if long_first
                                         else 'the same requests, short prompts first in each burst'),
                            requests=reqs)

    r = rng('mixed_steady_3')
    arrivals = poisson(r, 3., 36)
    traces['mixed_steady_3'] = dict(
        description='36 requests, Poisson 3 req/s, prompts uniform 20-300, outputs uniform 16-160',
        requests=[dict(rid=f'm{k:02d}', arrival=a, prompt=r.randint(20, 300), max_tokens=160,
                       output=r.randint(16, 160)) for k, a in enumerate(arrivals)])

    r = rng('burst_then_steady')
    arrivals = [0.] * 12 + poisson(r, 2., 24, start=.5)
    traces['burst_then_steady'] = dict(
        description='12 requests at t = 0, then 24 at Poisson 2 req/s from t = 0.5; prompts 20-300, outputs 16-160',
        requests=[dict(rid=f'b{k:02d}', arrival=a, prompt=r.randint(20, 300), max_tokens=160,
                       output=r.randint(16, 160)) for k, a in enumerate(arrivals)])

    r = rng('pressure_long')
    traces['pressure_long'] = dict(
        description='32 requests at t = 0, prompts 200-260, output = cap = 128 (block-limited admission)',
        requests=[dict(rid=f'q{k:02d}', arrival=0., prompt=r.randint(200, 260), max_tokens=128, output=128)
                  for k in range(32)])

    pool = sampled_pool()
    for name, rate in (('load_1_0', 1.), ('load_1_5', 1.5), ('load_2_0', 2.)):
        r = rng(name)
        arrivals = poisson(r, rate, 48)
        traces[name] = dict(
            description=f'48 requests (the 24 sampled prompts cycled, Phase 9B realized lengths), Poisson {rate} req/s',
            requests=[dict(rid=f'l{k:02d}', arrival=a, prompt=pool[k % 24][0], max_tokens=pool[k % 24][1],
                           output=pool[k % 24][2]) for k, a in enumerate(arrivals)])
    return dict(namespace='phase9d-traces', traces=traces)


def load(name):
    """(specs, outputs) for a historical or frozen synthetic trace."""
    if name in HISTORICAL:
        return predict.requests(name)
    t = json.loads(FROZEN.read_text(encoding='utf-8'))['traces'][name]
    specs = [B.Spec(q['rid'], q['arrival'], q['prompt'], q['max_tokens']) for q in t['requests']]
    return specs, {q['rid']: q['output'] for q in t['requests']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    text = json.dumps(generate(), indent=1) + '\n'
    if args.write:
        if FROZEN.exists() and FROZEN.read_text(encoding='utf-8') != text:
            raise SystemExit('traces.json is frozen and differs from the generator output')
        FROZEN.write_text(text, encoding='utf-8', newline='\n')
    if args.check or not args.write:
        same = FROZEN.exists() and FROZEN.read_text(encoding='utf-8') == text
        print('traces.json matches the generator' if same else 'MISMATCH')
        if not same:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
