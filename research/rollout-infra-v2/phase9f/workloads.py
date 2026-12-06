"""Phase 9F workloads (PLAN.md section F).

Historical and Phase 9D synthetic traces come from phase9d/traces.py unchanged. The eight Phase 9F sensitivity
traces are generated once into traces.json by this module (frozen before evaluation) from fixed seeds:
  rate_1_5 .. rate_3_0   48 requests from the 24 sampled prompts (cycled, Phase 9B realized lengths), Poisson
                         1.5 / 2.0 / 2.5 / 3.0 req/s, around K1's measured service capacity (about 2.4 req/s)
  burst_gap_3 .. _8      the sampled_bursty requests in their 3 bursts of 8, spaced 3 / 4 / 6 / 8 s (historical 5 s)

Usage: python workloads.py --write | --check
"""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(V2 / 'phase9d')]
import blocks as B  # noqa: E402
import predict  # noqa: E402
import traces as t9d  # noqa: E402

FROZEN = HERE / 'traces.json'
RATES = (('rate_1_5', 1.5), ('rate_2_0', 2.0), ('rate_2_5', 2.5), ('rate_3_0', 3.0))
GAPS = (('burst_gap_3', 3.), ('burst_gap_4', 4.), ('burst_gap_6', 6.), ('burst_gap_8', 8.))
SENSITIVITY = tuple(n for n, _ in RATES + GAPS)
HISTORICAL = t9d.HISTORICAL
SYNTHETIC_9D = t9d.SYNTHETIC
PRIMARY = t9d.PRIMARY


def generate():
    traces = {}
    pool = t9d.sampled_pool()
    for name, rate in RATES:
        r = t9d.rng(f'phase9f:{name}')
        arrivals = t9d.poisson(r, rate, 48)
        traces[name] = dict(description=f'48 sampled-pool requests, Poisson {rate} req/s',
                            requests=[dict(rid=f'r{k:02d}', arrival=a, prompt=pool[k % 24][0], max_tokens=pool[k % 24][1],
                                           output=pool[k % 24][2]) for k, a in enumerate(arrivals)])
    specs, outputs = predict.requests('sampled_bursty')
    for name, gap in GAPS:
        traces[name] = dict(description=f'sampled_bursty requests, 3 bursts of 8 spaced {gap} s',
                            requests=[dict(rid=s.rid, arrival=round(s.arrival / 5. * gap, 6), prompt=s.prompt,
                                           max_tokens=s.max_tokens, output=outputs[s.rid])
                                      for s in sorted(specs, key=lambda s: s.rid)])
    return dict(namespace='phase9f-traces', traces=traces)


def load(name):
    if name in SENSITIVITY:
        t = json.loads(FROZEN.read_text(encoding='utf-8'))['traces'][name]
        specs = [B.Spec(q['rid'], q['arrival'], q['prompt'], q['max_tokens']) for q in t['requests']]
        return specs, {q['rid']: q['output'] for q in t['requests']}
    return t9d.load(name)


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
    same = FROZEN.exists() and FROZEN.read_text(encoding='utf-8') == text
    print('traces.json matches the generator' if same else 'MISMATCH')
    if not same:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
