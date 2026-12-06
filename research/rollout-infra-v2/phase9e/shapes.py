"""Phase 9E recorded decode shapes (CPU): per-row sequence lengths of real Phase 9B-engine decode steps, rebuilt
from the Phase 9C formal C0 runs (the unchanged Phase 9B engine; phase9c/evidence/phase9c-local-001).

For each decode iteration, the decode starts at start + prefill_s + plan_s. A request takes part if it has emitted
g >= 1 tokens by then and has not finished; its attended length is prompt + g (decode writes position P + g - 1).
A step is kept only if the rebuilt rows reproduce the recorded width and kv_tokens (= sum of lengths - width)
exactly. From each trace a fixed stratified sample (by width, then window) is stored for the microbenchmarks.

Usage: python shapes.py --out shapes.json
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
RUNS = V2 / 'phase9c/evidence/phase9c-local-001/qualify/perf'
TRACES = ('sampled_bursty', 'sampled_steady_4', 'pressure_sampled')
PER_TRACE = 12


def prompts():
    bench = json.loads((V2 / 'phase9a/benchmark.json').read_text(encoding='utf-8'))
    pressure = json.loads((V2 / 'phase9b/pressure.json').read_text(encoding='utf-8'))
    out = {r['rid']: len(r['prompt_ids']) for r in bench['sampled']}
    out.update({r['rid']: len(r['prompt_ids']) for r in pressure['requests']})
    return out


def rebuild(run, plen):
    steps, rejected = [], 0
    times = run['token_times']
    for it in run['iterations']:
        if not it.get('width'):
            continue
        t = it['start'] + it.get('prefill_s', 0.) + it.get('plan_s', 0.)
        lens = []
        for rid, ts in times.items():
            g = sum(1 for x in ts if x <= t)
            if 1 <= g < len(ts):
                lens.append(plen[rid] + g)
        if len(lens) == it['width'] and sum(lens) - len(lens) == it['kv_tokens']:
            steps.append(sorted(lens, reverse=True))
        else:
            rejected += 1
    return steps, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plen = prompts()
    out = dict(source='phase9c-local-001 C0 rep 0 (formal, unchanged Phase 9B engine)', traces={})
    for name in TRACES:
        run = json.loads((RUNS / f'{name}.C0.0.json').read_text(encoding='utf-8'))
        steps, rejected = rebuild(run, plen)
        ordered = sorted(steps, key=lambda s: (len(s), max(s)))
        picks = [ordered[round(k * (len(ordered) - 1) / (PER_TRACE - 1))] for k in range(PER_TRACE)]
        out['traces'][name] = dict(decode_steps=len(run['iterations']), matched=len(steps), unmatched=rejected,
                                   widths=[min(map(len, steps)), max(map(len, steps))],
                                   max_window=max(max(s) for s in steps),
                                   padded_over_actual=sum(len(s) * max(s) for s in steps) / sum(sum(s) for s in steps),
                                   sample=picks)
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: {x: y for x, y in v.items() if x != 'sample'} for k, v in out['traces'].items()}, indent=1))


if __name__ == '__main__':
    main()
