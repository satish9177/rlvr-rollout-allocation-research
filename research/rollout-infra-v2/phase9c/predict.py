"""Phase 9C simulator predictions (CPU), published before the formal benchmark.

Inputs: the checkpoint-1 GPU calibration (cost model), the frozen Phase 9A/9B traces, and each request's output
length as already realized in Phase 9B (phase9b/evidence/.../perf/<trace>.paged_reservation.0.json). Per-request
random streams make a request's tokens the same in every arm, so these lengths are properties of the requests,
not of any 9C measurement. C0 is simulated by the unchanged Phase 9B paged simulator (reservation, 32 rows),
C1-C3 by chunked_sim. The frozen criteria are evaluated on the predictions; thresholds are not changed by them.
The simulator has no host or thermal jitter, so it under-predicts tail latencies (Phase 9A/9B experience).

Usage: python predict.py --calibration QUALIFY_JSON --out phase9c/predictions.json
"""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(HERE)]
import simulator as sim9a  # noqa: E402
import blocks as B  # noqa: E402
import paged_sim  # noqa: E402
import chunked as C  # noqa: E402
import chunked_sim  # noqa: E402

TRACES = ('sampled_bursty', 'sampled_steady_4', 'sampled_steady_1', 'pressure_sampled')
ARMS = dict(C1=('whole', None), C2=('chunked', 128), C3=('chunked', 64))
EVIDENCE = V2 / 'phase9b/evidence/phase9b-local-001/qualify/perf'


def requests(name):
    bench = json.loads((V2 / 'phase9a/benchmark.json').read_text(encoding='utf-8'))
    pressure = json.loads((V2 / 'phase9b/pressure.json').read_text(encoding='utf-8'))
    if name in pressure['traces']:
        source = {r['rid']: r for r in pressure['requests']}
        items = pressure['traces'][name]['requests']
    else:
        source = {r['rid']: r for r in bench['sampled']}
        items = bench['traces'][name]['requests']
    realized = json.loads((EVIDENCE / f'{name}.paged_reservation.0.json').read_text(encoding='utf-8'))['lengths']
    specs = [B.Spec(t['rid'], t['arrival'], len(source[t['rid']]['prompt_ids']), source[t['rid']]['max_tokens'])
             for t in items]
    return specs, {t['rid']: realized[t['rid']] for t in items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.calibration.read_text(encoding='utf-8'))
    cost = report['sections']['calibrate']['result']['cost']
    chunk_cost = chunked_sim.ChunkCost(**cost)
    paged_cost = paged_sim.PagedCost(**{k: v for k, v in cost.items() if not k.startswith('chunk_')})
    out = dict(cost=cost, basis='calibrated cost model; Phase 9B realized output lengths; no jitter', traces={})
    for name in TRACES:
        specs, outputs = requests(name)
        arms = {}
        records, trace = paged_sim.simulate(specs, B.PagedConfig('reservation', total_blocks=256, max_active=32),
                                            paged_cost, outputs)
        arms['C0'] = sim9a.summarize(records, trace['makespan'])
        for arm, (mode, budget) in ARMS.items():
            records, trace = chunked_sim.simulate(specs, C.ChunkedConfig(mode, budget=budget, total_blocks=256,
                                                                          max_active=32), chunk_cost, outputs)
            if trace['violations']:
                raise SystemExit(f'Scheduler violations in prediction {name}/{arm}')
            arms[arm] = sim9a.summarize(records, trace['makespan'])
            arms[arm]['chunked_requests'] = sum(c > 1 for c in trace['chunks'].values())
        criteria = {}
        c0 = arms['C0']
        for arm in ARMS:
            a = arms[arm]
            ratios = dict(itl_p99=a['itl']['p99'] / c0['itl']['p99'],
                          throughput=a['output_tokens_per_s'] / c0['output_tokens_per_s'],
                          ttft_p95=a['ttft']['p95'] / c0['ttft']['p95'],
                          ttft_p95_increase_s=a['ttft']['p95'] - c0['ttft']['p95'],
                          e2e_p95=a['e2e']['p95'] / c0['e2e']['p95'])
            ratios.update(P1=ratios['itl_p99'] <= .80, P2=ratios['throughput'] >= .95,
                          P3=ratios['ttft_p95'] <= 1.20 or ratios['ttft_p95_increase_s'] <= .150,
                          P4=ratios['e2e_p95'] <= 1.05)
            criteria[arm] = ratios
        out['traces'][name] = dict(arms={k: dict(tokens_per_s=v['output_tokens_per_s'], makespan_s=v['makespan_s'],
                                                 ttft=v['ttft'], itl=v['itl'], e2e=v['e2e'],
                                                 chunked_requests=v.get('chunked_requests')) for k, v in arms.items()},
                                   criteria=criteria)
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    for name, t in out['traces'].items():
        for arm, c in t['criteria'].items():
            print(name, arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()})


if __name__ == '__main__':
    main()
