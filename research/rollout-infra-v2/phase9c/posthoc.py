"""Phase 9C post-hoc attribution (CPU, written after the formal results; descriptive only, not part of the frozen
decision in analyze_chunked.py).

1. TTFT decomposition per run: queue (arrival -> first prompt work) and prompt span (first prompt work -> first
   token, host times at synchronization points).
2. Serialization versus repeated dispatch, from the instrumented steady_4 runs of C2 and C3 (CUDA events around
   every decode and prompt-work item, matched to iterations in order). Host prompt_s cannot be used for this: a
   non-final chunk does not synchronize, so its host time is launch time and its remaining GPU work lands in the
   next decode's host time. For every multi-chunk request:
     chunk_gpu      sum of its chunk items' CUDA-event times
     interleaved    CUDA-event times of the decode steps run between its first and final chunk (k - 1 of them)
     full_c1        the same request's full-prefill item in the four C1 primary runs (host time, synchronized by
                    sampling; median), the cost of serving the identical prompt in one item
   Repeated-dispatch overhead = chunk_gpu - full_c1. Serialization = interleaved: under decode-first with one
   prompt-work item per iteration and a single prefilling request, a k-chunk prompt holds the prompt slot for k
   iterations, and every queued request waits behind those decode steps too.
3. Measured versus predicted (predictions.json, published before the freeze).
4. Board and clocks per run.

Usage: python posthoc.py RUNS --out posthoc.json
"""

import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ARMS = ('C0', 'C1', 'C2', 'C3')


def load(perf):
    runs = {}
    for f in sorted(perf.glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        runs[(r['trace'], r['arm'], str(r['rep']))] = r
    return runs


def ttft_split(run):
    queue, span = [], []
    for q in run['per_request'].values():
        if q.get('first') is not None:
            queue.append(q['prefill_started'] - q['arrival'])
            span.append(q['first'] - q['prefill_started'])
    mean = lambda v: sum(v) / len(v)
    return dict(ttft_mean=mean(queue) + mean(span), queue_mean=mean(queue), span_mean=mean(span),
                multi_chunk_span_mean=mean([q['first'] - q['prefill_started'] for q in run['per_request'].values()
                                            if q.get('chunks', 1) > 1] or [0]))


def full_prefill_costs(c1_runs):
    """rid -> median host time of its single full-prefill item across the C1 runs."""
    costs = {}
    for run in c1_runs:
        for it in run['iterations']:
            w = it.get('work')
            if w and w[1] == 'full':
                costs.setdefault(w[0], []).append(it['prompt_s'])
    return {rid: median(v) for rid, v in costs.items()}


def gpu_split(run, full):
    """Match CUDA events to iterations in order and split each multi-chunk request's prompt span."""
    prof = run['profile']
    decode_ev, chunk_ev, full_ev = iter(prof['decode']), iter(prof['chunk']), iter(prof['full'])
    per_iter = []
    for it in run['iterations']:
        d = next(decode_ev) if it.get('width') else 0.0
        w = it.get('work')
        p = (next(chunk_ev) if w[1] == 'chunk' else next(full_ev)) if w else 0.0
        per_iter.append((d, w, p))
    first_chunk, out = {}, {}
    for n, (d, w, p) in enumerate(per_iter):
        if not w or w[1] != 'chunk':
            continue
        rid = w[0]
        first_chunk.setdefault(rid, n)
        o = out.setdefault(rid, dict(chunks=0, tokens=0, chunk_gpu_s=0.0))
        o['chunks'] += 1
        o['tokens'] += w[3]
        o['chunk_gpu_s'] += p
        if w[4]:
            o['interleaved_decode_s'] = sum(per_iter[j][0] for j in range(first_chunk[rid] + 1, n + 1))
            o['full_c1_s'] = full.get(rid)
            o['dispatch_overhead_s'] = o['chunk_gpu_s'] - o['full_c1_s'] if o['full_c1_s'] is not None else None
    reqs = list(out.values())
    tot = lambda k: sum(r[k] for r in reqs)
    return dict(requests=len(reqs), chunks=tot('chunks'),
                chunk_item_ms=1e3 * median(prof['chunk']), decode_step_ms=1e3 * median(prof['decode']),
                full_item_ms=1e3 * median(prof['full']) if prof['full'] else None,
                chunk_gpu_s=tot('chunk_gpu_s'), full_c1_s=tot('full_c1_s'),
                dispatch_overhead_s=tot('dispatch_overhead_s'), serialization_s=tot('interleaved_decode_s'),
                per_request_ms=dict(dispatch_overhead=1e3 * tot('dispatch_overhead_s') / len(reqs),
                                    serialization=1e3 * tot('interleaved_decode_s') / len(reqs)),
                serialization_share=tot('interleaved_decode_s') / (tot('interleaved_decode_s')
                                                                    + tot('dispatch_overhead_s')),
                ttft=ttft_split(run), per_request=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    runs = load(args.runs / 'qualify' / 'perf')
    analysis = json.loads((args.runs / 'phase9c.json').read_text(encoding='utf-8'))
    predictions = json.loads((HERE / 'predictions.json').read_text(encoding='utf-8'))

    ttft = {}
    for trace in sorted({k[0] for k in runs}):
        for arm in ARMS:
            ds = [ttft_split(r) for (t, a, rep), r in runs.items() if t == trace and a == arm and rep != 'instrumented']
            if ds:
                ttft[f'{trace}/{arm}'] = {k: median(d[k] for d in ds) for k in ds[0]} | dict(runs=len(ds))

    c1 = [r for (t, a, rep), r in runs.items() if t == 'sampled_steady_4' and a == 'C1' and rep != 'instrumented']
    full = full_prefill_costs(c1)
    split = {arm: gpu_split(runs[('sampled_steady_4', arm, 'instrumented')], full) for arm in ('C2', 'C3')}

    measured_vs_predicted = {}
    secondary = analysis.get('secondary_arms') or {}
    for trace, pt in predictions['traces'].items():
        for arm, crit in pt['criteria'].items():
            if trace in analysis['decision']['primary'] and arm == 'C2':
                meas = analysis['decision']['primary'][trace]['medians']
            elif arm in ('C1', 'C3') and trace in (secondary.get(arm) or {}):
                meas = secondary[arm][trace]['medians']
            else:
                c0 = analysis['runs'].get(f'{trace}/C0/0')
                cx = analysis['runs'].get(f'{trace}/{arm}/0')
                if not (c0 and cx):
                    continue
                meas = dict(itl_p99=cx['itl']['p99'] / c0['itl']['p99'],
                            throughput=cx['tokens_per_s'] / c0['tokens_per_s'],
                            ttft_p95=cx['ttft']['p95'] / c0['ttft']['p95'],
                            ttft_p95_increase_s=cx['ttft']['p95'] - c0['ttft']['p95'],
                            e2e_p95=cx['e2e']['p95'] / c0['e2e']['p95'])
            measured_vs_predicted[f'{trace}/{arm}'] = {
                k: dict(predicted=crit[k], measured=meas[k]) for k in
                ('itl_p99', 'throughput', 'ttft_p95', 'ttft_p95_increase_s', 'e2e_p95') if k in crit and k in meas}
        for arm, pa in pt['arms'].items():
            ms = [v for k, v in analysis['runs'].items()
                  if k.startswith(f'{trace}/{arm}/') and v['kind'] != 'instrumented']
            if ms:
                measured_vs_predicted.setdefault(f'{trace}/{arm}', {})['absolute'] = dict(
                    tokens_per_s=dict(predicted=pa['tokens_per_s'], measured=median(m['tokens_per_s'] for m in ms)),
                    ttft_p95=dict(predicted=pa['ttft']['p95'], measured=median(m['ttft']['p95'] for m in ms)),
                    itl_p99=dict(predicted=pa['itl']['p99'], measured=median(m['itl']['p99'] for m in ms)),
                    e2e_p95=dict(predicted=pa['e2e']['p95'], measured=median(m['e2e']['p95'] for m in ms)))

    board = {k: v['board'] for k, v in analysis['runs'].items()}
    out = dict(note='post-hoc, descriptive; the frozen decision is phase9c.json', ttft=ttft,
               serialization_vs_dispatch=split, measured_vs_predicted=measured_vs_predicted, board=board)
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
