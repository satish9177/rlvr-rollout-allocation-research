"""Phase 9E post-hoc attribution (CPU; written after the formal results; descriptive, never part of the decision).

1. Kernel effect at equal shapes: decode steps of all A1 and K1 runs of a trace, binned by (width, window // 32);
   per bin the ratio of median host decode-step times K1 / A1; reported as the step-weighted median over bins
   present in both arms. Unlike the run-level median step ratio, this does not mix in K1's different realized
   widths (faster steps change concurrency).
2. Scheduling consequences: requests still decoding when each burst arrives (sampled_bursty arrivals at 5 and 10 s),
   mean live concurrency, decode-step counts, prefill and decode time per run.
3. Memory (peak allocated / reserved) and board readings per arm.
4. Measured vs predicted: the Phase 9D post-hoc C0-varlen control (phase9d/analysis.json) against the measured
   K1/A1 medians.

Usage: python posthoc.py RUNS --out posthoc.json
"""

import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PRIMARY = ('sampled_bursty', 'sampled_steady_4')


def load(runs_dir):
    return [json.loads(f.read_text(encoding='utf-8')) for f in sorted((runs_dir / 'qualify' / 'perf').glob('*.json'))]


def matched_steps(runs, trace, kind='primary'):
    bins = {'A1': {}, 'K1': {}}
    for r in runs:
        if r['trace'] != trace or r['kind'] != kind or r['arm'] not in bins:
            continue
        for it in r['iterations']:
            if it.get('width') and it.get('decode_s') is not None:
                bins[r['arm']].setdefault((it['width'], it['window'] // 32), []).append(it['decode_s'])
    common = sorted(set(bins['A1']) & set(bins['K1']))
    rows = [(k, median(bins['K1'][k]) / median(bins['A1'][k]), len(bins['A1'][k]) + len(bins['K1'][k]),
             median(bins['A1'][k]), median(bins['K1'][k])) for k in common]
    weighted = sorted((ratio, n) for _, ratio, n, _, _ in rows)
    total = sum(n for _, n in weighted)
    acc, wmed = 0, None
    for ratio, n in weighted:
        acc += n
        if acc >= total / 2:
            wmed = ratio
            break
    covered = sum(n for _, _, n, _, _ in rows) / max(1, sum(len(v) for b in bins.values() for v in b.values()))
    return dict(bins=len(rows), steps_covered=covered, weighted_median_ratio=wmed,
                ratio_range=[min(r for _, r, _, _, _ in rows), max(r for _, r, _, _, _ in rows)] if rows else None,
                by_width={w: median(r for (ww, _), r, _, _, _ in rows if ww == w) for w in sorted({k[0] for k in common})})


def decoding_at(run, t):
    return sum(1 for rid, ts in run['token_times'].items() if ts and ts[0] <= t < ts[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = load(args.runs)
    out = dict(note='post-hoc, descriptive; the frozen decision is phase9e.json', kernel_at_equal_shapes={},
               scheduling={}, per_run={})
    for trace in PRIMARY:
        out['kernel_at_equal_shapes'][trace] = matched_steps(runs, trace)
        out['kernel_at_equal_shapes'][f'{trace} (forced replay)'] = matched_steps(runs, trace, 'forced')
    for trace in ('pressure_sampled', 'forced_uniform'):
        kind = 'pressure' if trace == 'pressure_sampled' else 'uniform'
        out['kernel_at_equal_shapes'][trace] = matched_steps(runs, trace, kind)
    for r in runs:
        key = f'{r["trace"]}/{r["arm"]}/{r["rep"]}'
        row = dict(kind=r['kind'], wall_s=r['wall_s'], makespan_s=r['summary']['makespan_s'],
                   decode_s=r['timing']['decode_s'], prefill_s=r['timing']['prefill_s'],
                   decode_forwards=r['forwards']['decode'], prefill_forwards=r['forwards']['prefill'],
                   decode_step_median_ms=1e3 * r['decode_step']['median_s'], mean_live=r['capacity']['mean_live'],
                   max_decoding=r['capacity']['max_decoding'], gather_gb=r['timing']['gather_bytes'] / 1e9,
                   peak_allocated_gib=r['memory']['peak_allocated'] / 2 ** 30,
                   peak_reserved_gib=r['memory']['peak_reserved'] / 2 ** 30,
                   cooling_s=r['cooling']['waited_s'], temp_start=r['cooling']['after'].get('temp_c'),
                   temp_end=r['board_after'].get('temp_c'), power_end=r['board_after'].get('power_w'),
                   sm_end=r['board_after'].get('sm_mhz'), reasons_end=r['board_after'].get('event_reasons'),
                   integrity=r['integrity']['passed'])
        if r['trace'] == 'sampled_bursty':
            row['decoding_at_burst'] = {t: decoding_at(r, t) for t in (5., 10.)}
        out['per_run'][key] = row
    for trace in PRIMARY:
        for arm in ('A1', 'K1'):
            rs = [v for k, v in out['per_run'].items() if k.startswith(f'{trace}/{arm}/') and v['kind'] == 'primary']
            agg = {m: median(x[m] for x in rs) for m in ('wall_s', 'decode_s', 'prefill_s', 'decode_forwards',
                                                         'prefill_forwards', 'decode_step_median_ms', 'mean_live',
                                                         'gather_gb', 'peak_allocated_gib', 'peak_reserved_gib',
                                                         'cooling_s')}
            if trace == 'sampled_bursty':
                agg['decoding_at_burst'] = rs[0]['decoding_at_burst']
            out['scheduling'][f'{trace}/{arm}'] = agg
    prediction = json.loads((HERE.parent / 'phase9d' / 'analysis.json').read_text(encoding='utf-8'))['c0_varlen']
    out['phase9d_prediction_c0_varlen_vs_c0'] = {m: {t: {k: prediction[m][t]['c0_varlen_vs_c0'][k]
                                                         for k in ('throughput', 'e2e_p95', 'itl_p99', 'ttft_p95',
                                                                   'ttft_inc')}
                                                     for t in PRIMARY} for m in ('CP1', 'FIT9C')}
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(kernel=out['kernel_at_equal_shapes'], scheduling=out['scheduling'],
                          predicted=out['phase9d_prediction_c0_varlen_vs_c0']), indent=1))


if __name__ == '__main__':
    main()
