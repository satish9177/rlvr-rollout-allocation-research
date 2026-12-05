"""Phase 9B analysis (CPU): four independent frozen decisions (phase9b/PROTOCOL.md), capacity and memory
accounting, equal-concurrency diagnostic, simulator-versus-live comparison, board attribution.

Usage: python analyze_paged.py RUNS --out phase9b.json     (exit 0 when the numerical gates pass, else 52)
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase9a'), str(HERE)]
import analyze as analyze9a  # noqa: E402  (board parsing)

SLOT = 'slot'
POLICIES = ('paged_reservation', 'paged_optimistic')
PRIMARY = ('sampled_steady_4', 'pressure_sampled')
CAPACITY_TRACE, CAPACITY_MIN = 'pressure_sampled', 1.5
THROUGHPUT_MIN, E2E_P95_MAX, ITL_P99_MAX, MEMORY_MAX = 1.15, 1.00, 1.25, 1.05
MEMORY_CAP = .65 * 8546484224


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def med(runs, getter):
    values = [getter(r) for r in runs]
    values = [v for v in values if v is not None]
    return median(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.runs / 'qualify'
    report = read(root / 'qualify.json')
    sections = report['sections']
    out = dict(version=report['version'], smoke=report['smoke'], startup_s=report['startup_s'],
               model_memory=report['model_memory'], memory_gate=report.get('memory_gate'))
    validation = sections.get('validate', {}).get('result')
    numerical = bool(validation and validation['passed'] and (report.get('memory_gate') or {}).get('passed')
                     and report.get('policy_unchanged'))
    out['validation'] = validation and dict(gates=validation['gates'], summary=validation['summary'],
                                            checks=validation['checks'])
    calibration = sections.get('calibrate', {}).get('result')
    predictions = sections.get('predict', {}).get('result', {})
    runs = {}
    for entry in sections.get('perf', {}).get('result', {}).get('runs', []):
        runs[entry['trace'], entry['arm'], str(entry['rep'])] = read(root / entry['file'])
    spans = {f'{t}/{a}/{r}': (datetime.fromisoformat(x['started']), datetime.fromisoformat(x['stopped']))
             for (t, a, r), x in runs.items()}
    boards = analyze9a.board(args.runs / 'board.csv', spans) if (args.runs / 'board.csv').exists() else {}
    table = {}
    for (t, a, r), x in runs.items():
        s, c, m = x['summary'], x['capacity'], x['memory']
        key = f'{t}/{a}/{r}'
        table[key] = dict(
            tokens_per_s=s['output_tokens_per_s'], requests_per_s=s['requests_per_s'], makespan_s=s['makespan_s'],
            ttft=s['ttft'], itl=s['itl'], e2e=s['e2e'], queue_wait=s['queue_wait'], finished=s['finished'],
            requests=s['requests'], output_tokens=s['output_tokens'], capacity=c, timing=x['timing'],
            mean_step_ms=1e3 * x['timing']['decode_s'] / max(1, x['timing']['decode_steps']),
            memory=dict(m, workspace_peak_allocated=m['peak_allocated'] - m['baseline_allocated'] - m['pool_bytes']),
            lifecycle=x['lifecycle'], capture_max=x['capture_max'], rng_exact=x['rng_exact'],
            gather_profile=x['gather_profile'], board=boards.get(key))
        pred = predictions.get(f'{t}/{a}')
        if pred and r in ('0',):
            p = pred['summary']
            table[key]['simulator'] = dict(
                basis=pred['basis'], predicted_tokens_per_s=p['output_tokens_per_s'],
                makespan_error=(p['makespan_s'] - s['makespan_s']) / s['makespan_s'],
                e2e_p95_error=(p['e2e']['p95'] - s['e2e']['p95']) / s['e2e']['p95'] if s['e2e']['p95'] else None,
                predicted_mean_live=pred['capacity'].get('mean_live'),
                predicted_preemptions=pred['capacity'].get('preemptions'))
    out['runs'] = table

    def group(trace, arm):
        return [v for (t, a, r), v in runs.items() if t == trace and a == arm and r != 'profiled']

    medians = {}
    for (t, a, _) in runs:
        g = group(t, a)
        if g:
            medians[f'{t}/{a}'] = dict(
                runs=len(g), tokens_per_s=med(g, lambda x: x['summary']['output_tokens_per_s']),
                e2e_p95=med(g, lambda x: x['summary']['e2e']['p95']), ttft_p95=med(g, lambda x: x['summary']['ttft']['p95']),
                itl_p99=med(g, lambda x: x['summary']['itl']['p99']), peak_reserved=med(g, lambda x: x['memory']['peak_reserved']),
                mean_live=med(g, lambda x: x['capacity']['mean_live']),
                max_decoding=med(g, lambda x: x['capacity']['max_decoding']),
                preemptions=med(g, lambda x: x['timing']['preemptions']),
                spread_tokens_per_s=[min(x['summary']['output_tokens_per_s'] for x in g),
                                     max(x['summary']['output_tokens_per_s'] for x in g)])
    out['medians'] = medians
    # Decision 2: capacity (reservation vs slot on the memory-pressure trace).
    capacity = None
    s, p = medians.get(f'{CAPACITY_TRACE}/{SLOT}'), medians.get(f'{CAPACITY_TRACE}/paged_reservation')
    if s and p:
        capacity = dict(mean_live_ratio=p['mean_live'] / s['mean_live'], max_decoding_ratio=p['max_decoding'] / s['max_decoding'])
        capacity['passed'] = capacity['mean_live_ratio'] >= CAPACITY_MIN and capacity['max_decoding_ratio'] >= CAPACITY_MIN
    # Decision 3: end-to-end performance, per policy, on both primary traces (medians of the repeats).
    performance = {}
    for policy in POLICIES:
        per = {}
        for trace in PRIMARY:
            s, p = medians.get(f'{trace}/{SLOT}'), medians.get(f'{trace}/{policy}')
            if not s or not p:
                per[trace] = dict(measured=False)
                continue
            e = dict(throughput_ratio=p['tokens_per_s'] / s['tokens_per_s'], e2e_p95_ratio=p['e2e_p95'] / s['e2e_p95'],
                     itl_p99_ratio=p['itl_p99'] / s['itl_p99'], memory_ratio=p['peak_reserved'] / s['peak_reserved'],
                     peak_reserved=p['peak_reserved'])
            e.update(throughput=e['throughput_ratio'] >= THROUGHPUT_MIN, e2e=e['e2e_p95_ratio'] <= E2E_P95_MAX,
                     itl=e['itl_p99_ratio'] <= ITL_P99_MAX,
                     memory=e['memory_ratio'] <= MEMORY_MAX and e['peak_reserved'] <= MEMORY_CAP)
            e['passed'] = e['throughput'] and e['e2e'] and e['itl'] and e['memory']
            per[trace] = e
        performance[policy] = dict(traces=per, passed=all(v.get('passed') for v in per.values()))
    passing = [p for p in POLICIES if performance[p]['passed']]
    best = None
    if passing:
        best = max(passing, key=lambda p: math.prod(performance[p]['traces'][t]['throughput_ratio'] for t in PRIMARY))
    # Decision 4: gather-overhead bound (calibration).
    gather = calibration and dict(shares_w8=calibration['gather_share_w8'], passed=calibration['gather_bound_passed'])
    # Equal-concurrency diagnostic: paged_eq8 vs slot (same admission, same widths) isolates paging overhead.
    eq = {}
    for trace in ('forced_uneven', 'sampled_steady_4', 'pressure_sampled'):
        s, p = medians.get(f'{trace}/{SLOT}'), medians.get(f'{trace}/paged_eq8')
        if s and p:
            slot_steps = [table[k]['mean_step_ms'] for k in table if k.startswith(f'{trace}/{SLOT}/')]
            eq_steps = [table[k]['mean_step_ms'] for k in table if k.startswith(f'{trace}/paged_eq8/')]
            eq[trace] = dict(throughput_ratio=p['tokens_per_s'] / s['tokens_per_s'],
                             mean_step_ms=dict(slot=median(slot_steps), paged_eq8=median(eq_steps)),
                             mean_live=dict(slot=s['mean_live'], paged_eq8=p['mean_live']))
    out['equal_concurrency'] = eq
    out['decisions'] = dict(
        numerical=dict(passed=numerical, gates=dict(validation['gates'] if validation else {},
                                                    N7_memory=(report.get('memory_gate') or {}).get('passed'))),
        capacity=capacity, performance=dict(per_policy=performance, any_policy_passed=bool(passing),
                                            best_policy=best, best_policy_selection='exploratory (chosen on the '
                                            'same measurements: higher product of primary throughput ratios)'),
        gather_bound=gather,
        frozen=dict(capacity_min=CAPACITY_MIN, throughput_min=THROUGHPUT_MIN, e2e_p95_max=E2E_P95_MAX,
                    itl_p99_max=ITL_P99_MAX, memory_max=MEMORY_MAX, gather_share_max=.15, primary=PRIMARY))
    out['calibration'] = calibration
    out['warmup_s'] = sections.get('perf', {}).get('result', {}).get('warmup_s')
    out['sections_s'] = {k: v['seconds'] for k, v in sections.items()}
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(out['decisions'], indent=1, default=str))
    return 0 if numerical else 52


if __name__ == '__main__':
    sys.exit(main())
