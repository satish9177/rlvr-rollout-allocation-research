"""Phase 9A analysis (CPU): numerical gates, frozen performance criteria, simulator-versus-live comparison,
GPU board attribution. Criteria are frozen in phase9a/PROTOCOL.md before the formal run.

Usage: python analyze.py RUNS --out phase9a.json
Exit: 0 GO, 50 CONDITIONAL (benefit without the ITL-tail bound), 51 NO-GO (performance), 49 numerical failure.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import simulator as sim  # noqa: E402

CANDIDATE, CONTROL = 'continuous', 'static_compact'
PRIMARY = ('forced_uneven', 'sampled_bursty', 'sampled_steady_4')
THROUGHPUT_MIN = 1.20      # output tokens/s, candidate / control
E2E_P95_MAX = 1.00         # p95 end-to-end latency, candidate / control
TTFT_P95_MAX = 1.00        # p95 time to first token, candidate / control
ITL_P99_MAX = 2.00         # p99 inter-token latency, candidate / control
MEMORY_MARGIN = 1.05       # candidate peak reserved / control peak reserved
MEMORY_CAP = .65 * 8546484224


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ratio(a, b):
    return a / b if a is not None and b else None


def board(path, spans):
    samples = []
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        try:
            when = datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
            samples.append((when, int(parts[1]), float(parts[4]), float(parts[6]), int(parts[7]), int(parts[8])))
        except (ValueError, IndexError):
            continue
    out = {}
    for name, (start, stop) in spans.items():
        inside = [s for s in samples if start <= s[0] <= stop]
        if inside:
            out[name] = dict(samples=len(inside), mean_utilization=sum(s[2] for s in inside) / len(inside),
                             median_power_w=median(s[3] for s in inside), max_temperature_c=max(s[4] for s in inside),
                             median_sm_clock_mhz=median(s[5] for s in inside), max_used_mib=max(s[1] for s in inside))
    return out


def steady_state(run):
    """Tokens per second between the 4th completion and the last arrival (steady traces only)."""
    finished = sorted(t[-1] for t in run['token_times'].values() if t)
    last_arrival = max(run['arrivals'].values())
    if len(finished) < 4 or last_arrival <= finished[3]:
        return None
    lo, hi = finished[3], last_arrival
    tokens = sum(lo <= x <= hi for t in run['token_times'].values() for x in t)
    return dict(window_s=hi - lo, tokens=tokens, tokens_per_s=tokens / (hi - lo))


def posthoc(run, bench, cost):
    """Simulator replay with the arm's realized output lengths and the same arrivals."""
    trace = bench['traces'][run['trace']]
    source = {r['rid']: r for r in bench['forced' if trace['kind'] == 'forced' else 'sampled']}
    reqs = [sim.Request(rid, run['arrivals'][rid], len(source[rid]['prompt_ids']), max(1, n))
            for rid, n in run['lengths'].items()]
    cfg = sim.Config(run['arm'], max_active=bench['slots'], slot_tokens=bench['length'])
    records, log = sim.simulate(reqs, cfg, sim.CostModel(**cost))
    return sim.summarize(records, log['makespan'])


def error(predicted, measured):
    return (predicted - measured) / measured if predicted is not None and measured else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.runs / 'qualify'
    report = read(root / 'qualify.json')
    sections = report['sections']
    bench = read(HERE / 'benchmark.json')
    out = dict(version=report['version'], smoke=report['smoke'], startup_s=report['startup_s'],
               memory_gate=report.get('memory_gate'), policy=report['policy'])
    validation = sections.get('validate', {}).get('result')
    out['validation'] = validation and dict(gates=validation['gates'], summary=validation['summary'],
                                            checks=validation['checks'])
    numerical = bool(validation and validation['passed'] and (report.get('memory_gate') or {}).get('passed')
                     and report.get('policy_unchanged'))
    out['numerical'] = dict(passed=numerical, gates=dict(validation['gates'] if validation else {},
                                                         N7_memory=(report.get('memory_gate') or {}).get('passed')))
    calibration = sections.get('calibrate', {}).get('result')
    predictions = sections.get('predict', {}).get('result', {})
    runs = {}
    for entry in sections.get('perf', {}).get('result', {}).get('runs', []):
        runs[entry['trace'], entry['arm']] = read(root / entry['file'])
    spans = {f'{t}/{a}': (datetime.fromisoformat(r['started']), datetime.fromisoformat(r['stopped']))
             for (t, a), r in runs.items()}
    boards = board(args.runs / 'board.csv', spans) if (args.runs / 'board.csv').exists() else {}
    table, comparison = {}, {}
    for (trace, arm), r in runs.items():
        s = r['summary']
        key = f'{trace}/{arm}'
        prediction = predictions.get(key, {}).get('summary')
        replay = posthoc(r, bench, calibration['cost']) if calibration else None
        table[key] = dict(
            offered_rate=bench['traces'][trace].get('offered_rate'),
            output_tokens=s['output_tokens'], makespan_s=s['makespan_s'],
            output_tokens_per_s=s['output_tokens_per_s'], requests_per_s=s['requests_per_s'],
            ttft=s['ttft'], itl=s['itl'], e2e=s['e2e'], queue_wait=s['queue_wait'],
            occupancy=r['occupancy'], kv=r['kv'], timing=r['timing'], peak_allocated=r['memory']['peak_allocated'],
            peak_reserved=r['memory']['peak_reserved'], capture_max=r['capture_max'],
            steady_state=steady_state(r) if trace.startswith('sampled_steady') else None,
            board=boards.get(key), wall_s=r['wall_s'], finished=s['finished'], requests=s['requests'])
        comparison[key] = dict(
            basis=predictions.get(key, {}).get('basis'),
            a_priori=prediction and dict(
                makespan_error=error(prediction['makespan_s'], s['makespan_s']),
                tokens_per_s_error=error(prediction['output_tokens_per_s'], s['output_tokens_per_s']),
                e2e_p95_error=error(prediction['e2e']['p95'], s['e2e']['p95']),
                ttft_p95_error=error(prediction['ttft']['p95'], s['ttft']['p95']),
                predicted=dict(makespan_s=prediction['makespan_s'], tokens_per_s=prediction['output_tokens_per_s'],
                               e2e_p95=prediction['e2e']['p95'], ttft_p95=prediction['ttft']['p95'],
                               itl_p99=prediction['itl']['p99'])),
            post_hoc=replay and dict(
                makespan_error=error(replay['makespan_s'], s['makespan_s']),
                tokens_per_s_error=error(replay['output_tokens_per_s'], s['output_tokens_per_s']),
                e2e_p95_error=error(replay['e2e']['p95'], s['e2e']['p95']),
                ttft_p95_error=error(replay['ttft']['p95'], s['ttft']['p95']),
                itl_p99_error=error(replay['itl']['p99'], s['itl']['p99'])))
    out['runs'] = table
    out['simulator_vs_live'] = comparison
    traces = sorted({t for t, _ in runs})
    ranking = {}
    for trace in traces:
        arms = [a for a in sim.POLICIES if (trace, a) in runs]
        live = sorted(arms, key=lambda a: -table[f'{trace}/{a}']['output_tokens_per_s'])
        pred = sorted(arms, key=lambda a: -(predictions.get(f'{trace}/{a}', {}).get('summary') or {}).get(
            'output_tokens_per_s', 0))
        ranking[trace] = dict(live=live, predicted=pred, agree=live == pred)
    out['ranking'] = ranking
    forced = [c['a_priori'] for k, c in comparison.items() if k.startswith('forced') and c['a_priori']]
    hoc = [c['post_hoc'] for c in comparison.values() if c['post_hoc']]
    out['simulator_fidelity'] = dict(
        forced_a_priori_median_abs_makespan_error=median(abs(c['makespan_error']) for c in forced) if forced else None,
        post_hoc_median_abs_makespan_error=median(abs(c['makespan_error']) for c in hoc) if hoc else None,
        post_hoc_median_abs_e2e_p95_error=median(abs(c['e2e_p95_error']) for c in hoc
                                                 if c['e2e_p95_error'] is not None) if hoc else None,
        ranking_agreement=sum(r['agree'] for r in ranking.values()), traces=len(ranking))
    # Frozen criteria, candidate vs the compaction static control, on every primary trace.
    criteria = {}
    for trace in PRIMARY:
        c, k = table.get(f'{trace}/{CANDIDATE}'), table.get(f'{trace}/{CONTROL}')
        if not c or not k:
            criteria[trace] = dict(measured=False)
            continue
        entry = dict(
            throughput_ratio=ratio(c['output_tokens_per_s'], k['output_tokens_per_s']),
            e2e_p95_ratio=ratio(c['e2e']['p95'], k['e2e']['p95']),
            ttft_p95_ratio=ratio(c['ttft']['p95'], k['ttft']['p95']),
            itl_p99_ratio=ratio(c['itl']['p99'], k['itl']['p99']),
            memory_ratio=ratio(c['peak_reserved'], k['peak_reserved']))
        entry.update(
            P1_throughput=entry['throughput_ratio'] >= THROUGHPUT_MIN,
            P2_latency=entry['e2e_p95_ratio'] <= E2E_P95_MAX and entry['ttft_p95_ratio'] <= TTFT_P95_MAX,
            P3_itl_tail=entry['itl_p99_ratio'] <= ITL_P99_MAX,
            P4_memory=entry['memory_ratio'] <= MEMORY_MARGIN and c['peak_reserved'] <= MEMORY_CAP)
        criteria[trace] = entry
    out['criteria'] = criteria
    measured = all(v.get('P1_throughput') is not None for v in criteria.values())
    benefit = measured and all(v['P1_throughput'] and v['P2_latency'] and v['P4_memory'] for v in criteria.values())
    itl = measured and all(v['P3_itl_tail'] for v in criteria.values())
    if not numerical:
        decision, code = 'NO-GO: the prototype failed numerical or lifecycle validation', 49
    elif benefit and itl:
        decision, code = 'GO: continuous batching beats the compaction static control within every frozen bound', 0
    elif benefit:
        decision, code = ('CONDITIONAL: throughput and request latency improve, but the p99 inter-token latency '
                          'exceeds the frozen bound (no streaming-latency superiority claim)'), 50
    else:
        decision, code = 'NO-GO: the frozen throughput, latency or memory criteria are not all met', 51
    out['decision'] = dict(outcome=decision, numerical=numerical, benefit=benefit, itl_tail=itl,
                           frozen=dict(primary=PRIMARY, throughput_min=THROUGHPUT_MIN, e2e_p95_max=E2E_P95_MAX,
                                       ttft_p95_max=TTFT_P95_MAX, itl_p99_max=ITL_P99_MAX,
                                       memory_margin=MEMORY_MARGIN))
    out['calibration'] = calibration
    out['warmup_s'] = sections.get('perf', {}).get('result', {}).get('warmup_s')
    out['sections_s'] = {k: v['seconds'] for k, v in sections.items()}
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(decision=out['decision'], numerical=out['numerical'], criteria=criteria,
                          fidelity=out['simulator_fidelity']), indent=1, default=str))
    return code


if __name__ == '__main__':
    sys.exit(main())
