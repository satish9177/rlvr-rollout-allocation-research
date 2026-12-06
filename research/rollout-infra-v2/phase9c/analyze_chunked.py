"""Phase 9C analysis (CPU): the frozen C2-vs-C0 decision (phase9c/PROTOCOL.md), C1 and C3 reported separately,
slow-gap attribution, per-request tails, board attribution.

Primary metric for each criterion: the median of the four paired ratios (C2 repetition k / C0 repetition k, same
trace). Outcome: BLOCKED (a gate failed), INCOMPLETE (a mandatory primary pair missing), GO (every criterion on both
primary traces), NO-GO (otherwise).

Usage: python analyze_chunked.py RUNS --out phase9c.json      (exit 0 GO, 54 NO-GO, 55 INCOMPLETE, 53 BLOCKED)
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase9a'), str(HERE)]
import analyze as analyze9a  # noqa: E402  (board parsing)

PRIMARY = ('sampled_bursty', 'sampled_steady_4')
CANDIDATE, CONTROL = 'C2', 'C0'
REPS = 4
ITL_P99_MAX, THROUGHPUT_MIN, TTFT_P95_MAX, TTFT_INCREASE_MAX_S, E2E_P95_MAX, MEMORY_MAX = .80, .95, 1.20, .150, 1.05, 1.05
MEMORY_CAP = .65 * 8546484224


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def paired(runs, trace, arm, reps):
    out = []
    for rep in reps:
        a, c = runs.get((trace, arm, rep)), runs.get((trace, CONTROL, rep))
        if a is None or c is None:
            continue
        sa, sc = a['summary'], c['summary']
        out.append(dict(rep=rep, itl_p99=sa['itl']['p99'] / sc['itl']['p99'],
                        throughput=sa['output_tokens_per_s'] / sc['output_tokens_per_s'],
                        ttft_p95=sa['ttft']['p95'] / sc['ttft']['p95'],
                        ttft_p95_increase_s=sa['ttft']['p95'] - sc['ttft']['p95'],
                        e2e_p95=sa['e2e']['p95'] / sc['e2e']['p95'],
                        memory=a['memory']['peak_reserved'] / c['memory']['peak_reserved']))
    return out


def decide(pairs):
    m = {k: median(p[k] for p in pairs) for k in ('itl_p99', 'throughput', 'ttft_p95', 'ttft_p95_increase_s',
                                                   'e2e_p95', 'memory')}
    spread = {k: [min(p[k] for p in pairs), max(p[k] for p in pairs)] for k in m}
    m.update(P1=m['itl_p99'] <= ITL_P99_MAX, P2=m['throughput'] >= THROUGHPUT_MIN,
             P3=m['ttft_p95'] <= TTFT_P95_MAX or m['ttft_p95_increase_s'] <= TTFT_INCREASE_MAX_S,
             P4=m['e2e_p95'] <= E2E_P95_MAX, P5_ratio=m['memory'] <= MEMORY_MAX)
    return dict(medians=m, spread=spread, pairs=pairs)


def attribution(run):
    """Top 1% pooled inter-token gaps (a, b) of each request, attributed in the engine's own iteration order.
    C0 runs prompt work *before* decode: a gap contains prompt work if an iteration with prefills starts inside
    (a, b), or if a is a first token emitted inside a prefill loop. C1-C3 run prompt work *after* decode: a gap
    contains prompt work if the iteration in which a was decoded carried prompt work. Remaining gaps whose
    interval contains a decode wider than the run's median width are 'wider_decode'; the rest are 'other'."""
    iterations = sorted(run['iterations'], key=lambda i: i['start'])
    starts = [i['start'] for i in iterations]
    ends = starts[1:] + [float('inf')]
    prompt = [bool(i.get('work') or i.get('prefill_tokens')) for i in iterations]
    widths = sorted(i['width'] for i in iterations if i.get('width'))
    mid = widths[len(widths) // 2] if widths else 0
    control = run['arm'] == 'C0'

    def containing(t):
        k = max((j for j, s in enumerate(starts) if s <= t), default=None)
        return k

    gaps = []
    for times in run['token_times'].values():
        for n, (a, b) in enumerate(zip(times, times[1:])):
            gaps.append((b - a, a, b, n == 0))
    gaps.sort()
    top = gaps[int(.99 * len(gaps)):] if gaps else []
    counts = dict(prompt_work=0, wider_decode=0, other=0)
    for _, a, b, first in top:
        k = containing(a)
        if control:
            hit = any(prompt[j] and a < starts[j] < b for j in range(len(starts))) or (first and k is not None
                                                                                       and prompt[k])
        else:
            hit = k is not None and prompt[k] and not first
        if hit:
            counts['prompt_work'] += 1
        elif any(iterations[j].get('width', 0) > mid and starts[j] < b and ends[j] > a for j in range(len(starts))):
            counts['wider_decode'] += 1
        else:
            counts['other'] += 1
    return dict(top_gaps=len(top), median_width=mid, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.runs / 'qualify'
    report = read(root / 'qualify.json')
    sections = report['sections']
    validation = sections.get('validate', {}).get('result')
    numerical = bool(validation and validation['passed'] and (report.get('memory_gate') or {}).get('passed')
                     and report.get('policy_unchanged'))
    perf = sections.get('perf', {}).get('result') or {}
    runs = {}
    for entry in perf.get('runs', []):
        runs[entry['trace'], entry['arm'], entry['rep']] = read(root / entry['file'])
    spans = {f'{t}/{a}/{r}': (datetime.fromisoformat(x['started']), datetime.fromisoformat(x['stopped']))
             for (t, a, r), x in runs.items()}
    boards = analyze9a.board(args.runs / 'board.csv', spans) if (args.runs / 'board.csv').exists() else {}
    table = {}
    for (t, a, r), x in runs.items():
        s = x['summary']
        tails = sorted(p['p99_gap'] for p in x['per_request'].values() if p['p99_gap'] is not None)
        table[f'{t}/{a}/{r}'] = dict(
            kind=x['kind'], tokens_per_s=s['output_tokens_per_s'], requests_per_s=s['requests_per_s'],
            makespan_s=s['makespan_s'], ttft=s['ttft'], itl=s['itl'], e2e=s['e2e'], queue_wait=s['queue_wait'],
            finished=s['finished'], requests=s['requests'], output_tokens=s['output_tokens'],
            per_request_p99_gap=dict(median=tails[len(tails) // 2] if tails else None,
                                     p95=tails[int(.95 * (len(tails) - 1))] if tails else None),
            interruptions_per_request=sum(p['interruptions'] for p in x['per_request'].values()) / len(x['per_request']),
            chunked_requests=sum((p['chunks'] or 1) > 1 for p in x['per_request'].values()),
            capacity=x['capacity'], timing=x['timing'], memory=x['memory'], lifecycle=x['lifecycle'],
            capture_max=x['capture_max'], attribution=attribution(x), board=boards.get(f'{t}/{a}/{r}'),
            profile={k: dict(count=len(v), total_s=sum(v), mean_ms=1e3 * sum(v) / len(v)) for k, v in
                     (x['profile'] or {}).items() if v} if x.get('profile') else None)
    out = dict(version=report['version'], smoke=report['smoke'], validation=validation and dict(
        gates=validation['gates'], summary=validation['summary'], checks=validation['checks']),
        memory_gate=report.get('memory_gate'), runs=table, skipped=perf.get('skipped'), stop=perf.get('stop'))
    reps = list(range(REPS))
    missing = [(t, a, r) for t in PRIMARY for a in (CANDIDATE, CONTROL) for r in reps if (t, a, r) not in runs]
    every_under_cap = all(x['memory']['peak_reserved'] <= MEMORY_CAP for x in runs.values())
    arms = {}
    for arm in ('C1', 'C2', 'C3'):
        arms[arm] = {t: decide(paired(runs, t, arm, reps)) for t in PRIMARY if paired(runs, t, arm, reps)}
    chunking_effect = {}
    for t in PRIMARY:
        pairs = []
        for rep in reps:
            a, c = runs.get((t, 'C2', rep)), runs.get((t, 'C1', rep))
            if a and c:
                pairs.append(dict(itl_p99=a['summary']['itl']['p99'] / c['summary']['itl']['p99'],
                                  throughput=a['summary']['output_tokens_per_s'] / c['summary']['output_tokens_per_s'],
                                  ttft_p95=a['summary']['ttft']['p95'] / c['summary']['ttft']['p95']))
        if pairs:
            chunking_effect[t] = {k: median(p[k] for p in pairs) for k in pairs[0]}
    primary = arms.get(CANDIDATE, {})
    if not numerical:
        outcome, code = 'BLOCKED: numerical or lifecycle qualification failed', 53
    elif missing:
        outcome, code = f'INCOMPLETE: {len(missing)} mandatory primary runs missing', 55
    else:
        passed = all(primary[t]['medians'][k] for t in PRIMARY for k in ('P1', 'P2', 'P3', 'P4', 'P5_ratio'))
        passed = passed and every_under_cap
        outcome, code = ('GO: C2 meets every frozen criterion on both primary traces', 0) if passed else \
            ('NO-GO: at least one frozen primary criterion fails', 54)
    out['decision'] = dict(outcome=outcome, numerical=numerical, missing_primary=missing,
                           every_run_under_cap=every_under_cap, primary=primary,
                           frozen=dict(itl_p99_max=ITL_P99_MAX, throughput_min=THROUGHPUT_MIN, ttft_p95_max=TTFT_P95_MAX,
                                       ttft_increase_max_s=TTFT_INCREASE_MAX_S, e2e_p95_max=E2E_P95_MAX,
                                       memory_max=MEMORY_MAX, primary=PRIMARY, repetitions=REPS))
    out['secondary_arms'] = dict(C1=arms.get('C1'), C3=arms.get('C3'),
                                 note='reported separately; never substitutes for C2')
    out['chunking_effect_C2_vs_C1'] = chunking_effect
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(out['decision'], indent=1, default=str)[:6000])
    return code


if __name__ == '__main__':
    sys.exit(main())
