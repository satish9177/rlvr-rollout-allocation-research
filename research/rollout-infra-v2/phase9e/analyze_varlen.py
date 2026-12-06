"""Phase 9E analysis (CPU): the frozen K1-vs-A1 decision (PROTOCOL.md section G) and the diagnostics.

Each criterion is the median over the 4 primary repetitions of the paired ratio K1 rep k / A1 rep k (same trace):
  E1 throughput (realized output tokens / s)  >= 1.05
  E2 p95 end-to-end latency                  <= 0.95
  E3 p99 inter-token latency (pooled gaps)   <= 1.05
  E4 p95 TTFT ratio <= 1.05, or the median paired absolute p95 TTFT increase <= 0.050 s
  E5 peak reserved ratio <= 1.05, and every run's peak reserved under the 5.17 GiB cap
These allow small ITL / TTFT regressions; they are not zero-regression criteria.
Outcome: BLOCKED (validation failed), INCOMPLETE (a primary pair missing), GO (all criteria on both primary traces),
NO-GO (otherwise).

Workload accounting (reported, not gated): per pair, the fraction of requests whose generated tokens are identical
in A1 and K1, and the output-token ratio. Sampled trajectories can diverge (numerically different but valid
logits), which changes the realized workload; the identical-history forced replay (both arms replay A1 rep 0's
tokens) isolates the kernel effect. Diagnostics: forced replay, pressure_sampled, forced_uniform, K0.

Usage: python analyze_varlen.py RUNS --out phase9e.json     (exit 0 GO, 54 NO-GO, 55 INCOMPLETE, 53 BLOCKED)
"""

import argparse
import json
from pathlib import Path
from statistics import median

PRIMARY = ('sampled_bursty', 'sampled_steady_4')
REPS = 4
THRESHOLDS = dict(throughput=1.05, e2e_p95=.95, itl_p99=1.05, ttft_p95=1.05, ttft_increase_s=.050, memory=1.05)


def load(runs_dir):
    q = json.loads((runs_dir / 'qualify' / 'qualify.json').read_text(encoding='utf-8'))
    runs = {}
    for f in sorted((runs_dir / 'qualify' / 'perf').glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        runs[(r['trace'], r['arm'], str(r['rep']))] = r
    return q, runs


def ratios(k, a):
    sk, sa = k['summary'], a['summary']
    return dict(throughput=sk['output_tokens_per_s'] / sa['output_tokens_per_s'],
                e2e_p95=sk['e2e']['p95'] / sa['e2e']['p95'], itl_p99=sk['itl']['p99'] / sa['itl']['p99'],
                ttft_p95=sk['ttft']['p95'] / sa['ttft']['p95'], ttft_increase_s=sk['ttft']['p95'] - sa['ttft']['p95'],
                memory=k['memory']['peak_reserved'] / a['memory']['peak_reserved'],
                identical_requests=sum(k['tokens'][r] == a['tokens'].get(r) for r in k['tokens']) / len(k['tokens']),
                output_token_ratio=sk['output_tokens'] / sa['output_tokens'])


def decide(per_trace):
    out = {}
    for trace, pairs in per_trace.items():
        med = {m: median(p[m] for p in pairs) for m in pairs[0]}
        spread = {m: [min(p[m] for p in pairs), max(p[m] for p in pairs)] for m in pairs[0]}
        med.update(E1=med['throughput'] >= THRESHOLDS['throughput'], E2=med['e2e_p95'] <= THRESHOLDS['e2e_p95'],
                   E3=med['itl_p99'] <= THRESHOLDS['itl_p99'],
                   E4=med['ttft_p95'] <= THRESHOLDS['ttft_p95'] or med['ttft_increase_s'] <= THRESHOLDS['ttft_increase_s'],
                   E5_ratio=med['memory'] <= THRESHOLDS['memory'])
        out[trace] = dict(medians=med, spread=spread, pairs=pairs)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    q, runs = load(args.runs)
    validation = q['sections'].get('validate', {}).get('result', {})
    numerical = bool(validation.get('passed'))
    per_trace, missing = {}, []
    for trace in PRIMARY:
        pairs = []
        for rep in range(REPS):
            k, a = runs.get((trace, 'K1', str(rep))), runs.get((trace, 'A1', str(rep)))
            if k is None or a is None:
                missing.append((trace, rep))
                continue
            pairs.append(dict(rep=rep, **ratios(k, a)))
        if pairs:
            per_trace[trace] = pairs
    decision = decide(per_trace) if per_trace else {}
    cap = q['memory_gate']['cap_bytes']                 # 0.65 x device memory (q9a.MEMORY_FRACTION): 5.17 GiB
    every_under_cap = all(r['memory']['peak_reserved'] <= cap for r in runs.values())
    if not numerical:
        outcome = 'BLOCKED: numerical or lifecycle gate failed'
    elif missing:
        outcome = f'INCOMPLETE: {len(missing)} mandatory primary pairs missing'
    elif all(all(d['medians'][c] for c in ('E1', 'E2', 'E3', 'E4', 'E5_ratio')) for d in decision.values()) \
            and every_under_cap:
        outcome = 'GO'
    else:
        outcome = 'NO-GO: at least one frozen criterion fails'
    diagnostics = {}
    for kind, rep in (('forced', 'forced'), ('pressure', '0'), ('uniform', '0')):
        for trace in {t for (t, _, r) in runs if r == rep}:
            k, a = runs.get((trace, 'K1', rep)), runs.get((trace, 'A1', rep))
            if k and a and k['kind'] == kind:
                diagnostics[f'{kind}/{trace}'] = ratios(k, a)
    for trace in PRIMARY:
        k0 = runs.get((trace, 'K0', '0'))
        a1 = [runs[(trace, 'A1', str(r))] for r in range(REPS) if (trace, 'A1', str(r)) in runs]
        if k0 and a1:
            diagnostics[f'K0/{trace}'] = dict(
                throughput_vs_median_A1=k0['summary']['output_tokens_per_s']
                / median(x['summary']['output_tokens_per_s'] for x in a1),
                e2e_p95_vs_median_A1=k0['summary']['e2e']['p95'] / median(x['summary']['e2e']['p95'] for x in a1))
    board = {f'{k[0]}/{k[1]}/{k[2]}': dict(cooling_s=r.get('cooling', {}).get('waited_s'),
                                           temp_before=r.get('cooling', {}).get('after', {}).get('temp_c'),
                                           temp_after=r.get('board_after', {}).get('temp_c'),
                                           sm_after=r.get('board_after', {}).get('sm_mhz'),
                                           reasons_after=r.get('board_after', {}).get('event_reasons'))
             for k, r in runs.items()}
    out = dict(version='phase9e-analysis-v1', outcome=outcome, numerical=numerical, missing_primary=missing,
               every_run_under_cap=every_under_cap, thresholds=THRESHOLDS, primary=decision,
               diagnostics=diagnostics, board=board, validation_summary=validation.get('summary'),
               gates=validation.get('gates'))
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(outcome=outcome, primary={t: d['medians'] for t, d in decision.items()},
                          diagnostics=diagnostics), indent=1, default=str))
    return 53 if outcome.startswith('BLOCKED') else 55 if outcome.startswith('INCOMPLETE') else \
        0 if outcome == 'GO' else 54


if __name__ == '__main__':
    raise SystemExit(main())
