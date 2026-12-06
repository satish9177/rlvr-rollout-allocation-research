"""Phase 9E analysis (CPU): the frozen K1-vs-A1 decision (PROTOCOL.md section G) and the diagnostics.

Each criterion is the median over the 4 primary repetitions of the paired ratio K1 rep k / A1 rep k (same trace):
  E1 throughput (realized output tokens / s)  >= 1.05
  E2 p95 end-to-end latency                  <= 0.95
  E3 p99 inter-token latency (pooled gaps)   <= 1.05
  E4 p95 TTFT ratio <= 1.05, or the median paired absolute p95 TTFT increase <= 0.050 s
  E5 peak reserved ratio <= 1.05, and every run's peak reserved under the 5.17 GiB cap
These allow small ITL / TTFT regressions; they are not zero-regression criteria.

Outcome precedence (the analyzer can return GO only when every integrity condition holds):
  BLOCKED     validation missing or failed (any gate, validation memory, adapter), final campaign memory gate
              failed, adapter changed, or any mandatory (primary) timed run missing its integrity record or failing
              it (requests, completion, token accounting, lifecycle, block release, capture, K1 gather, memory cap)
  INCOMPLETE  otherwise, a mandatory primary pair missing (budget, cooling, thermal, AC or watchdog stop), validation
              not completed, or the final memory / adapter verification missing (process stopped early)
  NO-GO       otherwise, any E1-E5 criterion fails on either primary trace
  GO          otherwise
Diagnostic runs (forced replay, pressure, uniform) never change the outcome; their integrity is reported.

Workload accounting (reported): per pair, the fraction of requests with identical generated tokens, the output-token
ratio, the decode-step-count ratio and the mean-live-concurrency ratio. Sampled trajectories can diverge (valid but
numerically different logits); then realized differences mix kernel and scheduling effects, and the identical-history
forced replay (both arms replay A1 rep 0's tokens) is the kernel-isolating diagnostic.

Usage: python analyze_varlen.py RUNS --out phase9e.json     (exit 0 GO, 54 NO-GO, 55 INCOMPLETE, 53 BLOCKED)
"""

import argparse
import json
from pathlib import Path
from statistics import median

PRIMARY = ('sampled_bursty', 'sampled_steady_4')
REPS = 4
THRESHOLDS = dict(throughput=1.05, e2e_p95=.95, itl_p99=1.05, ttft_p95=1.05, ttft_increase_s=.050, memory=1.05)
EXIT = dict(GO=0, NO_GO=54, INCOMPLETE=55, BLOCKED=53)


def load(runs_dir):
    qpath = runs_dir / 'qualify' / 'qualify.json'
    q = json.loads(qpath.read_text(encoding='utf-8')) if qpath.exists() else {}
    runs = {}
    for f in sorted((runs_dir / 'qualify' / 'perf').glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        runs[(r['trace'], r['arm'], str(r['rep']))] = r
    return q, runs


def ratios(k, a):
    sk, sa = k['summary'], a['summary']
    out = dict(throughput=sk['output_tokens_per_s'] / sa['output_tokens_per_s'],
               e2e_p95=sk['e2e']['p95'] / sa['e2e']['p95'], itl_p99=sk['itl']['p99'] / sa['itl']['p99'],
               ttft_p95=sk['ttft']['p95'] / sa['ttft']['p95'], ttft_increase_s=sk['ttft']['p95'] - sa['ttft']['p95'],
               memory=k['memory']['peak_reserved'] / a['memory']['peak_reserved'],
               identical_requests=sum(k['tokens'][r] == a['tokens'].get(r) for r in k['tokens']) / len(k['tokens']),
               output_token_ratio=sk['output_tokens'] / sa['output_tokens'])
    if k.get('capacity') and a.get('capacity'):
        out.update(decode_steps_ratio=k['capacity']['decode_steps'] / max(1, a['capacity']['decode_steps']),
                   mean_live_ratio=k['capacity']['mean_live'] / a['capacity']['mean_live']
                   if a['capacity']['mean_live'] else None)
    if k.get('decode_step') and a.get('decode_step') and a['decode_step'].get('median_s'):
        out['decode_step_median_ratio'] = k['decode_step']['median_s'] / a['decode_step']['median_s']
    return out


def criteria(pairs):
    keys = [k for k in pairs[0] if all(p.get(k) is not None for p in pairs) and k != 'rep']
    med = {m: median(p[m] for p in pairs) for m in keys}
    spread = {m: [min(p[m] for p in pairs), max(p[m] for p in pairs)] for m in keys}
    med.update(E1=med['throughput'] >= THRESHOLDS['throughput'], E2=med['e2e_p95'] <= THRESHOLDS['e2e_p95'],
               E3=med['itl_p99'] <= THRESHOLDS['itl_p99'],
               E4=med['ttft_p95'] <= THRESHOLDS['ttft_p95'] or med['ttft_increase_s'] <= THRESHOLDS['ttft_increase_s'],
               E5_ratio=med['memory'] <= THRESHOLDS['memory'])
    return dict(medians=med, spread=spread, pairs=pairs)


def evaluate(q, runs):
    """The decision from qualify.json (`q`) and the per-run records (`runs`, keyed (trace, arm, rep))."""
    validation = (q.get('sections', {}).get('validate') or {}).get('result')
    unfinished = []
    blocked = []
    if validation is None:
        unfinished.append('validation not completed')
        validation = {}
    else:
        if not validation.get('passed'):
            blocked.append('validation gates failed')
        if not (validation.get('memory') or {}).get('passed'):
            blocked.append('validation memory qualification failed or missing')
        if not validation.get('policy_unchanged'):
            blocked.append('adapter integrity after validation failed or missing')
    if q.get('memory_gate') is None or q.get('policy_unchanged') is None:
        unfinished.append('campaign did not finish: final memory or adapter verification missing')
    if q.get('memory_gate') is not None and not q['memory_gate'].get('passed'):
        blocked.append('campaign memory gate failed')
    if q.get('policy_unchanged') is False:
        blocked.append('adapter changed during the campaign')
    per_trace, missing, failed_runs = {}, [], []
    for trace in PRIMARY:
        pairs = []
        for rep in range(REPS):
            k, a = runs.get((trace, 'K1', str(rep))), runs.get((trace, 'A1', str(rep)))
            for arm, r in (('K1', k), ('A1', a)):
                if r is not None and not (r.get('integrity') or {}).get('passed'):
                    failed_runs.append(f'{trace}/{arm}/{rep}')
            if k is None or a is None:
                missing.append([trace, rep])
                continue
            pairs.append(dict(rep=rep, **ratios(k, a)))
        if pairs:
            per_trace[trace] = criteria(pairs)
    if failed_runs:
        blocked.append('mandatory timed-run integrity failed: ' + ', '.join(failed_runs))
    if blocked:
        outcome, code = 'BLOCKED: ' + '; '.join(blocked), 'BLOCKED'
    elif missing or unfinished:
        reasons = unfinished + ([f'{len(missing)} mandatory primary pairs missing'] if missing else [])
        outcome, code = 'INCOMPLETE: ' + '; '.join(reasons), 'INCOMPLETE'
    elif all(all(d['medians'][c] for c in ('E1', 'E2', 'E3', 'E4', 'E5_ratio')) for d in per_trace.values()):
        outcome, code = 'GO', 'GO'
    else:
        failing = [f'{t}:{c}' for t, d in per_trace.items() for c in ('E1', 'E2', 'E3', 'E4', 'E5_ratio')
                   if not d['medians'][c]]
        outcome, code = 'NO-GO: ' + ', '.join(failing), 'NO_GO'
    diagnostics = {}
    for (trace, arm, rep), k in runs.items():
        if arm != 'K1' or k.get('kind') not in ('forced', 'pressure', 'uniform'):
            continue
        a = runs.get((trace, 'A1', rep))
        if a is not None:
            diagnostics[f'{k["kind"]}/{trace}'] = dict(ratios(k, a), integrity=dict(
                K1=(k.get('integrity') or {}).get('passed'), A1=(a.get('integrity') or {}).get('passed')))
    board = {f'{t}/{a}/{r}': dict(cooling_s=x.get('cooling', {}).get('waited_s'),
                                  temp_start=x.get('cooling', {}).get('after', {}).get('temp_c'),
                                  temp_end=x.get('board_after', {}).get('temp_c'),
                                  power_end=x.get('board_after', {}).get('power_w'),
                                  sm_end=x.get('board_after', {}).get('sm_mhz'),
                                  reasons_end=x.get('board_after', {}).get('event_reasons'))
             for (t, a, r), x in runs.items()}
    return dict(version='phase9e-analysis-v2', outcome=outcome, code=code, blocked_reasons=blocked,
                incomplete_reasons=unfinished,
                missing_primary=missing, thresholds=THRESHOLDS, primary=per_trace, diagnostics=diagnostics,
                board=board, validation_summary=validation.get('summary'), gates=validation.get('gates'),
                kernel_identity=validation.get('kernel_identity'),
                memory_gate=q.get('memory_gate'), watchdog_stop=q.get('watchdog_stop'),
                perf_stop=((q.get('sections', {}).get('perf') or {}).get('result') or {}).get('stop'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    q, runs = load(args.runs)
    out = evaluate(q, runs)
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(outcome=out['outcome'], primary={t: d['medians'] for t, d in out['primary'].items()},
                          diagnostics=out['diagnostics']), indent=1, default=str))
    return EXIT[out['code']]


if __name__ == '__main__':
    raise SystemExit(main())
