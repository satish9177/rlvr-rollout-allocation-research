#!/usr/bin/env python3
"""CPU analysis of the completed Phase 2A job directories (two-engine HF vs vLLM; SGLang unavailable).

Reads saved job artifacts only. Writes phase2a_analysis.json and records Qualia tables.
Usage: analyze_phase2a.py RESULTS_DIR OUT_JSON
"""
import asyncio
import json
import statistics
import sys
from pathlib import Path

import qualia

PROFILES = ['fixed-128-b1', 'fixed-128-b8', 'fixed-128-b32', 'fixed-256-b8', 'fixed-256-b32', 'sample-256-b8', 'sample-256-b32']
JOBS = {
    ('bfloat16', 'hf'): 'hf',
    ('bfloat16', 'vllm'): 'vllm-retry-2',
    ('float16', 'hf'): 'hf-fp16',
    ('float16', 'vllm'): 'vllm-fp16',
}


def read_trials(job):
    summary = json.loads((job / 'full' / 'summary.json').read_text())
    out = {}
    for t in summary['trials']:
        out.setdefault(t['profile'], {})[t['trial']] = t
    return summary, out


def peak_vram_mib(job):
    peak = 0
    for line in (job / 'full.telemetry.csv').read_text().splitlines()[1:]:
        parts = [p.strip() for p in line.split(',')]
        for p in parts:
            if p.endswith('MiB'):
                try:
                    peak = max(peak, float(p.split()[0]))
                except ValueError:
                    pass
    return peak


def audit_rows(path):
    audit = json.loads(path.read_text())
    res = {}
    for engine, block in audit['engines'].items():
        rows = block['rows']
        keys = sorted(rows[0].keys())
        max_key = next(k for k in keys if 'max' in k and 'tol' not in k)
        mean_key = next(k for k in keys if 'mean' in k and 'tol' not in k)
        res[engine] = {
            'passed': bool(block['passed']), 'rows': len(rows),
            'rows_passing': sum(1 for r in rows if r[max_key] <= audit['max_tolerance'] and r[mean_key] <= audit['mean_tolerance']),
            'worst_max_abs_error': max(r[max_key] for r in rows), 'worst_mean_abs_error': max(r[mean_key] for r in rows),
            'max_tolerance': audit['max_tolerance'], 'mean_tolerance': audit['mean_tolerance'], 'dtype': audit['dtype'],
        }
    return res


def main(results, out_json):
    results = Path(results)
    data = {}
    for key, name in JOBS.items():
        data[key] = read_trials(results / name)
        data[key] = (*data[key], peak_vram_mib(results / name))
    rows = []
    decision = {}
    for dtype in ('bfloat16', 'float16'):
        hf, vl = data[(dtype, 'hf')][1], data[(dtype, 'vllm')][1]
        for prof in PROFILES:
            hf_t = [hf[prof][i]['completion_tokens_per_second'] for i in sorted(hf[prof])]
            vl_t = [vl[prof][i]['completion_tokens_per_second'] for i in sorted(vl[prof])]
            ratios = [v / h for v, h in zip(vl_t, hf_t)]
            rows.append({
                'dtype': dtype, 'profile': prof,
                'hf_tok_s_median': statistics.median(hf_t), 'vllm_tok_s_median': statistics.median(vl_t),
                'paired_speedup_median': statistics.median(ratios), 'vllm_trial_wins': sum(r > 1 for r in ratios), 'trials': len(ratios),
                'hf_p95_wave_s': max(hf[prof][i]['batch_p95_seconds'] for i in hf[prof]),
                'vllm_p95_wave_s': max(vl[prof][i]['batch_p95_seconds'] for i in vl[prof]),
            })
        r8 = next(r for r in rows if r['dtype'] == dtype and r['profile'] == 'fixed-128-b8')
        r32 = next(r for r in rows if r['dtype'] == dtype and r['profile'] == 'fixed-128-b32')
        # frozen triage: >=1.20x median speedup at b8 and b32, >=2 of 3 trial wins each, board memory <= 90% of 81920 MiB
        decision[dtype] = {
            'speed_triage_pass': r8['paired_speedup_median'] >= 1.2 and r32['paired_speedup_median'] >= 1.2
            and r8['vllm_trial_wins'] >= 2 and r32['vllm_trial_wins'] >= 2,
            'vllm_peak_vram_mib': data[(dtype, 'vllm')][2], 'memory_triage_pass': data[(dtype, 'vllm')][2] <= 0.9 * 81920,
        }
    audits = {'bfloat16': audit_rows(results / 'backend-audit-2engine' / 'backend_scores.json'),
              'float16': audit_rows(results / 'backend-audit-fp16-2engine' / 'backend_scores.json')}
    numerics = json.loads((results / 'numerics' / 'cases' / 'summary.json').read_text())
    case_counts = {}
    for c in numerics['cases']:
        dt = c['case'].split('-')[1]
        case_counts.setdefault(dt, {'passed': 0, 'no_go': 0, 'other': 0})
        case_counts[dt]['passed' if c['status'] == 'passed' else 'no_go' if c['status'] == 'no_go' else 'other'] += 1
    out = {'throughput': rows, 'triage_decision': decision, 'audits': audits, 'numerics_case_counts': case_counts}
    Path(out_json).write_text(json.dumps(out, indent=2) + '\n')

    async def record():
        t = qualia.table('rlvr-v2-phase2a-throughput', title='Phase 2A HF versus vLLM paired throughput by profile and precision')
        r1 = await t.write(rows, row_ids=[f"{r['dtype']}:{r['profile']}" for r in rows])
        a_rows = [{'dtype': dt, 'engine': e, **{k: v for k, v in v_.items() if k != 'dtype'}} for dt, d in audits.items() for e, v_ in d.items()]
        t2 = qualia.table('rlvr-v2-phase2a-score-audit', title='Phase 2A selected-token score audit against the HF training forward')
        r2 = await t2.write(a_rows, row_ids=[f"{r['dtype']}:{r['engine']}" for r in a_rows])
        print('THROUGHPUT_TABLE', r1['claim_id'], 'AUDIT_TABLE', r2['claim_id'])

    asyncio.run(record())
    print(json.dumps({'triage': decision, 'audits': audits, 'numerics': case_counts}, indent=1))
    for r in rows:
        print(r['dtype'], r['profile'], round(r['hf_tok_s_median'], 1), round(r['vllm_tok_s_median'], 1), round(r['paired_speedup_median'], 2), r['vllm_trial_wins'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
