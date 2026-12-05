"""Phase 8C analysis (CPU only, receipts only): per-arm Phase 7B/7C training gates, graph lifecycle and memory gates,
reproduction of the archived Phase 7C batched-84143 run by the fresh batched reference, first divergences between
the batched and graph arms, and the performance breakdown.

Usage: python analyze.py RUNS --archived PHASE7C_RUN_DIR --archived-summary phase7c.json --out phase8c.json
Exit 0: every correctness and resource gate passed (the graph backend qualifies for this configuration).
Exit 47: a gate failed. The report is always written.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase4b'), str(V2 / 'phase3'), str(V2 / 'phase4d'),
                str(V2 / 'phase5a'), str(V2 / 'phase6b')]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


p7b = module('phase7b_analyze', V2 / 'phase7b/analyze.py')
p7c = module('phase7c_analyze', V2 / 'phase7c/analyze.py')

SEED = 84143
ARMS = dict(batched='batched', graph='graph')
MEMORY_CAP = .65 * 8546484224  # the 5.17 GiB process cap (phase5c/run.setup) on this 8 GiB board
TARGET = 1.15  # prespecified training-loop expectation: reported, not a gate
QUALIFICATION_FIELDS = ('seed', 'generated_ids', 'behavior_logp', 'phase1_logp', 'forward_logp', 'policy')


def correctness(run, arm):
    """The Phase 7B/7C per-arm gates. A graph run decodes training groups on the graph backend and its
    qualifications on the eager batched backend, so the backend tag is checked per row kind."""
    gates, info = p7c.correctness(run, ARMS[arm], SEED)
    if arm == 'graph':
        gates['backend_tag'] = (all(r.get('backend') == 'graph' for r in run.training_rows())
                                and all(r.get('backend') == 'batched' for r in run.qualification_rows()))
    return gates, info


def lifecycle(run):
    """Graph receipts: one capture per process (the formal run is one process), no recapture, a constant parameter
    fingerprint, every group decoded on the graph with its cache reset, timing collected."""
    events = p7b.lines(run.home / 'graph.jsonl')
    captures = [e for e in events if e['event'] == 'capture']
    recaptures = [e for e in events if e['event'] == 'recapture']
    receipts = [g.get('graph') for g in run.groups]
    fingerprints = {r['fingerprint'] for r in receipts if r}
    processes = 1 + len(p7b.lines(run.home / 'resumes.jsonl')) if (run.home / 'resumes.jsonl').exists() else 1
    gates = dict(
        one_capture_per_process=len(captures) == processes,
        no_recapture=not recaptures and all(r and r['new_captures'] == 0 and r['new_recaptures'] == 0
                                            for r in receipts),
        stable_fingerprint=bool(fingerprints) and len(fingerprints) <= processes
        and fingerprints <= {c['fingerprint'] for c in captures},
        every_group_on_graph=all(r is not None and r['steps'] > 0 and r['load_count'] == 1
                                 and r['step_count'] == r['steps'] - 1 for r in receipts),
        cache_reset_every_group=all(r is not None and 'reset_host_ms' in r for r in receipts))
    info = dict(captures=captures, recaptures=recaptures, groups=len(receipts), fingerprints=len(fingerprints))
    return gates, info


def memory_gate(run):
    peak = max(i['memory']['peak_reserved'] for i in run.iterations)
    return dict(peak_reserved=peak, cap=MEMORY_CAP, passed=peak <= MEMORY_CAP)


def reproduction(fresh, archived_dir):
    """The fresh batched reference against the archived Phase 7C batched-84143 receipts (adapter tensors are in
    the HF dataset; their identity is the published SHA-256 receipt compared here)."""
    archived = p7b.Run(archived_dir)
    report = dict(groups=len(fresh.groups), archived_groups=len(archived.groups))
    report['groups_identical'] = len(fresh.groups) == len(archived.groups) and all(
        a['group'] == b['group'] and a['mixed'] == b['mixed'] and a['task']['id'] == b['task']['id']
        and all(x[f] == y[f] for x, y in zip(a['rows'], b['rows'], strict=True) for f in p7b.FIELDS)
        for a, b in zip(fresh.groups, archived.groups))
    report['first_group_difference'] = next(
        (i for i, (a, b) in enumerate(zip(fresh.groups, archived.groups))
         if any(x[f] != y[f] for x, y in zip(a['rows'], b['rows']) for f in p7b.FIELDS)), None)
    report['updates_identical'] = len(fresh.updates) == len(archived.updates) and all(
        a['group'] == b['group'] and a['source'] == b['source'] and a['target'] == b['target']
        and a['optimizer_sha256'] == b['optimizer_sha256'] and a['gradient_l2_preclip'] == b['gradient_l2_preclip']
        and a['parameter_delta_l2'] == b['parameter_delta_l2'] for a, b in zip(fresh.updates, archived.updates))
    report['policies_identical'] = fresh.version == archived.version and all(
        fresh.policy(v) == archived.policy(v) for v in range(fresh.version + 1))
    report['qualification_identical'] = fresh.version == archived.version and all(
        all(x[f] == y[f] for x, y in zip(fresh.qualified[v]['rows'], archived.qualified[v]['rows'], strict=True)
            for f in QUALIFICATION_FIELDS) for v in range(fresh.version + 1))
    report['bitwise_reproduction'] = all(report[k] for k in ('groups_identical', 'updates_identical',
                                                             'policies_identical', 'qualification_identical'))
    return report


def graph_breakdown(run):
    receipts = [g['graph'] for g in run.groups]
    events = p7b.lines(run.home / 'graph.jsonl')
    total = lambda key: sum(r[key] for r in receipts)  # noqa: E731
    return dict(
        cold_capture_s=sum(e['seconds'] for e in events if e['event'] == 'capture'),
        capture_s=[s for e in events for s in e.get('capture_s', [])],
        prefill_gpu_s=total('load_gpu_ms') / 1e3, prefill_host_s=total('load_host_ms') / 1e3,
        replay_gpu_s=total('step_gpu_ms') / 1e3, replay_host_s=total('step_host_ms') / 1e3,
        replays=total('step_count'), replay_gpu_ms_mean=total('step_gpu_ms') / max(total('step_count'), 1),
        compaction_gpu_s=total('compact_gpu_ms') / 1e3, compactions=total('compact_count'),
        reset_host_s=total('reset_host_ms') / 1e3,
        # Generation time not spent in prompt load, replay or compaction: selection, behavior capture, host
        # bookkeeping and receipt writing (eager, unchanged code).
        sampling_capture_and_host_s=sum(g['generation_s'] for g in run.groups)
        - (total('load_gpu_ms') + total('step_gpu_ms') + total('compact_gpu_ms')) / 1e3,
        steps=total('steps'), row_steps=total('row_steps'))


def performance(runs, archived, archived_summary, spans):
    out = {}
    for name, run in runs.items():
        m = p7b.measurements(run)
        span = spans.get(name)
        m['process_wall_s'] = (span['stop'] - span['start']).total_seconds() if span else None
        out[name] = m
    out['graph-breakdown'] = graph_breakdown(runs['graph'])
    archived_m = archived_summary['measurements']['batched-84143']
    archived_m['process_wall_s'] = archived_summary['speedups']['per_seed']['84143']['batched_process_s'] \
        if 'per_seed' in archived_summary.get('speedups', {}) else None
    out['archived-batched'] = archived_m
    b, g = out['batched'], out['graph']
    capture = out['graph-breakdown']['cold_capture_s']

    def ratio(x, y):
        return x / y if x and y else None
    out['speedups'] = dict(
        training_loop_vs_fresh=ratio(b['loop_s'], g['loop_s']),
        training_loop_including_capture_vs_fresh=ratio(b['loop_s'], g['loop_s'] + capture),
        training_loop_vs_archived=ratio(archived_m['loop_s'], g['loop_s']),
        generation_vs_fresh=ratio(b['components']['generation_s'], g['components']['generation_s']),
        generation_vs_archived=ratio(archived_m['components']['generation_s'], g['components']['generation_s']),
        generation_ms_per_token=dict(batched=1e3 * b['components']['generation_s'] / b['train_tokens'],
                                     graph=1e3 * g['components']['generation_s'] / g['train_tokens'],
                                     archived=1e3 * archived_m['components']['generation_s'] / archived_m['train_tokens']),
        process_wall_vs_fresh=ratio(b['process_wall_s'], g['process_wall_s']),
        fresh_batched_vs_archived_loop=ratio(archived_m['loop_s'], b['loop_s']),
        target=TARGET)
    out['speedups']['target_met'] = (out['speedups']['training_loop_vs_fresh'] or 0) >= TARGET
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--archived', type=Path, required=True)
    parser.add_argument('--archived-summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = {arm: p7b.Run(args.runs / f'{arm}-{SEED}') for arm in ARMS}
    spans = {k.split('-')[0]: v for k, v in p7b.windows(args.runs / 'campaign.txt').items() if k.endswith(str(SEED))}
    report = dict(seed=SEED, gates={}, info={})
    for arm, run in runs.items():
        report['gates'][arm], report['info'][arm] = correctness(run, arm)
        report['gates'][arm]['memory'] = memory_gate(run)['passed']
        report['info'][arm]['memory'] = memory_gate(run)
    report['gates']['graph_lifecycle'], report['info']['graph_lifecycle'] = lifecycle(runs['graph'])
    report['reproduction_vs_archived'] = reproduction(runs['batched'], args.archived)
    report['divergence_batched_vs_graph'] = p7c.divergence(runs['batched'], runs['graph'])
    report['performance'] = performance(runs, args.archived, json.loads(args.archived_summary.read_text()), spans)
    passed = all(all(v.values()) for v in report['gates'].values())
    report['decision'] = dict(
        correctness_and_resources_passed=passed,
        qualification='QUALIFIED for the bounded fixed4 configuration' if passed else 'NOT QUALIFIED',
        performance_target_met=report['performance']['speedups']['target_met'])
    args.out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(gates=report['gates'], decision=report['decision'],
                          speedups=report['performance']['speedups']), indent=1, default=str))
    return 0 if passed else 47


if __name__ == '__main__':
    sys.exit(main())
