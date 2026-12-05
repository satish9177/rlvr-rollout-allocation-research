"""Phase 7A summary: steady-state throughput, memory and board telemetry, frozen promotion rules, projections.

Usage: python summarize.py RUN_DIR --archive archive_timing.json --out decision.json
RUN_DIR holds equivalence/equivalence.json, bench/bench.json and board.csv.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

THRESHOLD = 1.5
PATHS = {'fixed4_rollout': [('train/b4_shared', 'train/hf_serial')],
         'qualification': [('qualify/b4_serial_teacher', 'qualify/hf_serial')],
         'evaluation': [('eval_greedy/b8', 'eval_greedy/hf_serial'), ('eval_sampled/b8', 'eval_sampled/hf_serial')]}
REFERENCES = ('train/hf_serial', 'eval_sampled/hf_serial', 'eval_greedy/hf_serial', 'qualify/hf_serial')
EVAL_REQUESTS = dict(greedy=96, sampled=64)  # Per evaluated target in Phase 6B.


def board_samples(path):
    samples = []
    if not path.exists():
        return samples
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        try:
            when = datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
            samples.append((when, int(parts[1]), int(parts[4])))
        except (ValueError, IndexError):
            continue
    return samples


def window(samples, start, stop):
    a, b = datetime.fromisoformat(start), datetime.fromisoformat(stop)
    return [s for s in samples if a <= s[0] <= b]


def config_stats(trials, samples):
    steady = [t for t in trials if not t['warmup']]
    seconds = [t['seconds'] for t in steady]
    inside = [s for t in steady for s in window(samples, t['utc_start'], t['utc_stop'])]
    out = dict(warmup_s=trials[0]['seconds'], median_s=median(seconds), min_s=min(seconds), max_s=max(seconds),
               trials=len(steady), requests=steady[0]['requests'], tokens=steady[0]['tokens'],
               tokens_identical_across_trials=len({t['tokens'] for t in steady}) == 1,
               peak_allocated_mib=max(t['peak_allocated'] for t in trials) / 2**20,
               peak_reserved_mib=max(t['peak_reserved'] for t in trials) / 2**20,
               board_samples=len(inside),
               board_utilization=(sum(s[2] for s in inside) / len(inside)) if inside else None,
               board_used_mib=max((s[1] for s in inside), default=None))
    if steady[0]['tokens']:
        out['tokens_per_s'] = steady[0]['tokens'] / out['median_s']
        out['seconds_per_request'] = out['median_s'] / steady[0]['requests']
    if 'row_steps' in steady[0]:
        out.update(occupancy=steady[0]['row_steps'] / steady[0]['slots'], decode_steps=steady[0]['steps'],
                   prefill_rows=steady[0]['prefill_rows'])
    if 'group_tokens' in steady[0]:
        out['group_tokens'] = steady[0]['group_tokens']
        out['seconds_per_group'] = out['median_s'] / len(steady[0]['group_tokens'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    equivalence = json.loads((args.run / 'equivalence' / 'equivalence.json').read_text())
    bench = json.loads((args.run / 'bench' / 'bench.json').read_text())
    start = json.loads((args.run / 'bench' / 'bench_start.json').read_text())
    archive = json.loads(args.archive.read_text())
    samples = board_samples(args.run / 'board.csv')
    adapters, speedups = {}, {}
    for label, result in bench['results'].items():
        configs = {name: config_stats(v['trials'], samples) for name, v in result['configs'].items()}
        family = {name: next(r for r in REFERENCES if r.split('/')[0] == name.split('/')[0]) for name in configs}
        for name, stats in configs.items():
            stats['speedup_vs_hf_serial'] = configs[family[name]]['median_s'] / stats['median_s']
        teacher = {k: dict(median_s=median(v['seconds'][1:]), tokens=v['tokens']) for k, v in result['teacher'].items()}
        teacher['speedup'] = teacher['serial_teacher']['median_s'] / teacher['group_teacher']['median_s']
        overhead = dict(
            hf_instrumentation=configs['train/hf_serial']['median_s'] / configs['train/hf_plain']['median_s'] - 1,
            b1_capture=configs['train/b1']['median_s'] / configs['train/b1_nocapture']['median_s'] - 1,
            b4_capture=configs['train/b4_shared']['median_s'] / configs['train/b4_nocapture']['median_s'] - 1)
        adapters[label] = dict(configs=configs, teacher=teacher, instrumentation_overhead=overhead)
        speedups[label] = {name: s['speedup_vs_hf_serial'] for name, s in configs.items()}
    gates_passed = equivalence['passed']
    decisions = {}
    for path, pairs in PATHS.items():
        measured = {f'{c} / {r}': {a: adapters[a]['configs'][r]['median_s'] / adapters[a]['configs'][c]['median_s']
                                   for a in adapters} for c, r in pairs}
        fast = all(v >= THRESHOLD for m in measured.values() for v in m.values())
        decisions[path] = dict(speedups=measured, meets_speed=fast, gates_passed=gates_passed,
                               promoted=gates_passed and fast)
    decisions['bounded_end_to_end_comparison'] = 'GO' if decisions['fixed4_rollout']['promoted'] else 'NO-GO'

    # Projections: measured speedups (the smaller across adapters) applied to archived Phase 6B components.
    worst = {name: min(speedups[a][name] for a in speedups) for name in speedups['zero']}
    runs = {k: v for k, v in archive['training']['runs'].items() if k.startswith('fixed4')}
    projected_runs = {}
    for name, run in runs.items():
        c = run['components']
        new = dict(c, generation_s=c['generation_s'] / worst['train/b4_shared'],
                   post_qualification_s=c['post_qualification_s'] / worst['qualify/b4_serial_teacher'])
        other = run['loop_s'] - sum(c.values())
        projected_runs[name] = dict(archived_loop_s=run['loop_s'], projected_loop_s=sum(new.values()) + other,
                                    archived_components=c, projected_components=new)
    per_request = {mode: {a: (adapters[a]['configs'][f'eval_{mode}/hf_serial']['seconds_per_request'],
                              adapters[a]['configs'][f'eval_{mode}/b8']['seconds_per_request']) for a in adapters}
                   for mode in EVAL_REQUESTS}
    eval_speed = {a: sum(EVAL_REQUESTS[m] * per_request[m][a][0] for m in EVAL_REQUESTS)
                  / sum(EVAL_REQUESTS[m] * per_request[m][a][1] for m in EVAL_REQUESTS) for a in adapters}
    archived_eval = archive['evaluation']['target_seconds']
    projection = dict(
        method='archived Phase 6B fixed4 component times divided by the smaller measured speedup across adapters; '
               'teacher forward, update, publication and process startup unchanged',
        fixed4_runs=projected_runs,
        fixed4_loop_ratio=sum(r['projected_loop_s'] for r in projected_runs.values())
        / sum(r['archived_loop_s'] for r in projected_runs.values()),
        evaluation=dict(archived_target_s=archived_eval, blended_speedup=eval_speed,
                        projected_target_s=archived_eval / min(eval_speed.values())))
    report = dict(equivalence_gates=equivalence['gates'], equivalence_summary=equivalence['summary'],
                  initialization=dict(startup_s=start['startup_s']), adapters=adapters, decisions=decisions,
                  projection=projection, board_samples=len(samples), threshold=THRESHOLD)
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for label, a in adapters.items():
        print(f'\n[{label}] name: median_s (warmup) tok/s speedup occupancy util% board_MiB peak_alloc/reserved')
        for name, s in a['configs'].items():
            print(f"{name:32s} {s['median_s']:6.2f} ({s['warmup_s']:5.2f}) {s.get('tokens_per_s', 0):6.1f} "
                  f"{s['speedup_vs_hf_serial']:5.2f}x {s.get('occupancy', 1):.2f} "
                  f"{s['board_utilization'] if s['board_utilization'] is not None else float('nan'):5.1f} "
                  f"{s['board_used_mib']} {s['peak_allocated_mib']:.0f}/{s['peak_reserved_mib']:.0f}")
        print('teacher', a['teacher'], 'overhead', {k: round(v, 3) for k, v in a['instrumentation_overhead'].items()})
    print('\ndecisions', json.dumps(decisions, indent=1))
    print('projection loop ratio', round(projection['fixed4_loop_ratio'], 3), 'eval',
          {k: round(v, 2) for k, v in eval_speed.items()}, round(projection['evaluation']['projected_target_s'], 1))


if __name__ == '__main__':
    main()
