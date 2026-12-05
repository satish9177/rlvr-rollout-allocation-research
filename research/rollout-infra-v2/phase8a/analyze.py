"""Summarize a Phase 8A profile.json (CPU only): environment, uninstrumented benchmarks, step decomposition,
operator counts, the sensitivity matrix, roofline references and board utilization.

Usage: python analyze.py RUNS_DIR --out summary.json
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

SECTIONS = ('select', 'capture', 'sync', 'host', 'compact', 'forward')
PAIRS = {'decode/b1_train': 'decode/serial_hf_train', 'decode/b4_shared_train': 'decode/serial_hf_train',
         'decode/b8_separate_eval_sampled': 'decode/serial_hf_eval_sampled',
         'decode/b8_separate_eval_greedy': 'decode/serial_hf_eval_greedy',
         'teacher/group_diagnostic': 'teacher/singleton', 'qualify/b4_with_teacher': 'qualify/serial_with_teacher'}


def measured(trials):
    return [t for t in trials if not t.get('warmup')]


def bench(section):
    out = {}
    for adapter, block in section.items():
        rows = {}
        for name, trials in block['configs'].items():
            if name.startswith('_'):
                continue
            m = measured(trials)
            wall = median(t['wall_s'] for t in m)
            tokens = m[0].get('tokens')
            rows[name] = dict(wall_s=wall, spread_s=[min(t['wall_s'] for t in m), max(t['wall_s'] for t in m)],
                              tokens=tokens, ms_per_token=1e3 * wall / tokens if tokens else None,
                              peak_allocated_mib=max(t.get('peak_allocated', 0) for t in m) / 2**20,
                              **{k: median(t[k] for t in m) for k in ('autograd_forward_s', 'backward_s', 'optimizer_s')
                                 if k in m[0]})
        for name, base in PAIRS.items():
            if name in rows and base in rows:
                rows[name]['speedup_vs'] = dict(reference=base, ratio=rows[base]['wall_s'] / rows[name]['wall_s'])
        out[adapter] = rows
    return out


def steps(section):
    out = {}
    for name, block in section.items():
        per_run = []
        for run in block['runs']:
            records = run['steps']
            per_step = [sum(r['cpu'].values()) for r in records]
            per_run.append(dict(
                wall_s=run['wall_s'], prefill_cpu_ms=1e3 * run['prefill_cpu_s'], prefill_gpu_ms=1e3 * run['prefill_gpu_s'],
                step_ms=1e3 * median(per_step),
                cpu_ms={s: 1e3 * median(r['cpu'].get(s, 0.) for r in records) for s in SECTIONS},
                gpu_ms={s: 1e3 * median(r['gpu'].get(s, 0.) for r in records) for s in SECTIONS},
                # Host blocked at the per-step sync: the only time the GPU is ahead of the host.
                sync_share=sum(r['cpu']['sync'] for r in records) / sum(per_step),
                forward_cpu_over_gpu=median(r['cpu']['forward'] / r['gpu']['forward'] for r in records
                                            if r['gpu'].get('forward')) if any('forward' in r['gpu'] for r in records)
                else None))
        out[name] = dict(identical_to_batched_decode=block['identical_to_batched_decode'], steps=block['steps'],
                         row_steps=block['row_steps'], tokens=block['tokens'],
                         **{k: median(r[k] for r in per_run) for k in ('wall_s', 'step_ms', 'sync_share',
                                                                      'prefill_cpu_ms', 'prefill_gpu_ms')},
                         forward_cpu_over_gpu=per_run[-1]['forward_cpu_over_gpu'],
                         cpu_ms={s: median(r['cpu_ms'][s] for r in per_run) for s in SECTIONS},
                         gpu_ms={s: median(r['gpu_ms'][s] for r in per_run) for s in SECTIONS})
    return out


def ops(section, step_counts):
    out = {}
    for name, block in section.items():
        table = block['ops']
        calls = sum(o['count'] for o in table)
        views = sum(o['count'] for o in table if o['name'] in ('aten::as_strided', 'aten::view', 'aten::transpose',
                                                              'aten::reshape', 'aten::t', 'aten::expand',
                                                              'aten::slice', 'aten::select', 'aten::unsqueeze',
                                                              'aten::_unsafe_view', 'aten::alias', 'aten::squeeze'))
        sync = {o['name']: o['count'] for o in table if o['name'] in ('aten::_local_scalar_dense', 'aten::item',
                                                                       'aten::is_nonzero', 'aten::nonzero')}
        out[name] = dict(
            profiled_wall_s=block['profiled']['wall_s'], uninstrumented_wall_s=block['uninstrumented']['wall_s'],
            profiler_overhead=block['profiled']['wall_s'] / block['uninstrumented']['wall_s'],
            aten_calls=calls, view_calls=views, scalar_sync_calls=sync,
            steps=step_counts.get(name), top_by_count=[(o['name'], o['count']) for o in
                                                       sorted(table, key=lambda o: -o['count'])[:12]],
            # Legacy per-op "device" time is the GPU-timeline span between CUDA events around each op: it includes
            # GPU idle while the host launches, so view ops with no kernel get large values. Not kernel time.
            view_op_device_ms=sum(o['self_device_us'] for o in table if o['name'] in ('aten::as_strided',
                                                                                     'aten::transpose',
                                                                                     'aten::reshape')) / 1e3,
            total_self_device_ms=sum(o['self_device_us'] for o in table) / 1e3)
    return out


def matrix(section):
    rows = []
    for cell in section['cells']:
        if cell.get('skipped'):
            rows.append(dict({k: cell[k] for k in ('size', 'length', 'cap', 'prefill', 'stop')}, skipped=True))
            continue
        t = cell['trials']
        wall = median(x['wall_s'] for x in t)
        steps, row_steps, tokens = t[0]['steps'], t[0]['row_steps'], median(x['tokens'] for x in t)
        rows.append(dict({k: cell[k] for k in ('size', 'length', 'cap', 'prefill', 'stop')}, wall_s=wall,
                         spread=[min(x['wall_s'] for x in t), max(x['wall_s'] for x in t)], steps=steps,
                         ms_per_step=1e3 * wall / steps, tokens=tokens, tokens_per_s=tokens / wall,
                         occupancy=row_steps / (steps * cell['size']), prefill_tokens=t[0]['prefill_tokens']))
    return dict(prompt_lengths=section['prompt_lengths'], cells=rows)


def synchronization(section):
    """Controlled synchronization experiments: stack dispatch vs eager span vs graph replay, sampler block,
    deferred host synchronization."""
    out = dict(round_trip_ms=section['round_trip_ms'], prompt_tokens=section['prompt_tokens'], stack={})
    for name, r in section['stack'].items():
        if isinstance(r, str):
            out['stack'][name] = r
            continue
        out['stack'][name] = dict(host_ms=r['host_ms'], eager_gpu_ms=r['eager_gpu_ms'],
                                  forward_wall_ms=r['forward_wall_ms'],
                                  packed_valid=r['packed_attempt']['valid'],
                                  packed_host_over_sleep_max=max(r['packed_attempt']['host_over_sleep']))
    out['graph_replay'] = {}
    for name, r in section.get('graph_replay', {}).items():
        if r.get('captured'):
            r = dict(r, launch_overhead_share=1 - r['replay_gpu_ms'] / r['eager_forward_ms'],
                     forward_speedup_ceiling=r['eager_forward_ms'] / r['replay_gpu_ms'])
        out['graph_replay'][name] = r
    out['select'] = section['select']
    out['deferred'] = {}
    for name, r in section['deferred'].items():
        if isinstance(r, str):
            out['deferred'][name] = r
            continue
        w = r['wall_s']
        out['deferred'][name] = dict(r, per_step_saving_ms=1e3 * (w['per_step_sync'] - w['deferred_sync']) / r['steps'],
                                     saving_share=1 - w['deferred_sync'] / w['per_step_sync'],
                                     single_draw_further_share=1 - w['deferred_single_draw'] / w['deferred_sync'])
    return out


def board(path):
    samples = []
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        try:
            samples.append((datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc),
                            int(parts[1]), int(parts[4]), *parts[5:8]))
        except (ValueError, IndexError):
            continue
    if not samples:
        return None
    util = [s[2] for s in samples]
    out = dict(samples=len(samples), mean_utilization=sum(util) / len(util), median_utilization=median(util),
               max_used_mib=max(s[1] for s in samples),
               histogram=dict(sorted(Counter(u // 10 * 10 for u in util).items())))
    if len(samples[0]) > 3:  # pstate, power draw (W), temperature (C) columns (Phase 8A v2 monitor)
        watts = [float(s[4]) for s in samples if s[4].replace('.', '', 1).isdigit() and float(s[4]) < 500]
        temps = [int(s[5]) for s in samples if s[5].isdigit()]
        out.update(pstates=dict(Counter(s[3] for s in samples)),
                   power_w=dict(median=median(watts), max=max(watts)) if watts else None,
                   temperature_c=dict(median=median(temps), max=max(temps)) if temps else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads((args.runs / 'profile/profile.json').read_text(encoding='utf-8'))
    s = {k: v['result'] for k, v in profile['sections'].items()}
    summary = dict(version=profile['version'], environment=s.get('env'),
                   section_seconds={k: v['seconds'] for k, v in profile['sections'].items()})
    if 'bench' in s:
        summary['bench'] = bench(s['bench'])
    if 'steps' in s:
        summary['steps'] = steps(s['steps'])
    if 'ops' in s:
        counts = defaultdict(lambda: None)
        summary['ops'] = ops(s['ops'], counts)
    if 'matrix' in s:
        summary['matrix'] = matrix(s['matrix'])
    if 'sync' in s:
        summary['sync'] = synchronization(s['sync'])
    if 'graph' in s:
        summary['graph'] = s['graph']
    if (args.runs / 'board.csv').exists():
        summary['board'] = board(args.runs / 'board.csv')
    args.out.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k in ('environment', 'section_seconds', 'board')}, indent=1))


if __name__ == '__main__':
    main()
