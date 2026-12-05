"""Summarize the Phase 8A Nsight Systems capture (CPU only, standard library).

Every kernel is attributed to the host NVTX ranges that were open when its launch call ran (CUDA runtime/driver
correlation IDs), not to wall-clock windows, so the attribution is exact for launches. Per case it reports wall
time, kernel count, summed kernel time, the GPU-busy share (union of kernel intervals over the case's wall
time) and kernel categories; per decode step (select -> next select) and per section it reports host time,
launches and kernel time. Tracing adds host cost per launch, so these are attribution numbers; throughput comes
from the uninstrumented sections of profile.json.

Usage: python nsys_analyze.py phase8a.sqlite --out nsys_summary.json
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
from statistics import median

CATEGORIES = (
    ('attention', re.compile(r'fmha|flash|[Aa]ttention')),
    ('gemm_gemv', re.compile(r'gemv|gemm|sgemm|cutlass::Kernel2|magma')),
    ('softmax', re.compile(r'softmax|log_softmax|logsumexp')),
    ('sampling', re.compile(r'multinomial|distribution|exponential|cub::|DeviceScan|renormRows|cumsum|argmax')),
    ('reduce', re.compile(r'reduce_kernel')),
    ('copy_cat_index', re.compile(r'CatArrayBatchedCopy|direct_copy|copy_kernel|index|gather|scatter|masked_fill')),
    ('elementwise', re.compile(r'elementwise|vectorized|unrolled')),
)
SECTIONS = ('prefill', 'select', 'capture', 'sync', 'host', 'compact', 'forward')
LAUNCH = re.compile(r'^(cudaLaunchKernel|cuLaunchKernel|cudaLaunchKernelExC|cuLaunchKernelEx)')


def category(name):
    for label, pattern in CATEGORIES:
        if pattern.search(name):
            return label
    return 'other'


def union(intervals):
    total, end = 0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def load(path):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    strings = dict(db.execute('SELECT id, value FROM StringIds'))
    ranges = [(s, e, text if text is not None else strings.get(tid, ''))
              for s, e, text, tid in db.execute(
                  'SELECT start, end, text, textId FROM NVTX_EVENTS WHERE eventType = 59 AND end IS NOT NULL')]
    api = {}
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME',):
        for s, e, corr, nid in db.execute(f'SELECT start, end, correlationId, nameId FROM {table}'):
            api[corr] = (s, e, strings.get(nid, ''))
    kernels = [(s, e, corr, strings.get(n, '')) for s, e, corr, n in db.execute(
        'SELECT start, end, correlationId, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL')]
    memcpy = [(s, e, corr, kind, size) for s, e, corr, kind, size in db.execute(
        'SELECT start, end, correlationId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY')]
    return ranges, api, kernels, memcpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ranges, api, kernels, memcpy = load(args.sqlite)
    cases = sorted((s, e, t[5:]) for s, e, t in ranges if t.startswith('case/'))
    inner = sorted((s, e, t) for s, e, t in ranges if t in SECTIONS)
    inner_starts = [s for s, _, _ in inner]
    case_starts = [s for s, _, _ in cases]

    def enclosing(at, spans, starts):
        k = bisect_right(starts, at) - 1
        while k >= 0:
            s, e, t = spans[k]
            if s <= at <= e:
                return k
            if at - s > 60e9:
                return None
            k -= 1
        return None

    per_case = defaultdict(lambda: dict(kernels=[], launches=0, launch_ns=0, d2h=0, d2h_ns=0))
    per_section = defaultdict(lambda: defaultdict(lambda: dict(kernel_ns=0, kernels=0)))
    by_category = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    top = defaultdict(lambda: [0, 0])
    for s, e, corr, name in kernels:
        launch = api.get(corr)
        at = launch[0] if launch else s
        c = enclosing(at, cases, case_starts)
        case = cases[c][2] if c is not None else '(outside cases)'
        per_case[case]['kernels'].append((s, e))
        cat = category(name)
        by_category[case][cat][0] += 1
        by_category[case][cat][1] += e - s
        top[name][0] += 1
        top[name][1] += e - s
        k = enclosing(at, inner, inner_starts)
        if k is not None:
            slot = per_section[case][(inner[k][2], k)]
            slot['kernel_ns'] += e - s
            slot['kernels'] += 1
    for corr, (s, e, name) in api.items():
        if LAUNCH.match(name):
            c = enclosing(s, cases, case_starts)
            case = cases[c][2] if c is not None else '(outside cases)'
            per_case[case]['launches'] += 1
            per_case[case]['launch_ns'] += e - s
    for s, e, corr, kind, size in memcpy:
        if kind == 2:  # device to host: a host-visible result, the synchronization points of the decode loop
            launch = api.get(corr)
            c = enclosing(launch[0] if launch else s, cases, case_starts)
            case = cases[c][2] if c is not None else '(outside cases)'
            per_case[case]['d2h'] += 1
            per_case[case]['d2h_ns'] += e - s
    summary = dict(source=args.sqlite.name, cases={})
    for s, e, name in cases:
        block = per_case[name]
        wall = e - s
        kernel_ns = sum(b - a for a, b in block['kernels'])
        busy = union([(max(a, s), min(b, e)) for a, b in block['kernels'] if b > s and a < e])
        out = dict(wall_ms=wall / 1e6, kernels=len(block['kernels']), kernel_ms=kernel_ns / 1e6,
                   gpu_busy_share=busy / wall, launches=block['launches'], launch_api_ms=block['launch_ns'] / 1e6,
                   d2h_copies=block['d2h'],
                   categories={k: dict(kernels=v[0], ms=v[1] / 1e6, share=v[1] / kernel_ns if kernel_ns else 0)
                               for k, v in sorted(by_category[name].items(), key=lambda kv: -kv[1][1])})
        # Sections and decode steps inside this case.
        spans = [(i, t) for i, (a, b, t) in enumerate(inner) if s <= a and b <= e]
        if spans:
            sec = defaultdict(lambda: dict(instances=0, host_ns=[], kernel_ns=0, kernels=0))
            for i, t in spans:
                a, b, _ = inner[i]
                slot = per_section[name].get((t, i), dict(kernel_ns=0, kernels=0))
                sec[t]['instances'] += 1
                sec[t]['host_ns'].append(b - a)
                sec[t]['kernel_ns'] += slot['kernel_ns']
                sec[t]['kernels'] += slot['kernels']
            out['sections'] = {t: dict(instances=v['instances'], host_ms_median=median(v['host_ns']) / 1e6,
                                       host_ms_total=sum(v['host_ns']) / 1e6, kernel_ms_total=v['kernel_ns'] / 1e6,
                                       kernels_per_instance=v['kernels'] / v['instances'],
                                       kernel_ms_per_instance=v['kernel_ns'] / v['instances'] / 1e6)
                               for t, v in sec.items()}
            selects = [inner[i][0] for i, t in spans if t == 'select']
            bounds = selects + [e]
            steps = []
            for a, b in zip(bounds, bounds[1:]):
                ks = [(x, y) for x, y in block['kernels'] if a <= x < b]
                steps.append(dict(wall_ns=b - a, kernel_ns=sum(y - x for x, y in ks), kernels=len(ks)))
            if steps:
                out['decode_steps'] = dict(
                    steps=len(steps), wall_ms_median=median(x['wall_ns'] for x in steps) / 1e6,
                    kernel_ms_median=median(x['kernel_ns'] for x in steps) / 1e6,
                    kernels_median=median(x['kernels'] for x in steps),
                    gpu_busy_share_median=median(x['kernel_ns'] / x['wall_ns'] for x in steps))
        summary['cases'][name] = out
    launch_calls = sorted((e - s) for s, e, n in api.values() if LAUNCH.match(n))
    summary['launch_api_us'] = dict(calls=len(launch_calls), median=launch_calls[len(launch_calls) // 2] / 1e3,
                                    p90=launch_calls[int(.9 * len(launch_calls))] / 1e3) if launch_calls else None
    total = sum(v[1] for v in top.values())
    summary['top_kernels'] = [dict(name=n[:160], category=category(n), instances=v[0], ms=v[1] / 1e6,
                                   share=v[1] / total) for n, v in sorted(top.items(), key=lambda kv: -kv[1][1])[:20]]
    args.out.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    for name, c in summary['cases'].items():
        print(f"{name:28s} wall {c['wall_ms']:8.1f} ms  kernels {c['kernels']:6d}  kernel {c['kernel_ms']:7.1f} ms  "
              f"busy {c['gpu_busy_share']:.2f}")


if __name__ == '__main__':
    main()
