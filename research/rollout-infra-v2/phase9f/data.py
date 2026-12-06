"""Phase 9F data preparation (CPU, read-only): Phase 9E formal decode steps with reconstructed per-row lengths,
the development decode grid, and prefill observations (PLAN.md sections A and B).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
FORMAL = V2 / 'phase9e/evidence/phase9e-local-001/qualify/perf'
DEV = V2 / 'phase9e/evidence/dev-0ede8e5/dev/dev.json'
BLOCK = 16
FAMILY = dict(sampled_bursty='bursty', sampled_steady_4='steady_4', pressure_sampled='pressure',
              forced_uniform='uniform')


def prompt_lengths():
    bench = json.loads((V2 / 'phase9a/benchmark.json').read_text(encoding='utf-8'))
    pressure = json.loads((V2 / 'phase9b/pressure.json').read_text(encoding='utf-8'))
    out = {r['rid']: len(r['prompt_ids']) for r in bench['sampled'] + bench['forced'] + pressure['requests']}
    return out


def features(lens):
    w, s, m = len(lens), sum(lens), max(lens)
    return dict(w=w, S=s, M=m, N=sum(-(-t // BLOCK) for t in lens), W=w * m, het=w * m - s)


def load_runs():
    return [json.loads(f.read_text(encoding='utf-8')) for f in sorted(FORMAL.glob('*.json'))]


def reconstruct(run, plen):
    """Decode steps with per-row lengths, kept only if width, window, kv_tokens and allocated blocks all match."""
    steps, rejected = [], dict(width=0, window=0, kv_tokens=0, blocks=0)
    times = run['token_times']
    for k, it in enumerate(run['iterations']):
        if not it.get('width'):
            continue
        t = it['start'] + it.get('prefill_s', 0.) + it.get('plan_s', 0.)
        lens = []
        for rid, ts in times.items():
            g = sum(1 for x in ts if x <= t)
            if 1 <= g < len(ts):
                lens.append(plen[rid] + g)
        checks = dict(width=len(lens) == it['width'],
                      window=bool(lens) and max(lens) == it['window'],
                      kv_tokens=sum(lens) - len(lens) == it['kv_tokens'],
                      blocks=sum(-(-x // BLOCK) for x in lens) == it['allocated_blocks'])
        failed = [c for c, ok in checks.items() if not ok]
        if failed:
            rejected[failed[0]] += 1
            continue
        steps.append(dict(trace=run['trace'], arm=run['arm'], rep=str(run['rep']), kind=run['kind'],
                          family=FAMILY[run['trace']], iteration=k, d=it['decode_s'], lens=sorted(lens, reverse=True),
                          **features(lens)))
    total = sum(len(v) for v in times.values())
    return steps, dict(decode_steps=sum(1 for it in run['iterations'] if it.get('width')), kept=len(steps),
                       rejected=rejected, tokens_match=total == run['summary']['output_tokens'])


def formal_steps():
    plen = prompt_lengths()
    steps, report = [], {}
    for run in load_runs():
        s, r = reconstruct(run, plen)
        steps += s
        report[f'{run["trace"]}/{run["arm"]}/{run["rep"]}'] = r
    return steps, report


def prefill_observations():
    """(k prefills, sum of prompt tokens, seconds) for every iteration that ran prefills (A1 and K1 separately)."""
    out = []
    for run in load_runs():
        firsts = sorted(ts[0] for ts in run['token_times'].values() if ts)
        for it in run['iterations']:
            if it.get('prefill_tokens'):
                lo, hi = it['start'], it['start'] + it['prefill_s']
                k = sum(1 for x in firsts if lo < x <= hi + 1e-9)
                out.append(dict(arm=run['arm'], trace=run['trace'], k=k, tokens=it['prefill_tokens'], s=it['prefill_s']))
    return out


def residual_per_iteration():
    vals = []
    for run in load_runs():
        t = run['timing']
        vals.append((run['summary']['makespan_s'] - t['decode_s'] - t['prefill_s'] - t['sleep_s'])
                    / len(run['iterations']))
    vals.sort()
    return vals[len(vals) // 2]


def dev_grid():
    """The 20 development decode shapes with exact lengths (frozen definitions of phase9e/dev_gpu.section_decode)."""
    shapes = [(f'uniform w{w} x {t}', [t] * w) for w in (1, 8, 16, 32) for t in (64, 256, 448)]
    shapes += [(f'hetero w{w}', [448] + [16 + (37 * k) % 49 for k in range(w - 1)]) for w in (8, 32)]
    recorded = json.loads((V2 / 'phase9e/shapes.json').read_text(encoding='utf-8'))['traces']
    for name, t in recorded.items():
        shapes += [(f'{name}#{i}', t['sample'][i]) for i in (6, 11)]
    rows = {r['shape']: r for r in json.loads(DEV.read_text(encoding='utf-8'))['sections']['decode']['result']['shapes']}
    out = []
    for name, lens in shapes:
        r = rows[name]
        if r['width'] != len(lens) or r['max_len'] != max(lens) or r['sum_len'] != sum(lens):
            raise ValueError(f'dev shape mismatch {name}')
        for arm in ('A1', 'K1'):
            out.append(dict(trace=name, arm=arm, family='dev', d=r['host_ms'][arm] / 1e3, lens=lens, **features(lens)))
    return out
