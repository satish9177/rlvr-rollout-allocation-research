"""Phase 9E checkpoint-1 development on the local GPU (never formal evidence; development namespace).

Sections (each checks the remaining process budget and the thermal stop before starting):
  kernel   Triton compile and first-launch cost; PTX instruction report (no mma / tf32); the synthetic suite on the
           GPU: K1 and A1 against the FP64 oracle under the frozen per-(row, head) gate, K1 against A1; poisoned
           unused / future positions (1e3, NaN, inf) bitwise; page reuse; extreme logits (diagnostic).
  k0       feasibility of jagged SDPA in FP32 on this GPU and torch: each SDPA backend and GQA mode separately;
           exceptions are recorded verbatim, nothing is forced.
  micro    one attention layer (pool 256 x 16, Qwen3 heads): per-step metadata host time; per layer the unchanged
           cache write, A1 gather, A1 attention (repeat_kv + masked SDPA), K1 kernel, K0 (if feasible) by CUDA events,
           and the complete call's synchronized host time; peak memory. Shapes: widths 1/4/8/16/32 x windows
           64/256/448, heterogeneous mixes, and the recorded Phase 9C C0 decode steps (shapes.json).
  decode   complete 28-layer decode forwards of the real model (v024 adapter) through A1 (phase9b PagedLayer) and K1
           (VarlenLayer) over the same pool, alternating per repetition: synchronized host latency, CUDA-event
           latency, peak allocated / reserved.
  cooling  idle cooling curve after the sustained sections (sets the formal cooling rule).
  v1diag   (added after the first development run) every decode attention call of the smoke validation run
           compared K1/FP64, A1/FP64 and K1/A1, to attribute the smoke's V1 (K1 vs A1) failure.

Usage: python dev_gpu.py --model MODEL --out OUT [--sections kernel,k0,micro,decode,cooling] [--budget-s 300]
"""

import argparse
import json
import os
from pathlib import Path
import sys
from statistics import median
from time import monotonic, perf_counter

import torch

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(V2 / 'phase9b'),
                str(V2 / 'phase9c'), str(HERE)]
import board  # noqa: E402
import cases  # noqa: E402
import oracle  # noqa: E402
import varlen  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = 'cuda'
QWEN3 = cases.QWEN3


def write(path, obj):
    path.write_text(json.dumps(obj, indent=1, default=str) + '\n', encoding='utf-8')


def sync():
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------------------------- kernel

def section_kernel():
    out = {}
    c = cases.make('compile', [33, 300], seed=31, device=DEV)
    sync()
    tick = perf_counter()
    varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
    sync()
    out['first_launch_s'] = perf_counter() - tick
    tick = perf_counter()
    varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
    sync()
    out['second_launch_s'] = perf_counter() - tick
    out['ptx'] = varlen.ptx_report(varlen.k1_attention.last)
    rows = []
    for c in cases.suite(device=DEV, large=True):
        truth = oracle.oracle(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
        k1 = varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
        a1 = varlen.a1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
        row = dict(case=c['name'], k1_vs_fp64=oracle.errors(k1, truth), a1_vs_fp64=oracle.errors(a1, truth),
                   k1_vs_a1=oracle.errors(k1, a1))
        if c['keys'].shape[0] <= 1024:
            row['poison_bitwise'] = {str(v): bool(torch.equal(k1, varlen.k1_attention(
                **{k: cases.poisoned(c, v)[k] for k in ('q', 'keys', 'values', 'tables', 'lens', 'scale')})))
                for v in (1e3, float('nan'), float('inf'))}
        rows.append(row)
    out['suite'] = rows
    first, second = cases.reuse_sequence(device=DEV)
    out['reuse'] = [oracle.errors(varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'],
                                                      c['scale']),
                                  oracle.oracle(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale']))
                    for c in (first, second)]
    c = cases.extreme(device=DEV)
    truth = oracle.oracle(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
    out['extreme_diagnostic'] = dict(
        k1=oracle.errors(varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale']),
                         truth),
        a1=oracle.errors(varlen.a1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale']),
                         truth))
    out['passed'] = (all(r['k1_vs_fp64']['passed'] and r['k1_vs_a1']['passed'] for r in rows)
                     and all(all(r.get('poison_bitwise', {}).values()) for r in rows)
                     and all(e['passed'] for e in out['reuse']))
    out['a1_passed'] = all(r['a1_vs_fp64']['passed'] for r in rows)
    return out


# ---------------------------------------------------------------------------------------------- k0

def section_k0():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    c = cases.make('k0', [1, 17, 33, 300], seed=32, device=DEV)
    truth = oracle.oracle(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
    out = {}
    backends = dict(default=None, math=SDPBackend.MATH, efficient=SDPBackend.EFFICIENT_ATTENTION,
                    flash=SDPBackend.FLASH_ATTENTION, cudnn=SDPBackend.CUDNN_ATTENTION)
    for name, backend in backends.items():
        for gqa in ('enable', 'repeat'):
            key = f'{name}/{gqa}'
            try:
                if backend is None:
                    got = varlen.k0_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'],
                                              gqa=gqa)
                else:
                    with sdpa_kernel([backend]):
                        got = varlen.k0_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'],
                                                  c['scale'], gqa=gqa)
                sync()
                e = oracle.errors(got, truth)
                out[key] = dict(ok=True, dtype=str(got.dtype), passed=e['passed'], worst=e['worst_fraction_of_bound'])
            except Exception as exc:
                out[key] = dict(ok=False, error=f'{type(exc).__name__}: {str(exc)[:400]}')
    working = [k for k, v in out.items() if v.get('ok') and v.get('passed')]
    return dict(results=out, feasible=bool(working), working=working,
                selected=('default/enable' if 'default/enable' in working else
                          'default/repeat' if 'default/repeat' in working else None))


# ---------------------------------------------------------------------------------------------- micro

def micro_shapes():
    out = [(f'uniform w{w} x {t}', [t] * w) for w in (1, 4, 8, 16, 32) for t in (64, 256, 448)]
    out += [(f'hetero w{w}', [448] + [16 + (37 * k) % 49 for k in range(w - 1)]) for w in (4, 8, 16, 32)]
    shapes = json.loads((HERE / 'shapes.json').read_text(encoding='utf-8'))
    for name, t in shapes['traces'].items():
        out += [(f'{name}#{i}', lens) for i, lens in enumerate(t['sample'])]
    return out


def tables_for(lens, blocks=256, seed=0):
    """Per-row page lists over a 256-block pool (pages may repeat across rows when the shape exceeds the pool:
    timing only, never numerics)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(blocks, generator=g).tolist()
    out, k = [], 0
    for n in lens:
        need = -(-n // 16)
        out.append([perm[(k + i) % blocks] for i in range(need)])
        k += need
    return out


def events(n):
    return [torch.cuda.Event(enable_timing=True) for _ in range(n)]


def section_micro(k0_mode, reps=15, warm=3):
    from paged_engine import PagedLayer
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    hq, hkv, dim = QWEN3
    g = torch.Generator(device=DEV).manual_seed(33)
    keys = torch.randn((256, 16, hkv, dim), device=DEV, generator=g)
    values = torch.randn((256, 16, hkv, dim), device=DEV, generator=g)
    layer = PagedLayer(keys, values)
    module = varlen._Module(hq // hkv)
    scale = dim ** -0.5
    rows = []
    for name, lens in micro_shapes():
        if board.too_hot():
            rows.append(dict(shape=name, skipped='thermal stop'))
            break
        tables = tables_for(lens)
        positions = [n - 1 for n in lens]
        w = len(lens)
        q = torch.randn((w, hq, dim), device=DEV, generator=g)
        new_k = torch.randn((w, hkv, 1, dim), device=DEV, generator=g)
        new_v = torch.randn((w, hkv, 1, dim), device=DEV, generator=g)

        def meta_a1():
            window = max(positions) + 1
            blocks = -(-window // 16)
            table = torch.tensor([t[:blocks] + [t[0]] * (blocks - len(t[:blocks])) for t in tables], device=DEV)
            position = torch.tensor(positions, device=DEV)
            slots = table.gather(1, (position // 16).unsqueeze(1)).squeeze(1) * 16 + position % 16
            mask = (torch.arange(window, device=DEV).unsqueeze(0) <= position.unsqueeze(1)).view(w, 1, 1, window)
            return table, slots, window, mask

        def meta_k1():
            need = [-(-(p + 1) // 16) for p in positions]
            widest = max(need)
            table = torch.tensor([t[:n] + [t[0]] * (widest - n) for t, n in zip(tables, need)], device=DEV,
                                 dtype=torch.int32)
            position = torch.tensor(positions, device=DEV)
            slots = table.gather(1, (position // 16).unsqueeze(1)).to(torch.int64).squeeze(1) * 16 + position % 16
            return table, slots, (position + 1).to(torch.int32)

        def run_a1(m):
            table, slots, window, mask = m
            layer.slots, layer.table, layer.window = slots, table, window
            e = events(4)
            e[0].record()
            layer.flat_keys[slots] = new_k[:, :, 0]
            layer.flat_values[slots] = new_v[:, :, 0]
            e[1].record()
            width, blocks = table.shape
            kk = keys.index_select(0, table.view(-1)).view(width, blocks * 16, hkv, dim)[:, :window].transpose(1, 2)
            vv = values.index_select(0, table.view(-1)).view(width, blocks * 16, hkv, dim)[:, :window].transpose(1, 2)
            e[2].record()
            sdpa_attention_forward(module, q.unsqueeze(2), kk, vv, mask, dropout=0.0, scaling=scale)
            e[3].record()
            return e

        def run_k1(m):
            table, slots, lens_t = m
            e = events(4)
            e[0].record()
            layer.flat_keys[slots] = new_k[:, :, 0]
            layer.flat_values[slots] = new_v[:, :, 0]
            e[1].record()
            e[2].record()
            varlen.k1_attention(q, keys, values, table, lens_t, scale)
            e[3].record()
            return e

        def run_k0(m):
            table, slots, lens_t = m
            meta = varlen.flat_slots(table, lens_t)
            e = events(4)
            e[0].record()
            layer.flat_keys[slots] = new_k[:, :, 0]
            layer.flat_values[slots] = new_v[:, :, 0]
            e[1].record()
            e[2].record()
            varlen.k0_attention(q, keys, values, table, lens_t, scale, meta=meta, gqa=k0_mode)
            e[3].record()
            return e

        arms = dict(A1=(meta_a1, run_a1), K1=(meta_k1, run_k1))
        if k0_mode:
            arms['K0'] = (meta_k1, run_k0)
        row = dict(shape=name, width=w, max_len=max(lens), sum_len=sum(lens), padded=w * max(lens), arms={})
        for arm, (meta, fn) in arms.items():
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            m_host, call_host, write, gather, attend = [], [], [], [], []
            for i in range(warm + reps):
                sync()
                tick = perf_counter()
                m = meta()
                sync()
                m_s = perf_counter() - tick
                tick = perf_counter()
                e = fn(m)
                sync()
                c_s = perf_counter() - tick
                if i >= warm:
                    m_host.append(m_s)
                    call_host.append(c_s)
                    write.append(e[0].elapsed_time(e[1]) / 1e3)
                    gather.append(e[1].elapsed_time(e[2]) / 1e3)
                    attend.append(e[2].elapsed_time(e[3]) / 1e3)
            row['arms'][arm] = dict(metadata_host_ms=1e3 * median(m_host), call_host_ms=1e3 * median(call_host),
                                    write_gpu_ms=1e3 * median(write), gather_gpu_ms=1e3 * median(gather),
                                    attention_gpu_ms=1e3 * median(attend),
                                    peak_extra_mib=(torch.cuda.max_memory_allocated() - base) / 2 ** 20)
        rows.append(row)
    return dict(shapes=rows, reps=reps, warmup=warm)


# ---------------------------------------------------------------------------------------------- decode

def section_decode(ctx, reps=8, warm=2):
    import paged_engine
    import varlen_engine
    eng = varlen_engine.VarlenEngine(ctx.model, 256, ctx.eos, ctx.pad, kernel='k1')
    a1_layers = [paged_engine.PagedLayer(k, v, None) for k, v in zip(eng.keys, eng.values)]
    a1_cache = paged_engine.Cache(layers=a1_layers)
    k1_layers, k1_cache = eng.layers, eng.cache
    g = torch.Generator(device=DEV).manual_seed(34)
    with torch.inference_mode():
        for t in eng.keys + eng.values:
            t.normal_(generator=g)
    shapes = [(f'uniform w{w} x {t}', [t] * w) for w in (1, 8, 16, 32) for t in (64, 256, 448)]
    shapes += [(f'hetero w{w}', [448] + [16 + (37 * k) % 49 for k in range(w - 1)]) for w in (8, 32)]
    recorded = json.loads((HERE / 'shapes.json').read_text(encoding='utf-8'))['traces']
    for name, t in recorded.items():
        shapes += [(f'{name}#{i}', t['sample'][i]) for i in (6, 11)]
    rows = []
    for name, lens in shapes:
        if board.too_hot():
            rows.append(dict(shape=name, skipped='thermal stop'))
            break
        tables = tables_for(lens)
        positions = [n - 1 for n in lens]
        tokens = [int(x) for x in torch.randint(10, 1000, (len(lens),), generator=torch.Generator().manual_seed(1))]
        times = dict(A1=[], K1=[])
        gpu = dict(A1=[], K1=[])
        peak = {}
        for i in range(warm + reps):
            for arm in (('A1', 'K1') if i % 2 == 0 else ('K1', 'A1')):
                if arm == 'A1':
                    eng.layers, eng.cache = a1_layers, a1_cache
                    fn = paged_engine.PagedEngine._decode
                else:
                    eng.layers, eng.cache = k1_layers, k1_cache
                    fn = varlen_engine.VarlenEngine._decode
                torch.cuda.reset_peak_memory_stats()
                e0, e1 = events(2)
                sync()
                tick = perf_counter()
                e0.record()
                with torch.inference_mode():
                    fn(eng, tokens, positions, tables)
                e1.record()
                sync()
                if i >= warm:
                    times[arm].append(perf_counter() - tick)
                    gpu[arm].append(e0.elapsed_time(e1) / 1e3)
                    peak[arm] = dict(allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                                     reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30)
        rows.append(dict(shape=name, width=len(lens), max_len=max(lens), sum_len=sum(lens),
                         host_ms={a: 1e3 * median(v) for a, v in times.items()},
                         event_ms={a: 1e3 * median(v) for a, v in gpu.items()}, peak=peak,
                         k1_over_a1=median(times['K1']) / median(times['A1'])))
    eng.layers, eng.cache = k1_layers, k1_cache
    del eng
    torch.cuda.empty_cache()
    return dict(shapes=rows, reps=reps, warmup=warm, note='pages may repeat across rows (timing only)')


def section_v1diag(ctx):
    """Development diagnostic for the smoke's V1 (K1 vs A1) failure: on the smoke validation run (the first 4 Phase
    9A validation requests, staggered, K1 engine), every decode attention call is compared three ways under the
    per-(row, head) bound: K1 vs FP64, A1 vs FP64 (A1 = the real Phase 9B PagedLayer + sdpa path on the same
    inputs), K1 vs A1. Never formal evidence; the smoke's gate result is not changed by it."""
    import qualify_chunked as qc
    import varlen_engine
    qc.SMOKE = True
    nine_a, _ = qc.validation_requests(ctx)
    calls = []

    def probe(layer, q, keys, values, tables, lens, scale, out):
        a1 = varlen.a1_attention(q, keys, values, tables, lens, scale)
        truth = oracle.oracle(q, keys, values, tables, lens, scale)
        e_k, e_a, e_ka = oracle.errors(out, truth), oracle.errors(a1, truth), oracle.errors(out, a1)
        calls.append(dict(layer=layer, rows=int(q.shape[0]), max_len=int(lens.max()),
                          k1_fp64=e_k['worst_fraction_of_bound'], a1_fp64=e_a['worst_fraction_of_bound'],
                          k1_a1=e_ka['worst_fraction_of_bound'], k1_fp64_abs=e_k['max_abs'],
                          a1_fp64_abs=e_a['max_abs'], k1_a1_abs=e_ka['max_abs'],
                          ref_max=e_k['max_ref_magnitude']))
    eng = varlen_engine.VarlenEngine(ctx.model, 256, ctx.eos, ctx.pad, kernel='k1')
    eng.probe = probe
    import blocks as B
    eng.run(qc.jobs_of(nine_a), B.PagedConfig('reservation', total_blocks=256, max_active=4), clock='iteration')
    del eng
    torch.cuda.empty_cache()
    over = [c for c in calls if c['k1_a1'] > 1.]

    def stat(key):
        v = sorted(c[key] for c in calls)
        return dict(max=v[-1], p99=v[int(.99 * (len(v) - 1))], median=v[len(v) // 2], over_bound=sum(x > 1. for x in v))
    return dict(calls=len(calls), k1_fp64=stat('k1_fp64'), a1_fp64=stat('a1_fp64'), k1_a1=stat('k1_a1'),
                k1_closer_to_fp64=sum(c['k1_fp64_abs'] <= c['a1_fp64_abs'] for c in calls),
                k1_a1_over_bound=over, by_layer_max={l: max(c['k1_a1'] for c in calls if c['layer'] == l)
                                                     for l in sorted({c['layer'] for c in calls})})


def section_cooling(seconds=40):
    curve = []
    start = monotonic()
    while monotonic() - start < seconds:
        curve.append(dict(t=monotonic() - start, **board.read()))
        torch.cuda.synchronize()
        import time
        time.sleep(1.)
    return dict(curve=curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sections', default='kernel,k0,micro,decode,cooling')   # v1diag on request
    parser.add_argument('--budget-s', type=float, default=300.)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    report = dict(version='phase9e-dev-v1', torch=torch.__version__, cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(0), tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,
                                                                  cudnn=torch.backends.cudnn.allow_tf32),
                  triton=__import__('triton').__version__, triton_cache=os.environ.get('TRITON_CACHE_DIR'),
                  board_start=board.read(), sections={})
    ctx = None
    k0_mode = None
    for name in args.sections.split(','):
        remaining = args.budget_s - (monotonic() - started)
        if remaining < 20 or board.too_hot():
            report['sections'][name] = dict(skipped=f'budget {remaining:.0f} s or thermal stop', board=board.read())
            continue
        tick = monotonic()
        before = board.read()
        if name == 'kernel':
            result = section_kernel()
        elif name == 'k0':
            result = section_k0()
            k0_mode = (result['selected'] or '/').split('/')[1] or None
        elif name == 'micro':
            result = section_micro(k0_mode)
        elif name in ('decode', 'v1diag'):
            if ctx is None:
                import importlib.util
                spec = importlib.util.spec_from_file_location('qualify9a', V2 / 'phase9a' / 'qualify.py')
                q9a = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(q9a)
                args.bench = args.workload = V2 / 'phase9a' / 'benchmark.json'
                if name == 'v1diag':
                    import qualify_chunked as qc
                    ctx = qc.Context(args)
                else:
                    ctx = q9a.Context(args)
            result = section_decode(ctx) if name == 'decode' else section_v1diag(ctx)
        elif name == 'cooling':
            result = section_cooling()
        report['sections'][name] = dict(result=result, seconds=monotonic() - tick, board_before=before,
                                        board_after=board.read(), peak_reserved_gib=torch.cuda.max_memory_reserved()
                                        / 2 ** 30)
        write(args.out / 'dev.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    write(args.out / 'dev.json', report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
