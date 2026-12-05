"""Phase 8A GPU profiling harness (local RTX 5050, development prompts only, no training campaign).

Sections, in one process, each with its own time budget:
  env        profiler availability: Kineto/CUPTI device activity, legacy CUDA-event op profiler, NVTX, CUDA graphs,
             Triton; device copy bandwidth, FP32 GEMM rate and the model's per-token weight traffic.
  bench      uninstrumented timing (CUDA events + wall clock, warmup then three trials) of the qualified paths:
             historical serial decoding, batched B = 1 / 4 shared / 8 separate, singleton teacher, qualification,
             one forward/backward/AdamW step with synthetic advantages (discarded), publication.
  steps      instrumented step decomposition (phase8a/instrumented.py), checked bit for bit against batched.decode.
  ops        legacy autograd profiler with per-operator CUDA-event timing (CUPTI is unavailable under WSL2 here),
             plus a Kineto CPU-only trace; traces are exported.
  sync       controlled synchronization experiments: idle round trip, decoder-stack dispatch vs eager GPU span,
             sampler block per-request vs single draw, deferred host synchronization, and decode forwards replayed
             from CUDA graphs (kernel time without launch gaps).
  matrix     uninstrumented sensitivity matrix: B x prompt length x cap x prefill x uniform/uneven lengths.
  graph      CUDA graph capture probe of one decode forward (last: a failed capture can poison the context).
  nsys       workloads for a separate Nsight Systems capture (run alone under nsys; see run_local.sh).
Frozen inference diagnostics only: nothing is promoted and no reward reaches an optimizer that is kept.

Usage: python profile_gpu.py --model MODEL --out OUT [--budget-s 1080] [--sections env,bench,...]
"""

import argparse
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import tempfile
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7a'), str(HERE)]
import run as runner  # noqa: E402
import hf_batched  # noqa: E402
import batched  # noqa: E402
import instrumented  # noqa: E402
from common import write_json  # noqa: E402
from freeze_hf_bank import derived_seed  # noqa: E402
from grpo_update import clipped_objective  # noqa: E402
from reference import compare  # noqa: E402
from rollout_policy import score_response  # noqa: E402
import adapter8  # noqa: E402

import torch  # noqa: E402

VERSION = 'phase8a-gpu-profiling-v2'
NS = 'phase8a'
# Software smoke (PHASE8A_SMOKE=1): every code path once on a reduced plan, before the bounded run.
SMOKE = os.environ.get('PHASE8A_SMOKE') == '1'
TRIALS = 2 if SMOKE else 4  # The first is warmup.
GROUP = 4


def sync_timed(fn):
    """Wall and GPU-timeline seconds of fn, both measured from an idle, synchronized device."""
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    tick = perf_counter()
    start.record()
    value = fn()
    stop.record()
    returned = perf_counter() - tick
    torch.cuda.synchronize()
    return value, dict(wall_s=perf_counter() - tick, gpu_span_s=start.elapsed_time(stop) / 1e3,
                       host_return_s=returned)


class Budget:
    def __init__(self, seconds):
        self.deadline = monotonic() + seconds

    def left(self):
        return self.deadline - monotonic()


# ---------------------------------------------------------------------------------------------- env

def environment(ctx):
    out = {}
    from torch.profiler import ProfilerActivity, profile
    x = torch.randn(1024, 1024, device='cuda')
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        x @ x
        torch.cuda.synchronize()
    out['kineto_device_events'] = sum(e.device_type == torch.autograd.DeviceType.CUDA for e in p.events())
    with torch.autograd.profiler.profile(use_device='cuda') as legacy:
        x @ x
        torch.cuda.synchronize()
    out['legacy_cuda_event_ops'] = {e.key: e.self_device_time_total for e in legacy.key_averages()
                                    if e.self_device_time_total > 0}
    try:
        with torch.cuda.nvtx.range('phase8a-probe'):
            x @ x
        out['nvtx'] = 'callable (collected only when run under Nsight Systems)'
    except Exception as exc:  # noqa: BLE001
        out['nvtx'] = f'error: {exc!r}'
    try:
        static = torch.randn(256, 256, device='cuda')
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                static @ static
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(graph):
            result = static @ static
        graph.replay()
        torch.cuda.synchronize()
        out['cuda_graph'] = bool(torch.allclose(result, static @ static))
    except Exception as exc:  # noqa: BLE001
        out['cuda_graph'] = f'error: {exc!r}'
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def double(src, dst, n, block: tl.constexpr):
            offsets = tl.program_id(0) * block + tl.arange(0, block)
            keep = offsets < n
            tl.store(dst + offsets, 2 * tl.load(src + offsets, mask=keep), mask=keep)

        a = torch.randn(4096, device='cuda')
        b = torch.empty_like(a)
        double[(4,)](a, b, a.numel(), block=1024)
        torch.cuda.synchronize()
        out['triton'] = dict(version=triton.__version__, kernel_ok=bool(torch.equal(b, 2 * a)),
                             cc=os.environ.get('CC', 'unset'))
    except Exception as exc:  # noqa: BLE001
        out['triton'] = f'error: {exc!r}'
    # Device references: copy bandwidth (read + write) and FP32 GEMM rate with TF32 off.
    big = torch.empty(256 * 2**20, device='cuda')  # 1 GiB
    dst = torch.empty_like(big)
    times = []
    for _ in range(6):
        _, t = sync_timed(lambda: dst.copy_(big))
        times.append(t['gpu_span_s'])
    out['copy_bandwidth_gb_s'] = 2 * big.numel() * 4 / min(times[1:]) / 1e9
    del big, dst
    a = torch.randn(4096, 4096, device='cuda')
    times = []
    for _ in range(4):
        _, t = sync_timed(lambda: a @ a)
        times.append(t['gpu_span_s'])
    out['fp32_gemm_tflops'] = 2 * 4096**3 / min(times[1:]) / 1e12
    del a
    torch.cuda.empty_cache()
    model = ctx.model
    embed = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    total = sum(p.numel() for p in model.parameters())
    body = total - embed.numel()  # embedding rows are gathered, not streamed
    tied = head.data_ptr() == embed.data_ptr()
    out['weights'] = dict(parameters=total, embedding=embed.numel(), lm_head_tied=tied,
                          streamed_per_token_bytes=4 * (body + (head.numel() if tied else 0)))
    out['roofline_ms_per_decode_step'] = 1e3 * out['weights']['streamed_per_token_bytes'] / (
        out['copy_bandwidth_gb_s'] * 1e9)
    return out


# ---------------------------------------------------------------------------------------------- bench

def requests(ctx):
    train = [(i, derived_seed(NS, 'train', i, d)) for i in ctx.probes[:2] for d in range(GROUP)]
    evaluate = [(i, derived_seed(NS, 'eval', i)) for i in ctx.ids[:8]]
    return train, evaluate


def update_step(ctx, rows):
    """One reference-style forward/backward/AdamW step on synthetic advantages; the adapter is restored after."""
    for p in ctx.parameters:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(ctx.parameters, lr=runner.LR, betas=runner.BETAS, eps=runner.EPS, weight_decay=0.)
    total = sum(len(r['generated_ids']) for r in rows)
    times = dict(autograd_forward_s=0., backward_s=0.)
    advantages = (1., -1., 1., -1.)
    optimizer.zero_grad(set_to_none=True)
    for row, advantage in zip(rows, advantages):
        tick = perf_counter()
        current, _ = score_response(ctx.model, row['prompt_ids'], row['generated_ids'])
        log_ratio = (current - current.new_tensor(row['behavior_logp'])).double()
        loss = -clipped_objective(log_ratio, advantage, .2).sum() / total
        torch.cuda.synchronize()
        times['autograd_forward_s'] += perf_counter() - tick
        tick = perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        times['backward_s'] += perf_counter() - tick
    tick = perf_counter()
    torch.nn.utils.clip_grad_norm_(ctx.parameters, 1., error_if_nonfinite=True).item()
    optimizer.step()
    torch.cuda.synchronize()
    times['optimizer_s'] = perf_counter() - tick
    for p in ctx.parameters:
        p.requires_grad_(False)
        p.grad = None
    return times


def publication(ctx, root):
    """Publish the current adapter to a scratch directory and read it back (the post-update path)."""
    root.mkdir(exist_ok=True)
    version = len(list(root.iterdir())) + 1
    path, policy = adapter8.publish(torch, root, ctx.base, version, ctx.parameters)
    adapter8.reload(torch, path, policy, ctx.parameters)


def bench(ctx, budget):
    train, evaluate = requests(ctx)
    p = ctx.prompts
    results = {}
    for label in ('trained',) if SMOKE else ('zero', 'trained'):
        policy, admission = ctx.use(label)
        groups = [train[k:k + GROUP] for k in range(0, len(train), GROUP)]
        rows_b4 = []

        def b4():
            out = []
            for g in groups:
                rows, _ = hf_batched.batch_rows(ctx, policy, admission, [p[i] for i, _ in g], [s for _, s in g],
                                                32, 'bench')
                out += rows
            rows_b4[:] = out
            return out

        def singleton_teacher():
            compare(ctx.model, [dict(r) for r in rows_b4])
            return rows_b4

        def group_teacher():
            for k in range(0, len(rows_b4), GROUP):
                part = rows_b4[k:k + GROUP]
                batched.score_group(ctx.model, [r['prompt_ids'] for r in part], [r['generated_ids'] for r in part])
            return rows_b4

        configs = {
            'decode/serial_hf_train': lambda: [hf_batched.serial_row(ctx, policy, admission, p[i], s, 32, 'bench')
                                               for i, s in train],
            'decode/b1_train': lambda: [r for i, s in train for r in hf_batched.batch_rows(
                ctx, policy, admission, [p[i]], [s], 32, 'bench')[0]],
            'decode/b4_shared_train': b4,
            'decode/serial_hf_eval_sampled': lambda: [hf_batched.serial_row(ctx, policy, admission, p[i], s, 64, 'bench')
                                                      for i, s in evaluate],
            'decode/b8_separate_eval_sampled': lambda: hf_batched.batch_rows(
                ctx, policy, admission, [p[i] for i, _ in evaluate], [s for _, s in evaluate], 64, 'bench')[0],
            'decode/serial_hf_eval_greedy': lambda: [hf_batched.serial_greedy(ctx, p[i], 64) for i, _ in evaluate],
            'decode/b8_separate_eval_greedy': lambda: [asdict(r) for r in batched.decode(
                ctx.model, [p[i] for i, _ in evaluate], 64, ctx.eos, ctx.pad, mode='greedy')[0]],
            'teacher/singleton': singleton_teacher,
            'teacher/group_diagnostic': group_teacher,
            'qualify/b4_with_teacher': lambda: hf_batched.configurations(ctx, policy, admission)[0][
                'qualify/b4_serial_teacher']()[0],
            'qualify/serial_with_teacher': lambda: hf_batched.configurations(ctx, policy, admission)[0][
                'qualify/hf_serial']()[0],
        }
        stats = {}
        for trial in range(TRIALS):
            for name, fn in configs.items():
                if budget.left() < 60:
                    stats.setdefault('_skipped', []).append(f'{name}#{trial}')
                    continue
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    rows, t = sync_timed(fn)
                tokens = sum(len(r['generated_ids']) for r in rows) if rows else None
                stats.setdefault(name, []).append(dict(trial=trial, warmup=trial == 0, tokens=tokens,
                                                       requests=len(rows) if rows else None,
                                                       peak_allocated=torch.cuda.max_memory_allocated(), **t))
        # Update and publication on the B = 4 rows of this adapter; the adapter file is reloaded afterwards.
        scratch = Path(tempfile.mkdtemp(prefix='phase8a-publish-'))
        for trial in range(TRIALS):
            torch.cuda.reset_peak_memory_stats()
            times, t = sync_timed(lambda: update_step(ctx, rows_b4[:GROUP]))
            stats.setdefault('update/forward_backward_adamw', []).append(
                dict(trial=trial, warmup=trial == 0, tokens=sum(len(r['generated_ids']) for r in rows_b4[:GROUP]),
                     peak_allocated=torch.cuda.max_memory_allocated(), **t, **times))
            _, t = sync_timed(lambda: publication(ctx, scratch))
            stats.setdefault('update/publish_and_reload', []).append(dict(trial=trial, warmup=trial == 0, **t))
        shutil.rmtree(scratch)
        restored, _ = ctx.use(label)
        if restored != policy or admission.pending:
            raise RuntimeError('Adapter restore or request accounting failed')
        results[label] = dict(policy=policy.receipt(), configs=stats)
    return results


# ---------------------------------------------------------------------------------------------- steps

def steps(ctx, budget):
    train, evaluate = requests(ctx)
    p = ctx.prompts
    cases = {
        'b1_train_cap32': ([p[train[0][0]]], [train[0][1]], 32, 'sample'),
        'b4_shared_train_cap32': ([p[train[0][0]]] * 4, [s for _, s in train[:4]], 32, 'sample'),
        'b8_separate_eval_cap64': ([p[i] for i, _ in evaluate], [s for _, s in evaluate], 64, 'sample'),
        'b8_separate_greedy_cap64': ([p[i] for i, _ in evaluate], None, 64, 'greedy'),
        'b1_uniform_cap128': ([p[train[0][0]]], [train[0][1]], 128, 'sample-uniform'),
        'b8_separate_uniform_cap128': ([p[i] for i, _ in evaluate], [s for _, s in evaluate], 128, 'sample-uniform'),
    }
    if SMOKE:
        cases = {k: cases[k] for k in ('b4_shared_train_cap32', 'b8_separate_greedy_cap64')}
    out = {}
    for label in ('zero', 'trained'):
        ctx.use(label)
        for name, (prompts, seeds, cap, mode) in cases.items():
            if budget.left() < 30:
                continue
            eos = set() if mode.endswith('uniform') else ctx.eos
            kind = mode.split('-')[0]
            runs = []
            for _ in range(3):  # first is warmup
                rows, trace, timing = instrumented.decode_timed(ctx.model, prompts, cap, eos, ctx.pad, mode=kind,
                                                                seeds=seeds)
                runs.append(timing)
            reference, _ = batched.decode(ctx.model, prompts, cap, eos, ctx.pad, mode=kind, seeds=seeds)
            identical = [asdict(a) for a in rows] == [asdict(b) for b in reference]
            out[f'{label}/{name}'] = dict(identical_to_batched_decode=identical, steps=trace.steps,
                                          row_steps=trace.row_steps, tokens=sum(len(r.generated_ids) for r in rows),
                                          runs=runs[1:])
    return out


# ---------------------------------------------------------------------------------------------- ops

def table(prof):
    return [dict(name=e.key, count=e.count, cpu_total_us=e.cpu_time_total, self_cpu_us=e.self_cpu_time_total,
                 device_total_us=e.device_time_total, self_device_us=e.self_device_time_total)
            for e in prof.key_averages()]


def ops(ctx, budget, out_dir):
    train, evaluate = requests(ctx)
    p = ctx.prompts
    policy, admission = ctx.use('trained')
    shared, seeds = [p[train[0][0]]] * GROUP, [s for _, s in train[:GROUP]]
    rows, _ = hf_batched.batch_rows(ctx, policy, admission, shared, seeds, 32, 'ops')
    cases = {
        'serial_hf_b1_cap32': lambda: hf_batched.serial_row(ctx, policy, admission, shared[0], seeds[0], 32, 'ops'),
        'b1_cap32': lambda: batched.decode(ctx.model, shared[:1], 32, ctx.eos, ctx.pad, seeds=seeds[:1]),
        'b4_shared_cap32': lambda: batched.decode(ctx.model, shared, 32, ctx.eos, ctx.pad, seeds=seeds),
        'b8_separate_cap64': lambda: batched.decode(ctx.model, [p[i] for i, _ in evaluate], 64, ctx.eos, ctx.pad,
                                                    seeds=[s for _, s in evaluate]),
        'teacher_singleton_4rows': lambda: [score_response(ctx.model, r['prompt_ids'], r['generated_ids']) for r in rows],
        'update_step': lambda: update_step(ctx, rows),
    }
    result = {}
    traces = out_dir / 'traces'
    traces.mkdir()
    for name, fn in cases.items():
        if budget.left() < 30:
            continue
        fn()  # warm
        torch.cuda.synchronize()
        grad = torch.enable_grad() if name == 'update_step' else torch.no_grad()
        with grad, torch.autograd.profiler.profile(use_device='cuda', record_shapes=False) as prof:
            _, t = sync_timed(fn)
        path = traces / f'{name}.legacy.json'
        prof.export_chrome_trace(str(path))
        with open(path, 'rb') as src, gzip.open(str(path) + '.gz', 'wb') as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()
        _, plain = sync_timed(fn)
        result[name] = dict(profiled=t, uninstrumented=plain, ops=table(prof))
    ctx.use('trained')
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as kineto:
        batched.decode(ctx.model, shared, 32, ctx.eos, ctx.pad, seeds=seeds)
    path = traces / 'b4_shared_cap32.kineto_cpu.json'
    kineto.export_chrome_trace(str(path))
    with open(path, 'rb') as src, gzip.open(str(path) + '.gz', 'wb') as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()
    if admission.pending:
        raise RuntimeError('Requests left outstanding')
    return result


# ---------------------------------------------------------------------------------------------- sync

def sleep_rate():
    """torch.cuda._sleep cycles per GPU millisecond, measured now (clocks vary with the power state)."""
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(50_000_000)
    stop.record()
    torch.cuda.synchronize()
    return 50_000_000 / start.elapsed_time(stop)


def stack(ctx, run, repeats=7):
    """Decoder-stack timing of the one forward that run() issues: host dispatch time and eager GPU span (kernels
    plus launch gaps), and one packed attempt (a GPU sleep queued first so the host can enqueue the stack before
    the GPU starts it). The packed time is kernel-only only if the host finished within the sleep
    (host_over_sleep < 1); otherwise it is reported as invalid and the CUDA graph replay is the reference."""
    run()
    torch.cuda.synchronize()
    eager = []
    for _ in range(repeats):
        windows = instrumented.Windows(ctx.model)
        run()
        torch.cuda.synchronize()
        windows.remove()
        eager += windows.spans()
    host = [h for h, _, _ in eager]
    out = dict(host_ms=1e3 * median(host), eager_gpu_ms=1e3 * median(g for _, g, _ in eager))
    cycles = int(sleep_rate() * (2e3 * max(host) + 5))
    packed_runs = []
    for _ in range(3):
        windows = instrumented.Windows(ctx.model, None, cycles)
        run()
        torch.cuda.synchronize()
        windows.remove()
        packed_runs += windows.spans()
    ratios = [h / s for h, _, s in packed_runs]
    out['packed_attempt'] = dict(host_over_sleep=ratios, valid=max(ratios) < 1,
                                 gpu_ms=1e3 * median(g for _, g, _ in packed_runs))
    return out


def packed(fn, repeats=7):
    """The same three numbers for a closure that never synchronizes (the sampler block)."""
    fn()
    eager = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        tick = perf_counter()
        fn()
        host = perf_counter() - tick
        stop.record()
        torch.cuda.synchronize()
        eager.append((host, start.elapsed_time(stop) / 1e3))
    cycles = int(sleep_rate() * (2e3 * max(h for h, _ in eager) + 5))
    runs = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        asleep, start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        asleep.record()
        torch.cuda._sleep(cycles)
        start.record()
        tick = perf_counter()
        fn()
        host = perf_counter() - tick
        stop.record()
        torch.cuda.synchronize()
        runs.append((host, start.elapsed_time(stop) / 1e3, asleep.elapsed_time(start) / 1e3))
    return dict(host_ms=1e3 * median(h for h, _ in eager), eager_gpu_ms=1e3 * median(g for _, g in eager),
                packed_gpu_ms=1e3 * median(g for _, g, _ in runs), valid=all(h < s for h, _, s in runs))


def synchronization(ctx, budget):
    """Controlled synchronization experiments (trained adapter, development prompts, outputs discarded)."""
    from transformers import DynamicCache
    train, evaluate = requests(ctx)
    p = ctx.prompts
    ctx.use('trained')
    model, out = ctx.model, {}
    # 1. Host round trip of a synchronization on an idle device.
    x = torch.zeros(4, device='cuda')
    trip, bare = [], []
    for _ in range(50):
        torch.cuda.synchronize()
        tick = perf_counter()
        (x + 1).tolist()
        trip.append(perf_counter() - tick)
        tick = perf_counter()
        torch.cuda.synchronize()
        bare.append(perf_counter() - tick)
    out['round_trip_ms'] = dict(launch_and_tolist=1e3 * median(trip), idle_synchronize=1e3 * median(bare))
    # 2. Decoder stack: dispatch, eager span and packed (launch-gap-free) GPU time, one forward at a time.
    short, long_ids = p[train[0][0]], long_prompt(ctx, ctx.ids[0])

    def decode_case(prompt, size):
        cache, trace = DynamicCache(config=model.config), batched.Trace()
        with torch.inference_mode():
            logits, mask = batched._prefill(model, [prompt] * size, ctx.pad, cache, trace, 'shared')
        state = dict(logits=logits, mask=mask, positions=(mask.cumsum(-1) - 1)[:, -1:], offset=mask.shape[1])

        @torch.inference_mode()
        def run():
            tokens = state['logits'].argmax(dim=-1, keepdim=True)
            state['mask'] = torch.cat((state['mask'], state['mask'].new_ones(size, 1)), dim=1)
            state['positions'] = state['positions'] + 1
            state['logits'] = batched._forward(model, tokens, state['mask'], state['positions'], cache,
                                               state['offset'])
            state['offset'] += 1
        run.state = state
        return run

    def prefill_case(prompt):
        @torch.inference_mode()
        def run():
            ids = torch.tensor([list(prompt)], device='cuda')
            ones = torch.ones_like(ids)
            batched._forward(model, ids, ones, ones.cumsum(-1) - 1, DynamicCache(config=model.config), 0)
        return run

    with torch.inference_mode():
        generated = batched.decode(model, [short], 32, set(), ctx.pad, mode='greedy')[0][0].generated_ids

    def teacher():
        with torch.no_grad():
            score_response(model, short, generated)

    cases = {'decode_b1_short': lambda: decode_case(short, 1), 'decode_b4_short': lambda: decode_case(short, 4),
             'decode_b8_short': lambda: decode_case(short, 8), 'decode_b8_long': lambda: decode_case(long_ids, 8),
             'prefill_b1_short': lambda: prefill_case(short), 'prefill_b1_long': lambda: prefill_case(long_ids),
             'teacher_b1_short_32': lambda: teacher}
    if SMOKE:
        cases = {k: cases[k] for k in ('decode_b4_short', 'teacher_b1_short_32')}
    out['stack'] = {}
    for name, make in cases.items():
        if budget.left() < 20:
            out['stack'][name] = 'skipped (budget)'
            continue
        run = make()
        out['stack'][name] = stack(ctx, run)
        _, whole = sync_timed(run)
        out['stack'][name]['forward_wall_ms'] = 1e3 * whole['wall_s']
    out['prompt_tokens'] = dict(short=len(short), long=len(long_ids), teacher_response=len(generated))
    # 3. Sampler block on real decode logits: per-request [1, V] draws (qualified) vs one [B, V] draw (diagnostic).
    out['select'] = {}
    for size in (4,) if SMOKE else (1, 4, 8):
        run = decode_case(short, size)
        run()
        out['select'][f'b{size}'] = select_block(run.state['logits'], size)
    # 4. Deferred synchronization: one host copy per decode instead of one per step (uniform lengths, cap 64).
    out['deferred'] = {}
    # Identical prompts take the shared prefill and distinct ones the separate prefill (batched.decode's rule).
    plans = {'b1_shared': [short], 'b4_shared': [short] * 4, 'b8_separate': [p[i] for i, _ in evaluate]}
    if SMOKE:
        plans = {'b4_shared': plans['b4_shared']}
    for name, prompts in plans.items():
        if budget.left() < 30:
            out['deferred'][name] = 'skipped (budget)'
            continue
        seeds = [derived_seed(NS, 'sync', name, j) for j in range(len(prompts))]
        variants = {
            'per_step_sync': lambda: batched.decode(model, prompts, 64, set(), ctx.pad, seeds=seeds),
            'deferred_sync': lambda: instrumented.decode_deferred(model, prompts, 64, ctx.pad, seeds),
            'deferred_single_draw': lambda: instrumented.decode_deferred(model, prompts, 64, ctx.pad, seeds,
                                                                         single_draw=True)}
        times, rows = {}, {}
        for trial in range(3):  # first is warmup
            for label, fn in variants.items():
                (result, _), t = sync_timed(fn)
                rows[label] = [asdict(r) for r in result]
                if trial:
                    times.setdefault(label, []).append(t['wall_s'])
        out['deferred'][name] = dict(
            steps=64, rows=len(prompts), wall_s={k: median(v) for k, v in times.items()},
            spread_s={k: [min(v), max(v)] for k, v in times.items()},
            deferred_identical_to_batched_decode=rows['deferred_sync'] == rows['per_step_sync'])
    # 5. The stack's decode forwards replayed from a CUDA graph (kernel time without launch gaps).
    out['graph_replay'] = {}
    replay_cases = {'decode_b1_short': (short, 1), 'decode_b4_short': (short, 4), 'decode_b8_short': (short, 8),
                    'decode_b8_long': (long_ids, 8)}
    if SMOKE:
        replay_cases = {'decode_b4_short': replay_cases['decode_b4_short']}
    for name, (prompt, size) in replay_cases.items():
        try:
            out['graph_replay'][name] = capture_decode(ctx, prompt, size, with_mask=False)
        except Exception as exc:  # noqa: BLE001
            out['graph_replay'][name] = dict(captured=False, error=f'{type(exc).__name__}: {str(exc)[:400]}')
            break
    return out


def select_block(logits, size):
    """Sampler-block timing on real decode logits [size, V]."""
    streams = batched.generators([derived_seed(NS, 'select', size, j) for j in range(size)], logits.device)

    @torch.inference_mode()
    def per_row():
        probs = torch.softmax(logits, dim=-1)
        tokens = torch.cat([torch.multinomial(probs[j:j+1], 1, generator=streams[j]) for j in range(size)])
        behavior = probs.gather(1, tokens).log()
        phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
        return torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1)

    @torch.inference_mode()
    def single():
        probs = torch.softmax(logits, dim=-1)
        tokens = torch.multinomial(probs, 1, generator=streams[0])
        behavior = probs.gather(1, tokens).log()
        phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
        return torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1)

    @torch.inference_mode()
    def greedy():
        return logits.argmax(dim=-1, keepdim=True)

    return dict(per_request_draws=packed(per_row), single_draw_diagnostic=packed(single), greedy=packed(greedy))


# ---------------------------------------------------------------------------------------------- graph

def capture_decode(ctx, prompt, size, with_mask, replays=10):
    """Capture one decode forward (shared prompt, `size` rows, no padding) in a CUDA graph and time its replay.
    Replay does not advance the cache (static addresses): its GPU time is the forward's kernel time without host
    launch gaps, a diagnostic, not a decoder. Without padding the qualified path also gives SDPA no mask
    (Transformers drops an all-ones mask after checking it with padding_mask.all(), a host synchronization), so
    the mask-free capture runs the same kernels; with_mask=True keeps that check inside the capture."""
    from transformers import DynamicCache
    with torch.inference_mode():
        cache, trace = DynamicCache(config=ctx.model.config), batched.Trace()
        logits, mask = batched._prefill(ctx.model, [prompt] * size, ctx.pad, cache, trace, 'shared')
        tokens = logits.argmax(dim=-1, keepdim=True)
        mask = torch.cat((mask, mask.new_ones(size, 1)), dim=1)
        positions = mask.sum(-1, keepdim=True) - 1
        offset = mask.shape[1] - 1
        args = (ctx.model, tokens, mask if with_mask else None, positions, cache, offset)
        eager = []
        for _ in range(5):
            _, t = sync_timed(lambda: batched._forward(*args))
            cache.crop(offset)
            eager.append(t)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            batched._forward(*args)
            cache.crop(offset)
        torch.cuda.current_stream().wait_stream(side)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, capture_error_mode='thread_local'):
            batched._forward(*args)
        captured.replay()
        torch.cuda.synchronize()
        runs = [sync_timed(captured.replay)[1] for _ in range(replays)]
    del captured
    return dict(captured=True, cache_tokens=offset, eager_forward_ms=1e3 * median(t['wall_s'] for t in eager),
                eager_gpu_span_ms=1e3 * median(t['gpu_span_s'] for t in eager),
                replay_wall_ms=1e3 * median(r['wall_s'] for r in runs),
                replay_gpu_ms=1e3 * median(r['gpu_span_s'] for r in runs))


def graph(ctx, budget):
    """CUDA graph capture probe of one decode forward (B = 4), without and with the 2-D attention mask.
    Runs last: a failed capture can leave the CUDA context unusable."""
    train, _ = requests(ctx)
    ctx.use('trained')
    out = {}
    for label, with_mask in (('without_mask', False), ('with_mask', True)):
        try:
            out[label] = capture_decode(ctx, ctx.prompts[train[0][0]], GROUP, with_mask)
        except Exception as exc:  # noqa: BLE001
            out[label] = dict(captured=False, error=f'{type(exc).__name__}: {str(exc)[:400]}')
            break
    return out


# ---------------------------------------------------------------------------------------------- nsys

def nsys_capture(ctx, budget):
    """Workloads for an Nsight Systems capture (run this section alone under
    `nsys profile --capture-range=cudaProfilerApi`). Everything is warmed first; the capture range holds one
    instance of each case inside an NVTX range `case/<name>`, with per-section NVTX ranges inside decode steps."""
    train, evaluate = requests(ctx)
    p = ctx.prompts
    policy, admission = ctx.use('trained')
    shared, seeds = [p[train[0][0]]] * GROUP, [s for _, s in train[:GROUP]]
    distinct, eval_seeds = [p[i] for i, _ in evaluate], [s for _, s in evaluate]
    rows, _ = hf_batched.batch_rows(ctx, policy, admission, shared, seeds, 32, 'nsys')
    model = ctx.model
    cases = {
        'serial_hf_b1_cap32': lambda: hf_batched.serial_row(ctx, policy, admission, shared[0], seeds[0], 32, 'nsys'),
        'b4_shared_sample_cap32': lambda: instrumented.decode_timed(model, shared, 32, ctx.eos, ctx.pad,
                                                                    seeds=seeds, nvtx=True),
        'b8_separate_sample_cap64': lambda: instrumented.decode_timed(model, distinct, 64, ctx.eos, ctx.pad,
                                                                      seeds=eval_seeds, nvtx=True),
        'b8_separate_greedy_cap64': lambda: instrumented.decode_timed(model, distinct, 64, ctx.eos, ctx.pad,
                                                                      mode='greedy', nvtx=True),
        'b8_separate_uniform_cap64': lambda: instrumented.decode_timed(model, distinct, 64, set(), ctx.pad,
                                                                       seeds=eval_seeds, nvtx=True),
        'teacher_singleton_4rows': lambda: [score_response(model, r['prompt_ids'], r['generated_ids']) for r in rows],
        'update_step': lambda: update_step(ctx, rows),
    }
    for name, fn in cases.items():
        with torch.enable_grad() if name == 'update_step' else torch.no_grad():
            fn()
    restored, _ = ctx.use('trained')  # the warm update moved the adapter; the capture starts from the file
    torch.cuda.synchronize()
    timings = {}
    torch.cuda.profiler.start()
    for name, fn in cases.items():
        with torch.enable_grad() if name == 'update_step' else torch.no_grad():
            with torch.cuda.nvtx.range(f'case/{name}'):
                _, timings[name] = sync_timed(fn)
    torch.cuda.profiler.stop()
    if ctx.use('trained')[0] != policy or restored != policy:
        raise RuntimeError('Adapter restore failed')
    if admission.pending:
        raise RuntimeError('Requests left outstanding')
    return timings


# ---------------------------------------------------------------------------------------------- matrix

def long_prompt(ctx, ident, target=480):
    """A development-only long prompt: earlier development questions as context, then the item itself."""
    data, others = ctx.data, [i for i in sorted(ctx.data['development']) if i != ident]
    context, k = [], 0
    while True:
        text = ('Practice problems for context (do not answer these):\n' + '\n'.join(context)
                + '\n\nNow the actual problem. ' + data['development'][ident]['question'] + data['frozen']['suffix'])
        ids = ctx.tok.apply_chat_template([dict(role='user', content=text)], tokenize=True, return_dict=False,
                                          add_generation_prompt=True, enable_thinking=False)
        if len(ids) >= target or k >= len(others):
            return ids
        context.append(f'{k + 1}. ' + data['development'][others[k]]['question'])
        k += 1


def matrix(ctx, budget):
    ctx.use('trained')
    ids = ctx.ids[:8]
    prompts = dict(short={i: ctx.prompts[i] for i in ids}, long={i: long_prompt(ctx, i) for i in ids})
    lengths = {k: sorted(len(v) for v in d.values()) for k, d in prompts.items()}
    cells = []
    for cap in (32, 64, 128):  # cap outermost: if the budget runs out, the cap-128 cells are the ones skipped
        for size in (1, 2, 4, 8):
            for length in ('short', 'long'):
                for prefill in (('shared',) if size == 1 else ('shared', 'separate')):
                    for stop in ('uneven', 'uniform'):
                        cells.append((size, length, cap, prefill, stop))
    if SMOKE:
        cells = cells[:2] + [c for c in cells if c[:2] == (8, 'long') and c[2] == 32 and c[4] == 'uniform']
    batched.decode(ctx.model, [prompts['short'][ids[0]]] * 2, 16, set(), ctx.pad, seeds=[1, 2])  # global warmup
    out = []
    for size, length, cap, prefill, stop in cells:
        if budget.left() < 20:
            out.append(dict(size=size, length=length, cap=cap, prefill=prefill, stop=stop, skipped=True))
            continue
        chosen = ids[:size] if prefill == 'separate' else [ids[0]] * size
        batch = [prompts[length][i] for i in chosen]
        seeds = [derived_seed(NS, 'matrix', size, length, cap, prefill, stop, j) for j in range(size)]
        eos = set() if stop == 'uniform' else ctx.eos
        trials = []
        for _ in range(2):
            (rows, trace), t = sync_timed(lambda: batched.decode(ctx.model, batch, cap, eos, ctx.pad, seeds=seeds))
            trials.append(dict(t, steps=trace.steps, row_steps=trace.row_steps,
                               tokens=sum(len(r.generated_ids) for r in rows), prefill_tokens=trace.prefill_tokens))
        out.append(dict(size=size, length=length, cap=cap, prefill=prefill, stop=stop, trials=trials,
                        prompt_tokens=[len(b) for b in batch]))
    return dict(prompt_lengths=lengths, cells=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget-s', type=float, default=1080)
    parser.add_argument('--sections', default='env,bench,steps,ops,matrix,sync,graph')
    args = parser.parse_args()
    args.workload = hf_batched.WORKLOAD
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = hf_batched.Context(args, 'phase8a-profile')
    total = Budget(args.budget_s)
    shares = dict(env=60, bench=300, steps=150, ops=120, matrix=300, sync=120, graph=30, nsys=240)
    report = dict(version=VERSION, startup_s=monotonic() - started, sections={})
    for name in args.sections.split(','):
        budget = Budget(min(shares[name], total.left()))
        tick = monotonic()
        fn = dict(env=lambda: environment(ctx), bench=lambda: bench(ctx, budget), steps=lambda: steps(ctx, budget),
                  sync=lambda: synchronization(ctx, budget), ops=lambda: ops(ctx, budget, args.out),
                  matrix=lambda: matrix(ctx, budget), graph=lambda: graph(ctx, budget),
                  nsys=lambda: nsys_capture(ctx, budget))[name]
        result = fn()
        try:
            memory = runner.snapshot()
        except Exception as exc:  # noqa: BLE001  (a failed graph capture can leave the context unusable)
            memory = f'unavailable: {exc!r}'
        report['sections'][name] = dict(result=result, seconds=monotonic() - tick, memory=memory)
        write_json(args.out / 'profile.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    write_json(args.out / 'profile.json', report)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    raise SystemExit(main())
