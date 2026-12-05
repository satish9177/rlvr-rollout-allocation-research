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
  matrix     uninstrumented sensitivity matrix: B x prompt length x cap x prefill x uniform/uneven lengths.
Frozen inference diagnostics only: nothing is promoted and no reward reaches an optimizer that is kept.

Usage: python profile_gpu.py --model MODEL --out OUT [--budget-s 1500]
"""

import argparse
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import shutil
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

VERSION = 'phase8a-gpu-profiling-v1'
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
        out['nvtx'] = 'callable (no collector: Nsight Systems is not installed)'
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
        out['triton'] = dict(version=triton.__version__, kernel_ok=bool(torch.equal(b, 2 * a)))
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
    for size in (1, 2, 4, 8):
        for length in ('short', 'long'):
            for cap in (32, 64, 128):
                for prefill in (('shared',) if size == 1 else ('shared', 'separate')):
                    for stop in ('uneven', 'uniform'):
                        cells.append((size, length, cap, prefill, stop))
    if SMOKE:
        cells = cells[:2] + [c for c in cells if c[:2] == (8, 'long') and c[2] == 32 and c[4] == 'uniform']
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
        for trial in range(3):  # first is warmup
            (rows, trace), t = sync_timed(lambda: batched.decode(ctx.model, batch, cap, eos, ctx.pad, seeds=seeds))
            if trial:
                trials.append(dict(t, steps=trace.steps, row_steps=trace.row_steps,
                                   tokens=sum(len(r.generated_ids) for r in rows),
                                   prefill_tokens=trace.prefill_tokens))
        out.append(dict(size=size, length=length, cap=cap, prefill=prefill, stop=stop, trials=trials,
                        prompt_tokens=[len(b) for b in batch]))
    return dict(prompt_lengths=lengths, cells=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget-s', type=float, default=1320)
    parser.add_argument('--sections', default='env,bench,steps,ops,matrix')
    args = parser.parse_args()
    args.workload = hf_batched.WORKLOAD
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = hf_batched.Context(args, 'phase8a-profile')
    total = Budget(args.budget_s)
    shares = dict(env=60, bench=360, steps=180, ops=180, matrix=540)
    report = dict(version=VERSION, startup_s=monotonic() - started, sections={})
    for name in args.sections.split(','):
        budget = Budget(min(shares[name], total.left()))
        tick = monotonic()
        fn = dict(env=lambda: environment(ctx), bench=lambda: bench(ctx, budget), steps=lambda: steps(ctx, budget),
                  ops=lambda: ops(ctx, budget, args.out), matrix=lambda: matrix(ctx, budget))[name]
        report['sections'][name] = dict(result=fn(), seconds=monotonic() - tick, memory=runner.snapshot())
        write_json(args.out / 'profile.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    write_json(args.out / 'profile.json', report)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    raise SystemExit(main())
