"""Phase 8B GPU stages on the local RTX 5050 (development prompts only, no training campaign, no held-out data).

lifecycle:   graph replay vs the same static-cache decoder run eagerly (graphs=False) and vs the qualified Phase 7
             batched decoder: cache positions, masking of unused slots, width transitions, reuse across groups,
             in-place adapter reloads and optimizer steps, publication round trip, parameter-storage
             replacement (stale-replay hazard and recapture), checkpoint restoration.
equivalence: numerical qualification gates Q1-Q7 of phase8b/PROTOCOL.md under the zero, synthetic and trained
             adapters, against the historical serial path and the historical singleton teacher.
bench:       the frozen Phase 7A trained-adapter train/b4_shared requests (32 requests, cap 32), eager Phase 7
             batched decoder vs graph decoder, alternating trials; capture, memory, cold/warm, reuse across
             policy versions; plus one instrumented (separate) decode for the component breakdown.
nsys:        one eager and one graph group inside NVTX ranges, for a separate Nsight Systems capture.

Usage: python qualify_graph.py --model MODEL --out OUT [--sections lifecycle,equivalence,bench]
"""

import argparse
from dataclasses import asdict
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
from hf_batched import (GROUP, TRAIN_CAP, Recorder, chunks, divergence, greedy_flip, history_metrics,  # noqa: E402
                        replay_serial, serial_greedy, serial_row)
import batched  # noqa: E402
from common import append, write_json  # noqa: E402
from freeze_hf_bank import derived_seed  # noqa: E402
from reference import CAPTURE_ERROR, MAX_ERROR, compare, validate_row  # noqa: E402
from rollout_policy import score_response  # noqa: E402
from sampling_contract import compare_chosen_logprobs  # noqa: E402
import adapter8  # noqa: E402
from graph_decode import GraphDecoder  # noqa: E402

import torch  # noqa: E402

VERSION = 'phase8b-cuda-graph-decode-v1'
SMOKE = os.environ.get('PHASE8B_SMOKE') == '1'
NS = 'phase8b-smoke' if SMOKE else 'phase8b'
LENGTH = 128  # static cache length: every training prompt plus the cap 32 fits (checked at startup)
SPEED_GATE = 1.4
MEMORY_FRACTION = .65  # the process cap set by phase5c/run.setup (5.17 GiB on this GPU)
EXIT_FAILED = 45


def graph_rows(ctx, decoder, policy, admission, prompts, seeds, cap, label, *, observe=None):
    """hf_batched.batch_rows with the graph decoder: same admission, capture check and row validation."""
    names = [ctx.name(label) for _ in prompts]
    for name in names:
        admission.submit(name, policy)
    rows, trace = decoder.decode(prompts, cap, ctx.eos, ctx.pad, seeds=seeds, observe=observe)
    out = []
    for name, ids, seed, row in zip(names, prompts, seeds, rows, strict=True):
        record = dict(seed=seed, prompt_ids=list(ids), generated_ids=row.generated_ids, truncated=row.truncated,
                      behavior_logp=row.behavior_logp, phase1_logp=row.phase1_logp, policy=policy.receipt(),
                      request_id=name, cap=cap)
        record['capture'] = compare_chosen_logprobs(torch.tensor(row.behavior_logp), torch.tensor(row.phase1_logp),
                                                    max_tol=CAPTURE_ERROR, mean_tol=CAPTURE_ERROR)
        validate_row(record, policy, ctx.eos, cap)
        admission.finish(name)
        out.append(record)
    return out, trace


def logits_of(decoder, prompt, cap, eos, pad, **kwargs):
    width = len(kwargs['forced']) if 'forced' in kwargs else len(kwargs.get('seeds') or [None])
    recorder = Recorder(width)
    rows, trace = decoder.decode([prompt] * width, cap, eos, pad, observe=recorder, **kwargs)
    return [asdict(r) for r in rows], trace, recorder.logits


def bitwise(a, b):
    return all(len(x) == len(y) and all(torch.equal(p, q) for p, q in zip(x, y)) for x, y in zip(a, b, strict=True))


def max_diff(a, b):
    return max(((p - q).abs().max().item() for x, y in zip(a, b) for p, q in zip(x, y)), default=0.)


def memory():
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())


# ---------------------------------------------------------------------------------------------- lifecycle

def lifecycle(ctx):
    """Every check compares graph replay with the eager static decoder (same semantics, no capture) under the
    adapter state of that moment; bitwise agreement is required (PROTOCOL.md L-gates)."""
    p, eos, pad = ctx.prompts, ctx.eos, ctx.pad
    probe, other = p[ctx.probes[0]], p[ctx.probes[1]]
    out, checks = {}, {}
    ctx.use('zero')
    before = memory()
    graph = GraphDecoder(ctx.model, LENGTH)
    tick = perf_counter()
    graph.ensure()
    out['capture'] = dict(seconds=perf_counter() - tick, before=before, after=memory())
    eager = GraphDecoder(ctx.model, LENGTH, graphs=False)
    # Four different real token histories (uniform-length sampling), forced at lengths 5/11/19/32: every width
    # 4 -> 3 -> 2 -> 1 and 32 cache positions of real autoregressive decoding.
    seeds = [derived_seed(NS, 'lifecycle', j) for j in range(GROUP)]
    sampled, _ = batched.decode(ctx.model, [probe] * GROUP, TRAIN_CAP, set(), pad, seeds=seeds)
    forced = [r.generated_ids[:n] for r, n in zip(sampled, (5, 11, 19, 32))]

    def compare_now(name, prompt=probe, history=forced):
        g = logits_of(graph, prompt, TRAIN_CAP, eos, pad, mode='forced', forced=history)
        e = logits_of(eager, prompt, TRAIN_CAP, eos, pad, mode='forced', forced=history)
        checks[name] = dict(bitwise=bitwise(g[2], e[2]) and g[0] == e[0], max_abs=max_diff(g[2], e[2]),
                            widths=g[1].widths, recaptures=graph.stats['recaptures'])
        return g

    zero = compare_now('L1_forced_transitions_zero_adapter')
    # Against the qualified DynamicCache path (tolerance, not bitwise: different attention geometry).
    recorder = Recorder(GROUP)
    _, trace = batched.decode(ctx.model, [probe] * GROUP, TRAIN_CAP, eos, pad, mode='forced', forced=forced,
                              observe=recorder)
    worst = [history_metrics(zero[2][j], recorder.logits[j], forced[j]) for j in range(GROUP)]
    checks['L1_vs_batched_decode'] = dict(
        widths_equal=trace.widths == zero[1].widths, max_chosen_logp=max(h['max_chosen_logp'] for h in worst),
        max_tv=max(h['max_tv'] for h in worst), max_full_logp=max(h['max_full_logp'] for h in worst),
        passed=trace.widths == zero[1].widths and all(h['max_chosen_logp'] <= MAX_ERROR and h['max_tv'] <= MAX_ERROR
                                                       for h in worst))
    # Real autoregressive sampling with EOS and compaction, several prompts: graph vs eager static, bitwise.
    transitions, same = 0, True
    for k, ident in enumerate(ctx.probes[:4]):
        s = [derived_seed(NS, 'lifecycle-eos', k, j) for j in range(GROUP)]
        g = logits_of(graph, p[ident], TRAIN_CAP, eos, pad, seeds=s)
        e = logits_of(eager, p[ident], TRAIN_CAP, eos, pad, seeds=s)
        same &= g[0] == e[0] and bitwise(g[2], e[2])
        transitions += len(set(g[1].widths)) > 1
    checks['L2_sampled_eos_compaction'] = dict(bitwise=same, groups_with_width_transitions=transitions)
    # Unused and future slots: poison every static K/V slot, then replay.
    with torch.inference_mode():
        for t in graph.keys + graph.values:
            t.fill_(1e3)
    poisoned = logits_of(graph, probe, TRAIN_CAP, eos, pad, mode='forced', forced=forced)
    checks['L3_poisoned_unused_slots'] = dict(bitwise=bitwise(poisoned[2], zero[2]) and poisoned[0] == zero[0])
    # Reuse across groups: A, then B (other prompt, three rows), then A; and a fresh decoder instance.
    s = [derived_seed(NS, 'lifecycle-reuse', j) for j in range(GROUP)]
    first = logits_of(graph, probe, TRAIN_CAP, eos, pad, seeds=s)
    logits_of(graph, other, TRAIN_CAP, eos, pad, seeds=s[:3])
    again = logits_of(graph, probe, TRAIN_CAP, eos, pad, seeds=s)
    fresh_decoder = GraphDecoder(ctx.model, LENGTH)
    fresh = logits_of(fresh_decoder, probe, TRAIN_CAP, eos, pad, seeds=s)
    fresh_decoder.release()
    del fresh_decoder
    checks['L4_no_stale_state'] = dict(bitwise=first[0] == again[0] == fresh[0] and bitwise(first[2], again[2])
                                       and bitwise(first[2], fresh[2]))
    # Adapter reload (in-place copy_) without recapture.
    ctx.use('synthetic')
    synthetic = compare_now('L5_reload_synthetic_adapter')
    checks['L5_reload_synthetic_adapter']['moved_from_zero'] = max_diff(synthetic[2], zero[2])
    # In-place AdamW step on a synthetic objective (the adapter is restored from its file afterwards).
    for q in ctx.parameters:
        q.requires_grad_(True)
    optimizer = torch.optim.AdamW(ctx.parameters, lr=runner.LR, betas=runner.BETAS, eps=runner.EPS, weight_decay=0.)
    with torch.enable_grad():
        logp, _ = score_response(ctx.model, probe, forced[3])
        (-logp.sum()).backward()
    optimizer.step()
    for q in ctx.parameters:
        q.requires_grad_(False)
        q.grad = None
    updated = compare_now('L6_inplace_optimizer_step')
    checks['L6_inplace_optimizer_step']['moved'] = max_diff(updated[2], synthetic[2])
    # Publication round trip: publish the updated adapter, load another policy, reload the published one.
    scratch = Path(tempfile.mkdtemp(prefix='phase8b-publish-'))
    path, published = adapter8.publish(torch, scratch, ctx.base, 1, ctx.parameters)
    ctx.use('zero')
    adapter8.reload(torch, path, published, ctx.parameters)
    reloaded = compare_now('L7_publish_and_reload')
    checks['L7_publish_and_reload']['equals_pre_publication'] = bitwise(reloaded[2], updated[2])
    shutil.rmtree(scratch)
    # Parameter storage replaced (as a re-attached adapter would be): stale replay hazard, then recapture.
    ctx.use('synthetic')
    originals = [q.data for q in ctx.parameters]
    for q in ctx.parameters:
        q.data = q.data.clone()
    with torch.no_grad():
        for q in ctx.parameters[1::2]:  # move every B factor of the new storage
            q.add_(.01)
    current = logits_of(eager, probe, TRAIN_CAP, eos, pad, mode='forced', forced=forced)
    saved = graph.fingerprint
    graph.fingerprint = graph.signature()  # bypass the check once, to demonstrate the hazard it prevents
    stale = logits_of(graph, probe, TRAIN_CAP, eos, pad, mode='forced', forced=forced)
    graph.fingerprint = saved
    recaptures = graph.stats['recaptures']
    tick = perf_counter()
    refreshed = logits_of(graph, probe, TRAIN_CAP, eos, pad, mode='forced', forced=forced)
    # The eager prefill reads the new storage and the stale graph the old one, so a stale replay is a mixture;
    # the hazard is that it differs from decoding with the current weights.
    checks['L8_storage_replacement'] = dict(
        stale_replay_differs_from_current=max_diff(stale[2], current[2]),
        recaptured=graph.stats['recaptures'] == recaptures + 1, recapture_and_decode_s=perf_counter() - tick,
        bitwise=bitwise(refreshed[2], current[2]))
    for q, original in zip(ctx.parameters, originals):
        q.data = original
    # Checkpoint restoration: reload the trained policy into the original storage (recapture back).
    ctx.use('trained')
    compare_now('L9_restore_trained_checkpoint')
    out['checks'] = checks
    out['stats'] = dict(graph.stats, capture_s=graph.stats['capture_s'])
    out['passed'] = all([
        checks['L1_forced_transitions_zero_adapter']['bitwise'], checks['L1_vs_batched_decode']['passed'],
        checks['L2_sampled_eos_compaction']['bitwise'], checks['L2_sampled_eos_compaction']['groups_with_width_transitions'] > 0,
        checks['L3_poisoned_unused_slots']['bitwise'], checks['L4_no_stale_state']['bitwise'],
        checks['L5_reload_synthetic_adapter']['bitwise'], checks['L5_reload_synthetic_adapter']['recaptures'] == 0,
        checks['L5_reload_synthetic_adapter']['moved_from_zero'] > 1e-3,
        checks['L6_inplace_optimizer_step']['bitwise'], checks['L6_inplace_optimizer_step']['recaptures'] == 0,
        checks['L6_inplace_optimizer_step']['moved'] > 0,
        checks['L7_publish_and_reload']['bitwise'], checks['L7_publish_and_reload']['equals_pre_publication'],
        checks['L8_storage_replacement']['stale_replay_differs_from_current'] > 1e-3,
        checks['L8_storage_replacement']['recaptured'], checks['L8_storage_replacement']['bitwise'],
        checks['L9_restore_trained_checkpoint']['bitwise']])
    graph.release()
    return out


# ---------------------------------------------------------------------------------------------- equivalence

def policy_check(ctx, decoder, label, zero_step):
    """Q6: after the reload, the first graph-replayed step equals the serial reference within 1e-4, and a
    nonzero adapter moves it away from the zero adapter."""
    probe = ctx.prompts[ctx.probes[0]]
    forced = [[0, 0]] * GROUP
    _, _, logits = logits_of(decoder, probe, 2, ctx.eos, ctx.pad, mode='forced', forced=forced)
    reference = replay_serial(ctx, probe, [0, 0])[1].double().log_softmax(-1)
    graph_step = [r[1].double().log_softmax(-1) for r in logits]
    moved = (reference - zero_step).abs().max().item() if zero_step is not None else None
    check = dict(label=label, max_graph_vs_serial=max((g - reference).abs().max().item() for g in graph_step),
                 change_from_zero=moved)
    check['passed'] = check['max_graph_vs_serial'] <= MAX_ERROR and (moved is None or moved > 1e-3)
    return check, reference


def equivalence(ctx, out_dir):
    sink = out_dir / 'equivalence.jsonl'
    decoder = GraphDecoder(ctx.model, LENGTH)
    receipts, policy_checks, zero_step = [], [], None
    labels = ('trained',) if SMOKE else ('zero', 'synthetic', 'trained')
    probes = ctx.probes[:2] if SMOKE else ctx.probes
    greedy_ids = ctx.ids[:4] if SMOKE else ctx.ids
    for label in labels:
        policy, admission = ctx.use(label)
        check, step = policy_check(ctx, decoder, label, zero_step)
        zero_step = step if label == 'zero' else zero_step
        policy_checks.append(check)
        append(sink, dict(case='policy', **check))
        plan = [(i, derived_seed(NS, 'equivalence', label, i, d)) for i in probes for d in range(GROUP)]
        for group in chunks(plan, GROUP):
            prompt = ctx.prompts[group[0][0]]
            seeds = [s for _, s in group]
            serial = [serial_row(ctx, policy, admission, prompt, s, TRAIN_CAP, f'{label}/serial') for s in seeds]
            eager, _ = hf_batched.batch_rows(ctx, policy, admission, [prompt] * GROUP, seeds, TRAIN_CAP,
                                             f'{label}/eager')
            recorder = Recorder(GROUP)
            rows, trace = graph_rows(ctx, decoder, policy, admission, [prompt] * GROUP, seeds, TRAIN_CAP,
                                     f'{label}/graph', observe=recorder)
            compare(ctx.model, rows)
            for j, row in enumerate(rows):
                tokens = row['generated_ids']
                reference = replay_serial(ctx, prompt, tokens)
                same = tokens == serial[j]['generated_ids']
                receipts.append(dict(
                    case=f'{label}/train', geometry='graph-B4', id=group[j][0], seed=seeds[j], tokens=len(tokens),
                    widths=trace.widths, identical_to_serial=same,
                    identical_to_eager_batched=tokens == eager[j]['generated_ids'],
                    bitwise_eager_batched=all(row[x] == eager[j][x] for x in ('generated_ids', 'behavior_logp',
                                                                             'phase1_logp', 'truncated')),
                    truncated=row['truncated'], capture=row['capture'], teacher=row['numerics'],
                    history=history_metrics(recorder.logits[j], reference, tokens),
                    first_token_bitwise=bool(torch.equal(recorder.logits[j][0], reference[0])),
                    divergence=None if same else divergence(
                        seeds[j], serial[j]['generated_ids'], tokens, recorder.logits[j],
                        replay_serial(ctx, prompt, serial[j]['generated_ids']))))
                append(sink, receipts[-1])
        # Width 1: the historical bitwise property is reported, not required of this backend.
        for i, s in plan[::GROUP]:
            serial = serial_row(ctx, policy, admission, ctx.prompts[i], s, TRAIN_CAP, f'{label}/serial-b1')
            (row,), _ = graph_rows(ctx, decoder, policy, admission, [ctx.prompts[i]], [s], TRAIN_CAP,
                                   f'{label}/graph-b1')
            receipts.append(dict(case=f'{label}/b1', geometry='graph-B1', id=i, seed=s, bitwise_serial=all(
                row[x] == serial[x] for x in ('generated_ids', 'behavior_logp', 'phase1_logp', 'truncated')),
                identical_tokens=row['generated_ids'] == serial['generated_ids']))
            append(sink, receipts[-1])
        # Greedy, widths 1 and 4 (shared prompt), cap 32, every development prompt.
        for i in greedy_ids:
            prompt = ctx.prompts[i]
            serial = serial_greedy(ctx, prompt, TRAIN_CAP)
            for width in (1, 4):
                recorder = Recorder(width)
                rows, _ = decoder.decode([prompt] * width, TRAIN_CAP, ctx.eos, ctx.pad, mode='greedy',
                                         observe=recorder)
                tokens = rows[0].generated_ids
                same = tokens == serial['generated_ids']
                receipts.append(dict(
                    case=f'{label}/greedy', geometry=f'graph-B{width}', id=i, tokens=len(tokens),
                    identical_to_serial=same, rows_agree=all(r.generated_ids == tokens for r in rows),
                    history=history_metrics(recorder.logits[0], replay_serial(ctx, prompt, tokens), tokens),
                    flip=None if same else greedy_flip(recorder.logits[0],
                                                       replay_serial(ctx, prompt, serial['generated_ids']),
                                                       serial['generated_ids'], tokens)))
                append(sink, receipts[-1])
        if admission.pending:
            raise RuntimeError('Requests left outstanding')
    result, summary = gates(receipts, policy_checks)
    by_adapter = {label: gates([r for r in receipts if r['case'].startswith(label)],
                               [c for c in policy_checks if c['label'] == label])[1] for label in labels}
    decoder.release()
    return dict(gates=result, passed=all(result.values()), summary=summary, by_adapter=by_adapter,
                policy_checks=policy_checks, decoder_stats=decoder.stats)


def gates(receipts, policy_checks):
    sampled = [r for r in receipts if r['case'].endswith('/train')]
    greedy = [r for r in receipts if r['case'].endswith('/greedy')]
    singles = [r for r in receipts if r['case'].endswith('/b1')]
    diverged = [r['divergence'] for r in sampled if r['divergence']]
    flips = [r['flip'] for r in greedy if r['flip']]
    history = [r['history'] for r in sampled + greedy]
    result = dict(
        Q1_capture=all(r['capture']['passed'] for r in sampled),
        Q2_teacher=all(r['teacher']['passed'] for r in sampled),
        Q3_identical_history=all(h['max_chosen_logp'] <= MAX_ERROR and h['max_tv'] <= MAX_ERROR for h in history),
        Q4_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged)
        and all(r['first_token_bitwise'] for r in sampled),
        Q5_greedy_near_ties=all(f['serial_top2_gap'] <= MAX_ERROR and f['tokens_are_serial_top2'] for f in flips)
        and all(r['rows_agree'] for r in greedy),
        Q6_policy_identity=all(c['passed'] for c in policy_checks))
    summary = dict(
        rows=dict(sampled=len(sampled), greedy=len(greedy), single=len(singles)),
        sampled_identical_to_serial=sum(r['identical_to_serial'] for r in sampled),
        sampled_identical_to_eager_batched=sum(r['identical_to_eager_batched'] for r in sampled),
        sampled_bitwise_eager_batched=sum(r['bitwise_eager_batched'] for r in sampled),
        greedy_identical_to_serial=sum(r['identical_to_serial'] for r in greedy),
        b1_bitwise_serial=sum(r['bitwise_serial'] for r in singles),
        b1_identical_tokens=sum(r['identical_tokens'] for r in singles),
        divergences=len(diverged), greedy_flips=len(flips),
        max_capture=max(r['capture']['max_abs_diff'] for r in sampled),
        max_teacher=max(r['teacher']['max_abs_diff'] for r in sampled),
        max_teacher_mean=max(r['teacher']['mean_abs_diff'] for r in sampled),
        max_history_chosen=max(h['max_chosen_logp'] for h in history),
        max_history_full=max(h['max_full_logp'] for h in history),
        max_history_tv=max(h['max_tv'] for h in history),
        min_divergence_margin=min((d['race_relative_margin'] for d in diverged), default=None),
        max_flip_gap=max((f['serial_top2_gap'] for f in flips), default=None),
        max_policy_vs_serial=max(c['max_graph_vs_serial'] for c in policy_checks))
    return result, summary


# ---------------------------------------------------------------------------------------------- bench

def timed(fn):
    torch.cuda.synchronize()
    tick = perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, perf_counter() - tick


class Probe:
    """Instrumented copy of one decoder's methods (a separate profiling run): CUDA-event and host time of the
    prompt load (eager prefill + K/V copy), each replay step (input writes + replay) and each compaction."""

    def __init__(self, decoder):
        self.records = dict(load=[], step=[], compact=[])
        for name in self.records:
            original = getattr(decoder, {'load': '_load_prompt', 'step': '_step', 'compact': '_compact'}[name])
            setattr(decoder, {'load': '_load_prompt', 'step': '_step', 'compact': '_compact'}[name],
                    self.wrap(name, original))

    def wrap(self, name, fn):
        def run(*args):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            tick = perf_counter()
            value = fn(*args)
            host = perf_counter() - tick
            stop.record()
            self.records[name].append((start, stop, host, args[0] if name == 'step' else None))
            return value
        return run

    def summary(self):
        torch.cuda.synchronize()
        out = {}
        for name, items in self.records.items():
            gpu = [a.elapsed_time(b) for a, b, _, _ in items]
            host = [1e3 * h for _, _, h, _ in items]
            out[name] = dict(count=len(items), gpu_ms_median=median(gpu) if gpu else None,
                             host_ms_median=median(host) if host else None)
            if name == 'step':
                out[name]['gpu_ms_by_width'] = {w: median(g for (a, b, _, ww), g in zip(items, gpu) if ww == w)
                                                for w in sorted({x[3] for x in items})}
        return out


def bench(ctx, out_dir):
    train, _, _ = hf_batched.workloads(ctx)  # the frozen Phase 7A bench requests (namespace phase7a)
    groups = chunks(train, GROUP)
    policy, admission = ctx.use('trained')
    configs, _ = hf_batched.configurations(ctx, policy, admission)
    eager_fn = configs['train/b4_shared']
    result = dict(requests=len(train), groups=len(groups))
    torch.cuda.reset_peak_memory_stats()
    before = memory()
    decoder = GraphDecoder(ctx.model, LENGTH)
    _, capture_s = timed(decoder.ensure)
    result['setup'] = dict(capture_s=capture_s, widths=decoder.rows, before=before, after_capture=memory(),
                           allocated_delta=memory()['allocated'] - before['allocated'],
                           reserved_delta=memory()['reserved'] - before['reserved'])

    def graph_fn(policy=policy, admission=admission):
        rows = []
        for g in groups:
            out, _ = graph_rows(ctx, decoder, policy, admission, [ctx.prompts[i] for i, _ in g], [s for _, s in g],
                                TRAIN_CAP, 'bench-graph')
            rows += out
        return rows

    (rows, cold) = timed(graph_fn)
    result['cold_first_run_s'] = cold
    trials = dict(eager=[], graph=[])
    tokens = dict(eager=[], graph=[])
    rounds = 2 if SMOKE else 6  # the first round is warmup
    for k in range(rounds):
        order = (('eager', lambda: eager_fn()[0]), ('graph', graph_fn))
        for name, fn in (order if k % 2 == 0 else order[::-1]):
            rows, seconds = timed(fn)
            if k:
                trials[name].append(seconds)
                tokens[name].append([r['generated_ids'] for r in rows])
    result['trials_s'] = trials
    result['tokens'] = {k: sum(map(len, v[0])) for k, v in tokens.items()}
    result['identical_tokens_eager_graph'] = tokens['eager'][0] == tokens['graph'][0]
    result['wall_s'] = {k: median(v) for k, v in trials.items()}
    result['speedup'] = result['wall_s']['eager'] / result['wall_s']['graph']
    result['speed_gate'] = result['speedup'] >= SPEED_GATE
    result['ms_per_token'] = {k: 1e3 * result['wall_s'][k] / result['tokens'][k] for k in trials}
    # Reuse across policy versions: reload the zero adapter (in place), no recapture expected.
    recaptures = decoder.stats['recaptures']
    zero, zero_admission = ctx.use('zero')
    zero_configs, _ = hf_batched.configurations(ctx, zero, zero_admission)
    reuse = dict(eager=[], graph=[])
    for k in range(2 if SMOKE else 3):
        for name, fn in (('eager', lambda: zero_configs['train/b4_shared']()[0]),
                         ('graph', lambda: graph_fn(zero, zero_admission))):
            _, seconds = timed(fn)
            if k:
                reuse[name].append(seconds)
    result['zero_adapter_reuse'] = dict(wall_s={k: median(v) for k, v in reuse.items()},
                                        speedup=median(reuse['eager']) / median(reuse['graph']),
                                        recaptures=decoder.stats['recaptures'] - recaptures)
    policy, admission = ctx.use('trained')
    # Separate instrumented run: component costs.
    probe = Probe(decoder)
    graph_fn(policy, admission)
    result['components'] = probe.summary()
    result['decoder_stats'] = dict(decoder.stats)
    result['memory_end'] = memory()
    decoder.release()
    if admission.pending or zero_admission.pending:
        raise RuntimeError('Requests left outstanding')
    return result


# ---------------------------------------------------------------------------------------------- nsys

def nsys(ctx, out_dir):
    train, _, _ = hf_batched.workloads(ctx)
    group = train[:GROUP]
    prompt, seeds = ctx.prompts[group[0][0]], [s for _, s in group]
    ctx.use('trained')
    decoder = GraphDecoder(ctx.model, LENGTH)
    for _ in range(2):
        batched.decode(ctx.model, [prompt] * GROUP, TRAIN_CAP, ctx.eos, ctx.pad, seeds=seeds)
        decoder.decode([prompt] * GROUP, TRAIN_CAP, ctx.eos, ctx.pad, seeds=seeds)
    torch.cuda.synchronize()
    timings = {}
    torch.cuda.profiler.start()
    for name, fn in (('eager_b4_group', lambda: batched.decode(ctx.model, [prompt] * GROUP, TRAIN_CAP, ctx.eos,
                                                               ctx.pad, seeds=seeds)),
                     ('graph_b4_group', lambda: decoder.decode([prompt] * GROUP, TRAIN_CAP, ctx.eos, ctx.pad,
                                                               seeds=seeds))):
        with torch.cuda.nvtx.range(f'case/{name}'):
            (rows, trace), seconds = timed(fn)
        timings[name] = dict(seconds=seconds, steps=trace.steps, tokens=sum(len(r.generated_ids) for r in rows))
    torch.cuda.profiler.stop()
    decoder.release()
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sections', default='lifecycle,equivalence,bench')
    args = parser.parse_args()
    args.workload = hf_batched.WORKLOAD
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = hf_batched.Context(args, 'phase8b')
    longest = max(len(runner.prompt(ctx.tok, task, ctx.data)) for task in ctx.data['training'].values())
    report = dict(version=VERSION, smoke=SMOKE, length=LENGTH, longest_training_prompt=longest,
                  fits=longest + TRAIN_CAP <= LENGTH, startup_s=monotonic() - started, sections={})
    if not report['fits']:
        raise RuntimeError('The static cache length does not cover every training prompt plus the cap')
    for name in args.sections.split(','):
        tick = monotonic()
        result = dict(lifecycle=lambda: lifecycle(ctx), equivalence=lambda: equivalence(ctx, args.out),
                      bench=lambda: bench(ctx, args.out), nsys=lambda: nsys(ctx, args.out))[name]()
        report['sections'][name] = dict(result=result, seconds=monotonic() - tick, memory=runner.snapshot(),
                                        peak_reserved=torch.cuda.max_memory_reserved())
        write_json(args.out / 'qualify.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    sections = report['sections']
    cap = MEMORY_FRACTION * torch.cuda.get_device_properties(0).total_memory
    peak = max(v['peak_reserved'] for v in sections.values())
    report['memory_gate'] = dict(cap_bytes=cap, peak_reserved_bytes=peak, passed=peak <= cap)
    report['decision_inputs'] = dict(memory=report['memory_gate']['passed'],
        lifecycle=sections.get('lifecycle', {}).get('result', {}).get('passed'),
        numerical=sections.get('equivalence', {}).get('result', {}).get('passed'),
        speed=sections.get('bench', {}).get('result', {}).get('speed_gate'))
    write_json(args.out / 'qualify.json', report)
    print('decision inputs', report['decision_inputs'], flush=True)
    return 0 if all(v is not False for v in report['decision_inputs'].values()) else EXIT_FAILED


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    raise SystemExit(main())
