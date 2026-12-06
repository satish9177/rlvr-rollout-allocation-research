"""Phase 9C GPU stages on the local RTX 5050 (inference only).

references: historical serial validation references (reference.draw sampling; serial greedy), computed once and
            keyed by their full identity; reused by every arm (checkpoint 1).
calibrate:  paged decode steps, historical full prefill, and prompt chunks by (chunk length, prefix length), for
            the simulator (checkpoint 1).
validate:   numerical and lifecycle qualification of C0-C3 against the serial references (checkpoint 2).
perf:       the frozen counterbalanced performance plan with a GPU-budget stop rule (checkpoint 2).
PHASE9C_SMOKE=1 runs reduced validation and performance sets (development only, never decision evidence).

Arms: C0 = the unchanged Phase 9B paged reservation engine; C1 = decode-first, one whole prompt per iteration;
C2 = decode-first chunked, budget 128 (primary); C3 = the same, budget 64 (secondary).

Usage: python qualify_chunked.py --model MODEL --out OUT --sections ... [--budget-s SECONDS]
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(HERE)]
spec = importlib.util.spec_from_file_location('qualify9a', V2 / 'phase9a' / 'qualify.py')
q9a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q9a)

from common import write_json  # noqa: E402
from hf_batched import divergence, greedy_flip, history_metrics, replay_serial, serial_greedy  # noqa: E402
from reference import CAPTURE_ERROR, MAX_ERROR, compare, draw, validate_row  # noqa: E402
from sampling_contract import TRAIN_SAMPLING, compare_chosen_logprobs  # noqa: E402
import engine as engine9a  # noqa: E402
import simulator as sim9a  # noqa: E402
import blocks as B  # noqa: E402
import paged_engine  # noqa: E402
import chunked as C  # noqa: E402
import chunked_engine  # noqa: E402

import torch  # noqa: E402
from transformers import DynamicCache  # noqa: E402
import batched  # noqa: E402

VERSION = 'phase9c-chunked-prefill-v1'
SMOKE = os.environ.get('PHASE9C_SMOKE') == '1'
TOTAL_BLOCKS, MAX_ACTIVE = 256, 32
ARMS = dict(C0=dict(kind='paged'), C1=dict(kind='chunked', mode='whole', budget=None),
            C2=dict(kind='chunked', mode='chunked', budget=128), C3=dict(kind='chunked', mode='chunked', budget=64))
PRIMARY = ('sampled_bursty', 'sampled_steady_4')
SECONDARY = ('sampled_steady_1', 'pressure_sampled')
ORDER = (('C0', 'C1', 'C3', 'C2'), ('C1', 'C2', 'C0', 'C3'), ('C2', 'C3', 'C1', 'C0'), ('C3', 'C0', 'C2', 'C1'))
INSTRUMENTED = ('C0', 'C2', 'C3')
ESTIMATE_S = dict(primary=25., instrumented=25., sampled_steady_1=40., pressure_sampled=30.)
VALIDATION_ROWS = 4
EXIT_FAILED = 53


class Context(q9a.Context):
    def __init__(self, args):
        super().__init__(args)
        self.pressure = json.loads((V2 / 'phase9b' / 'pressure.json').read_text(encoding='utf-8'))
        self.boundary = json.loads((HERE / 'validation.json').read_text(encoding='utf-8'))


def config(arm, rows=MAX_ACTIVE, total=TOTAL_BLOCKS):
    a = ARMS[arm]
    if a['kind'] == 'paged':
        return B.PagedConfig('reservation', total_blocks=total, max_active=rows)
    return C.ChunkedConfig(a['mode'], budget=a['budget'], total_blocks=total, max_active=rows)


def engine_for(ctx, arm, total=TOTAL_BLOCKS, profile=False):
    if ARMS[arm]['kind'] == 'paged':
        return paged_engine.PagedEngine(ctx.model, total, ctx.eos, ctx.pad, profile=profile)
    return chunked_engine.ChunkedEngine(ctx.model, total, ctx.eos, ctx.pad)


# ---------------------------------------------------------------------------------------------- references

def reference_key(ctx, kind, prompt_ids, seed, cap):
    import transformers
    identity = dict(model=ctx.base, policy=ctx.policy.receipt(), kind=kind, seed=seed, cap=cap,
                    prompt_sha256=hashlib.sha256(json.dumps(list(prompt_ids)).encode()).hexdigest(),
                    sampling=TRAIN_SAMPLING if kind == 'sample' else 'greedy',
                    reference='phase4c.reference.draw' if kind == 'sample' else 'phase7a.hf_batched.serial_greedy',
                    transformers=transformers.__version__, torch=torch.__version__)
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest(), identity


def validation_requests(ctx):
    nine_a = ctx.bench['validation'][:4 if SMOKE else None]
    boundary = ctx.boundary['requests']
    if SMOKE:
        boundary = [r for r in boundary if r['rid'] in ('b64', 'b65', 'b128', 'b129')]
    return nine_a, boundary


def make_reference(ctx, kind, r):
    if kind == 'sample':
        row = draw(ctx.model, ctx.tok, r['prompt_ids'], r['seed'], ctx.policy, r['max_tokens'])
        return dict(generated_ids=row['generated_ids'], behavior_logp=row['behavior_logp'],
                    phase1_logp=row['phase1_logp'], truncated=row['truncated'])
    row = serial_greedy(ctx.ns, r['prompt_ids'], r['max_tokens'])
    return dict(generated_ids=row['generated_ids'], truncated=row['truncated'])


def references(ctx):
    nine_a, boundary = validation_requests(ctx)
    out = {}
    tick = monotonic()
    for r in nine_a + boundary:
        for kind in ('sample', 'greedy'):
            key, identity = reference_key(ctx, kind, r['prompt_ids'], r['seed'] if kind == 'sample' else None,
                                          r['max_tokens'])
            out[key] = dict(identity=identity, rid=r['rid'], **make_reference(ctx, kind, r))
    return dict(references=out, seconds=monotonic() - tick, count=len(out))


class References:
    """The committed reference file plus in-process caches of serial replays (keyed by prompt and history)."""

    def __init__(self, ctx, path):
        self.ctx = ctx
        self.table = json.loads(Path(path).read_text(encoding='utf-8'))['references'] if Path(path).exists() else {}
        self.replays = {}
        self.computed = 0
        self.hits = 0

    def get(self, kind, r):
        key, identity = reference_key(self.ctx, kind, r['prompt_ids'], r['seed'] if kind == 'sample' else None,
                                      r['max_tokens'])
        hit = self.table.get(key)
        if hit is None or hit['identity'] != json.loads(json.dumps(identity, default=str)):
            hit = dict(identity=identity, rid=r['rid'], **make_reference(self.ctx, kind, r))
            self.table[key] = hit
            self.computed += 1
        else:
            self.hits += 1
        return hit

    def replay(self, prompt_ids, tokens):
        key = (tuple(prompt_ids), tuple(tokens))
        if key not in self.replays:
            self.replays[key] = replay_serial(self.ctx.ns, prompt_ids, tokens)
        return self.replays[key]

    def spot_check(self, items):
        """Recompute two sampled references and require bitwise equality with the cached ones."""
        out = []
        for r in items[:2]:
            fresh = make_reference(self.ctx, 'sample', r)
            cached = self.get('sample', r)
            out.append(all(fresh[k] == cached[k] for k in ('generated_ids', 'behavior_logp', 'phase1_logp')))
        return out


# ---------------------------------------------------------------------------------------------- validate

def jobs_of(items, *, spacing=None, mode='sample', cancel=None):
    """spacing None: Phase 9A staggered iteration arrivals (two every three iterations); an integer: one request
    every `spacing` iterations (each runs alone, so prompt routing sits exactly at the allowance boundary)."""
    out = []
    for k, r in enumerate(items):
        arrival = 3 * (k // 2) if spacing is None else spacing * k
        out.append(engine9a.Job(r['rid'], r['prompt_ids'], r['max_tokens'],
                                seed=r['seed'] if mode == 'sample' else None, arrival=arrival,
                                cancel=(cancel or {}).get(r['rid'])))
    return out


def serve_iter(ctx, arm, jobs, *, mode='sample', fill=0., poison=False, observe=True, rows=VALIDATION_ROWS):
    eng = engine_for(ctx, arm)
    eng.fill(fill)
    recorder = q9a.Logits() if observe else None
    results, log = eng.run(jobs, config(arm, rows), mode=mode, clock='iteration', observe=recorder,
                           poison_freed=poison)
    del eng
    torch.cuda.empty_cache()
    return results, log, recorder


def lifecycle(log, total=TOTAL_BLOCKS):
    return dict(violations=len(log['violations']), final_check=all(log['final_check'].values()),
                all_free=log['free_at_end'] == total, relocations=log.get('relocations', 0))


def numerics(ctx, refs, arm, results, recorder, items, label, mode='sample'):
    out = []
    by_rid = {r['rid']: r for r in items}
    for rid, res in sorted(results.items()):
        r = by_rid[rid]
        chunks = getattr(res, 'chunks', 1) or 1
        reference = refs.get(mode, r)
        tokens = res.generated_ids
        replay = refs.replay(r['prompt_ids'], tokens)
        history = history_metrics(recorder.rows[rid], replay, tokens)
        first = history_metrics(recorder.rows[rid][:1], replay[:1], tokens[:1])
        same = tokens == reference['generated_ids']
        row = dict(arm=arm, case=label, rid=rid, mode=mode, chunks=chunks, tokens=len(tokens), identical_to_serial=same,
                   history=history, first_token=first,
                   first_token_bitwise=bool(torch.equal(recorder.rows[rid][0], replay[0])))
        if mode == 'sample':
            record = q9a.receipt(ctx, res, r['max_tokens'])
            validate_row(record, ctx.policy, ctx.eos, r['max_tokens'])
            compare(ctx.model, [record])
            row.update(capture=record['capture'], teacher=record['numerics'],
                       bitwise_serial=same and res.behavior_logp == reference['behavior_logp'],
                       rng_untouched=getattr(res, 'rng_untouched_before_first', None),
                       divergence=None if same else divergence(
                           r['seed'], reference['generated_ids'], tokens, recorder.rows[rid],
                           refs.replay(r['prompt_ids'], reference['generated_ids'])))
        else:
            row['flip'] = None if same else greedy_flip(recorder.rows[rid], refs.replay(r['prompt_ids'],
                                                                                        reference['generated_ids']),
                                                        reference['generated_ids'], tokens)
        out.append(row)
    return out


@torch.inference_mode()
def kv_diagnostics(ctx, items, budget):
    """Per-layer max |K/V chunked - K/V full prefill| for prompts that need several chunks at this budget."""
    out = {}
    for r in items:
        prompt = r['prompt_ids']
        if len(prompt) <= budget:
            continue
        eng = chunked_engine.ChunkedEngine(ctx.model, B.blocks_for(len(prompt)), ctx.eos, ctx.pad)
        table = list(range(B.blocks_for(len(prompt))))
        for start in range(0, len(prompt), budget):
            eng._chunk(prompt[start:start + budget], start, table)
        cache = DynamicCache(config=ctx.model.config)
        ids = torch.tensor([prompt], device='cuda')
        batched._forward(ctx.model, ids, torch.ones_like(ids), torch.arange(len(prompt), device='cuda').unsqueeze(0),
                         cache, 0)
        keys = [(layer.flat_keys[:len(prompt)] - own.keys[0].transpose(0, 1)).abs().max().item()
                for layer, own in zip(eng.layers, cache.layers)]
        values = [(layer.flat_values[:len(prompt)] - own.values[0].transpose(0, 1)).abs().max().item()
                  for layer, own in zip(eng.layers, cache.layers)]
        scale = max(own.keys[0].abs().max().item() for own in cache.layers)
        out[r['rid']] = dict(chunks=-(-len(prompt) // budget), max_key=max(keys), max_value=max(values),
                             max_key_magnitude=scale, relative_key=max(keys) / scale,
                             per_layer_key=keys, per_layer_value=values)
        del eng
    torch.cuda.empty_cache()
    return out


def validate(ctx, refs):
    nine_a, boundary = validation_requests(ctx)
    receipts, checks, logs = [], {}, {}
    checks['reference_spot_check'] = refs.spot_check(nine_a)
    spacing = 40 if not SMOKE else 30
    for arm in ARMS:
        # V-A: boundary prompts, each alone (allowance = budget at admission): routing exactly at the boundaries.
        res, log, rec = serve_iter(ctx, arm, jobs_of(boundary, spacing=spacing))
        logs[f'{arm}/boundary'] = lifecycle(log)
        receipts += numerics(ctx, refs, arm, res, rec, boundary, 'boundary')
        if arm != 'C0':
            checks[f'{arm}/boundary_chunks'] = {k: v.chunks for k, v in res.items()}
        del rec
        # V-B: Phase 9A validation requests, staggered: requests join during decoding; allowance varies.
        res, log, rec = serve_iter(ctx, arm, jobs_of(nine_a))
        logs[f'{arm}/staggered'] = lifecycle(log)
        receipts += numerics(ctx, refs, arm, res, rec, nine_a, 'staggered')
        base = res
        del rec
        # Greedy (near-tie rule) on the staggered set.
        res, log, rec = serve_iter(ctx, arm, jobs_of(nine_a, mode='greedy'), mode='greedy')
        logs[f'{arm}/greedy'] = lifecycle(log)
        receipts += numerics(ctx, refs, arm, res, rec, nine_a, 'greedy', mode='greedy')
        del rec
        if arm in ('C2', 'C3'):
            # Poisoning (every block and position 1e3 at start; every freed block 1e3 on release) and replay.
            again, log_a, _ = serve_iter(ctx, arm, jobs_of(nine_a), observe=False)
            dirty, log_d, _ = serve_iter(ctx, arm, jobs_of(nine_a), observe=False, fill=1e3, poison=True)
            logs[f'{arm}/replay'], logs[f'{arm}/poison'] = lifecycle(log_a), lifecycle(log_d)
            checks[f'{arm}/replay_bitwise'] = q9a.bitwise(base, again)
            checks[f'{arm}/poisoned_bitwise'] = q9a.bitwise(base, dirty)
            checks[f'{arm}/kv'] = kv_diagnostics(ctx, boundary, ARMS[arm]['budget'])
    # Cancellation under C2: the long boundary prompt is cancelled mid-prefill, a queued and a decoding request too.
    items = sorted(boundary, key=lambda r: -len(r['prompt_ids']))[:1] + nine_a
    jobs = jobs_of(items)
    long_rid = items[0]['rid']
    cancel = {long_rid: 1, nine_a[-1]['rid']: 2, nine_a[0]['rid']: 6}
    jobs = jobs_of(items, cancel=cancel)
    res, log, _ = serve_iter(ctx, 'C3', jobs, observe=False)
    full, _, _ = serve_iter(ctx, 'C3', jobs_of(items), observe=False)
    logs['C3/cancel'] = lifecycle(log)
    checks['cancellation'] = dict(
        statuses={k: res[k].status for k in cancel}, tokens={k: len(res[k].generated_ids) for k in cancel},
        long_started_prefill=bool(res[long_rid].work), long_emitted=len(res[long_rid].generated_ids),
        prefixes=all(res[k].generated_ids == full[k].generated_ids[:len(res[k].generated_ids)] for k in cancel),
        others_finished=all(res[k].status == 'finished' for k in res if k not in cancel))
    # Capacity rejection (a request larger than an 8-block pool) and duplicate-identity refusal.
    big = engine9a.Job('big', list(range(10, 140)), 10, seed=1)
    eng = chunked_engine.ChunkedEngine(ctx.model, 8, ctx.eos, ctx.pad)
    small, log = eng.run(jobs_of(nine_a[:1]) + [big], C.ChunkedConfig('chunked', budget=128, total_blocks=8,
                                                                       max_active=4), clock='iteration')
    logs['capacity'] = lifecycle(log, 8)
    try:
        eng.run(jobs_of(nine_a) * 2, C.ChunkedConfig('chunked', budget=128, total_blocks=8, max_active=4))
        refused = False
    except ValueError:
        refused = True
    del eng
    torch.cuda.empty_cache()
    checks['capacity'] = dict(rejected=small['big'].status == 'rejected', duplicate_refused=refused)
    checks['lifecycle'] = logs
    checks['policy_unchanged'] = q9a.checksum(ctx.parameters) == ctx.checksum
    checks['references'] = dict(cached_hits=refs.hits, computed=refs.computed, replays=len(refs.replays))
    gates, summary = gate(receipts, checks)
    return dict(gates=gates, passed=all(gates.values()), summary=summary, checks=checks), receipts


def gate(receipts, checks):
    sampled = [r for r in receipts if r['mode'] == 'sample']
    greedy = [r for r in receipts if r['mode'] == 'greedy']
    diverged = [r['divergence'] for r in sampled if r['divergence']]
    flips = [r['flip'] for r in greedy if r['flip']]
    single = [r for r in receipts if r['chunks'] <= 1]
    multi = [r for r in receipts if r['chunks'] > 1]
    logs = checks['lifecycle'].values()
    c = checks['cancellation']
    gates = dict(
        N1_capture=all(r['capture']['passed'] for r in sampled),
        N2_teacher=all(r['teacher']['passed'] for r in sampled),
        N3_identical_history=all(r['history']['max_chosen_logp'] <= MAX_ERROR and r['history']['max_tv'] <= MAX_ERROR
                                 for r in receipts),
        N4_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged),
        N4_first_token_bitwise_full_prefill=all(r['first_token_bitwise'] for r in single),
        N4_first_token_contract_multi_chunk=all(r['first_token']['max_chosen_logp'] <= MAX_ERROR
                                                and r['first_token']['max_tv'] <= MAX_ERROR for r in multi),
        N5_greedy_near_ties=all(f['serial_top2_gap'] <= MAX_ERROR and f['tokens_are_serial_top2'] for f in flips),
        N6_lifecycle=c['prefixes'] and c['others_finished'] and c['long_started_prefill'] and c['long_emitted'] == 0
        and all(s == 'cancelled' for s in c['statuses'].values()) and checks['capacity']['rejected']
        and checks['capacity']['duplicate_refused'] and checks['policy_unchanged'],
        L_rng_untouched_before_first=all(r['rng_untouched'] is not False for r in sampled),
        B1_B2_ownership_conservation_ledger=all(l['violations'] == 0 and l['final_check'] and l['all_free'] for l in logs),
        B3_stale_and_future_positions=all(v for k, v in checks.items() if k.endswith(('replay_bitwise', 'poisoned_bitwise'))),
        B6_zero_relocation=all(l['relocations'] == 0 for l in logs),
        references_reproduce=all(checks['reference_spot_check']),
        chunked_path_exercised=bool(multi))
    summary = dict(
        rows=dict(sampled=len(sampled), greedy=len(greedy), multi_chunk=len(multi), single=len(single)),
        identical_to_serial=sum(r['identical_to_serial'] for r in receipts), divergences=len(diverged),
        greedy_flips=len(flips),
        max_capture=max(r['capture']['max_abs_diff'] for r in sampled),
        max_teacher=max(r['teacher']['max_abs_diff'] for r in sampled),
        max_history_chosen=max(r['history']['max_chosen_logp'] for r in receipts),
        max_history_tv=max(r['history']['max_tv'] for r in receipts),
        max_first_token_chosen_multi=max((r['first_token']['max_chosen_logp'] for r in multi), default=None),
        max_first_token_tv_multi=max((r['first_token']['max_tv'] for r in multi), default=None),
        not_applicable=['B4 (C0 is the Phase 9B engine itself)', 'B5 and optimistic-preemption gates'])
    return gates, summary


# ---------------------------------------------------------------------------------------------- calibrate

@torch.inference_mode()
def calibrate(ctx):
    import numpy as np
    filler = [t for r in ctx.bench['forced'] for t in r['prompt_ids']]
    eng = chunked_engine.ChunkedEngine(ctx.model, TOTAL_BLOCKS, ctx.eos, ctx.pad)
    table = list(range(B.blocks_for(512)))
    out = dict(full={}, chunk={}, decode={})
    for size in (20, 64, 128, 256):
        ids = filler[:size]
        eng._prefill(ids, table)
        out['full'][size] = q9a.timed(lambda ids=ids: eng._prefill(ids, table), 5)
    for start in (0, 64, 128, 256):
        for size in (32, 64, 96, 128):
            ids = filler[start:start + size]
            eng._chunk(ids, start, table)
            out['chunk'][f'{size}@{start}'] = q9a.timed(lambda ids=ids, s=start: eng._chunk(ids, s, table), 5)
    for window in (64, 256, 448):
        for width in (1, 4, 8, 16, 32):
            positions, tokens = [window - 1] * width, [ctx.pad] * width
            n = B.blocks_for(window)
            tables = [[(r * n + k) % TOTAL_BLOCKS for k in range(n)] for r in range(width)]
            eng._decode(tokens, positions, tables)
            out['decode'][f'{width}x{window}'] = q9a.timed(lambda: eng._decode(tokens, positions, tables), 6)
    logits = torch.randn(8, ctx.model.config.vocab_size, device='cuda')
    gens = [torch.Generator(device='cuda').manual_seed(i) for i in range(8)]

    def sample(w):
        probs = torch.softmax(logits[:w], dim=-1)
        t = torch.cat([torch.multinomial(probs[j:j + 1], 1, generator=gens[j]) for j in range(w)])
        torch.cat((t.double(), probs.gather(1, t).log().double()), dim=1).tolist()
    sampling = {w: q9a.timed(lambda w=w: sample(w), 8) for w in (1, 8)}
    del eng
    torch.cuda.empty_cache()
    per_row = (sampling[8] - sampling[1]) / 7
    a, b = np.linalg.lstsq(np.array([[1, s] for s in out['full']]), np.array(list(out['full'].values())), rcond=None)[0]
    rows = [(int(k.split('x')[0]), int(k.split('x')[1]), v) for k, v in out['decode'].items()]
    c, d, e = np.linalg.lstsq(np.array([[1, w, w * t] for w, t, _ in rows]), np.array([v for *_, v in rows]),
                              rcond=None)[0]
    chunks = [(int(k.split('@')[0]), int(k.split('@')[1]), v) for k, v in out['chunk'].items()]
    f, g, h, i = np.linalg.lstsq(np.array([[1, n, s + n, n * (s + n)] for n, s, _ in chunks]),
                                 np.array([v for *_, v in chunks]), rcond=None)[0]
    fixed = sampling[1] - per_row
    out['sampling'] = sampling
    out['cost'] = dict(prefill_base=float(a + fixed), prefill_per_token=float(b), step_base=float(c + fixed),
                       step_per_row=float(d), step_per_row_token=float(e), sample_per_row=float(per_row),
                       copy_per_row=0., gather_per_row_token=0., chunk_base=float(f), chunk_per_token=float(g),
                       chunk_per_window=float(h), chunk_per_pair=float(i))
    out['fit_residuals'] = dict(
        full={k: float(v - (a + b * k)) for k, v in out['full'].items()},
        chunk={f'{n}@{s}': float(v - (f + g * n + h * (s + n) + i * n * (s + n))) for n, s, v in chunks},
        decode={f'{w}x{t}': float(v - (c + d * w + e * w * t)) for w, t, v in rows})
    return out


# ---------------------------------------------------------------------------------------------- perf

def trace_jobs(ctx, name):
    if name in ctx.pressure['traces']:
        trace = ctx.pressure['traces'][name]
        source = {r['rid']: r for r in ctx.pressure['requests']}
        items = trace['requests'][:8 if SMOKE else None]
        return [engine9a.Job(t['rid'], source[t['rid']]['prompt_ids'], source[t['rid']]['max_tokens'],
                             seed=source[t['rid']]['seed'], arrival=t['arrival']) for t in items]
    return q9a.jobs_for(ctx.bench, name)


def plan():
    """The frozen run order: primary repetitions in the Williams square, the two traces alternating which goes
    first; then the instrumented attribution runs; then the secondary traces (budget permitting)."""
    out = []
    for rep, order in enumerate(ORDER[:1] if SMOKE else ORDER):
        for trace in (PRIMARY if rep % 2 == 0 else PRIMARY[::-1]):
            out += [dict(trace=trace, arm=arm, rep=rep, kind='primary') for arm in order]
    out += [dict(trace='sampled_steady_4', arm=arm, rep='instrumented', kind='instrumented') for arm in INSTRUMENTED]
    if not SMOKE:
        for trace in SECONDARY:
            out += [dict(trace=trace, arm=arm, rep=0, kind='secondary') for arm in ORDER[0]]
    return out


def serve(ctx, item):
    arm, name = item['arm'], item['trace']
    jobs = trace_jobs(ctx, name)
    profiled = item['kind'] == 'instrumented'
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    started = q9a.utc()
    tick = perf_counter()
    eng = engine_for(ctx, arm, profile=profiled and ARMS[arm]['kind'] == 'paged')
    if ARMS[arm]['kind'] == 'paged':
        results, log = eng.run(jobs, config(arm), clock='wall')
        profile = None
    else:
        results, log = eng.run(jobs, config(arm), clock='wall', profile_work=profiled)
        profile = log.get('work_profile')
    if profiled and ARMS[arm]['kind'] == 'paged':
        torch.cuda.synchronize()
        profile = dict(gather=[s.elapsed_time(e) / 1e3 for s, e in eng.profile])
    wall = perf_counter() - tick
    torch.cuda.synchronize()
    stopped = q9a.utc()
    mem = dict(q9a.memory(), baseline_allocated=baseline, pool_bytes=eng.kv_bytes)
    del eng
    torch.cuda.empty_cache()
    iterations = log.pop('iterations')
    records = engine9a.to_records(results)
    summary = sim9a.summarize(records, log['makespan'])
    steps = [i for i in iterations if i.get('width')]
    prompt_iterations = [i['start'] for i in iterations if i.get('work') or i.get('prefill_tokens')]
    per_request = {}
    for rid, r in results.items():
        gaps = [b - a for a, b in zip(r.token_times, r.token_times[1:])]
        works = getattr(r, 'work', [])
        per_request[rid] = dict(
            arrival=r.arrival, admitted=r.admitted, first=r.token_times[0] if r.token_times else None,
            finished=r.finished, tokens=len(r.generated_ids), chunks=getattr(r, 'chunks', 1),
            prefill_started=works[0][4] if works else r.admitted,
            interruptions=sum(1 for s in prompt_iterations if r.token_times and r.token_times[0] < s < r.token_times[-1]),
            max_gap=max(gaps, default=None), p99_gap=sorted(gaps)[int(.99 * (len(gaps) - 1))] if gaps else None)
    return dict(trace=name, arm=arm, rep=item['rep'], kind=item['kind'], started=started, stopped=stopped,
                wall_s=wall, summary=summary, memory=mem, profile=profile,
                capacity=dict(mean_live=sum(i['width'] for i in steps) / len(steps) if steps else 0.,
                              max_decoding=max((i['width'] for i in steps), default=0), decode_steps=len(steps)),
                timing=dict(decode_s=sum(i.get('decode_s', 0.) for i in iterations), sleep_s=log.get('sleep_s', 0.),
                            prompt_items=log.get('full_prompts', 0) + log.get('chunk_items', 0),
                            chunk_items=log.get('chunk_items', 0), chunk_tokens=log.get('chunk_tokens', 0),
                            gather_bytes=log.get('gather_bytes', 0)),
                lifecycle=dict(violations=len(log.get('violations', [])), final_check=log.get('final_check')),
                statuses={k: r.status for k, r in results.items()},
                tokens={k: r.generated_ids for k, r in results.items()},
                token_times={k: r.token_times for k, r in results.items()},
                arrivals={k: r.arrival for k, r in results.items()}, per_request=per_request,
                capture_max=max((abs(x - y) for r in results.values() for x, y in zip(r.behavior_logp, r.phase1_logp)),
                                default=0.),
                iterations=[{k: v for k, v in i.items() if k not in ('admitted', 'resumed')} for i in iterations])


def perf(ctx, out_dir, budget_s, started):
    sink = out_dir / 'perf'
    sink.mkdir()
    warm = engine9a.Job('w0', ctx.bench['forced'][0]['prompt_ids'], 16, seed=1, ignore_eos=True)
    long = engine9a.Job('w1', ctx.bench['forced'][1]['prompt_ids'] * 2, 8, seed=2, ignore_eos=True)
    for arm in ARMS:
        engine_for(ctx, arm).run([warm, long], config(arm), clock='wall')
        torch.cuda.empty_cache()
    runs, skipped, stop = [], [], None
    for item in plan():
        estimate = ESTIMATE_S[item['kind'] if item['kind'] != 'secondary' else item['trace']]
        remaining = budget_s - (monotonic() - started)
        if stop or remaining < estimate:
            stop = stop or f'budget: {remaining:.0f} s left before {item["trace"]}/{item["arm"]} (estimate {estimate} s)'
            skipped.append(dict(item, reason=stop))
            continue
        if not q9a.on_ac():
            stop = f'AC power lost before {item["trace"]}/{item["arm"]}'
            skipped.append(dict(item, reason=stop))
            continue
        result = serve(ctx, item)
        file = f'perf/{item["trace"]}.{item["arm"]}.{item["rep"]}.json'
        write_json(out_dir / file, result)
        runs.append(dict(item, file=file, started=result['started'], stopped=result['stopped'], wall_s=result['wall_s']))
        print(f'{item["trace"]} {item["arm"]} {item["rep"]} {result["wall_s"]:.1f}s '
              f'tok/s {result["summary"]["output_tokens_per_s"]:.1f} itl99 {result["summary"]["itl"]["p99"]:.3f}',
              flush=True)
        if result['lifecycle']['violations']:
            stop = f'lifecycle violation in {item["trace"]}/{item["arm"]}'
    return dict(runs=runs, skipped=skipped, stop=stop, plan=plan(), budget_s=budget_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sections', default='validate,perf')
    parser.add_argument('--budget-s', type=float, default=1500.)
    parser.add_argument('--references', type=Path, default=HERE / 'references.json')
    args = parser.parse_args()
    args.bench = V2 / 'phase9a' / 'benchmark.json'
    args.workload = args.bench
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = Context(args)
    report = dict(version=VERSION, smoke=SMOKE, policy=ctx.policy.receipt(), startup_s=monotonic() - started,
                  model_memory=q9a.memory(), budget_s=args.budget_s, sections={})
    refs = References(ctx, args.references)
    status = 0
    for name in args.sections.split(','):
        tick = monotonic()
        torch.cuda.reset_peak_memory_stats()
        if name == 'references':
            result = references(ctx)
            write_json(args.out / 'references.json', result)
            result = dict(count=result['count'], seconds=result['seconds'])
        elif name == 'calibrate':
            result = calibrate(ctx)
        elif name == 'validate':
            result, receipts = validate(ctx, refs)
            write_json(args.out / 'validation_receipts.json', receipts)
            if not result['passed']:
                status = EXIT_FAILED
        elif name == 'perf':
            if status:
                result = dict(skipped='numerical or lifecycle qualification failed: no timed runs (BLOCKED)')
            else:
                result = perf(ctx, args.out, args.budget_s, started)
        report['sections'][name] = dict(result=result, seconds=monotonic() - tick, finished=q9a.utc(),
                                        peak_reserved=torch.cuda.max_memory_reserved())
        write_json(args.out / 'qualify.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    cap = q9a.MEMORY_FRACTION * torch.cuda.get_device_properties(0).total_memory
    peak = max(v['peak_reserved'] for v in report['sections'].values())
    report['memory_gate'] = dict(cap_bytes=cap, peak_reserved_bytes=peak, passed=peak <= cap)
    report['policy_unchanged'] = q9a.checksum(ctx.parameters) == ctx.checksum
    write_json(args.out / 'qualify.json', report)
    validation = report['sections'].get('validate', {}).get('result', {})
    print('validation gates', validation.get('gates'), 'memory', report['memory_gate']['passed'], flush=True)
    return status or (0 if report['memory_gate']['passed'] and report['policy_unchanged'] else EXIT_FAILED)


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    raise SystemExit(main())
