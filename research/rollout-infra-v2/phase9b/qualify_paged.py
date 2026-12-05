"""Phase 9B GPU stages on the local RTX 5050 (inference only).

validate:  Stage 5 gates N1-N7 (Phase 9A, unchanged) and B1-B6 (paging lifecycle) for arm A1, against the
           historical serial path, the historical singleton teacher and the Phase 9A slot engine.
calibrate: prefill + K/V transfer, decode steps (slot and paged) by width and window, gather alone, decode
           workspace memory; the frozen gather-overhead bound is evaluated here.
predict:   simulator predictions for every trace and arm before measurement.
perf:      Phase 9A traces + the frozen memory-pressure traces; arms slot (Phase 9A engine, 8 x 512),
           paged_reservation and paged_optimistic (256 blocks of 16 = the same 4,096-token KV pool, 32 rows), and the
           equal-concurrency diagnostic paged_eq8 (reservation, 8 rows); primary traces repeated three times with
           rotated arm order; one separately profiled run (CUDA events around every gather).

Usage: python qualify_paged.py --model MODEL --out OUT [--sections validate,calibrate,predict,perf]
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(HERE)]
spec = importlib.util.spec_from_file_location('qualify9a', V2 / 'phase9a' / 'qualify.py')
q9a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q9a)

from common import write_json  # noqa: E402
from hf_batched import greedy_flip, history_metrics, replay_serial, serial_greedy  # noqa: E402
from reference import MAX_ERROR  # noqa: E402
import engine as engine9a  # noqa: E402
import simulator as sim9a  # noqa: E402
import blocks as B  # noqa: E402
import paged_engine  # noqa: E402
import paged_sim  # noqa: E402

import torch  # noqa: E402

VERSION = 'phase9b-paged-kv-v1'
SMOKE = os.environ.get('PHASE9A_SMOKE') == '1'
TOTAL_BLOCKS, SLOTS, LENGTH = 256, 8, 512
ARMS = dict(slot=dict(kind='slot', max_active=SLOTS),
            paged_reservation=dict(kind='paged', policy='reservation', max_active=32),
            paged_optimistic=dict(kind='paged', policy='optimistic', max_active=32),
            paged_eq8=dict(kind='paged', policy='reservation', max_active=SLOTS))
MAIN = ('slot', 'paged_reservation', 'paged_optimistic')
PRIMARY = ('sampled_steady_4', 'pressure_sampled')
REPEATS = 3
# Preemption validation: the smallest pool that fits the longest validation request (blocks(280 + 48 - 1) = 21)
# with watermark 0, so admissions fill the pool and decode growth must preempt. Performance arms keep the frozen
# watermark (blocks.WATERMARK).
VALIDATION_ROWS, VALIDATION_TIGHT, VALIDATION_WATERMARK = 4, 21, 0
EXIT_FAILED = 52


class Context(q9a.Context):
    def __init__(self, args):
        super().__init__(args)
        self.pressure = json.loads((HERE / 'pressure.json').read_text(encoding='utf-8'))


def paged_config(policy, total, rows, watermark=B.WATERMARK):
    return B.PagedConfig(policy, total_blocks=total, max_active=rows, watermark=watermark)


def pserve(ctx, jobs, policy, total, rows, *, mode='sample', fill=0., observe=True, poison=False,
           watermark=B.WATERMARK):
    eng = paged_engine.PagedEngine(ctx.model, total, ctx.eos, ctx.pad)
    eng.fill(fill)
    recorder = q9a.Logits() if observe else None
    results, log = eng.run(jobs, paged_config(policy, total, rows, watermark), mode=mode, clock='iteration',
                           observe=recorder, poison_freed=poison)
    del eng
    torch.cuda.empty_cache()
    return results, log, recorder


def lifecycle(log, total):
    return dict(violations=len(log['violations']), final_check=all(log['final_check'].values()),
                all_free=log['free_at_end'] == total, relocations=log['relocations'], preemptions=log['preemptions'])


# ---------------------------------------------------------------------------------------------- validate

def validate(ctx):
    items = ctx.bench['validation'][:4 if SMOKE else None]
    caps = {v['rid']: v['max_tokens'] for v in items}
    receipts, checks, logs = [], {}, {}
    # PV1: reservation, 4 rows, staggered arrivals (requests join running batches; cross-block decoding;
    # partially filled final blocks), full numerics against serial; and B4 against the Phase 9A slot engine.
    base, log, recorder = pserve(ctx, q9a.validation_jobs(ctx), 'reservation', TOTAL_BLOCKS, VALIDATION_ROWS)
    logs['PV1'] = lifecycle(log, TOTAL_BLOCKS)
    slot = engine9a.SlotEngine(ctx.model, VALIDATION_ROWS, LENGTH, ctx.eos, ctx.pad)
    sresults, _, srecorder = q9a.serve(ctx, slot, q9a.validation_jobs(ctx))
    del slot
    torch.cuda.empty_cache()
    b4 = [history_metrics(recorder.rows[k], srecorder.rows[k], base[k].generated_ids) for k in base
          if base[k].generated_ids == sresults[k].generated_ids] or [dict(max_chosen_logp=float('inf'), max_tv=float('inf'))]
    checks['B4_vs_slot_engine'] = dict(
        tokens_identical=sum(base[k].generated_ids == sresults[k].generated_ids for k in base), requests=len(base),
        bitwise_logits=sum(all(torch.equal(a, b) for a, b in zip(recorder.rows[k], srecorder.rows[k])) for k in base),
        max_chosen=max(h['max_chosen_logp'] for h in b4), max_tv=max(h['max_tv'] for h in b4))
    del srecorder
    receipts += q9a.numerics(ctx, base, recorder, caps, 'PV1-reservation')
    del recorder
    # PV2: optimistic admission on the tight 21-block pool (watermark 0): forced preemption, recomputation of
    # prompt + generated tokens, random-stream continuation; full numerics against serial.
    tight, log, recorder = pserve(ctx, q9a.validation_jobs(ctx), 'optimistic', VALIDATION_TIGHT, 8,
                                 watermark=VALIDATION_WATERMARK)
    logs['PV2'] = lifecycle(log, VALIDATION_TIGHT)
    receipts += q9a.numerics(ctx, tight, recorder, caps, 'PV2-preemption')
    del recorder
    checks['B5_preemption'] = dict(
        preemptions=log['preemptions'], recompute_tokens=log['recompute_tokens'],
        preempted_requests=sum(r.preemptions > 0 for r in tight.values()),
        rng_roundtrips=sum(len(r.rng_roundtrip) for r in tight.values()),
        rng_exact=all(all(r.rng_roundtrip) and len(r.rng_roundtrip) == r.preemptions for r in tight.values()),
        tokens_identical_to_unpreempted=sum(tight[k].generated_ids == base[k].generated_ids for k in base),
        no_duplicates=all(len(r.generated_ids) == len(r.token_times) <= caps[k] for k, r in tight.items()))
    # PV3: replay and poisoning (every block 1e3 at start, every freed block 1e3 on release), bitwise.
    again, log3, _ = pserve(ctx, q9a.validation_jobs(ctx), 'optimistic', VALIDATION_TIGHT, 8, observe=False,
                           watermark=VALIDATION_WATERMARK)
    dirty, log4, _ = pserve(ctx, q9a.validation_jobs(ctx), 'optimistic', VALIDATION_TIGHT, 8, observe=False,
                            fill=1e3, poison=True, watermark=VALIDATION_WATERMARK)
    logs['PV3-replay'], logs['PV3-poison'] = lifecycle(log3, VALIDATION_TIGHT), lifecycle(log4, VALIDATION_TIGHT)
    checks['B3_replay_bitwise'] = q9a.bitwise(tight, again)
    checks['B3_poisoned_bitwise'] = q9a.bitwise(tight, dirty)
    # PV4: reversed arrival order (reservation).
    reordered, log, _ = pserve(ctx, q9a.validation_jobs(ctx, reverse=True), 'reservation', TOTAL_BLOCKS,
                               VALIDATION_ROWS, observe=False)
    logs['PV4'] = lifecycle(log, TOTAL_BLOCKS)
    receipts += q9a.light(ctx, reordered, caps, 'PV4-reordered', base)
    # PV5: cancellation (queued and running) under memory pressure.
    rids = sorted(caps)
    cancel = {rids[0]: 4, rids[-1]: 2, rids[len(rids) // 2]: 9} if not SMOKE else {rids[0]: 4}
    cut, log, _ = pserve(ctx, q9a.validation_jobs(ctx, cancel=cancel), 'optimistic', VALIDATION_TIGHT, 8,
                         observe=False, watermark=VALIDATION_WATERMARK)
    logs['PV5'] = lifecycle(log, VALIDATION_TIGHT)
    checks['N6_cancellation'] = dict(
        statuses={k: cut[k].status for k in cancel}, partial_tokens={k: len(cut[k].generated_ids) for k in cancel},
        prefixes=all(cut[k].generated_ids == tight[k].generated_ids[:len(cut[k].generated_ids)] for k in cancel),
        others_finished=all(cut[k].status == 'finished' for k in caps if k not in cancel))
    receipts += q9a.light(ctx, {k: v for k, v in cut.items() if k not in cancel}, caps, 'PV5-after-cancel', tight)
    # PV6: greedy (reservation) against the historical serial greedy path.
    greedy_jobs = [engine9a.Job(j.rid, j.prompt_ids, j.max_tokens, arrival=j.arrival) for j in q9a.validation_jobs(ctx)]
    greedy, log, recorder = pserve(ctx, greedy_jobs, 'reservation', TOTAL_BLOCKS, VALIDATION_ROWS, mode='greedy')
    logs['PV6'] = lifecycle(log, TOTAL_BLOCKS)
    for rid, r in sorted(greedy.items()):
        reference = serial_greedy(ctx.ns, r.prompt_ids, caps[rid])
        same = r.generated_ids == reference['generated_ids']
        receipts.append(dict(case='PV6-greedy', rid=rid, identical_to_serial=same,
                             history=history_metrics(recorder.rows[rid],
                                                     replay_serial(ctx.ns, r.prompt_ids, r.generated_ids),
                                                     r.generated_ids),
                             flip=None if same else greedy_flip(recorder.rows[rid],
                                                                replay_serial(ctx.ns, r.prompt_ids,
                                                                              reference['generated_ids']),
                                                                reference['generated_ids'], r.generated_ids)))
    del recorder
    # PV7: capacity rejection (a request larger than a 4-block pool) and duplicate-identity refusal.
    big = engine9a.Job('big', list(range(10, 110)), 40, seed=1)        # blocks(139) = 9 > 8
    small, log, _ = pserve(ctx, q9a.validation_jobs(ctx)[:2] + [big], 'optimistic', 8, 8, observe=False)
    logs['PV7'] = lifecycle(log, 8)
    try:
        pserve(ctx, q9a.validation_jobs(ctx) * 2, 'reservation', TOTAL_BLOCKS, 4, observe=False)
        refused = False
    except ValueError:
        refused = True
    checks['N6_capacity'] = dict(rejected=small['big'].status == 'rejected', duplicate_refused=refused)
    checks['lifecycle'] = logs
    checks['policy_unchanged'] = q9a.checksum(ctx.parameters) == ctx.checksum
    gates, summary = gate(receipts, checks)
    return dict(gates=gates, passed=all(gates.values()), summary=summary, checks=checks), receipts


def gate(receipts, checks):
    sampled = [r for r in receipts if 'history' in r and r['case'] != 'PV6-greedy']
    light = [r for r in receipts if r['case'].startswith(('PV4', 'PV5'))]
    greedy = [r for r in receipts if r['case'] == 'PV6-greedy']
    diverged = [r['divergence'] for r in sampled if r['divergence']]
    flips = [r['flip'] for r in greedy if r['flip']]
    history = [r['history'] for r in sampled + greedy]
    logs = checks['lifecycle'].values()
    b4, b5, cancel = checks['B4_vs_slot_engine'], checks['B5_preemption'], checks['N6_cancellation']
    gates = dict(
        N1_capture=all(r['capture']['passed'] for r in sampled + light),
        N2_teacher=all(r['teacher']['passed'] for r in sampled + light),
        N3_identical_history=all(h['max_chosen_logp'] <= MAX_ERROR and h['max_tv'] <= MAX_ERROR for h in history),
        N4_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged)
        and all(r['first_token_bitwise'] for r in sampled if r['case'] == 'PV1-reservation'),
        N5_greedy_near_ties=all(f['serial_top2_gap'] <= MAX_ERROR and f['tokens_are_serial_top2'] for f in flips),
        N6_lifecycle=cancel['prefixes'] and cancel['others_finished']
        and all(s == 'cancelled' for s in cancel['statuses'].values()) and checks['N6_capacity']['rejected']
        and checks['N6_capacity']['duplicate_refused'] and checks['policy_unchanged'],
        B1_ownership_B2_conservation=all(l['violations'] == 0 and l['final_check'] and l['all_free'] for l in logs),
        B3_stale_blocks=checks['B3_replay_bitwise'] and checks['B3_poisoned_bitwise'],
        B4_equivalence_to_slot_engine=b4['tokens_identical'] == b4['requests'] and b4['max_chosen'] <= MAX_ERROR
        and b4['max_tv'] <= MAX_ERROR,
        B5_preemption_resume=b5['preemptions'] > 0 and b5['rng_exact'] and b5['no_duplicates'],
        B6_zero_relocation=all(l['relocations'] == 0 for l in logs))
    summary = dict(
        rows=dict(sampled=len(sampled), light=len(light), greedy=len(greedy)),
        sampled_identical_to_serial=sum(r['identical_to_serial'] for r in sampled),
        greedy_identical_to_serial=sum(r['identical_to_serial'] for r in greedy),
        light_identical_to_reference=sum(r['identical_to_reference'] for r in light),
        divergences=len(diverged), greedy_flips=len(flips),
        max_capture=max(r['capture']['max_abs_diff'] for r in sampled + light),
        max_teacher=max(r['teacher']['max_abs_diff'] for r in sampled + light),
        max_teacher_mean=max(r['teacher']['mean_abs_diff'] for r in sampled + light),
        max_history_chosen=max(h['max_chosen_logp'] for h in history),
        max_history_tv=max(h['max_tv'] for h in history),
        resumed_rows_first_token_bitwise=sum(r['first_token_bitwise'] for r in sampled if r['case'] == 'PV2-preemption'))
    return gates, summary


# ---------------------------------------------------------------------------------------------- calibrate

@torch.inference_mode()
def calibrate(ctx):
    import numpy as np
    filler = [t for r in ctx.bench['forced'] for t in r['prompt_ids']]
    out = dict(prefill={}, slot_decode={}, paged_decode={}, gather={}, workspace={})
    slot = engine9a.SlotEngine(ctx.model, SLOTS, LENGTH, ctx.eos, ctx.pad)
    paged = paged_engine.PagedEngine(ctx.model, TOTAL_BLOCKS, ctx.eos, ctx.pad)
    table = list(range(B.blocks_for(LENGTH)))
    for size in (20, 64, 128, 256):
        ids = filler[:size]
        slot._prefill(ids, 0)
        paged._prefill(ids, table)
        out['prefill'][size] = dict(slot=q9a.timed(lambda ids=ids: slot._prefill(ids, 0), 5),
                                    paged=q9a.timed(lambda ids=ids: paged._prefill(ids, table), 5))
    for window in (64, 256, 448):
        for width in (1, 2, 4, 8, 16, 32):
            positions, tokens = [window - 1] * width, [ctx.pad] * width
            n = B.blocks_for(window)
            tables = [[(r * n + k) % TOTAL_BLOCKS for k in range(n)] for r in range(width)]
            if width <= SLOTS:
                slot._decode(tokens, positions)
                out['slot_decode'][f'{width}x{window}'] = q9a.timed(lambda: slot._decode(tokens, positions), 8)
            paged._decode(tokens, positions, tables)
            out['paged_decode'][f'{width}x{window}'] = q9a.timed(lambda: paged._decode(tokens, positions, tables), 8)
            index = torch.tensor(tables, device='cuda').view(-1)

            def gather(index=index):
                for k, v in zip(paged.keys, paged.values):
                    k.index_select(0, index)
                    v.index_select(0, index)
            out['gather'][f'{width}x{window}'] = q9a.timed(gather, 8)
            if window == 448 and width in (8, 32):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                paged._decode(tokens, positions, tables)
                torch.cuda.synchronize()
                paged_peak = torch.cuda.max_memory_allocated() - before
                slot_peak = None
                if width <= SLOTS:
                    torch.cuda.reset_peak_memory_stats()
                    slot._decode(tokens, positions)
                    torch.cuda.synchronize()
                    slot_peak = torch.cuda.max_memory_allocated() - before
                out['workspace'][f'{width}x{window}'] = dict(paged_bytes=paged_peak, slot_bytes=slot_peak)
    out['pool_bytes'] = dict(slot=slot.kv_bytes, paged=paged.kv_bytes)
    del slot, paged
    torch.cuda.empty_cache()
    # Frozen gather-overhead bound: at width 8, gather <= 15% of the paged decode step at every window.
    out['gather_share_w8'] = {w: out['gather'][f'8x{w}'] / out['paged_decode'][f'8x{w}'] for w in (64, 256, 448)}
    out['gather_bound_passed'] = all(v <= .15 for v in out['gather_share_w8'].values())
    # Cost models (least squares), as Phase 9A: prefill = a + b P; decode = c + d w + e w T.
    def fit(table_):
        rows = [(int(k.split('x')[0]), int(k.split('x')[1]), v) for k, v in table_.items()]
        x = np.array([[1, w, w * t] for w, t, _ in rows])
        return np.linalg.lstsq(x, np.array([v for _, _, v in rows]), rcond=None)[0]

    def fit_prefill(kind):
        x = np.array([[1, s] for s in out['prefill']])
        return np.linalg.lstsq(x, np.array([v[kind] for v in out['prefill'].values()]), rcond=None)[0]
    per_row_sample = 1.91e-4   # Phase 9A calibrated sampling cost per row (phase9a-local-001)
    costs = {}
    for kind, table_ in (('slot', out['slot_decode']), ('paged', out['paged_decode'])):
        c, d, e = fit(table_)
        a, b = fit_prefill(kind)
        costs[kind] = dict(prefill_base=float(a), prefill_per_token=float(b), step_base=float(c),
                           step_per_row=float(d), step_per_row_token=float(e), sample_per_row=per_row_sample,
                           copy_per_row=0., gather_per_row_token=0.)
    out['cost'] = costs
    return out


# ---------------------------------------------------------------------------------------------- predict / perf

def trace_jobs(ctx, name):
    if name in ctx.pressure['traces']:
        trace = ctx.pressure['traces'][name]
        source = {r['rid']: r for r in ctx.pressure['requests']}
        items = trace['requests'][:8 if SMOKE else None]
        return [engine9a.Job(source[t['rid']]['rid'], source[t['rid']]['prompt_ids'],
                             t.get('max_tokens', source[t['rid']]['max_tokens']), seed=source[t['rid']]['seed'],
                             arrival=t['arrival'], ignore_eos=trace['kind'] == 'forced') for t in items]
    return q9a.jobs_for(ctx.bench, name)


def trace_names(ctx):
    names = list(ctx.bench['traces']) + list(ctx.pressure['traces'])
    return [n for n in names if not SMOKE or n in ('sampled_steady_4', 'pressure_sampled')]


def plan(ctx):
    """Frozen run order: every trace with the three main arms (rotating order); primary traces three times with
    a different rotation each time; then the equal-concurrency diagnostic; then one profiled run."""
    out, k = [], 0
    for name in trace_names(ctx):
        for rep in range(REPEATS if name in PRIMARY and not SMOKE else 1):
            order = MAIN[k % 3:] + MAIN[:k % 3]
            out += [(name, arm, rep) for arm in order]
            k += 1
    for name in ('forced_uneven', 'sampled_steady_4', 'pressure_sampled'):
        if name in trace_names(ctx):
            out.append((name, 'paged_eq8', 0))
    out.append(('pressure_sampled', 'paged_reservation', 'profiled'))
    return out


def predict(ctx, costs):
    out = {}
    for name in trace_names(ctx):
        jobs = trace_jobs(ctx, name)
        outputs = {j.rid: j.max_tokens for j in jobs}
        for arm, a in ARMS.items():
            if a['kind'] == 'slot':
                reqs = [sim9a.Request(j.rid, j.arrival, len(j.prompt_ids), j.max_tokens) for j in jobs]
                records, trace = sim9a.simulate(reqs, sim9a.Config('continuous', max_active=SLOTS, slot_tokens=LENGTH),
                                                sim9a.CostModel(**{k: v for k, v in costs['slot'].items()
                                                                   if k != 'gather_per_row_token'}))
                capacity = dict(max_decoding=max((i['width'] for i in trace['iterations']), default=0))
            else:
                specs = [B.Spec(j.rid, j.arrival, len(j.prompt_ids), j.max_tokens) for j in jobs]
                records, trace = paged_sim.simulate(specs, paged_config(a['policy'], TOTAL_BLOCKS, a['max_active']),
                                                    paged_sim.PagedCost(**costs['paged']), outputs)
                capacity = paged_sim.capacity(trace['iterations'])
                capacity['preemptions'] = trace['preemptions']
            out[f'{name}/{arm}'] = dict(summary=sim9a.summarize(records, trace['makespan']), capacity=capacity,
                                        basis='forced lengths' if 'forced' in name else 'caps (upper bound)')
    return out


def serve(ctx, name, arm, *, profiled=False):
    a = ARMS[arm]
    jobs = trace_jobs(ctx, name)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    started = q9a.utc()
    tick = perf_counter()
    if a['kind'] == 'slot':
        eng = engine9a.SlotEngine(ctx.model, SLOTS, LENGTH, ctx.eos, ctx.pad)
        results, log = eng.run(jobs, sim9a.Config('continuous', max_active=SLOTS, slot_tokens=LENGTH), clock='wall')
    else:
        eng = paged_engine.PagedEngine(ctx.model, TOTAL_BLOCKS, ctx.eos, ctx.pad, profile=profiled)
        results, log = eng.run(jobs, paged_config(a['policy'], TOTAL_BLOCKS, a['max_active']), clock='wall')
    wall = perf_counter() - tick
    torch.cuda.synchronize()
    stopped = q9a.utc()
    mem = dict(q9a.memory(), baseline_allocated=baseline, pool_bytes=eng.kv_bytes)
    gather_profile = None
    if profiled and eng.profile:
        gather_profile = dict(events=len(eng.profile), gpu_s=sum(s.elapsed_time(e) for s, e in eng.profile) / 1e3)
    del eng
    torch.cuda.empty_cache()
    iterations = log.pop('iterations')
    records = engine9a.to_records(results)
    summary = sim9a.summarize(records, log['makespan'])
    steps = [i for i in iterations if i.get('width')]
    widths = [i['live'] if a['kind'] == 'slot' else i['width'] for i in steps]
    holding = [i['width'] for i in steps]
    kv = [i['kv_tokens'] for i in steps]
    if a['kind'] == 'slot':
        blocks = [i['width'] * LENGTH // B.BLOCK for i in steps]            # each slot pins 32 blocks
        reserved = [B.blocks_for(i['kv_reserved']) for i in steps]
    else:
        blocks = [i['allocated_blocks'] for i in steps]
        reserved = [i['reserved_blocks'] if i['reserved_blocks'] is not None else i['allocated_blocks'] for i in steps]
    finished = [r for r in results.values() if r.status == 'finished']
    capacity = dict(
        max_admitted=max(holding, default=0), max_decoding=max(widths, default=0),
        mean_live=sum(widths) / len(widths) if widths else 0.,
        completed_without_preemption=sum(getattr(r, 'preemptions', 0) == 0 for r in finished),
        preempted_requests=sum(getattr(r, 'preemptions', 0) > 0 for r in results.values()),
        mean_kv_tokens=sum(kv) / len(kv) if kv else 0., peak_kv_tokens=max(kv, default=0),
        mean_blocks_held=sum(blocks) / len(blocks) if blocks else 0., peak_blocks_held=max(blocks, default=0),
        mean_blocks_reserved=sum(reserved) / len(reserved) if reserved else 0.,
        mean_fragmentation_tokens=(sum(blocks) * B.BLOCK - sum(kv)) / len(kv) if kv else 0.)
    timing = dict(prefill_s=sum(i['prefill_s'] for i in iterations), decode_s=sum(i.get('decode_s', 0.) for i in iterations),
                  plan_s=sum(i.get('plan_s', 0.) for i in iterations), decode_steps=len(steps),
                  move_s=log.get('move_s', 0.), moves=log.get('moves', 0), sleep_s=log.get('sleep_s', 0.),
                  gather_bytes=log.get('gather_bytes', 0), recompute_tokens=log.get('recompute_tokens', 0),
                  recompute_s=log.get('recompute_s', 0.), preemptions=log.get('preemptions', 0),
                  prompt_transfer_tokens=log.get('prompt_transfer_tokens'))
    timing['host_overhead_s'] = log['makespan'] - timing['prefill_s'] - timing['decode_s'] - timing['sleep_s']
    return dict(trace=name, arm=arm, started=started, stopped=stopped, wall_s=wall, summary=summary,
                capacity=capacity, timing=timing, memory=mem, gather_profile=gather_profile,
                lifecycle=dict(violations=len(log.get('violations', [])), relocations=log.get('relocations', 0),
                               final_check=log.get('final_check')),
                statuses={k: r.status for k, r in results.items()},
                tokens={k: r.generated_ids for k, r in results.items()},
                lengths={k: len(r.generated_ids) for k, r in results.items()},
                capture_max=max((abs(x - y) for r in results.values() for x, y in zip(r.behavior_logp, r.phase1_logp)),
                                default=0.),
                rng_exact=all(all(getattr(r, 'rng_roundtrip', [])) for r in results.values()),
                token_times={k: r.token_times for k, r in results.items()},
                arrivals={k: r.arrival for k, r in results.items()},
                iterations=[{k: v for k, v in i.items() if k not in ('admitted', 'resumed')} for i in iterations])


def perf(ctx, out_dir):
    sink = out_dir / 'perf'
    sink.mkdir()
    warm = engine9a.Job('w0', ctx.bench['forced'][0]['prompt_ids'], 16, seed=1, ignore_eos=True)
    warm_s = {}
    for arm in ARMS:
        tick = perf_counter()
        if ARMS[arm]['kind'] == 'slot':
            engine9a.SlotEngine(ctx.model, SLOTS, LENGTH, ctx.eos, ctx.pad).run(
                [warm], sim9a.Config('continuous', max_active=SLOTS, slot_tokens=LENGTH), clock='wall')
        else:
            paged_engine.PagedEngine(ctx.model, TOTAL_BLOCKS, ctx.eos, ctx.pad).run(
                [warm], paged_config(ARMS[arm]['policy'], TOTAL_BLOCKS, ARMS[arm]['max_active']), clock='wall')
        warm_s[arm] = perf_counter() - tick
        torch.cuda.empty_cache()
    runs = []
    for name, arm, rep in plan(ctx):
        if not q9a.on_ac():
            raise RuntimeError(f'AC power lost before {name}/{arm}: stopping, completed runs are kept')
        result = serve(ctx, name, arm, profiled=rep == 'profiled')
        result['rep'] = rep
        file = f'perf/{name}.{arm}.{rep}.json'
        write_json(out_dir / file, result)
        runs.append(dict(trace=name, arm=arm, rep=rep, file=file, started=result['started'],
                         stopped=result['stopped'], wall_s=result['wall_s']))
        print(f'{name} {arm} {rep} {result["wall_s"]:.1f}s tok/s {result["summary"]["output_tokens_per_s"]:.1f} '
              f'live {result["capacity"]["mean_live"]:.1f} preempt {result["timing"]["preemptions"]}', flush=True)
    return dict(warmup_s=warm_s, runs=runs, plan=plan(ctx))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sections', default='validate,calibrate,predict,perf')
    args = parser.parse_args()
    args.bench = V2 / 'phase9a' / 'benchmark.json'
    args.workload = args.bench
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = Context(args)
    report = dict(version=VERSION, smoke=SMOKE, policy=ctx.policy.receipt(), startup_s=monotonic() - started,
                  model_memory=q9a.memory(), sections={})
    costs = None
    for name in args.sections.split(','):
        tick = monotonic()
        torch.cuda.reset_peak_memory_stats()
        if name == 'validate':
            result, receipts = validate(ctx)
            write_json(args.out / 'validation_receipts.json', receipts)
        elif name == 'calibrate':
            result = calibrate(ctx)
            costs = result['cost']
        elif name == 'predict':
            result = predict(ctx, costs)
        else:
            result = perf(ctx, args.out)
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
    ok = report['memory_gate']['passed'] and report['policy_unchanged'] and validation.get('passed', True)
    return 0 if ok else EXIT_FAILED


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    raise SystemExit(main())
