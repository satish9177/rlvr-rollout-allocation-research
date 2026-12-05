"""Phase 9A GPU stages on the local RTX 5050 (inference only: no training, no held-out arithmetic data).

validate:  Stage 5 numerical and lifecycle validation of the slot engine on the frozen validation requests,
           against the historical singleton (serial HF sampling with actual multinomial capture, the singleton
           teacher) and the qualified Phase 7 batched decoder; gates N1-N7 of phase9a/PROTOCOL.md.
calibrate: cost-model calibration for the simulator (prefill, decode step by width and window, sampling, row
           moves), on synthetic forced inputs, before any benchmark trace is served.
predict:   simulator predictions for every frozen trace and arm, written before measurement.
perf:      every frozen trace served by every arm (serial, static, static_compact, continuous) with wall-clock
           arrivals, after one unmeasured warmup per arm; arm order rotates per trace.

Usage: python qualify.py --model MODEL --bench benchmark.json --out OUT [--sections validate,calibrate,predict,perf]
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7a'), str(HERE)]
import run as runner  # noqa: E402  (adds the historical phase paths and pins the FP32 setup)
import batched  # noqa: E402
from hf_batched import divergence, greedy_flip, history_metrics, replay_serial, serial_greedy  # noqa: E402
from common import write_json  # noqa: E402
from reference import CAPTURE_ERROR, MAX_ERROR, compare, draw, validate_row  # noqa: E402
from sampling_contract import compare_chosen_logprobs  # noqa: E402
import adapter8  # noqa: E402
import engine  # noqa: E402
import simulator as sim  # noqa: E402

import torch  # noqa: E402

VERSION = 'phase9a-continuous-batching-v1'
TRAINED = V2 / 'phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024'
SMOKE = os.environ.get('PHASE9A_SMOKE') == '1'
MEMORY_FRACTION = .65
VALIDATION_SLOTS = 4
EXIT_FAILED = 49


def on_ac():
    """True when a mains supply reports online (WSL exposes the host's AC adapter)."""
    supplies = [p for p in Path('/sys/class/power_supply').glob('*') if (p / 'type').exists()
                and (p / 'type').read_text().strip() == 'Mains']
    return any((p / 'online').read_text().strip() == '1' for p in supplies)


def utc():
    return datetime.now(timezone.utc).isoformat()


def memory():
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())


def checksum(parameters):
    return float(sum(p.double().abs().sum().item() for p in parameters))


class Context:
    def __init__(self, args):
        self.args, self.out = args, args.out
        self.log, self.base, self.tok, self.model, self.eos = runner.setup(args, 'phase9a')
        self.pad = self.tok.pad_token_id
        self.policy = adapter8.inspect(TRAINED, self.base)
        attached, self.parameters = adapter8.attach(torch, self.model, TRAINED, self.base)
        if attached != self.policy:
            raise RuntimeError('Attached adapter identity differs')
        self.checksum = checksum(self.parameters)
        self.bench = json.loads(args.bench.read_text(encoding='utf-8'))
        self.ns = SimpleNamespace(model=self.model, eos=self.eos, pad=self.pad, tok=self.tok)


class Logits:
    def __init__(self):
        self.rows = {}

    def __call__(self, rid, step, logits):
        self.rows.setdefault(rid, []).append(logits.detach().float().cpu())


def receipt(ctx, result, cap):
    record = dict(seed=result.seed, prompt_ids=result.prompt_ids, generated_ids=result.generated_ids,
                  truncated=result.truncated, behavior_logp=result.behavior_logp, phase1_logp=result.phase1_logp,
                  policy=ctx.policy.receipt(), request_id=result.rid, cap=cap, status=result.status)
    if result.behavior_logp:
        record['capture'] = compare_chosen_logprobs(torch.tensor(result.behavior_logp),
                                                    torch.tensor(result.phase1_logp),
                                                    max_tol=CAPTURE_ERROR, mean_tol=CAPTURE_ERROR)
    return record


# ---------------------------------------------------------------------------------------------- validate

def validation_jobs(ctx, *, reverse=False, seeds=None, cancel=None, mode='sample'):
    items = ctx.bench['validation'][:4 if SMOKE else None]
    jobs = []
    for i, v in enumerate(items):
        k = len(items) - 1 - i if reverse else i
        jobs.append(engine.Job(v['rid'], v['prompt_ids'], v['max_tokens'],
                               seed=(seeds or {}).get(v['rid'], v['seed']) if mode == 'sample' else None,
                               arrival=3 * (k // 2), cancel=(cancel or {}).get(v['rid'])))
    return jobs


def serve(ctx, eng, jobs, policy='continuous', mode='sample', fill=0., observe=True):
    eng.fill(fill)
    recorder = Logits() if observe else None
    cfg = sim.Config(policy, max_active=VALIDATION_SLOTS, slot_tokens=eng.length)
    results, log = eng.run(jobs, cfg, mode=mode, clock='iteration', observe=recorder)
    return results, log, recorder


def numerics(ctx, results, recorder, caps, label):
    """Per request: capture, teacher, identical-history metrics and random-stream attribution vs serial."""
    out = []
    for rid, r in sorted(results.items()):
        record = receipt(ctx, r, caps[rid])
        validate_row(record, ctx.policy, ctx.eos, caps[rid])
        serial = draw(ctx.model, ctx.tok, r.prompt_ids, r.seed, ctx.policy, caps[rid])
        compare(ctx.model, [record])
        replay = replay_serial(ctx.ns, r.prompt_ids, r.generated_ids)
        same = r.generated_ids == serial['generated_ids']
        out.append(dict(
            case=label, rid=rid, tokens=len(r.generated_ids), rows=r.rows, identical_to_serial=same,
            bitwise_serial=same and r.behavior_logp == serial['behavior_logp'],
            capture=record['capture'], teacher=record['numerics'],
            history=history_metrics(recorder.rows[rid], replay, r.generated_ids),
            first_token_bitwise=bool(torch.equal(recorder.rows[rid][0], replay[0])),
            divergence=None if same else divergence(r.seed, serial['generated_ids'], r.generated_ids,
                                                    recorder.rows[rid],
                                                    replay_serial(ctx.ns, r.prompt_ids, serial['generated_ids'])),
            generated_ids=r.generated_ids, serial_generated_ids=serial['generated_ids']))
    return out


def light(ctx, results, caps, label, reference):
    """Capture and teacher gates plus token identity against a reference run (no logits)."""
    out = []
    for rid, r in sorted(results.items()):
        if r.status != 'finished':
            continue
        record = receipt(ctx, r, caps[rid])
        validate_row(record, ctx.policy, ctx.eos, caps[rid])
        compare(ctx.model, [record])
        out.append(dict(case=label, rid=rid, capture=record['capture'], teacher=record['numerics'],
                        identical_to_reference=r.generated_ids == reference[rid].generated_ids,
                        bitwise_reference=r.generated_ids == reference[rid].generated_ids
                        and r.behavior_logp == reference[rid].behavior_logp))
    return out


def bitwise(a, b):
    return all(a[k].generated_ids == b[k].generated_ids and a[k].behavior_logp == b[k].behavior_logp
               and a[k].phase1_logp == b[k].phase1_logp and a[k].status == b[k].status for k in a) and a.keys() == b.keys()


def validate(ctx):
    items = ctx.bench['validation'][:4 if SMOKE else None]
    caps = {v['rid']: v['max_tokens'] for v in items}
    eng = engine.SlotEngine(ctx.model, VALIDATION_SLOTS, ctx.bench['length'], ctx.eos, ctx.pad)
    checks, receipts = {}, []
    # V1: requests join partially completed batches (staggered iteration arrivals), mixed prompt lengths,
    # EOS and cap completions, slot reuse (16 requests on 4 slots, swap-remove moves).
    base, log, recorder = serve(ctx, eng, validation_jobs(ctx))
    receipts += numerics(ctx, base, recorder, caps, 'V1-continuous')
    del recorder
    checks['V1_slot_reuse'] = dict(moves=log['moves'], max_width=max(i.get('width', 0) for i in log['iterations']),
                                   joined_running_batch=sum(1 for i in log['iterations'] if i['admitted']
                                                            and i.get('width', 0) > len(i['admitted'])),
                                   eos_stops=sum(not r.truncated for r in base.values()),
                                   cap_stops=sum(r.truncated for r in base.values()))
    # V2/V3: determinism and cache contamination (every slot poisoned with 1e3 before serving).
    again, _, _ = serve(ctx, eng, validation_jobs(ctx), observe=False)
    poisoned, _, _ = serve(ctx, eng, validation_jobs(ctx), fill=1e3, observe=False)
    checks['V2_replay_bitwise'] = bitwise(base, again)
    checks['V3_poisoned_slots_bitwise'] = bitwise(base, poisoned)
    # V4: a different request ordering (reversed arrivals), full numerics against serial.
    reordered, _, recorder = serve(ctx, eng, validation_jobs(ctx, reverse=True))
    receipts += numerics(ctx, reordered, recorder, caps, 'V4-reordered')
    del recorder
    checks['V4_reordered_tokens_identical'] = sum(reordered[k].generated_ids == base[k].generated_ids for k in base)
    # V5: per-request random streams: reseed every odd request; the others keep their seeds.
    odd = {v['rid']: 1000 + i for i, v in enumerate(items) if i % 2}
    reseeded, _, _ = serve(ctx, eng, validation_jobs(ctx, seeds=odd), observe=False)
    receipts += light(ctx, {k: v for k, v in reseeded.items() if k not in odd}, caps, 'V5-reseeded-others', base)
    checks['V5_unchanged_requests_identical'] = sum(reseeded[k].generated_ids == base[k].generated_ids
                                                    for k in base if k not in odd)
    checks['V5_unchanged_requests'] = len(base) - len(odd)
    # V6: cancellation of queued and running requests at fixed iterations; partial outputs must be prefixes.
    rids = sorted(caps)
    cancel = {rids[0]: 4, rids[-1]: 2, rids[len(rids) // 2]: 9} if not SMOKE else {rids[0]: 4}
    cancelled, clog, _ = serve(ctx, eng, validation_jobs(ctx, cancel=cancel), observe=False)
    checks['V6_cancellation'] = dict(
        statuses={k: cancelled[k].status for k in cancel},
        partial_tokens={k: len(cancelled[k].generated_ids) for k in cancel},
        prefixes=all(cancelled[k].generated_ids == base[k].generated_ids[:len(cancelled[k].generated_ids)]
                     for k in cancel),
        others_finished=all(cancelled[k].status == 'finished' for k in caps if k not in cancel))
    receipts += light(ctx, {k: v for k, v in cancelled.items() if k not in cancel}, caps, 'V6-after-cancel', base)
    # V7: the same jobs under the other scheduling policies of the same engine.
    for policy in ('serial', 'static', 'static_compact'):
        other, _, _ = serve(ctx, eng, validation_jobs(ctx), policy=policy, observe=False)
        receipts += light(ctx, other, caps, f'V7-{policy}', base)
    # V8: the qualified Phase 7 batched decoder (separate prefill, distinct prompts, groups of 4 by cap).
    phase7 = {}
    for cap in sorted(set(caps.values())):
        group = [v for v in items if v['max_tokens'] == cap]
        for start in range(0, len(group), 4):
            chunk = group[start:start + 4]
            rows, _ = batched.decode(ctx.model, [v['prompt_ids'] for v in chunk], cap, ctx.eos, ctx.pad,
                                     seeds=[v['seed'] for v in chunk])
            phase7.update({v['rid']: row.generated_ids for v, row in zip(chunk, rows)})
    checks['V8_phase7_batched'] = dict(identical_to_engine=sum(phase7[k] == base[k].generated_ids for k in base),
                                       identical_to_serial=sum(phase7[r['rid']] == r['serial_generated_ids']
                                                               for r in receipts if r['case'] == 'V1-continuous'),
                                       requests=len(base))
    # V9: greedy, continuous engine vs the historical serial greedy path.
    greedy_jobs = [engine.Job(j.rid, j.prompt_ids, j.max_tokens, arrival=j.arrival) for j in validation_jobs(ctx)]
    greedy, _, recorder = serve(ctx, eng, greedy_jobs, mode='greedy')
    for rid, r in sorted(greedy.items()):
        reference = serial_greedy(ctx.ns, r.prompt_ids, caps[rid])
        same = r.generated_ids == reference['generated_ids']
        receipts.append(dict(case='V9-greedy', rid=rid, identical_to_serial=same,
                             history=history_metrics(recorder.rows[rid], replay_serial(ctx.ns, r.prompt_ids,
                                                                                       r.generated_ids),
                                                     r.generated_ids),
                             flip=None if same else greedy_flip(recorder.rows[rid],
                                                                replay_serial(ctx.ns, r.prompt_ids,
                                                                              reference['generated_ids']),
                                                                reference['generated_ids'], r.generated_ids)))
    del recorder
    # V10: capacity and identity handling.
    over = engine.Job('over', list(range(10, 10 + ctx.bench['length'])), 8, seed=1)
    rejected, _, _ = serve(ctx, eng, validation_jobs(ctx)[:2] + [over], observe=False)
    refusals = []
    for bad in (lambda: eng.run(validation_jobs(ctx) * 2, sim.Config('continuous', max_active=4)),
                lambda: eng.run(validation_jobs(ctx), sim.Config('continuous', max_active=VALIDATION_SLOTS + 1))):
        try:
            bad()
            refusals.append(False)
        except ValueError:
            refusals.append(True)
    checks['V10_capacity'] = dict(rejected=rejected['over'].status == 'rejected', refusals=refusals)
    checks['policy_unchanged'] = checksum(ctx.parameters) == ctx.checksum
    gates, summary = gate(receipts, checks)
    return dict(gates=gates, passed=all(gates.values()), summary=summary, checks=checks), receipts


def gate(receipts, checks):
    sampled = [r for r in receipts if 'history' in r and r['case'] != 'V9-greedy']
    light_rows = [r for r in receipts if r['case'].startswith(('V5', 'V6', 'V7'))]
    greedy = [r for r in receipts if r['case'] == 'V9-greedy']
    diverged = [r['divergence'] for r in sampled if r['divergence']]
    flips = [r['flip'] for r in greedy if r['flip']]
    history = [r['history'] for r in sampled + greedy]
    cancel = checks['V6_cancellation']
    gates = dict(
        N1_capture=all(r['capture']['passed'] for r in sampled + light_rows),
        N2_teacher=all(r['teacher']['passed'] for r in sampled + light_rows),
        N3_identical_history=all(h['max_chosen_logp'] <= MAX_ERROR and h['max_tv'] <= MAX_ERROR for h in history),
        N4_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged)
        and all(r['first_token_bitwise'] for r in sampled),
        N5_greedy_near_ties=all(f['serial_top2_gap'] <= MAX_ERROR and f['tokens_are_serial_top2'] for f in flips),
        N6_lifecycle=checks['V2_replay_bitwise'] and checks['V3_poisoned_slots_bitwise']
        and checks['V1_slot_reuse']['moves'] > 0 and checks['V1_slot_reuse']['joined_running_batch'] > 0
        and cancel['prefixes'] and cancel['others_finished']
        and all(s == 'cancelled' for s in cancel['statuses'].values())
        and checks['V10_capacity']['rejected'] and all(checks['V10_capacity']['refusals'])
        and checks['policy_unchanged'])
    summary = dict(
        rows=dict(sampled=len(sampled), light=len(light_rows), greedy=len(greedy)),
        sampled_identical_to_serial=sum(r['identical_to_serial'] for r in sampled),
        sampled_bitwise_serial=sum(r['bitwise_serial'] for r in sampled),
        light_identical_to_reference=sum(r['identical_to_reference'] for r in light_rows),
        greedy_identical_to_serial=sum(r['identical_to_serial'] for r in greedy),
        divergences=len(diverged), greedy_flips=len(flips),
        max_capture=max(r['capture']['max_abs_diff'] for r in sampled + light_rows),
        max_teacher=max(r['teacher']['max_abs_diff'] for r in sampled + light_rows),
        max_teacher_mean=max(r['teacher']['mean_abs_diff'] for r in sampled + light_rows),
        max_history_chosen=max(h['max_chosen_logp'] for h in history),
        max_history_full=max(h['max_full_logp'] for h in history),
        max_history_tv=max(h['max_tv'] for h in history),
        min_divergence_margin=min((d['race_relative_margin'] for d in diverged), default=None),
        max_flip_gap=max((f['serial_top2_gap'] for f in flips), default=None))
    return gates, summary


# ---------------------------------------------------------------------------------------------- calibrate

def timed(fn, repeats):
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        tick = perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(perf_counter() - tick)
    return sorted(out)[len(out) // 2]


@torch.inference_mode()
def calibrate(ctx):
    import numpy as np
    length = ctx.bench['length']
    eng = engine.SlotEngine(ctx.model, ctx.bench['slots'], length, ctx.eos, ctx.pad)
    prompt = ctx.bench['sampled'][0]['prompt_ids']
    filler = [t for r in ctx.bench['forced'] for t in r['prompt_ids']]
    prefill = {}
    for size in (20, 64, 128, 256):
        ids = filler[:size]
        eng._prefill(ids, 0)
        prefill[size] = timed(lambda ids=ids: eng._prefill(ids, 0), 5)
    decode = {}
    for width in (1, 2, 4, 8):
        for window in (64, 256, 448):
            positions = [window - 1] * width
            tokens = [ctx.pad] * width
            eng._decode(tokens, positions)
            decode[f'{width}x{window}'] = timed(lambda t=tokens, p=positions: eng._decode(t, p), 8)
    logits = torch.randn(8, ctx.model.config.vocab_size, device='cuda')
    generators = [torch.Generator(device='cuda').manual_seed(i) for i in range(8)]

    def sample(width):
        probs = torch.softmax(logits[:width], dim=-1)
        tokens = torch.cat([torch.multinomial(probs[j:j + 1], 1, generator=generators[j]) for j in range(width)])
        torch.cat((tokens.double(), probs.gather(1, tokens).log().double()), dim=1).tolist()
    sampling = {w: timed(lambda w=w: sample(w), 8) for w in (1, 8)}
    move = timed(lambda: eng._move(7, 0, 256), 8)
    # Least squares: prefill = a + b P; decode = c + d w + e w T.
    p = np.array([[1, s] for s in prefill]), np.array(list(prefill.values()))
    a, b = np.linalg.lstsq(*p, rcond=None)[0]
    rows = [(int(k.split('x')[0]), int(k.split('x')[1])) for k in decode]
    d = np.array([[1, w, w * t] for w, t in rows]), np.array(list(decode.values()))
    c, dw, e = np.linalg.lstsq(*d, rcond=None)[0]
    per_row_sample = (sampling[8] - sampling[1]) / 7
    cost = dict(prefill_base=float(a) + float(sampling[1]) - per_row_sample, prefill_per_token=float(b),
                step_base=float(c) + float(sampling[1]) - per_row_sample, step_per_row=float(dw),
                step_per_row_token=float(e), sample_per_row=float(per_row_sample), copy_per_row=float(move))
    # Fitted prefill and step exclude sampling: the fixed part of sampling (softmax, host transfer) joins the
    # base terms and sample_per_row is added per row by the cost model.
    fit = dict(prefill={k: (v, float(a + b * k)) for k, v in prefill.items()},
               decode={k: (decode[k], float(c + dw * w + e * w * t)) for k, (w, t) in zip(decode, rows)})
    del eng
    torch.cuda.empty_cache()
    return dict(prefill_s=prefill, decode_s=decode, sampling_s=sampling, move_256_s=move, cost=cost, fit=fit)


# ---------------------------------------------------------------------------------------------- predict / perf

ARMS = sim.POLICIES
SMOKE_TRACES = ('forced_uneven', 'sampled_steady_4')


def trace_names(bench):
    return [n for n in bench['traces'] if not SMOKE or n in SMOKE_TRACES]


def trace_requests(bench, name):
    trace = bench['traces'][name]
    source = {r['rid']: r for r in bench['forced' if trace['kind'] == 'forced' else 'sampled']}
    items = trace['requests'][:8 if SMOKE else None]
    return trace['kind'], [(source[t['rid']], t) for t in items]


def jobs_for(bench, name):
    kind, items = trace_requests(bench, name)
    return [engine.Job(s['rid'], s['prompt_ids'], t.get('max_tokens', s.get('max_tokens')), seed=s['seed'],
                       arrival=t['arrival'], ignore_eos=kind == 'forced') for s, t in items]


def config(bench, arm):
    return sim.Config(arm, max_active=bench['slots'], slot_tokens=bench['length'])


def predict(ctx, cost):
    model = sim.CostModel(**cost)
    out = {}
    for name in trace_names(ctx.bench):
        reqs = [sim.Request(j.rid, j.arrival, len(j.prompt_ids), j.max_tokens) for j in jobs_for(ctx.bench, name)]
        for arm in ARMS:
            records, trace = sim.simulate(reqs, config(ctx.bench, arm), model)
            out[f'{name}/{arm}'] = dict(summary=sim.summarize(records, trace['makespan']),
                                        occupancy=sim.occupancy(trace['iterations'], config(ctx.bench, arm).max_active),
                                        basis='forced lengths' if name.startswith('forced') else 'caps (upper bound)')
    return out


def serve_trace(ctx, eng, name, arm):
    jobs = jobs_for(ctx.bench, name)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = utc()
    tick = perf_counter()
    results, log = eng.run(jobs, config(ctx.bench, arm), mode='sample', clock='wall')
    wall = perf_counter() - tick
    stopped = utc()
    records = engine.to_records(results)
    summary = sim.summarize(records, log['makespan'])
    iterations = log.pop('iterations')
    timing = dict(prefill_s=sum(i['prefill_s'] for i in iterations),
                  decode_s=sum(i.get('decode_s', 0.) for i in iterations),
                  move_s=log['move_s'], moves=log['moves'],
                  prefills=sum(len(i['admitted']) for i in iterations),
                  prefill_tokens=sum(i['prefill_tokens'] for i in iterations),
                  decode_steps=sum(1 for i in iterations if i.get('width')),
                  row_steps=sum(i.get('width', 0) for i in iterations),
                  live_row_steps=sum(i.get('live', 0) for i in iterations))
    timing['idle_or_host_s'] = log['makespan'] - timing['prefill_s'] - timing['decode_s'] - timing['move_s']
    kv = [(i['kv_tokens'], i['kv_reserved']) for i in iterations if i.get('width')]
    capacity = eng.slots * eng.length
    lengths = {k: len(r.generated_ids) for k, r in results.items()}
    return dict(trace=name, arm=arm, started=started, stopped=stopped, wall_s=wall, summary=summary,
                occupancy=dict(mean_live=sum(i.get('live', 0) for i in iterations if i.get('width'))
                               / max(1, timing['decode_steps']),
                               fraction=sum(i.get('live', 0) for i in iterations if i.get('width'))
                               / max(1, timing['decode_steps']) / config(ctx.bench, arm).max_active,
                               padding_row_steps=timing['row_steps'] - timing['live_row_steps']),
                kv=dict(capacity_tokens=capacity, mean_used=sum(u for u, _ in kv) / max(1, len(kv)),
                        mean_reserved=sum(r for _, r in kv) / max(1, len(kv)),
                        peak_used=max((u for u, _ in kv), default=0)),
                timing=timing, memory=memory(), lengths=lengths,
                statuses={k: r.status for k, r in results.items()},
                tokens={k: r.generated_ids for k, r in results.items()},
                capture_max=max((abs(a - b) for r in results.values() for a, b in zip(r.behavior_logp, r.phase1_logp)),
                                default=0.),
                token_times={k: r.token_times for k, r in results.items()},
                arrivals={k: r.arrival for k, r in results.items()},
                admitted={k: r.admitted for k, r in results.items()},
                iterations=[{k: v for k, v in i.items() if k != 'start'} | dict(start=i['start'])
                            for i in iterations])


def perf(ctx, out_dir):
    eng = engine.SlotEngine(ctx.model, ctx.bench['slots'], ctx.bench['length'], ctx.eos, ctx.pad)
    sink = out_dir / 'perf'
    sink.mkdir()
    warm = {}
    # Unmeasured warmup: four forced requests per arm (kernels, allocator, generators).
    warm_jobs = [engine.Job(f'w{i}', ctx.bench['forced'][i]['prompt_ids'], 16, seed=i, ignore_eos=True)
                 for i in range(4)]
    for arm in ARMS:
        tick = perf_counter()
        eng.run(warm_jobs, config(ctx.bench, arm), clock='wall')
        warm[arm] = perf_counter() - tick
    runs = []
    for k, name in enumerate(trace_names(ctx.bench)):
        order = list(ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)])
        for arm in order:
            if not on_ac():
                raise RuntimeError(f'AC power lost before {name}/{arm}: stopping, completed runs are kept')
            result = serve_trace(ctx, eng, name, arm)
            write_json(sink / f'{name}.{arm}.json', result)
            runs.append(dict(trace=name, arm=arm, file=f'perf/{name}.{arm}.json', summary=result['summary'],
                             started=result['started'], stopped=result['stopped'], wall_s=result['wall_s'],
                             peak_reserved=result['memory']['peak_reserved'], capture_max=result['capture_max']))
            print(f'{name} {arm} {result["wall_s"]:.1f}s tok/s {result["summary"]["output_tokens_per_s"]:.1f}',
                  flush=True)
    return dict(warmup_s=warm, runs=runs, order=[(r['trace'], r['arm']) for r in runs],
                engine=dict(slots=eng.slots, length=eng.length, kv_bytes=eng.kv_bytes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--bench', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sections', default='validate,calibrate,predict,perf')
    args = parser.parse_args()
    args.workload = args.bench
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = Context(args)
    report = dict(version=VERSION, smoke=SMOKE, policy=ctx.policy.receipt(), startup_s=monotonic() - started,
                  startup_memory=memory(), sections={})
    cost = None
    for name in args.sections.split(','):
        tick = monotonic()
        torch.cuda.reset_peak_memory_stats()
        if name == 'validate':
            result, receipts = validate(ctx)
            write_json(args.out / 'validation_receipts.json', receipts)
        elif name == 'calibrate':
            result = calibrate(ctx)
            cost = result['cost']
        elif name == 'predict':
            result = predict(ctx, cost or report['sections']['calibrate']['result']['cost'])
        else:
            result = perf(ctx, args.out)
        report['sections'][name] = dict(result=result, seconds=monotonic() - tick, finished=utc(),
                                        peak_reserved=torch.cuda.max_memory_reserved())
        write_json(args.out / 'qualify.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    cap = MEMORY_FRACTION * torch.cuda.get_device_properties(0).total_memory
    peak = max(v['peak_reserved'] for v in report['sections'].values())
    report['memory_gate'] = dict(cap_bytes=cap, peak_reserved_bytes=peak, passed=peak <= cap)
    report['policy_unchanged'] = checksum(ctx.parameters) == ctx.checksum
    write_json(args.out / 'qualify.json', report)
    validation = report['sections'].get('validate', {}).get('result', {})
    print('validation gates', validation.get('gates'), 'memory', report['memory_gate']['passed'], flush=True)
    ok = report['memory_gate']['passed'] and report['policy_unchanged'] and validation.get('passed', True)
    return 0 if ok else EXIT_FAILED


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    raise SystemExit(main())
