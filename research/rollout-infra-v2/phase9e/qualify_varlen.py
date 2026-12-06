"""Phase 9E formal GPU stages on the local RTX 5050 (inference only): K1 (and K0 when feasible) vs A1.

validate  numerical and lifecycle qualification of K1 against the historical serial references
          (phase9c/references.json, reused by identity), plus the per-layer attention gate V1 on real decode
          states: every 4th decode step of every layer vs the independent FP64 oracle under the per-(row, head)
          bound (gated). K1 vs A1 on every call, and A1's own FP64 error on the oracle calls, are reported, not
          gated (A1 is itself an FP32 approximation that exceeded the bound once in development). Any failure:
          BLOCKED, no timed run.
perf      the frozen plan (PROTOCOL.md): one unmeasured warmup per arm; 4 counterbalanced A1/K1 pairs on each primary
          trace; then diagnostics (identical-history forced replay of A1's realized tokens, pressure_sampled,
          forced_uniform), then K0 (if enabled: its own reduced validation first, then one timed run per primary
          trace), each only while the budget stop rule allows. Before every timed run the same cooling rule
          (board.cool) is applied; readings are recorded.
PHASE9E_SMOKE=1 runs reduced sets (development only, never decision evidence).

Usage: python qualify_varlen.py --model MODEL --out OUT --sections validate,perf [--budget-s S] [--k0 MODE]
"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(V2 / 'phase9b'),
                str(V2 / 'phase9c'), str(HERE)]
import qualify_chunked as qc  # noqa: E402  (Phase 9C machinery: references, numerics, jobs, lifecycle)

q9a = qc.q9a
from common import write_json  # noqa: E402
from hf_batched import history_metrics  # noqa: E402
from reference import CAPTURE_ERROR, MAX_ERROR  # noqa: E402
import blocks as B  # noqa: E402
import engine as engine9a  # noqa: E402
import paged_engine  # noqa: E402
import simulator as sim9a  # noqa: E402

import torch  # noqa: E402

import board  # noqa: E402
import oracle  # noqa: E402
import varlen  # noqa: E402
import varlen_engine  # noqa: E402

VERSION = 'phase9e-varlen-decode-v1'
SMOKE = os.environ.get('PHASE9E_SMOKE') == '1'
qc.SMOKE = SMOKE
TOTAL_BLOCKS, MAX_ACTIVE, VALIDATION_ROWS = 256, 32, 4
PRIMARY = ('sampled_bursty', 'sampled_steady_4')
REPS = 1 if SMOKE else 4
ORACLE_EVERY = 4                                  # V1: every layer, every 4th decode step
COOL_C, COOL_MAX_S = (70, 15) if SMOKE else (70, 60)   # cooling rule (PROTOCOL.md section F; smoke: shorter)
ESTIMATE_S = dict(primary=25., forced=25., pressure=20., uniform=20., k0=75., k0_validation=120.)
EXIT_FAILED = 57


def engine_for(ctx, arm, total=TOTAL_BLOCKS, k0_mode=None):
    if arm == 'A1':
        return paged_engine.PagedEngine(ctx.model, total, ctx.eos, ctx.pad)
    return varlen_engine.VarlenEngine(ctx.model, total, ctx.eos, ctx.pad, kernel=arm.lower(),
                                      k0_gqa=k0_mode or 'enable')


def config(rows=MAX_ACTIVE, total=TOTAL_BLOCKS):
    return B.PagedConfig('reservation', total_blocks=total, max_active=rows)


class Probe:
    """V1: every 4th decode step of every layer compared with the FP64 oracle (CPU; gated), and with A1 on the
    same inputs; every call compared with A1 (GPU; reported)."""

    def __init__(self):
        self.calls = {}
        self.vs_a1 = []
        self.vs_fp64 = []

    def __call__(self, layer, q, keys, values, tables, lens, scale, out):
        step = self.calls.get(layer, 0)
        self.calls[layer] = step + 1
        a1 = varlen.a1_attention(q, keys, values, tables, lens, scale)
        e = oracle.errors(out, a1)
        self.vs_a1.append(dict(layer=layer, step=step, passed=e['passed'], worst=e['worst_fraction_of_bound'],
                               max_abs=e['max_abs']))
        if step % ORACLE_EVERY == 0:
            truth = oracle.oracle(q, keys, values, tables, lens, scale)
            e = oracle.errors(out, truth)
            ea = oracle.errors(a1, truth)
            self.vs_fp64.append(dict(layer=layer, step=step, passed=e['passed'], worst=e['worst_fraction_of_bound'],
                                     max_abs=e['max_abs'], max_rel=e['max_rel'], max_rms=e['max_rms'],
                                     per_head_max_abs=e['per_head_max_abs'], a1_passed=ea['passed'],
                                     a1_worst=ea['worst_fraction_of_bound'], a1_max_abs=ea['max_abs'],
                                     k1_closer=e['max_abs'] <= ea['max_abs']))

    def summary(self):
        def s(rows):
            return dict(calls=len(rows), passed=bool(rows) and all(r['passed'] for r in rows),
                        worst_fraction_of_bound=max((r['worst'] for r in rows), default=None),
                        max_abs=max((r['max_abs'] for r in rows), default=None))
        fp = self.vs_fp64
        return dict(vs_a1=s(self.vs_a1), vs_fp64=s(fp),
                    a1_vs_fp64=dict(calls=len(fp), passed=all(r['a1_passed'] for r in fp),
                                    over_bound=sum(not r['a1_passed'] for r in fp),
                                    worst_fraction_of_bound=max((r['a1_worst'] for r in fp), default=None)),
                    k1_closer_to_fp64=sum(r['k1_closer'] for r in fp))


def serve_iter(ctx, arm, jobs, *, mode='sample', fill=0., poison=False, observe=True, rows=VALIDATION_ROWS,
               total=TOTAL_BLOCKS, probe=None, k0_mode=None):
    eng = engine_for(ctx, arm, total, k0_mode)
    eng.fill(fill)
    if probe is not None:
        eng.probe = probe
    recorder = q9a.Logits() if observe else None
    results, log = eng.run(jobs, config(rows, total), mode=mode, clock='iteration', observe=recorder,
                           poison_freed=poison)
    del eng
    torch.cuda.empty_cache()
    return results, log, recorder


def validate(ctx, refs, arms, k0_mode):
    nine_a, boundary = qc.validation_requests(ctx)
    receipts, checks, logs = [], {}, {}
    checks['reference_spot_check'] = refs.spot_check(nine_a)
    for arm in arms:
        res, log, rec = serve_iter(ctx, arm, qc.jobs_of(boundary, spacing=40 if not SMOKE else 30), k0_mode=k0_mode)
        logs[f'{arm}/boundary'] = qc.lifecycle(log)
        receipts += qc.numerics(ctx, refs, arm, res, rec, boundary, 'boundary')
        del rec
        probe = Probe()
        base, log, rec = serve_iter(ctx, arm, qc.jobs_of(nine_a), probe=probe, k0_mode=k0_mode)
        logs[f'{arm}/staggered'] = qc.lifecycle(log)
        checks[f'{arm}/gather_bytes'] = log['gather_bytes']
        checks[f'{arm}/V1'] = probe.summary()
        receipts += qc.numerics(ctx, refs, arm, base, rec, nine_a, 'staggered')
        del rec
        res, log, rec = serve_iter(ctx, arm, qc.jobs_of(nine_a, mode='greedy'), mode='greedy', k0_mode=k0_mode)
        logs[f'{arm}/greedy'] = qc.lifecycle(log)
        receipts += qc.numerics(ctx, refs, arm, res, rec, nine_a, 'greedy', mode='greedy')
        del rec
        again, log_a, _ = serve_iter(ctx, arm, qc.jobs_of(nine_a), observe=False, k0_mode=k0_mode)
        dirty, log_d, _ = serve_iter(ctx, arm, qc.jobs_of(nine_a), observe=False, fill=1e3, poison=True,
                                     k0_mode=k0_mode)
        logs[f'{arm}/replay'], logs[f'{arm}/poison'] = qc.lifecycle(log_a), qc.lifecycle(log_d)
        checks[f'{arm}/replay_bitwise'] = q9a.bitwise(base, again)
        checks[f'{arm}/poisoned_bitwise'] = q9a.bitwise(base, dirty)
        rids = [r['rid'] for r in nine_a]
        cancel = {rids[-1]: 2, rids[0]: 6}
        cut, log, _ = serve_iter(ctx, arm, qc.jobs_of(nine_a, cancel=cancel), observe=False, k0_mode=k0_mode)
        logs[f'{arm}/cancel'] = qc.lifecycle(log)
        checks[f'{arm}/cancellation'] = dict(
            statuses={k: cut[k].status for k in cancel}, tokens={k: len(cut[k].generated_ids) for k in cancel},
            prefixes=all(cut[k].generated_ids == base[k].generated_ids[:len(cut[k].generated_ids)] for k in cancel),
            others_finished=all(cut[k].status == 'finished' for k in cut if k not in cancel))
        big = engine9a.Job('big', list(range(10, 140)), 10, seed=1)          # blocks(139) = 9 > 8
        small, log, _ = serve_iter(ctx, arm, qc.jobs_of(nine_a[:1]) + [big], observe=False, total=8, k0_mode=k0_mode)
        logs[f'{arm}/capacity'] = qc.lifecycle(log, 8)
        eng = engine_for(ctx, arm, 8, k0_mode)
        try:
            eng.run(qc.jobs_of(nine_a) * 2, config(4, 8))
            refused = False
        except ValueError:
            refused = True
        del eng
        torch.cuda.empty_cache()
        checks[f'{arm}/capacity'] = dict(rejected=small['big'].status == 'rejected', duplicate_refused=refused)
    checks['lifecycle'] = logs
    checks['policy_unchanged'] = q9a.checksum(ctx.parameters) == ctx.checksum
    checks['references'] = dict(cached_hits=refs.hits, computed=refs.computed, replays=len(refs.replays))
    gates, summary = gate(receipts, checks, arms)
    return dict(gates=gates, passed=all(gates.values()), summary=summary, checks=checks), receipts


def gate(receipts, checks, arms):
    sampled = [r for r in receipts if r['mode'] == 'sample']
    greedy = [r for r in receipts if r['mode'] == 'greedy']
    diverged = [r['divergence'] for r in sampled if r['divergence']]
    flips = [r['flip'] for r in greedy if r['flip']]
    logs = checks['lifecycle'].values()
    canc = [checks[f'{a}/cancellation'] for a in arms]
    cap = [checks[f'{a}/capacity'] for a in arms]
    gates = dict(
        V1_attention_vs_fp64=all(checks[f'{a}/V1']['vs_fp64']['passed'] and checks[f'{a}/V1']['vs_fp64']['calls']
                                 for a in arms),
        N1_capture=all(r['capture']['passed'] for r in sampled),
        N2_teacher=all(r['teacher']['passed'] for r in sampled),
        N3_identical_history=all(r['history']['max_chosen_logp'] <= MAX_ERROR and r['history']['max_tv'] <= MAX_ERROR
                                 for r in receipts),
        N4_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged),
        N4_first_token_bitwise=all(r['first_token_bitwise'] for r in receipts),
        N5_greedy_near_ties=all(f['serial_top2_gap'] <= MAX_ERROR and f['tokens_are_serial_top2'] for f in flips),
        N6_lifecycle=all(c['prefixes'] and c['others_finished'] and all(s == 'cancelled' for s in
                                                                         c['statuses'].values()) for c in canc)
        and all(c['rejected'] and c['duplicate_refused'] for c in cap) and checks['policy_unchanged'],
        B1_B2_ownership_conservation_ledger=all(l['violations'] == 0 and l['final_check'] and l['all_free'] for l in logs),
        B3_replay_and_poison_bitwise=all(checks[f'{a}/replay_bitwise'] and checks[f'{a}/poisoned_bitwise'] for a in arms),
        B6_zero_relocation=all(l['relocations'] == 0 for l in logs),
        references_reproduce=all(checks['reference_spot_check']),
        no_gather_in_k1=all(checks[f'{a}/gather_bytes'] == 0 for a in arms if a == 'K1'))
    summary = dict(
        rows=dict(sampled=len(sampled), greedy=len(greedy)),
        identical_to_serial=sum(r['identical_to_serial'] for r in receipts), divergences=len(diverged),
        greedy_flips=len(flips),
        max_capture=max((r['capture']['max_abs_diff'] for r in sampled), default=None),
        max_teacher=max((r['teacher']['max_abs_diff'] for r in sampled), default=None),
        max_history_chosen=max(r['history']['max_chosen_logp'] for r in receipts),
        max_history_tv=max(r['history']['max_tv'] for r in receipts),
        V1={a: checks[f'{a}/V1'] for a in arms},
        not_applicable=['B4 (A1 is the qualified Phase 9B engine)', 'B5 (reservation admission: no preemption)'])
    return gates, summary


# ---------------------------------------------------------------------------------------------- perf

def plan(k0):
    """Primary: rep k, trace i (traces alternate which goes first) runs A1 first when (k + i) is even, else K1
    first: every trace gets two A1-first and two K1-first pairs. Then diagnostics, then K0."""
    out = []
    for rep in range(REPS):
        for i, trace in enumerate(PRIMARY if rep % 2 == 0 else PRIMARY[::-1]):
            index = PRIMARY.index(trace)
            pair = ('A1', 'K1') if (rep + index) % 2 == 0 else ('K1', 'A1')
            out += [dict(trace=trace, arm=a, rep=rep, kind='primary') for a in pair]
    if not SMOKE:
        for i, trace in enumerate(PRIMARY):
            pair = ('A1', 'K1') if i == 0 else ('K1', 'A1')
            out += [dict(trace=trace, arm=a, rep='forced', kind='forced') for a in pair]
        out += [dict(trace='pressure_sampled', arm=a, rep=0, kind='pressure') for a in ('K1', 'A1')]
        out += [dict(trace='forced_uniform', arm=a, rep=0, kind='uniform') for a in ('A1', 'K1')]
    if k0:
        out += [dict(trace='validation', arm='K0', rep='validation', kind='k0_validation')]
        out += [dict(trace=t, arm='K0', rep=0, kind='k0') for t in PRIMARY]
    return out


def trace_jobs(ctx, item, realized):
    if item['kind'] == 'forced':
        source = realized[item['trace']]                      # A1 rep-0 realized tokens: identical histories
        return [engine9a.Job(j.rid, j.prompt_ids, j.max_tokens, arrival=j.arrival,
                             forced=source[j.rid]) for j in qc.trace_jobs(ctx, item['trace'])
                if source.get(j.rid)]
    return qc.trace_jobs(ctx, item['trace'])


def memory_cap():
    return q9a.MEMORY_FRACTION * torch.cuda.get_device_properties(0).total_memory


def integrity(item, jobs, results, log, summary, mem, capture_max, mode, cap):
    """Timed-run correctness (PROTOCOL.md section F): every check must hold for a mandatory run to count."""
    spec = {j.rid: j for j in jobs}
    lengths = {k: len(r.generated_ids) for k, r in results.items()}
    checks = dict(
        all_requests_present=set(results) == set(spec) and len(spec) > 0,
        all_finished=all(r.status == 'finished' for r in results.values()),
        token_accounting=all(len(r.generated_ids) == len(r.token_times) and 1 <= len(r.generated_ids)
                             <= spec[k].max_tokens for k, r in results.items())
        and summary['output_tokens'] == sum(lengths.values()),
        forced_tokens_replayed=mode != 'forced' or all(results[k].generated_ids == spec[k].forced for k in spec),
        lifecycle=len(log.get('violations', [])) == 0 and all((log.get('final_check') or {'missing': False}).values()),
        blocks_released=log.get('free_at_end') == TOTAL_BLOCKS,
        capture=capture_max <= CAPTURE_ERROR,
        no_gather_in_k1=item['arm'] != 'K1' or log.get('gather_bytes', 0) == 0,
        memory_under_cap=mem['peak_reserved'] <= cap)
    return dict(checks, passed=all(checks.values()))


def serve(ctx, item, jobs, k0_mode):
    arm = item['arm']
    mode = 'forced' if item['kind'] == 'forced' else 'sample'
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    started = q9a.utc()
    eng = engine_for(ctx, arm, k0_mode=k0_mode)
    tick = perf_counter()
    results, log = eng.run(jobs, config(), mode=mode, clock='wall')
    wall = perf_counter() - tick
    torch.cuda.synchronize()
    mem = dict(q9a.memory(), baseline_allocated=baseline, pool_bytes=eng.kv_bytes)
    del eng
    torch.cuda.empty_cache()
    iterations = log.pop('iterations')
    summary = sim9a.summarize(engine9a.to_records(results), log['makespan'])
    steps = [i for i in iterations if i.get('width')]
    capture_max = max((abs(x - y) for r in results.values() for x, y in zip(r.behavior_logp, r.phase1_logp)),
                      default=0.)
    decode = sorted(i['decode_s'] for i in steps if i.get('decode_s') is not None)
    return dict(trace=item['trace'], arm=arm, rep=item['rep'], kind=item['kind'], mode=mode, started=started,
                stopped=q9a.utc(), wall_s=wall, summary=summary, memory=mem,
                integrity=integrity(item, jobs, results, log, summary, mem, capture_max, mode, memory_cap()),
                forwards=dict(decode=len(steps), prefill=sum(len(i.get('admitted', [])) for i in iterations)),
                decode_step=dict(median_s=decode[len(decode) // 2] if decode else None,
                                 p95_s=decode[int(.95 * (len(decode) - 1))] if decode else None,
                                 mean_s=sum(decode) / len(decode) if decode else None),
                capacity=dict(mean_live=sum(i['width'] for i in steps) / len(steps) if steps else 0.,
                              max_decoding=max((i['width'] for i in steps), default=0), decode_steps=len(steps)),
                timing=dict(decode_s=sum(i.get('decode_s', 0.) for i in iterations),
                            prefill_s=sum(i.get('prefill_s', 0.) for i in iterations),
                            gather_bytes=log.get('gather_bytes', 0), sleep_s=log.get('sleep_s', 0.)),
                lifecycle=dict(violations=len(log.get('violations', [])), final_check=log.get('final_check'),
                               free_at_end=log.get('free_at_end')),
                statuses={k: r.status for k, r in results.items()},
                tokens={k: r.generated_ids for k, r in results.items()},
                token_times={k: r.token_times for k, r in results.items()},
                arrivals={k: r.arrival for k, r in results.items()},
                capture_max=capture_max,
                iterations=[{k: v for k, v in i.items() if k not in ('admitted', 'resumed')} for i in iterations])


def validate_k0(ctx, refs, k0_mode):
    """K0's reduced qualification (only after every mandatory and diagnostic run): staggered sampled set against
    the serial references, V1 vs FP64, ledger, replay and poisoning. K0 is timed only if all pass."""
    nine_a, _ = qc.validation_requests(ctx)
    probe = Probe()
    base, log, rec = serve_iter(ctx, 'K0', qc.jobs_of(nine_a), probe=probe, k0_mode=k0_mode)
    rows = qc.numerics(ctx, refs, 'K0', base, rec, nine_a, 'K0-staggered')
    del rec
    again, log_a, _ = serve_iter(ctx, 'K0', qc.jobs_of(nine_a), observe=False, k0_mode=k0_mode)
    dirty, log_d, _ = serve_iter(ctx, 'K0', qc.jobs_of(nine_a), observe=False, fill=1e3, poison=True,
                                 k0_mode=k0_mode)
    logs = [qc.lifecycle(x) for x in (log, log_a, log_d)]
    diverged = [r['divergence'] for r in rows if r['divergence']]
    gates = dict(V1_attention_vs_fp64=probe.summary()['vs_fp64']['passed'],
                 N1_capture=all(r['capture']['passed'] for r in rows),
                 N2_teacher=all(r['teacher']['passed'] for r in rows),
                 N3_identical_history=all(r['history']['max_chosen_logp'] <= MAX_ERROR
                                          and r['history']['max_tv'] <= MAX_ERROR for r in rows),
                 N4_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged),
                 N4_first_token_bitwise=all(r['first_token_bitwise'] for r in rows),
                 B1_B2_B6=all(l['violations'] == 0 and l['final_check'] and l['all_free'] and l['relocations'] == 0
                              for l in logs),
                 B3_replay_and_poison_bitwise=q9a.bitwise(base, again) and q9a.bitwise(base, dirty))
    return dict(passed=all(gates.values()), gates=gates, V1=probe.summary(),
                identical_to_serial=sum(r['identical_to_serial'] for r in rows), rows=len(rows)), rows


def perf(ctx, out_dir, budget_s, started, k0_mode, refs=None):
    sink = out_dir / 'perf'
    sink.mkdir()
    warm = engine9a.Job('w0', ctx.bench['forced'][0]['prompt_ids'], 16, seed=1, ignore_eos=True)
    long = engine9a.Job('w1', ctx.bench['forced'][1]['prompt_ids'] * 2, 8, seed=2, ignore_eos=True)
    warmups = {}
    for arm in ('A1', 'K1'):
        tick = perf_counter()
        engine_for(ctx, arm, k0_mode=k0_mode).run([warm, long], config(), clock='wall')
        torch.cuda.empty_cache()
        warmups[arm] = perf_counter() - tick
    runs, skipped, stop, realized, k0_result = [], [], None, {}, None
    for item in plan(bool(k0_mode)):
        estimate = ESTIMATE_S[item['kind']] + (COOL_MAX_S if item['kind'] != 'k0_validation' else 0.)
        remaining = budget_s - (monotonic() - started)
        if stop or remaining < estimate:
            stop = stop or f'budget: {remaining:.0f} s left before {item["trace"]}/{item["arm"]} (needs {estimate:.0f} s)'
            skipped.append(dict(item, reason=stop))
            continue
        if not q9a.on_ac():
            stop = f'AC power lost before {item["trace"]}/{item["arm"]}'
            skipped.append(dict(item, reason=stop))
            continue
        if board.stop_requested():
            stop = f'watchdog: {board.stop_requested()} (before {item["trace"]}/{item["arm"]})'
            skipped.append(dict(item, reason=stop))
            continue
        if item['kind'] == 'forced' and item['trace'] not in realized:
            skipped.append(dict(item, reason='no A1 rep-0 tokens to replay'))
            continue
        if item['kind'] == 'k0_validation':
            k0_result, k0_rows = validate_k0(ctx, refs, k0_mode)
            write_json(out_dir / 'k0_validation_receipts.json', k0_rows)
            if k0_result['passed']:
                tick = perf_counter()
                engine_for(ctx, 'K0', k0_mode=k0_mode).run([warm, long], config(), clock='wall')
                torch.cuda.empty_cache()
                warmups['K0'] = perf_counter() - tick
            continue
        if item['kind'] == 'k0' and not (k0_result and k0_result['passed']):
            skipped.append(dict(item, reason='K0 not validated'))
            continue
        cooling = board.cool(COOL_C, COOL_MAX_S)
        if not cooling['reached']:
            stop = (f'cooling target {COOL_C} C not reached in {COOL_MAX_S} s before {item["trace"]}/{item["arm"]} '
                    f'(last reading {cooling["after"].get("temp_c")}; telemetry {cooling["telemetry"]})')
            skipped.append(dict(item, reason=stop, cooling=cooling))
            continue
        result = serve(ctx, item, trace_jobs(ctx, item, realized), k0_mode)
        result['cooling'] = cooling
        result['board_after'] = board.read()
        if item['kind'] == 'primary' and item['arm'] == 'A1' and item['rep'] == 0:
            realized[item['trace']] = result['tokens']
        file = f'perf/{item["trace"]}.{item["arm"]}.{item["rep"]}.json'
        write_json(out_dir / file, result)
        runs.append(dict(item, file=file, wall_s=result['wall_s'], cooling_s=cooling['waited_s'],
                         integrity=result['integrity']['passed']))
        print(f'{item["trace"]} {item["arm"]} {item["rep"]} {result["wall_s"]:.1f}s cool {cooling["waited_s"]:.0f}s '
              f'({cooling["before"].get("temp_c")}->{cooling["after"].get("temp_c")} C) '
              f'tok/s {result["summary"]["output_tokens_per_s"]:.1f} itl99 {result["summary"]["itl"]["p99"]:.3f}',
              flush=True)
        if not result['integrity']['passed']:
            stop = f'integrity failure in {item["trace"]}/{item["arm"]}/{item["rep"]}: ' + ', '.join(
                k for k, v in result['integrity'].items() if v is False)
    return dict(runs=runs, skipped=skipped, stop=stop, plan=plan(bool(k0_mode)), budget_s=budget_s,
                warmup_s=warmups, k0_validation=k0_result,
                cooling_rule=dict(target_c=COOL_C, max_wait_s=COOL_MAX_S, stop_c=board.STOP_C))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sections', default='validate,perf')
    parser.add_argument('--budget-s', type=float, default=1200.)
    parser.add_argument('--k0', default=None, help="K0 GQA mode ('enable' or 'repeat') if feasible, else omitted")
    parser.add_argument('--references', type=Path, default=V2 / 'phase9c' / 'references.json')
    args = parser.parse_args()
    args.bench = args.workload = V2 / 'phase9a' / 'benchmark.json'
    args.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = monotonic()
    ctx = qc.Context(args)
    arms = ['K1']                                       # K0 (if enabled) is validated and timed at the end of perf
    report = dict(version=VERSION, smoke=SMOKE, policy=ctx.policy.receipt(), startup_s=monotonic() - started,
                  model_memory=q9a.memory(), budget_s=args.budget_s, arms=arms, k0_mode=args.k0,
                  launch=dict(num_warps=varlen.NUM_WARPS, num_stages=varlen.NUM_STAGES, block=varlen.BLOCK),
                  tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32),
                  board_start=board.read(), sections={})
    refs = qc.References(ctx, args.references)
    status = 0
    for name in args.sections.split(','):
        tick = monotonic()
        torch.cuda.reset_peak_memory_stats()
        if name == 'validate':
            result, receipts = validate(ctx, refs, arms, args.k0)
            write_json(args.out / 'validation_receipts.json', receipts)
            result['kernel_identity'] = varlen.kernel_identity(varlen.k1_attention.last)
            peak = torch.cuda.max_memory_reserved()
            result['memory'] = dict(peak_reserved_bytes=peak, cap_bytes=memory_cap(), passed=peak <= memory_cap())
            result['policy_unchanged'] = q9a.checksum(ctx.parameters) == ctx.checksum
            if not (result['passed'] and result['memory']['passed'] and result['policy_unchanged']):
                status = EXIT_FAILED
        elif name == 'perf':
            if status:
                result = dict(skipped='numerical, lifecycle, memory or adapter qualification failed: no timed runs '
                                      '(BLOCKED)')
            else:
                result = perf(ctx, args.out, args.budget_s, started, args.k0, refs)
        report['sections'][name] = dict(result=result, seconds=monotonic() - tick, finished=q9a.utc(),
                                        peak_reserved=torch.cuda.max_memory_reserved(), board=board.read())
        write_json(args.out / 'qualify.json', report)
        print(f'{name} done in {monotonic() - tick:.1f}s', flush=True)
    report['elapsed_s'] = monotonic() - started
    report['watchdog_stop'] = board.stop_requested()
    cap = memory_cap()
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
