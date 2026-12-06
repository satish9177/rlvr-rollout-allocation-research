"""Phase 9D simulator (CPU, no model): packed.PackedScheduler priced by a costs.Execution. Predictions only.

Iteration: arrivals -> cancellations -> decode rows -> prompt items -> emissions.
  separate execution  the decode forward runs first (its tokens are emitted when it ends), then each prompt item
                      as its own forward; a final item emits its request's first token when that item ends.
                      With one item per iteration and the CP1 costs this is exactly phase9c/chunked_sim.py.
  mixed execution     decode rows and all prompt items share one forward; every token of the iteration is
                      emitted when it ends. A decode-only iteration is priced as the scenario's decode step.
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(HERE)]
import simulator as sim9a  # noqa: E402
from packed import PackedScheduler  # noqa: E402


def simulate(specs, cfg, execution, outputs):
    """Returns (records by rid in Phase 9A Record form, trace)."""
    sched = PackedScheduler(cfg, specs)
    records = {s.rid: sim9a.Record(s.rid, s.arrival, s.prompt, outputs[s.rid]) for s in specs}
    now, iterations = 0., []
    acct = dict(decode_forwards=0, prompt_forwards=0, mixed_forwards=0, fixed_s=0., attention_s=0.,
                padded_waste_s=0., decode_s=0., prompt_s=0.)
    violations = []
    cost = execution.cost

    def emit(rid, decoded, t):
        rec = records[rid]
        rec.token_times.append(t)
        done = len(rec.token_times) == rec.output
        sched.emitted(rid, done, decoded=decoded)
        if done:
            rec.status, rec.finished = 'finished', t

    while sched.busy():
        for rid in sched.arrive(now):
            records[rid].status = 'rejected'
        for rid in sched.cancel(now):
            records[rid].status, records[rid].finished = 'cancelled', now
        if not sched.queue and not sched.decoding and not sched.prefilling:
            nxt = sched.next_arrival()
            if nxt is None:
                break
            now = max(now, nxt)
            continue
        entry = dict(start=now, iteration=sched.iteration)
        rows = sched.prepare_decode()
        positions = [p for _, p in rows]
        allowance = cfg.budget - len(rows) if rows else cfg.budget
        mixed = execution.s.mixed

        def start(w, t):
            if records[w.rid].admitted is None:
                records[w.rid].admitted, records[w.rid].status = t, 'running'

        def plan():
            planned = sched.plan_prompt(len(rows))
            if sum(w.size for w in planned) > allowance and not (cfg.mode == 'D3' and not rows):
                violations.append(dict(over_budget=sum(w.size for w in planned), allowance=allowance,
                                       iteration=sched.iteration))
            return planned

        # Mixed execution must plan before its single forward (rows finishing in it still hold their blocks);
        # separate execution plans after the decode emissions, as the Phase 9C engine and simulator do.
        items = plan() if mixed else None
        if not mixed or not items:
            if rows:
                step = execution.decode(rows=positions)
                now += step
                acct['decode_forwards'] += 1
                acct['decode_s'] += step
                acct['fixed_s'] += cost.step_base
                for rid, _ in rows:
                    emit(rid, True, now)
            if items is None:
                items = plan()
            for w in items:
                start(w, now)
                seconds = execution.item(w)
                now += seconds
                acct['prompt_forwards'] += 1
                acct['prompt_s'] += seconds
                acct['fixed_s'] += cost.prefill_base if w.kind == 'full' else cost.chunk_base
                sched.complete(w)
                if w.final:
                    emit(w.rid, False, now)
        else:
            for w in items:
                start(w, now)
            seconds = execution.mixed(positions, items)
            now += seconds
            acct['mixed_forwards'] += 1
            acct['fixed_s'] += cost.step_base * execution.s.phi
            for w in items:
                sched.complete(w)
            for rid, _ in rows:
                emit(rid, True, now)
            for w in items:
                if w.final:
                    emit(w.rid, False, now)
        dec_padded, dec_varlen, prompt_attn = execution.attention_parts(positions, items)
        acct['padded_waste_s'] += dec_padded - dec_varlen
        acct['attention_s'] += prompt_attn + (dec_varlen if execution.s.decode_attention == 'varlen' else dec_padded)
        entry.update(decode_width=len(rows), window=max(positions) + 1 if rows else 0,
                     work=[(w.rid, w.kind, w.start, w.size, w.final) for w in items])
        if not rows and not items:
            nxt = sched.next_arrival()
            if nxt is None:
                raise RuntimeError('Scheduler stalled')
            now = max(now, nxt)
        entry.update(end=now, **sched.snapshot())
        iterations.append(entry)
        sched.end_iteration()
    trace = dict(mode=cfg.mode, scenario=execution.s.name, makespan=now, iterations=iterations,
                 events=sched.events, violations=sched.violations + violations, stats=dict(sched.stats),
                 chunks={r: s.chunks for r, s in sched.state.items()}, accounting=acct,
                 bypassed=dict(sched.bypassed))
    return records, trace
