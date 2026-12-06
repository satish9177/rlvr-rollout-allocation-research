"""Phase 9F simulators (CPU; predictions only) with per-row decode costs (PLAN.md section E).

Cost object interface:
  decode(lens)        seconds of one decode forward over rows of attended lengths `lens` (T = position + 1)
  prefill(P)          seconds of one historical B = 1 full prefill (first token included)
  item(work)          seconds of one separate prompt-work item (phase9c.chunked.Work: full prefill or chunk)
  residual            seconds per iteration outside prefill and decode

simulate_c0      the unchanged Phase 9B reservation scheduler (blocks.PagedScheduler); loop identical to
                 phase9b/paged_sim.simulate (prefill-first admission of every admissible request, then one decode).
simulate_sched   the unchanged Phase 9C ChunkedScheduler (whole / chunked) or Phase 9D PackedScheduler (D1):
                 decode first, then prompt work. Separate forwards by default; `mixed` prices an iteration with both
                 rows and prompt items as decode(lens) + mixed(items) in one forward (planned before the forward).
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(V2 / 'phase9d')]
import blocks as B  # noqa: E402
import simulator as sim9a  # noqa: E402


def simulate_c0(specs, cost, outputs, total_blocks=256, max_active=32):
    sched = B.PagedScheduler(B.PagedConfig('reservation', total_blocks=total_blocks, max_active=max_active), specs)
    records = {s.rid: sim9a.Record(s.rid, s.arrival, s.prompt, outputs[s.rid]) for s in specs}
    now, iterations = 0., []
    while sched.busy():
        for rid in sched.arrive(now):
            records[rid].status = 'rejected'
        for rid in sched.cancel(now):
            records[rid].status, records[rid].finished = 'cancelled', now
        if not sched.queue and not sched.running:
            nxt = sched.next_arrival()
            if nxt is None:
                break
            now = max(now, nxt)
            continue
        start = now
        prefill_s = 0.
        while True:
            got = sched.admit_next()
            if got is None:
                break
            rid, tokens = got
            rec = records[rid]
            if rec.admitted is None:
                rec.admitted, rec.status = now + prefill_s, 'running'
            prefill_s += cost.prefill(tokens)
            rec.token_times.append(now + prefill_s)
            done = len(rec.token_times) == rec.output
            sched.emitted(rid, done, decoded=False)
            if done:
                rec.status, rec.finished = 'finished', now + prefill_s
        now += prefill_s
        if not sched.running:
            iterations.append(dict(start=start, width=0, prefill_s=prefill_s))
            now += cost.residual
            continue
        rows, _ = sched.prepare_decode()
        if not rows:
            iterations.append(dict(start=start, width=0, prefill_s=prefill_s))
            now += cost.residual
            continue
        lens = [p + 1 for _, p in rows]
        step = cost.decode(lens)
        now += step
        for rid, _ in rows:
            rec = records[rid]
            rec.token_times.append(now)
            done = len(rec.token_times) == rec.output
            sched.emitted(rid, done, decoded=True)
            if done:
                rec.status, rec.finished = 'finished', now
        now += cost.residual
        iterations.append(dict(start=start, width=len(rows), prefill_s=prefill_s, decode_s=step, window=max(lens)))
    return records, dict(makespan=now, iterations=iterations, violations=sched.violations)


def simulate_sched(sched, specs, cost, outputs, mixed=None):
    records = {s.rid: sim9a.Record(s.rid, s.arrival, s.prompt, outputs[s.rid]) for s in specs}
    now, iterations = 0., []

    def emit(rid, decoded, t):
        rec = records[rid]
        rec.token_times.append(t)
        done = len(rec.token_times) == rec.output
        sched.emitted(rid, done, decoded=decoded)
        if done:
            rec.status, rec.finished = 'finished', t

    def plan(width):
        got = sched.plan_prompt(width)
        return got if isinstance(got, list) else ([got] if got is not None else [])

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
        start = now
        rows = sched.prepare_decode()
        lens = [p + 1 for _, p in rows]
        items = plan(len(rows)) if mixed is not None else None
        step = None
        if mixed is None or not items:
            if rows:
                step = cost.decode(lens)
                now += step
                for rid, _ in rows:
                    emit(rid, True, now)
            if items is None:
                items = plan(len(rows))
            for w in items:
                rec = records[w.rid]
                if rec.admitted is None:
                    rec.admitted, rec.status = now, 'running'
                now += cost.item(w)
                sched.complete(w)
                if w.final:
                    emit(w.rid, False, now)
        else:
            for w in items:
                rec = records[w.rid]
                if rec.admitted is None:
                    rec.admitted, rec.status = now, 'running'
            step = (cost.decode(lens) if rows else 0.) + (mixed(items, lens) if rows else
                                                         sum(cost.item(w) for w in items))
            now += step
            for w in items:
                sched.complete(w)
            for rid, _ in rows:
                emit(rid, True, now)
            for w in items:
                if w.final:
                    emit(w.rid, False, now)
        if not rows and not items:
            nxt = sched.next_arrival()
            if nxt is None:
                raise RuntimeError('Scheduler stalled')
            now = max(now, nxt)
        now += cost.residual
        iterations.append(dict(start=start, width=len(rows), decode_s=step, items=len(items),
                               window=max(lens) if lens else 0))
        sched.end_iteration()
    return records, dict(makespan=now, iterations=iterations, violations=sched.violations)


def metrics(records, trace, bursts=()):
    s = sim9a.summarize(records, trace['makespan'])
    steps = [i for i in trace['iterations'] if i.get('width')]
    return dict(makespan_s=s['makespan_s'], throughput=s['output_tokens_per_s'], output_tokens=s['output_tokens'],
                finished=s['finished'], ttft_p95=s['ttft']['p95'], ttft_p99=s['ttft']['p99'],
                itl_p50=s['itl']['p50'], itl_p99=s['itl']['p99'], e2e_p95=s['e2e']['p95'],
                decode_steps=len(steps), mean_live=sum(i['width'] for i in steps) / len(steps) if steps else 0.,
                decoding_at={str(t): sum(1 for r in records.values() if r.token_times and r.token_times[0] <= t
                                         < r.token_times[-1]) for t in bursts})
