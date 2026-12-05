"""Phase 9B paged scheduler simulator (CPU, no model): blocks.PagedScheduler driven by a calibrated cost model.

Outputs are predictions, like Phase 9A's simulator. Iteration structure is the paged engine's: cancellations ->
admissions (each a B = 1 prefill of prompt + generated tokens that emits one token; resumed requests recompute) ->
block growth and preemption -> one decode step over the running rows (gathered window of blocks(T) * BLOCK
positions per row) -> emissions.
"""

from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'phase9a'))
import simulator as sim9a  # noqa: E402

from blocks import BLOCK, PagedScheduler, blocks_for  # noqa: E402


@dataclass
class PagedCost(sim9a.CostModel):
    gather_per_row_token: float = 0.   # seconds per gathered (row, position) per decode step

    def paged_decode(self, width, window):
        return self.decode(width, window) + self.gather_per_row_token * width * blocks_for(window) * BLOCK


def simulate(specs, cfg, cost, outputs):
    """specs: blocks.Spec list; outputs: rid -> tokens the request emits (forced or realized length).
    Returns (records by rid in Phase 9A Record form, trace)."""
    sched = PagedScheduler(cfg, specs)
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
        entry = dict(start=now, admitted=[], prefill_tokens=0, recompute_tokens=0)
        prefill_s = 0.
        while True:
            got = sched.admit_next()
            if got is None:
                break
            rid, tokens = got
            rec = records[rid]
            if rec.admitted is None:
                rec.admitted, rec.status = now + prefill_s, 'running'
            else:
                entry['recompute_tokens'] += tokens
            prefill_s += cost.prefill(tokens)
            rec.token_times.append(now + prefill_s)
            entry['admitted'].append(rid)
            entry['prefill_tokens'] += tokens
            done = len(rec.token_times) == rec.output
            sched.emitted(rid, done, decoded=False)
            if done:
                rec.status, rec.finished = 'finished', now + prefill_s
        now += prefill_s
        entry['prefill_s'] = prefill_s
        if not sched.running:
            iterations.append(dict(entry, width=0))
            continue
        rows, preempted = sched.prepare_decode()
        entry['preempted'] = preempted
        if not rows:
            iterations.append(dict(entry, width=0))
            continue
        window = max(p for _, p in rows) + 1
        step = cost.paged_decode(len(rows), window)
        now += step
        entry.update(sched.snapshot(), width=len(rows), window=window, step_s=step)
        for rid, _ in rows:
            rec = records[rid]
            rec.token_times.append(now)
            done = len(rec.token_times) == rec.output
            sched.emitted(rid, done, decoded=True)
            if done:
                rec.status, rec.finished = 'finished', now
        iterations.append(entry)
    for rid, st in sched.state.items():
        records[rid].preemptions = st.preemptions
    trace = dict(policy=cfg.policy, makespan=now, iterations=iterations, events=sched.events,
                 violations=sched.violations, preemptions=sum(s.preemptions for s in sched.state.values()),
                 recomputed_tokens=sum(s.recomputed_tokens for s in sched.state.values()))
    return records, trace


def capacity(iterations):
    """Concurrency measures from decode iterations (queued and preempted requests never count as active)."""
    steps = [i for i in iterations if i.get('width')]
    if not steps:
        return dict(max_decoding=0, mean_live=0.)
    return dict(max_decoding=max(i['width'] for i in steps), mean_live=sum(i['width'] for i in steps) / len(steps),
                decode_steps=len(steps), max_allocated_blocks=max(i['allocated_blocks'] for i in steps),
                mean_kv_tokens=sum(i['kv_tokens'] for i in steps) / len(steps))
