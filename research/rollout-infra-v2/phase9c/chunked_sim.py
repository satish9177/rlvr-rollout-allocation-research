"""Phase 9C simulator (CPU, no model): chunked.ChunkedScheduler driven by a calibrated cost model.

Outputs are predictions. Iteration structure is the chunked engine's: arrivals -> cancellations -> one decode
step over the decoding rows -> one prompt-work item (historical full prefill, or a chunk) -> emissions.

Chunk cost depends on both the chunk length c and the prefix length s already in the cache:
    chunk(c, s) = chunk_base + chunk_per_token * c + chunk_per_window * (s + c) + chunk_per_pair * c * (s + c)
(per-chunk dispatch, projection/MLP work, the gather of the prefix window, and causal attention). The C0 control
is simulated by the unchanged Phase 9B paged simulator (phase9b/paged_sim.py).
"""

from dataclasses import dataclass
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase9b'), str(HERE.parent / 'phase9a'), str(HERE)]
import paged_sim  # noqa: E402
import simulator as sim9a  # noqa: E402
from chunked import ChunkedScheduler  # noqa: E402


@dataclass
class ChunkCost(paged_sim.PagedCost):
    chunk_base: float = .025
    chunk_per_token: float = 1.6e-4
    chunk_per_window: float = 0.
    chunk_per_pair: float = 0.

    def chunk(self, size, start):
        window = start + size
        return (self.chunk_base + self.chunk_per_token * size + self.chunk_per_window * window
                + self.chunk_per_pair * size * window)


def simulate(specs, cfg, cost, outputs):
    """specs: blocks.Spec list; outputs: rid -> tokens the request emits. Returns (records, trace)."""
    sched = ChunkedScheduler(cfg, specs)
    records = {s.rid: sim9a.Record(s.rid, s.arrival, s.prompt, outputs[s.rid]) for s in specs}
    now, iterations = 0., []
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
        entry['width'] = len(rows)
        if rows:
            window = max(p for _, p in rows) + 1
            step = cost.paged_decode(len(rows), window)
            now += step
            entry.update(window=window, step_s=step)
            for rid, _ in rows:
                rec = records[rid]
                rec.token_times.append(now)
                done = len(rec.token_times) == rec.output
                sched.emitted(rid, done, decoded=True)
                if done:
                    rec.status, rec.finished = 'finished', now
        work = sched.plan_prompt(len(rows))
        entry['work'] = work and (work.rid, work.kind, work.start, work.size, work.final)
        if work is not None:
            rec = records[work.rid]
            if rec.admitted is None:
                rec.admitted, rec.status = now, 'running'
            seconds = (cost.prefill(work.size) if work.kind == 'full'
                       else cost.chunk(work.size, work.start) + (cost.sample_per_row if work.final else 0.))
            now += seconds
            entry['prompt_s'] = seconds
            sched.complete(work)
            if work.final:
                rec.token_times.append(now)
                done = len(rec.token_times) == rec.output
                sched.emitted(work.rid, done, decoded=False)
                if done:
                    rec.status, rec.finished = 'finished', now
        if not rows and work is None:
            # Nothing could run although work is queued: wait for the next arrival (cannot happen with the
            # frozen admission rule unless the queue is empty; guarded to keep the loop finite).
            nxt = sched.next_arrival()
            if nxt is None:
                raise RuntimeError('Scheduler stalled')
            now = max(now, nxt)
        entry.update(sched.snapshot())
        iterations.append(entry)
        sched.end_iteration()
    trace = dict(mode=cfg.mode, budget=cfg.budget, makespan=now, iterations=iterations, events=sched.events,
                 violations=sched.violations, chunks={r: s.chunks for r, s in sched.state.items()})
    return records, trace
