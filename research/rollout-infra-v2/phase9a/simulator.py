"""Phase 9A deterministic scheduler simulator (CPU only, no model, no GPU).

The simulator replays a fixed request trace through one of four scheduling policies and predicts every request's
queueing, first-token, inter-token and completion times from an injected cost model. It never measures anything:
its outputs are *predictions*, to be compared with the live GPU prototype (phase9a/engine.py), which shares the
policy definitions in POLICIES and the admission rule in `admissible`.

Execution model (the same iteration structure as the prototype, and as Orca/vLLM/SGLang at iteration level):
  one iteration = [cancellations] -> [admission + one eager B=1 prefill per admitted request, each producing that
  request's first token] -> [one decode step over every occupied row, one token per running request].
  A request whose prefill-produced first token ends it (EOS or output length 1) never takes a decode row.

Policies (`max_active` slots in every batched arm):
  serial          one slot; a request is admitted only when the engine is empty.
  static          a new batch is admitted only when every slot is free; finished rows keep their slot and keep
                  being computed (padding work, discarded) until the whole batch has finished.
  static_compact  as static, but finished rows leave the batch at once (the decode width shrinks); free slots are
                  not refilled until the batch has drained.
  continuous      free slots are refilled between any two decode iterations (iteration-level scheduling).

Admission is FIFO: the head of the queue is admitted if a slot is free, the per-iteration prefill-token budget
allows it (the first prefill of an iteration is always allowed, so an oversized prompt cannot starve) and the
KV memory budget can reserve prompt + max output tokens for it; otherwise admission stops (no skipping, so no
reordering). Requests that can never fit (prompt + output beyond the slot length) are rejected at arrival.
"""

from dataclasses import dataclass, field
import json
import math

POLICIES = ('serial', 'static', 'static_compact', 'continuous')


@dataclass(frozen=True)
class Request:
    rid: str
    arrival: float           # seconds from trace start
    prompt: int              # prompt tokens
    output: int              # output tokens the request will produce (forced length, or realized length)
    cancel: float = None     # absolute cancellation time, or None


@dataclass
class Config:
    policy: str
    max_active: int = 8
    slot_tokens: int = 512           # per-slot KV capacity (prompt + output must fit)
    memory_tokens: int = None        # KV reservation budget across active requests (None: max_active * slot_tokens)
    prefill_token_budget: int = None  # per-iteration prefill tokens (None: unlimited)

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(self.policy)
        if self.policy == 'serial':
            self.max_active = 1
        if self.memory_tokens is None:
            self.memory_tokens = self.max_active * self.slot_tokens


@dataclass
class CostModel:
    """Seconds. prefill(P) = prefill_base + prefill_per_token * P (one B = 1 forward plus the slot copy);
    decode(w, T) = step_base + step_per_row * w + step_per_row_token * w * T for a decode step over w rows whose
    attention window is T tokens; sample_per_row covers per-request sampling and host bookkeeping."""
    prefill_base: float = .025
    prefill_per_token: float = 5e-5
    step_base: float = .024
    step_per_row: float = .0008
    step_per_row_token: float = 0.
    sample_per_row: float = .0003
    copy_per_row: float = 0.        # slot refill / compaction copy per moved row

    def prefill(self, prompt):
        return self.prefill_base + self.prefill_per_token * prompt + self.sample_per_row

    def decode(self, width, window):
        return (self.step_base + self.step_per_row * width + self.step_per_row_token * width * window
                + self.sample_per_row * width)

    @classmethod
    def from_json(cls, path):
        return cls(**json.load(open(path)))


@dataclass
class Record:
    rid: str
    arrival: float
    prompt: int
    output: int
    status: str = 'queued'      # queued -> running -> finished | cancelled | rejected
    admitted: float = None
    token_times: list = field(default_factory=list)
    finished: float = None
    slot: int = None


def admissible(cfg, head, free_slots, batch_open, prefill_used, admitted_now, reserved):
    """FIFO admission decision for the head of the queue (shared with the live engine)."""
    if not free_slots or not batch_open:
        return False
    if cfg.prefill_token_budget is not None and admitted_now and prefill_used + head.prompt > cfg.prefill_token_budget:
        return False
    return reserved + head.prompt + head.output <= cfg.memory_tokens


def batch_open(cfg, occupied, running):
    """May new requests join now? static arms: only into an empty engine."""
    if cfg.policy == 'continuous':
        return True
    return occupied == 0


def simulate(requests, cfg, cost):
    """Returns (records by rid, trace dict). Deterministic: no randomness, ties broken by trace order."""
    requests = sorted(requests, key=lambda r: (r.arrival, r.rid))
    records = {r.rid: Record(r.rid, r.arrival, r.prompt, r.output) for r in requests}
    spec = {r.rid: r for r in requests}
    pending = list(requests)            # not yet arrived
    queue = []                          # arrived, waiting (FIFO)
    slots = [None] * cfg.max_active     # rid owning each slot
    running = []                        # rids in decode, in slot order
    done_rows = set()                   # static: finished rids still holding a slot
    reserved = 0
    now = 0.
    iterations = []
    events = []

    def arrive(until):
        while pending and pending[0].arrival <= until:
            r = pending.pop(0)
            if r.prompt + r.output > cfg.slot_tokens or r.prompt + r.output > cfg.memory_tokens or r.output < 1:
                records[r.rid].status = 'rejected'
                events.append(('reject', r.rid, r.arrival))
            else:
                queue.append(r)

    def release(rid, when, status):
        nonlocal reserved
        rec = records[rid]
        rec.status, rec.finished = status, when
        if rec.slot is not None and slots[rec.slot] == rid:
            if cfg.policy == 'static' and status == 'finished':
                done_rows.add(rid)      # keeps its slot (and its padding row) until the batch drains
            else:
                slots[rec.slot] = None
                if rid in running:
                    running.remove(rid)
        reserved -= rec.prompt + rec.output if rec.admitted is not None else 0
        events.append((status, rid, when))

    def drain_static():
        # The whole static batch finished: free every padding row.
        if done_rows and all(s is None or s in done_rows for s in slots):
            for i, s in enumerate(slots):
                if s in done_rows:
                    slots[i] = None
                    if s in running:
                        running.remove(s)
            done_rows.clear()

    while pending or queue or any(s is not None for s in slots):
        arrive(now)
        # Cancellations take effect at the iteration boundary.
        for r in [q for q in queue if spec[q.rid].cancel is not None and spec[q.rid].cancel <= now]:
            queue.remove(r)
            records[r.rid].status, records[r.rid].finished = 'cancelled', now
            events.append(('cancelled', r.rid, now))
        for rid in [x for x in running if x not in done_rows and spec[x].cancel is not None and spec[x].cancel <= now]:
            release(rid, now, 'cancelled')
        drain_static()
        occupied = sum(s is not None for s in slots)
        live = [x for x in running if x not in done_rows]
        if not queue and not live and not done_rows:
            if not pending:
                break
            now = max(now, pending[0].arrival)   # idle until the next arrival
            continue
        # Admission and prefill.
        admitted, prefill_used, prefill_s = [], 0, 0.
        while queue:
            free = [i for i, s in enumerate(slots) if s is None]
            if not admissible(cfg, queue[0], free, batch_open(cfg, occupied, live), prefill_used, admitted, reserved):
                break
            r = queue.pop(0)
            rec = records[r.rid]
            rec.status, rec.admitted, rec.slot = 'running', now + prefill_s, free[0]
            slots[free[0]] = r.rid
            reserved += r.prompt + r.output
            prefill_used += r.prompt
            prefill_s += cost.prefill(r.prompt) + (cost.copy_per_row if cfg.policy != 'serial' else 0.)
            rec.token_times.append(now + prefill_s)           # first token comes from the prefill logits
            admitted.append(r.rid)
            running.append(r.rid)
            if r.output == 1:
                release(r.rid, now + prefill_s, 'finished')
        now += prefill_s
        drain_static()
        rows = [x for x in running]                           # static keeps finished rows as padding
        live = [x for x in running if x not in done_rows]
        if not live:
            iterations.append(dict(t=now, admitted=admitted, prefill_s=prefill_s, width=0))
            continue
        window = max(records[x].prompt + len(records[x].token_times) for x in rows)
        step = cost.decode(len(rows), window)
        now += step
        finished = []
        for rid in live:
            rec = records[rid]
            rec.token_times.append(now)
            if len(rec.token_times) == rec.output:
                finished.append(rid)
        compaction = 0
        for rid in finished:
            release(rid, now, 'finished')
            compaction += cfg.policy in ('static_compact', 'continuous')
        now += compaction * cost.copy_per_row
        iterations.append(dict(t=now, admitted=admitted, prefill_s=prefill_s, width=len(rows), live=len(live),
                               window=window, step_s=step, finished=finished))
        arrive(now)
    trace = dict(policy=cfg.policy, makespan=now, iterations=iterations, events=events)
    return records, trace


# ------------------------------------------------------------------------------------------------- metrics

def quantile(values, q):
    """Nearest-rank quantile (deterministic, no interpolation)."""
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def summarize(records, makespan, start=0.):
    """Latency and throughput metrics shared by the simulator and the live engine (times relative to start)."""
    done = [r for r in records.values() if r.status == 'finished']
    ttft = [r.token_times[0] - r.arrival for r in done]
    e2e = [r.finished - r.arrival for r in done]
    wait = [r.admitted - r.arrival for r in records.values() if r.admitted is not None]
    itl = [b - a for r in done for a, b in zip(r.token_times, r.token_times[1:])]
    tokens = sum(len(r.token_times) for r in records.values())
    span = makespan - start
    out = dict(requests=len(records), finished=len(done),
               cancelled=sum(r.status == 'cancelled' for r in records.values()),
               rejected=sum(r.status == 'rejected' for r in records.values()),
               output_tokens=tokens, makespan_s=span,
               output_tokens_per_s=tokens / span if span > 0 else None,
               requests_per_s=len(done) / span if span > 0 else None)
    for name, values in (('ttft', ttft), ('itl', itl), ('e2e', e2e), ('queue_wait', wait)):
        out[name] = dict(mean=sum(values) / len(values) if values else None,
                         p50=quantile(values, .5), p95=quantile(values, .95), p99=quantile(values, .99),
                         max=max(values) if values else None)
    return out


def occupancy(iterations, max_active):
    """Mean live decode rows per decode iteration, and as a fraction of the slots."""
    steps = [i for i in iterations if i.get('width')]
    if not steps:
        return dict(mean_live=0., fraction=0., padding_rows=0)
    live = sum(i['live'] for i in steps) / len(steps)
    return dict(mean_live=live, fraction=live / max_active, decode_steps=len(steps),
                padding_rows=sum(i['width'] - i['live'] for i in steps))


# ------------------------------------------------------------------------------------------------- invariants

def check(requests, records, trace, cfg):
    """Invariant checks; returns a dict of named booleans (all must hold)."""
    spec = {r.rid: r for r in requests}
    out = {}
    out['no_lost_or_duplicated'] = sorted(records) == sorted(spec) and len(set(spec)) == len(requests)
    out['terminal_states'] = all(r.status in ('finished', 'cancelled', 'rejected') for r in records.values())
    out['finished_token_counts'] = all(len(r.token_times) == r.output for r in records.values()
                                       if r.status == 'finished')
    out['cancelled_partial'] = all(len(r.token_times) < r.output for r in records.values() if r.status == 'cancelled')
    out['causal_times'] = all(
        (r.admitted is None or r.admitted >= r.arrival - 1e-12)
        and all(b >= a for a, b in zip(r.token_times, r.token_times[1:]))
        and (not r.token_times or r.token_times[0] >= r.arrival)
        and (r.finished is None or not r.token_times or r.finished >= r.token_times[-1] - 1e-12)
        for r in records.values())
    # FIFO: admission order equals arrival order among admitted requests.
    admitted = sorted((r for r in records.values() if r.admitted is not None), key=lambda r: (r.admitted, r.arrival))
    order = sorted(admitted, key=lambda r: (r.arrival, r.rid))
    out['fifo_admission'] = [r.rid for r in admitted] == [r.rid for r in order] or _fifo_ties(admitted)
    # Slot ownership: no two requests hold a slot over overlapping intervals.
    spans = {}
    for r in records.values():
        if r.slot is not None:
            spans.setdefault(r.slot, []).append((r.admitted, r.finished, r.rid))
    out['slot_ownership'] = all(a[1] <= b[0] + 1e-12 for s in spans.values() for a, b in
                                zip(sorted(s), sorted(s)[1:]))
    out['max_active'] = all(i.get('width', 0) <= cfg.max_active for i in trace['iterations'])
    out['no_starvation'] = all(r.status != 'queued' and r.status != 'running' for r in records.values())
    return out


def _fifo_ties(admitted):
    # Requests admitted in the same iteration share the iteration start time; accept equal-admission ties in
    # arrival order.
    arrivals = [(r.arrival, r.rid) for r in admitted]
    return arrivals == sorted(arrivals)
