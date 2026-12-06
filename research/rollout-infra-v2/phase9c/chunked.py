"""Phase 9C decode-first scheduling with whole or chunked prompt processing (reservation admission only).

Pure Python (no torch): the same `ChunkedScheduler` drives the CPU simulator (chunked_sim.py) and the GPU engine
(chunked_engine.py). The Phase 9B block pool, block size and reservation rule are reused unchanged
(phase9b/blocks.py); the C0 control is the unchanged Phase 9B engine and scheduler, not this module.

Iteration (frozen order): arrivals -> cancellations -> one decode token for every decoding request ->
prompt work -> emissions. Decode runs before prompt work.

Modes:
  whole    (C1)  at most one whole FIFO prompt per iteration, processed in full by the historical B = 1 prefill
                 whatever its length.
  chunked  (C2, C3) a total iteration token budget. allowance = budget - decoding rows of this iteration (the
                 whole budget when nothing decoded). At most one prompt-work item per iteration:
                   - a request already in partial prefill continues: chunk = min(remaining prompt, allowance);
                   - otherwise the FIFO head is admitted; if its whole prompt fits the allowance it uses the
                     historical B = 1 full prefill (single shot), else it becomes the prefilling request and its
                     first chunk has the allowance's size.
                 Only the FIFO head may be in partial prefill. With max_active <= 32 and budgets of 64 or 128
                 the allowance is at least budget - 32 > 0, so prompt work always progresses.

Admission (both modes): the FIFO head is admitted when a row is free (decoding + prefilling < max_active) and
total - sum(whole-life reservations of decoding and prefilling requests) >= blocks(P + cap - 1). The whole-life
reservation is held from admission (the first prompt work); all prompt blocks are allocated then. Requests with
blocks(P + cap - 1) > total are rejected at arrival. No preemption exists in this phase.

Token ledger: non-final prompt work emits nothing and consumes no random draws. The final prompt work's logits
give the first token; then generated g = 1 and cache length L = P. A decode step feeds the last token at
position L, then L += 1 and one token is emitted, so every decoding request satisfies L = P + g - 1.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'phase9b'))
from blocks import BLOCK, BlockPool, Spec, blocks_for  # noqa: E402,F401

MODES = ('whole', 'chunked')


@dataclass
class ChunkedConfig:
    mode: str
    budget: int = None
    total_blocks: int = 256
    max_active: int = 32

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(self.mode)
        if self.mode == 'chunked' and (self.budget is None or self.budget <= self.max_active):
            raise ValueError('A chunked budget must exceed max_active so prompt work always progresses')


@dataclass(frozen=True)
class Work:
    rid: str
    kind: str          # 'full' (historical B = 1 prefill of the whole prompt) or 'chunk'
    start: int         # first prompt position of this work
    size: int          # prompt tokens processed
    final: bool        # the prompt is complete after this work (the first token is sampled from its logits)


@dataclass
class State:
    spec: Spec
    order: int
    status: str = 'pending'    # pending -> queued -> prefilling -> decoding -> finished | cancelled | rejected
    generated: int = 0
    length: int = 0            # KV positions written
    cursor: int = 0            # prompt tokens processed
    reservation: int = 0
    chunks: int = 0            # prompt-work items (1 for a whole prompt)
    admitted_iteration: int = None


class ChunkedScheduler:
    def __init__(self, cfg, specs):
        if len({s.rid for s in specs}) != len(specs):
            raise ValueError('Request identities must be unique')
        self.cfg = cfg
        self.pool = BlockPool(cfg.total_blocks)
        ordered = sorted(specs, key=lambda s: (s.arrival, s.rid))
        self.state = {s.rid: State(s, k) for k, s in enumerate(ordered)}
        self.pending = deque(ordered)
        self.queue = []                 # rids in arrival order
        self.decoding = []              # rids in row (admission) order
        self.prefilling = None          # rid of the request in partial prefill (chunked mode)
        self.iteration = 0
        self.events = []
        self.violations = []

    # -------------------------------------------------------------------------------------------- bookkeeping

    def max_need(self, rid):
        s = self.state[rid].spec
        return blocks_for(s.prompt + s.max_tokens - 1)

    def holders(self):
        return self.decoding + ([self.prefilling] if self.prefilling else [])

    def reserved(self):
        return sum(self.state[r].reservation for r in self.holders())

    def busy(self):
        return bool(self.pending or self.queue or self.decoding or self.prefilling)

    def audit(self):
        """B1 ownership, B2 conservation, reservation bound and the token ledger, every iteration."""
        checks = self.pool.check()
        holders = self.holders()
        checks['tables_match_holders'] = set(self.pool.tables) <= set(holders)
        checks['lengths_fit'] = all(len(self.pool.tables.get(r, [])) >= blocks_for(self.state[r].length)
                                    for r in holders)
        checks['within_reservation'] = all(len(self.pool.tables.get(r, [])) <= self.state[r].reservation
                                           for r in holders) and self.reserved() <= self.pool.total
        checks['ledger'] = all(self.state[r].length == self.state[r].spec.prompt + self.state[r].generated - 1
                               for r in self.decoding)
        checks['single_prefill'] = self.prefilling is None or self.state[self.prefilling].status == 'prefilling'
        checks['max_active'] = len(holders) <= self.cfg.max_active
        if not all(checks.values()):
            self.violations.append(dict(checks, iteration=self.iteration))
        return checks

    # -------------------------------------------------------------------------------------------- arrivals

    def arrive(self, now):
        rejected = []
        while self.pending and self.pending[0].arrival <= now:
            s = self.pending.popleft()
            st = self.state[s.rid]
            if s.max_tokens < 1 or self.max_need(s.rid) > self.pool.total:
                st.status = 'rejected'
                rejected.append(s.rid)
                self.events.append(('reject', s.rid, self.iteration))
            else:
                st.status = 'queued'
                self.queue.append(s.rid)
        return rejected

    def next_arrival(self):
        return self.pending[0].arrival if self.pending else None

    def cancel(self, now):
        out = []
        for rid in list(self.queue):
            c = self.state[rid].spec.cancel
            if c is not None and c <= now:
                self.queue.remove(rid)
                self.state[rid].status = 'cancelled'
                out.append(rid)
        for rid in list(self.holders()):
            c = self.state[rid].spec.cancel
            if c is not None and c <= now:
                self._leave(rid, 'cancelled')
                out.append(rid)
        for rid in out:
            self.events.append(('cancel', rid, self.iteration))
        return out

    def _leave(self, rid, status):
        self.pool.release(rid)
        if rid == self.prefilling:
            self.prefilling = None
        else:
            self.decoding.remove(rid)
        st = self.state[rid]
        st.status, st.reservation = status, 0
        self.events.append((status, rid, self.iteration))

    # -------------------------------------------------------------------------------------------- decode

    def prepare_decode(self):
        """Blocks for every decoding row's next position (always within its reservation). Returns rows in row
        order with their write positions."""
        for rid in self.decoding:
            st = self.state[rid]
            need = st.length // BLOCK + 1
            if len(self.pool.tables[rid]) < need:
                if need > st.reservation:
                    raise RuntimeError(f'{rid}: growth beyond its reservation')
                self.pool.allocate(rid, need - len(self.pool.tables[rid]))
        self.audit()
        return [(r, self.state[r].length) for r in self.decoding]

    # -------------------------------------------------------------------------------------------- prompt work

    def _admissible(self, rid):
        return (len(self.holders()) < self.cfg.max_active
                and self.pool.total - self.reserved() >= self.max_need(rid))

    def _admit(self, rid):
        self.queue.remove(rid)
        st = self.state[rid]
        st.reservation = self.max_need(rid)
        self.pool.allocate(rid, blocks_for(st.spec.prompt))
        st.admitted_iteration = self.iteration
        self.events.append(('admit', rid, self.iteration))

    def plan_prompt(self, decoded_rows):
        """The single prompt-work item of this iteration, or None."""
        if self.cfg.mode == 'whole':
            if not self.queue or not self._admissible(self.queue[0]):
                return None
            rid = self.queue[0]
            self._admit(rid)
            self.state[rid].status = 'prefilling'
            return Work(rid, 'full', 0, self.state[rid].spec.prompt, True)
        allowance = self.cfg.budget - decoded_rows if decoded_rows else self.cfg.budget
        if self.prefilling is not None:
            st = self.state[self.prefilling]
            size = min(st.spec.prompt - st.cursor, allowance)
            return Work(self.prefilling, 'chunk', st.cursor, size, st.cursor + size == st.spec.prompt)
        if not self.queue or not self._admissible(self.queue[0]):
            return None
        rid = self.queue[0]
        self._admit(rid)
        st = self.state[rid]
        st.status = 'prefilling'
        if st.spec.prompt <= allowance:
            return Work(rid, 'full', 0, st.spec.prompt, True)
        self.prefilling = rid
        return Work(rid, 'chunk', 0, allowance, False)

    def complete(self, work):
        """Record executed prompt work. A final item moves the request to decoding with L = P; the caller then
        samples the first token and calls emitted(rid, done, decoded=False)."""
        st = self.state[work.rid]
        if work.start != st.cursor:
            raise RuntimeError(f'{work.rid}: prompt work out of order')
        st.cursor += work.size
        st.length = st.cursor
        st.chunks += 1
        self.events.append(('work', work.rid, work.kind, work.start, work.size, self.iteration))
        if work.final:
            if work.rid == self.prefilling:
                self.prefilling = None
            st.status = 'decoding'
            self.decoding.append(work.rid)

    def emitted(self, rid, done, decoded):
        st = self.state[rid]
        st.generated += 1
        if decoded:
            st.length += 1
        if done:
            self._leave(rid, 'finished')

    def end_iteration(self):
        self.audit()
        self.iteration += 1

    def snapshot(self):
        return dict(width=len(self.decoding), prefilling=self.prefilling, free_blocks=self.pool.free_count(),
                    allocated_blocks=self.pool.total - self.pool.free_count(), reserved_blocks=self.reserved(),
                    kv_tokens=sum(self.state[r].length for r in self.holders()), queued=len(self.queue))
