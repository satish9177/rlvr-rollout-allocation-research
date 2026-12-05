"""Phase 9B paged KV memory: block pool, per-request block tables and the frozen paged scheduling policy.

Pure Python (no torch): the same `PagedScheduler` drives the CPU simulator (paged_sim.py) and the GPU engine
(paged_engine.py), so both make identical admission, growth, preemption and resumption decisions.

Token accounting. A request with prompt P that has emitted g tokens holds L = P + g - 1 positions in the KV cache
while decoding (the last emitted token is fed at the next step). Its admission prefill covers P + g tokens (g = 0
for a new request, g > 0 when it resumes after preemption) and emits one token, after which L = P + g. A decode
step writes position L (needing block L // BLOCK), then L += 1 and one more token is emitted. The maximum cache
length is P + cap - 1.

Frozen policy:
  * Pool: `total` blocks of BLOCK = 16 tokens, free list FIFO (freed blocks join the tail, in table order).
  * Rejection at arrival: blocks(P + cap - 1) > total (cannot complete even with the entire pool).
  * Queue: ordered by arrival order (arrival time, then request id); a preempted request rejoins at its arrival
    position, i.e. ahead of every request that arrived after it. Admission is FIFO with no skipping.
  * reservation: admit the head if a row is free and total - sum(reservations) >= blocks(P + cap - 1); a running
    request's reservation covers its whole life, so it never needs preemption.
  * optimistic: admit the head if a row is free and free - blocks(P + g) >= WATERMARK, or, when nothing is
    running, if blocks(P + g) <= free. Decode growth takes blocks on demand; when none is free, the victim is the
    running request with the latest arrival order, excluding the running request with the earliest arrival order
    (which is never preempted, so it always progresses and the workload always finishes). A victim may be the
    requester itself. A victim's blocks are freed at once; it is recomputed on readmission (prefill of P + g).
"""

from collections import deque
from dataclasses import dataclass, field

BLOCK = 16
WATERMARK = 4
POLICIES = ('reservation', 'optimistic')


def blocks_for(tokens):
    return -(-tokens // BLOCK)


class BlockPool:
    def __init__(self, total):
        self.total = total
        self.free = deque(range(total))
        self.owner = {}                 # block -> rid
        self.tables = {}                # rid -> [block, ...] in position order
        self.allocations = 0

    def free_count(self):
        return len(self.free)

    def allocate(self, rid, count):
        if count > len(self.free):
            raise MemoryError(f'{rid}: {count} blocks requested, {len(self.free)} free')
        table = self.tables.setdefault(rid, [])
        for _ in range(count):
            block = self.free.popleft()
            if block in self.owner:
                raise RuntimeError(f'Block {block} handed out twice')
            self.owner[block] = rid
            table.append(block)
            self.allocations += 1
        return table

    def release(self, rid):
        table = self.tables.pop(rid, [])
        for block in table:
            if self.owner.pop(block, None) != rid:
                raise RuntimeError(f'Block {block} not owned by {rid}')
            self.free.append(block)
        return table

    def check(self):
        """B1 ownership and B2 conservation."""
        owned = [b for t in self.tables.values() for b in t]
        return dict(
            ownership=len(owned) == len(set(owned)) and all(self.owner.get(b) == r for r, t in self.tables.items()
                                                            for b in t) and len(self.owner) == len(owned),
            conservation=len(self.free) + len(owned) == self.total and not (set(self.free) & set(owned))
            and len(set(self.free)) == len(self.free))


@dataclass(frozen=True)
class Spec:
    rid: str
    arrival: float
    prompt: int
    max_tokens: int
    cancel: float = None


@dataclass
class PagedConfig:
    policy: str
    total_blocks: int = 256
    max_active: int = 32
    watermark: int = WATERMARK

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(self.policy)


@dataclass
class State:
    spec: Spec
    order: int
    status: str = 'pending'     # pending -> queued -> running <-> preempted(queued) -> finished|cancelled|rejected
    generated: int = 0
    length: int = 0             # KV positions held
    reservation: int = 0
    preemptions: int = 0
    admissions: int = 0
    recomputed_tokens: int = 0


class PagedScheduler:
    def __init__(self, cfg, specs):
        if len({s.rid for s in specs}) != len(specs):
            raise ValueError('Request identities must be unique')
        self.cfg = cfg
        self.pool = BlockPool(cfg.total_blocks)
        ordered = sorted(specs, key=lambda s: (s.arrival, s.rid))
        self.state = {s.rid: State(s, k) for k, s in enumerate(ordered)}
        self.pending = deque(ordered)
        self.queue = []                 # rids, kept in arrival order
        self.running = []               # rids, in row (admission) order
        self.events = []
        self.violations = []

    # -------------------------------------------------------------------------------------------- bookkeeping

    def max_need(self, rid):
        s = self.state[rid].spec
        return blocks_for(s.prompt + s.max_tokens - 1)

    def reserved(self):
        return sum(self.state[r].reservation for r in self.running)

    def busy(self):
        return bool(self.pending or self.queue or self.running)

    def _enqueue(self, rid):
        self.queue.append(rid)
        self.queue.sort(key=lambda r: self.state[r].order)

    def audit(self):
        checks = self.pool.check()
        checks['tables_match_running'] = set(self.pool.tables) <= set(self.running)
        checks['lengths_fit'] = all(len(self.pool.tables.get(r, [])) >= blocks_for(self.state[r].length)
                                    for r in self.running)
        if self.cfg.policy == 'reservation':
            checks['within_reservation'] = all(len(self.pool.tables.get(r, [])) <= self.state[r].reservation
                                               for r in self.running) and self.reserved() <= self.pool.total
        if not all(checks.values()):
            self.violations.append(checks)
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
                self.events.append(('reject', s.rid, now))
            else:
                st.status = 'queued'
                self._enqueue(s.rid)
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
        for rid in list(self.running):
            c = self.state[rid].spec.cancel
            if c is not None and c <= now:
                self._leave(rid, 'cancelled')
                out.append(rid)
        for rid in out:
            self.events.append(('cancel', rid, now))
        return out

    # -------------------------------------------------------------------------------------------- admission

    def _admissible(self, rid):
        st = self.state[rid]
        if len(self.running) >= self.cfg.max_active:
            return False
        if self.cfg.policy == 'reservation':
            return self.pool.total - self.reserved() >= self.max_need(rid)
        need = blocks_for(st.spec.prompt + st.generated)
        if not self.running:
            return need <= self.pool.free_count()
        return self.pool.free_count() - need >= self.cfg.watermark

    def admit_next(self):
        """Admit the queue head if the policy allows; returns (rid, prefill_tokens) or None. The caller prefills
        prompt + generated tokens and then calls emitted(rid, done)."""
        if not self.queue or not self._admissible(self.queue[0]):
            return None
        rid = self.queue.pop(0)
        st = self.state[rid]
        tokens = st.spec.prompt + st.generated
        self.pool.allocate(rid, blocks_for(tokens))
        if self.cfg.policy == 'reservation':
            st.reservation = self.max_need(rid)
        st.status, st.length = 'running', tokens
        st.admissions += 1
        if st.generated:
            st.recomputed_tokens += tokens
        self.running.append(rid)
        self.events.append(('admit', rid, tokens))
        return rid, tokens

    # -------------------------------------------------------------------------------------------- decode

    def _victim(self):
        oldest = min(self.running, key=lambda r: self.state[r].order)
        candidates = [r for r in self.running if r != oldest]
        return max(candidates, key=lambda r: self.state[r].order) if candidates else None

    def prepare_decode(self):
        """Give every running row the block its next position needs, preempting under the frozen rule.
        Returns (rows, preempted): rows in row order with their write positions."""
        preempted = []
        for rid in list(self.running):
            if rid not in self.running:
                continue                          # preempted earlier in this pass
            st = self.state[rid]
            while len(self.pool.tables[rid]) < st.length // BLOCK + 1:
                if self.pool.free_count():
                    self.pool.allocate(rid, 1)
                    continue
                victim = self._victim()
                if victim is None:
                    raise RuntimeError('Pool exhausted by a single request (rejection rule violated)')
                self._preempt(victim)
                preempted.append(victim)
                if victim == rid:
                    break
        self.audit()
        return [(r, self.state[r].length) for r in self.running], preempted

    def _preempt(self, rid):
        st = self.state[rid]
        self.pool.release(rid)
        self.running.remove(rid)
        st.status, st.length, st.reservation = 'queued', 0, 0
        st.preemptions += 1
        self._enqueue(rid)
        self.events.append(('preempt', rid, st.generated))

    def _leave(self, rid, status):
        self.pool.release(rid)
        self.running.remove(rid)
        st = self.state[rid]
        st.status, st.reservation = status, 0
        self.events.append((status, rid, st.generated))

    def emitted(self, rid, done, decoded):
        """One token emitted by `rid` (decoded=True after a decode step, False after its admission prefill)."""
        st = self.state[rid]
        st.generated += 1
        if decoded:
            st.length += 1
        if done:
            self._leave(rid, 'finished')

    def snapshot(self):
        live = self.running
        return dict(width=len(live), free_blocks=self.pool.free_count(),
                    allocated_blocks=self.pool.total - self.pool.free_count(),
                    reserved_blocks=self.reserved() if self.cfg.policy == 'reservation' else None,
                    kv_tokens=sum(self.state[r].length for r in live), queued=len(self.queue))
