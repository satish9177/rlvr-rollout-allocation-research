"""Phase 9D scheduler variants (CPU, pure Python): several prompt-work items per iteration (PLAN.md section B).

PackedScheduler extends the frozen Phase 9C ChunkedScheduler (phase9c/chunked.py, unmodified) and reuses its
ledger, audit, admission, reservation and cancellation code. Only planning changes: plan_prompt returns a *list*
of prompt-work items for one iteration.

Modes:
  C2  the Phase 9C rule, delegated to ChunkedScheduler.plan_prompt (equivalence control).
  D1  FIFO packing: the partial request's chunk (if any) first, then FIFO heads as whole prompts while each fits
      the remaining allowance; stop at the first head that does not fit. A long head may start chunking only as
      the first item of an iteration. Nothing behind a partially prefilled request gets prompt work.
  D2  D1 plus bounded bypass of the partial request L by queued requests whose whole prompt fits: bypassers run
      first, L keeps at least ceil(allowance / 2) tokens per iteration (or its remainder), and at most 8 requests
      may bypass L over its life. Bypassers are taken from the FIFO head in order (no queue skipping).
  D3  D1 plus idle whole prompts: when no request decodes at the iteration start, the first item (a partial
      remainder or the FIFO head) runs whole whatever its length.

At most one request is ever in partial prefill (a long request starts chunking only as the first item), so the
single-prefill state of the parent suffices. Requests admitted for a full item are tracked in `inflight` until
complete(), so reservations of every item planned in one iteration are counted before the next admission.
"""

from dataclasses import dataclass
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase9b'), str(HERE.parent / 'phase9c')]
from chunked import ChunkedConfig, ChunkedScheduler, Work  # noqa: E402

MODES = ('C2', 'D1', 'D2', 'D3')
BUDGET = 128
BYPASS_FLOOR = .5       # D2: the partial request's guaranteed share of the allowance
BYPASS_LIMIT = 8        # D2: requests that may bypass one partial request over its life


@dataclass
class PackedConfig:
    mode: str
    budget: int = BUDGET
    total_blocks: int = 256
    max_active: int = 32

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(self.mode)
        if self.budget <= self.max_active:
            raise ValueError('The budget must exceed max_active so prompt work always progresses')


class PackedScheduler(ChunkedScheduler):
    def __init__(self, cfg, specs):
        super().__init__(ChunkedConfig('chunked', budget=cfg.budget, total_blocks=cfg.total_blocks,
                                       max_active=cfg.max_active), specs)
        self.variant = cfg.mode
        self.inflight = []                       # admitted for a full item this iteration, not yet complete
        self.bypassed = {}                       # partial rid -> requests that bypassed it
        self.first_emitted = set()
        self.stats = dict(iterations_with_prompt=0, multi_item_iterations=0, extra_items=0, hol_blocked=0,
                          behind_partial=0, bypasses=0, max_bypassed=0, over_budget_items=0, max_items=0)

    def holders(self):
        return self.decoding + self.inflight + ([self.prefilling] if self.prefilling else [])

    def _admit_full(self, rid, items):
        self._admit(rid)
        self.state[rid].status = 'prefilling'
        self.inflight.append(rid)
        items.append(Work(rid, 'full', 0, self.state[rid].spec.prompt, True))

    def _fits_later(self, left):
        return any(self.state[r].spec.prompt <= left for r in self.queue[1:])

    def plan_prompt(self, decoded_rows):
        """All prompt-work items of this iteration, in execution order (possibly empty)."""
        if self.variant == 'C2':
            work = super().plan_prompt(decoded_rows)
            items = [work] if work else []
        else:
            items = self._plan(decoded_rows)
        if items:
            self.stats['iterations_with_prompt'] += 1
            self.stats['max_items'] = max(self.stats['max_items'], len(items))
            if len(items) > 1:
                self.stats['multi_item_iterations'] += 1
                self.stats['extra_items'] += len(items) - 1
        return items

    def _plan(self, decoded_rows):
        allowance = self.cfg.budget - decoded_rows if decoded_rows else self.cfg.budget
        idle_whole = self.variant == 'D3' and decoded_rows == 0
        items, left = [], allowance
        if self.prefilling is not None:
            rid = self.prefilling
            st = self.state[rid]
            remaining = st.spec.prompt - st.cursor
            if idle_whole:
                size = remaining
                if size > allowance:
                    self.stats['over_budget_items'] += 1
            else:
                if self.variant == 'D2':
                    room = left - min(remaining, ceil(allowance * BYPASS_FLOOR))
                    while (room > 0 and self.queue and self.bypassed.get(rid, 0) < BYPASS_LIMIT
                           and self.state[self.queue[0]].spec.prompt <= room and self._admissible(self.queue[0])):
                        head = self.queue[0]
                        room -= self.state[head].spec.prompt
                        left -= self.state[head].spec.prompt
                        self._admit_full(head, items)
                        self.bypassed[rid] = self.bypassed.get(rid, 0) + 1
                        self.stats['bypasses'] += 1
                        self.stats['max_bypassed'] = max(self.stats['max_bypassed'], self.bypassed[rid])
                size = min(remaining, left)
            items.append(Work(rid, 'chunk', st.cursor, size, st.cursor + size == st.spec.prompt))
            left -= size
            if st.cursor + size < st.spec.prompt:
                if self.queue and any(self.state[r].spec.prompt <= allowance // 2 for r in self.queue):
                    self.stats['behind_partial'] += 1
                return items
        while self.queue:
            head = self.queue[0]
            if not self._admissible(head):
                break
            prompt = self.state[head].spec.prompt
            if idle_whole and not items:
                if prompt > allowance:
                    self.stats['over_budget_items'] += 1
                self._admit_full(head, items)
                left -= prompt
                continue
            if prompt <= left:
                self._admit_full(head, items)
                left -= prompt
                continue
            if not items:
                self._admit(head)
                self.state[head].status = 'prefilling'
                self.prefilling = head
                items.append(Work(head, 'chunk', 0, left, False))
                left = 0
                break
            if left > 0 and self._fits_later(left):
                self.stats['hol_blocked'] += 1
            break
        return items

    def complete(self, work):
        if work.rid in self.inflight:
            self.inflight.remove(work.rid)
        super().complete(work)

    def emitted(self, rid, done, decoded):
        if not decoded:
            if rid in self.first_emitted:
                self.violations.append(dict(duplicate_first_token=rid, iteration=self.iteration))
            self.first_emitted.add(rid)
        super().emitted(rid, done, decoded)

    def audit(self):
        """The parent's checks, plus: every planned item completed before the next decode or iteration end, and
        the per-iteration budget respected (D3's idle first item excepted)."""
        checks = super().audit()
        if self.inflight:
            self.violations.append(dict(inflight_not_completed=list(self.inflight), iteration=self.iteration))
            checks['inflight_completed'] = False
        return checks
