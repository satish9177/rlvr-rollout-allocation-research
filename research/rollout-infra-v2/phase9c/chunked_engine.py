"""Phase 9C engine for arms C1-C3: decode-first scheduling with whole (C1) or chunked (C2, C3) prompt work,
on the unchanged Phase 9B paged reservation substrate (A1 gather attention, 256 x 16-token blocks, FP32).

It subclasses phase9b.paged_engine.PagedEngine without modifying it:
  * decode steps are PagedEngine._decode, and a one-token-per-row update is PagedLayer.update, so decode
    numerics are those of the C0 control;
  * a whole prompt (C1, and C2/C3 prompts that fit their allowance) is PagedEngine._prefill: the historical
    qualified B = 1 DynamicCache prefill plus the counted K/V transfer (first token bitwise serial);
  * only prompts needing several chunks use _chunk: a B = 1 forward of query length c at absolute positions
    [s, s + c), which writes its K/V into the request's blocks (including partially filled ones), gathers the
    window [0, s + c) and attends causally under a [1, 1, c, s + c] mask. Each chunk is its own eager forward;
    prefill and decode are never fused.
Sampling, behavior capture, emission and wall-clock handling are those of PagedEngine.run. Non-final chunks
sample nothing; a request's generator is created at admission and first used for its first token.
profile_work=True (instrumented attribution runs only) records CUDA events around every decode step and every
prompt-work item, read after the workload; timed runs never use it.
"""

from dataclasses import dataclass, field
from pathlib import Path
import sys
from time import perf_counter, sleep

import torch
from torch.nn import functional as F
from transformers.cache_utils import Cache

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase9b'), str(HERE)]
import paged_engine  # noqa: E402
from chunked import BLOCK, ChunkedScheduler, Spec, blocks_for  # noqa: E402

Job = paged_engine.Job
MODES = paged_engine.MODES


@dataclass
class ChunkedResult(paged_engine.engine9a.Result):
    chunks: int = 0
    work: list = field(default_factory=list)          # (iteration, kind, start, size, host launch time)
    rng_untouched_before_first: bool = None


class ChunkLayer(paged_engine.PagedLayer):
    """PagedLayer whose update also accepts a multi-token query for one row (a prompt chunk)."""

    def update(self, key_states, value_states, cache_kwargs=None):
        if key_states.shape[2] == 1:
            return super().update(key_states, value_states, cache_kwargs)
        self.flat_keys[self.slots] = key_states[0].transpose(0, 1)
        self.flat_values[self.slots] = value_states[0].transpose(0, 1)
        blocks = self.table.shape[1]
        keys = self.pool_keys.index_select(0, self.table.view(-1))
        values = self.pool_values.index_select(0, self.table.view(-1))
        keys = keys.view(1, blocks * self.block, self.num_heads, self.head_dim)[:, :self.window].transpose(1, 2)
        values = values.view(1, blocks * self.block, self.num_heads, self.head_dim)[:, :self.window].transpose(1, 2)
        return keys, values


class ChunkedEngine(paged_engine.PagedEngine):
    def __init__(self, model, total_blocks, eos, pad):
        super().__init__(model, total_blocks, eos, pad)
        self.layers = [ChunkLayer(k, v, None) for k, v in zip(self.keys, self.values)]
        self.cache = Cache(layers=self.layers)

    def _chunk(self, ids, start, table):
        """Process prompt tokens ids = prompt[start:start + c] of one request; returns the float32 logits of the
        chunk's last position."""
        size = len(ids)
        window = start + size
        blocks = blocks_for(window)
        tbl = torch.tensor([table[:blocks]], device=self.device)
        positions = torch.arange(start, window, device=self.device)
        slots = tbl[0][positions // BLOCK] * BLOCK + positions % BLOCK
        for layer in self.layers:
            layer.slots, layer.table, layer.window = slots, tbl, window
        mask = (self.arange[:window].unsqueeze(0) <= positions.unsqueeze(1)).view(1, 1, size, window)
        out = self.model(input_ids=torch.tensor([list(ids)], device=self.device), attention_mask=mask,
                         position_ids=positions.view(1, size), past_key_values=self.cache, cache_position=positions,
                         use_cache=True, logits_to_keep=1)
        return out.logits[:, -1, :].to(copy=True, dtype=torch.float32)

    @torch.inference_mode()
    def run(self, jobs, cfg, *, mode='sample', clock='wall', observe=None, poison_freed=False, profile_work=False):
        """Serve `jobs` under `cfg` (chunked.ChunkedConfig); contract as PagedEngine.run."""
        if mode not in MODES:
            raise ValueError(mode)
        if cfg.total_blocks != self.total_blocks:
            raise ValueError('Configuration and engine pool sizes differ')
        for j in jobs:
            if (mode == 'sample') != (j.seed is not None) or (mode == 'forced') != (j.forced is not None):
                raise ValueError('Seeds belong to sampling and token lists to forced replay')
        self.model.eval()
        spec = {j.rid: j for j in jobs}
        sched = ChunkedScheduler(cfg, [Spec(j.rid, j.arrival, len(j.prompt_ids), j.max_tokens, j.cancel)
                                       for j in jobs])
        results = {j.rid: ChunkedResult(j.rid, list(j.prompt_ids), j.seed, arrival=j.arrival) for j in jobs}
        streams, last = {}, {}
        log = dict(mode=cfg.mode, budget=cfg.budget, total_blocks=self.total_blocks, prompt_tokens=0,
                   chunk_tokens=0, full_prompts=0, chunk_items=0, gather_bytes=0, relocations=0, sleep_s=0.)
        iterations, events = [], []
        start = perf_counter()
        tick = [0]
        owned = set()

        def now():
            return perf_counter() - start if clock == 'wall' else float(tick[0])

        def poison():
            nonlocal owned
            current = set(sched.pool.owner)
            if poison_freed and owned - current:
                self.fill(1e3, owned - current)
            owned = current

        def timed(kind, fn):
            if not profile_work:
                return fn()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            value = fn()
            b.record()
            events.append((kind, a, b))
            return value

        def select(logits, rids):
            if mode == 'sample':
                probs = F.softmax(logits, dim=-1)
                tokens = torch.cat([torch.multinomial(probs[j:j + 1], 1, generator=streams[r])
                                    for j, r in enumerate(rids)])
                behavior = probs.gather(1, tokens).log()
                phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
                return torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1).tolist()
            if mode == 'greedy':
                return [[float(t)] for t in logits.argmax(dim=-1).tolist()]
            return [[float(spec[r].forced[len(results[r].generated_ids)])] for r in rids]

        def emit(rid, values):
            result, job = results[rid], spec[rid]
            token = int(values[0])
            result.generated_ids.append(token)
            result.token_times.append(now())
            if len(values) > 1:
                result.behavior_logp.append(values[1])
                result.phase1_logp.append(values[2])
            if mode == 'forced':
                return len(result.generated_ids) == len(job.forced)
            stop = (not job.ignore_eos and token in self.eos) or len(result.generated_ids) == job.max_tokens
            result.truncated = stop and token not in self.eos
            return stop

        while sched.busy():
            current = now()
            for rid in sched.arrive(current):
                results[rid].status = 'rejected'
            for rid in sched.cancel(current):
                results[rid].status, results[rid].finished = 'cancelled', current
            poison()
            if not sched.queue and not sched.decoding and not sched.prefilling:
                nxt = sched.next_arrival()
                if nxt is None:
                    break
                if clock == 'wall':
                    wait = nxt - now()
                    if wait > 0:
                        sleep(wait)
                        log['sleep_s'] += wait
                else:
                    tick[0] = max(tick[0], int(nxt))
                continue
            entry = dict(start=now(), iteration=sched.iteration)
            # 1. One decode token for every decoding request.
            rows = sched.prepare_decode()
            entry['width'] = len(rows)
            if rows:
                rids = [r for r, _ in rows]
                positions = [p for _, p in rows]
                decode_tick = perf_counter()
                logits, window, gathered = timed('decode', lambda: self._decode(
                    [last[r] for r in rids], positions, [sched.pool.tables[r] for r in rids]))
                if observe is not None:
                    for j, r in enumerate(rids):
                        observe(r, len(results[r].generated_ids), logits[j])
                values = select(logits, rids)
                entry.update(decode_s=perf_counter() - decode_tick, window=window, gather_bytes=gathered)
                log['gather_bytes'] += gathered
                for r, v in zip(rids, values, strict=True):
                    last[r] = int(v[0])
                    done = emit(r, v)
                    sched.emitted(r, done, decoded=True)
                    if done:
                        results[r].status, results[r].finished = 'finished', now()
                poison()
            # 2. At most one prompt-work item.
            work = sched.plan_prompt(len(rows))
            entry['work'] = work and (work.rid, work.kind, work.start, work.size, work.final)
            if work is not None:
                result = results[work.rid]
                if result.admitted is None:
                    result.status, result.admitted = 'running', now()
                    if mode == 'sample':
                        streams[work.rid] = torch.Generator(device=self.device).manual_seed(spec[work.rid].seed)
                ids = list(spec[work.rid].prompt_ids)
                table = sched.pool.tables[work.rid]
                result.work.append((sched.iteration, work.kind, work.start, work.size, now()))
                prompt_tick = perf_counter()
                if work.kind == 'full':
                    logits = timed('full', lambda: self._prefill(ids, table))
                    log['full_prompts'] += 1
                else:
                    logits = timed('chunk', lambda: self._chunk(ids[work.start:work.start + work.size], work.start,
                                                                table))
                    log['chunk_items'] += 1
                    log['chunk_tokens'] += work.size
                log['prompt_tokens'] += work.size
                sched.complete(work)
                if work.final:
                    if mode == 'sample':
                        fresh = torch.Generator(device=self.device).manual_seed(spec[work.rid].seed)
                        result.rng_untouched_before_first = bool(torch.equal(streams[work.rid].get_state(),
                                                                             fresh.get_state()))
                    if observe is not None:
                        observe(work.rid, 0, logits[0])
                    values, = select(logits, [work.rid])
                    last[work.rid] = int(values[0])
                    done = emit(work.rid, values)
                    sched.emitted(work.rid, done, decoded=False)
                    result.chunks = sched.state[work.rid].chunks
                    if done:
                        result.status, result.finished = 'finished', now()
                entry['prompt_s'] = perf_counter() - prompt_tick
            if not rows and work is None and clock == 'iteration':
                nxt = sched.next_arrival()
                if nxt is None:
                    raise RuntimeError('Scheduler stalled')
                tick[0] = max(tick[0], int(nxt))
            entry.update(sched.snapshot())
            poison()
            iterations.append(entry)
            sched.end_iteration()
            tick[0] += 1
        for rid, st in sched.state.items():
            results[rid].chunks = st.chunks
        profile = None
        if profile_work:
            torch.cuda.synchronize()
            profile = {}
            for kind, a, b in events:
                profile.setdefault(kind, []).append(a.elapsed_time(b) / 1e3)
        log.update(iterations=iterations, makespan=now(), violations=sched.violations, events=sched.events,
                   final_check=sched.pool.check(), free_at_end=sched.pool.free_count(), work_profile=profile)
        return results, log
