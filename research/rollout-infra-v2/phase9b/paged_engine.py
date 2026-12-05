"""Phase 9B arm A1: an inference-only paged-KV engine with gather-based attention (eager, FP32).

Memory: per layer a block pool [blocks, BLOCK, kv_heads, head_dim] for K and for V, allocated and freed by
blocks.PagedScheduler (the same object the simulator drives). A request owns only the blocks its positions
need (or, under `reservation`, is admitted only when its whole-life reservation fits).

Attention (A1, *not* PagedAttention): at every decode step each layer
  1. writes every row's new K/V into its own block at (block, offset) of its position, then
  2. gathers every row's block list with index_select into a materialized [w, blocks(T)*BLOCK, H, D] tensor
     (a copy, not a view), viewed as [w, H, T, D], and
  3. runs the model's ordinary SDPA over the first T = max(position) + 1 positions under the per-row 4-D mask
     of Phase 9A.
So A1 still attends over the longest live row's window and still pays padded attention work; it adds the
gather traffic and a temporary workspace. What it removes is per-request worst-case reservation (on the
optimistic policy) and every relocation of live KV: arrival, departure, cancellation and preemption never move
another request's blocks.

Prefill: the qualified B = 1 DynamicCache prefill of batched.py (first-token distribution bitwise serial), then a
transfer of its K/V into the request's blocks (counted). A resumed request is recomputed by a B = 1 prefill of
prompt + generated tokens; its torch.Generator is the same object, untouched while preempted (its state is
snapshotted at preemption and compared at resumption).
Sampling and capture are the qualified eager sampler of batched.decode, as in Phase 9A.
"""

from dataclasses import dataclass, field
from pathlib import Path
import sys
from time import perf_counter, sleep

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.cache_utils import Cache, StaticLayer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'phase9a'))
import batched  # noqa: E402
import engine as engine9a  # noqa: E402  (Job, Result)
from blocks import BLOCK, PagedScheduler, Spec, blocks_for  # noqa: E402

Job = engine9a.Job
MODES = ('sample', 'greedy', 'forced')


@dataclass
class PagedResult(engine9a.Result):
    preemptions: int = 0
    rng_roundtrip: list = field(default_factory=list)


class PagedLayer(StaticLayer):
    """Writes each row's new K/V into its block slot, then returns the gathered window (a materialized copy)."""

    def __init__(self, keys, values, profile=None):
        super().__init__(keys.shape[0] * keys.shape[1])
        self.num_blocks, self.block, self.num_heads, self.head_dim = keys.shape
        self.dtype, self.device = keys.dtype, keys.device
        self.pool_keys, self.pool_values = keys, values
        self.flat_keys = keys.view(-1, self.num_heads, self.head_dim)
        self.flat_values = values.view(-1, self.num_heads, self.head_dim)
        self.keys, self.values = keys, values
        self.is_initialized = True
        self.slots = self.table = self.window = None
        self.profile = profile

    def update(self, key_states, value_states, cache_kwargs=None):
        self.flat_keys[self.slots] = key_states[:, :, 0]
        self.flat_values[self.slots] = value_states[:, :, 0]
        width, blocks = self.table.shape
        if self.profile is not None:
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        keys = self.pool_keys.index_select(0, self.table.view(-1))
        values = self.pool_values.index_select(0, self.table.view(-1))
        if self.profile is not None:
            stop.record()
            self.profile.append((start, stop))
        keys = keys.view(width, blocks * self.block, self.num_heads, self.head_dim)[:, :self.window].transpose(1, 2)
        values = values.view(width, blocks * self.block, self.num_heads, self.head_dim)[:, :self.window].transpose(1, 2)
        return keys, values


class PagedEngine:
    def __init__(self, model, total_blocks, eos, pad, *, profile=False):
        config = model.config
        self.model, self.total_blocks, self.eos, self.pad = model, total_blocks, set(eos), pad
        self.device = next(model.parameters()).device
        heads = config.num_key_value_heads
        dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        dtype = next(model.parameters()).dtype
        self.heads, self.dim, self.layers_count = heads, dim, config.num_hidden_layers
        with torch.inference_mode():
            shape = (total_blocks, BLOCK, heads, dim)
            self.keys = [torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(config.num_hidden_layers)]
            self.values = [torch.zeros(shape, dtype=dtype, device=self.device)
                           for _ in range(config.num_hidden_layers)]
            self.arange = torch.arange(total_blocks * BLOCK, device=self.device)
            self.zero_position = torch.zeros(1, dtype=torch.long, device=self.device)
        self.profile = [] if profile else None
        self.layers = [PagedLayer(k, v, self.profile) for k, v in zip(self.keys, self.values)]
        self.cache = Cache(layers=self.layers)
        self.kv_bytes = 2 * sum(t.numel() * t.element_size() for t in self.keys)
        self.element = torch.finfo(dtype).bits // 8

    @torch.inference_mode()
    def fill(self, value, blocks=None):
        for t in self.keys + self.values:
            if blocks is None:
                t.fill_(value)
            elif blocks:
                t[torch.tensor(sorted(blocks), device=self.device)] = value

    # ------------------------------------------------------------------------------------------ model operations

    def _prefill(self, ids, table):
        cache = DynamicCache(config=self.model.config)
        tensor = torch.tensor([list(ids)], device=self.device)
        ones = torch.ones_like(tensor)
        logits = batched._forward(self.model, tensor, ones, ones.cumsum(-1) - 1, cache, 0)
        size = tensor.shape[1]
        positions = torch.arange(size, device=self.device)
        blocks = torch.tensor(table, device=self.device)
        slots = blocks[positions // BLOCK] * BLOCK + positions % BLOCK
        for layer, own in zip(self.layers, cache.layers):
            layer.flat_keys.index_copy_(0, slots, own.keys[0].transpose(0, 1))
            layer.flat_values.index_copy_(0, slots, own.values[0].transpose(0, 1))
        return logits

    def _decode(self, tokens, positions, tables):
        width = len(positions)
        window = max(positions) + 1
        blocks = blocks_for(window)
        table = torch.tensor([t[:blocks] + [t[0]] * (blocks - len(t[:blocks])) for t in tables], device=self.device)
        position = torch.tensor(positions, device=self.device)
        slots = table.gather(1, (position // BLOCK).unsqueeze(1)).squeeze(1) * BLOCK + position % BLOCK
        for layer in self.layers:
            layer.slots, layer.table, layer.window = slots, table, window
        mask = (self.arange[:window].unsqueeze(0) <= position.unsqueeze(1)).view(width, 1, 1, window)
        out = self.model(input_ids=torch.tensor(tokens, device=self.device).view(width, 1), attention_mask=mask,
                         position_ids=position.view(width, 1), past_key_values=self.cache,
                         cache_position=self.zero_position, use_cache=True, logits_to_keep=1)
        gathered = 2 * self.layers_count * width * blocks * BLOCK * self.heads * self.dim * self.element
        return out.logits[:, -1, :].to(copy=True, dtype=torch.float32), window, gathered

    # ------------------------------------------------------------------------------------------ scheduling loop

    @torch.inference_mode()
    def run(self, jobs, cfg, *, mode='sample', clock='wall', observe=None, poison_freed=False):
        """Serve `jobs` under `cfg` (blocks.PagedConfig). Same contract as Phase 9A SlotEngine.run."""
        if mode not in MODES:
            raise ValueError(mode)
        if cfg.total_blocks != self.total_blocks:
            raise ValueError('Configuration and engine pool sizes differ')
        for j in jobs:
            if (mode == 'sample') != (j.seed is not None) or (mode == 'forced') != (j.forced is not None):
                raise ValueError('Seeds belong to sampling and token lists to forced replay')
        self.model.eval()
        spec = {j.rid: j for j in jobs}
        sched = PagedScheduler(cfg, [Spec(j.rid, j.arrival, len(j.prompt_ids), j.max_tokens, j.cancel) for j in jobs])
        results = {j.rid: PagedResult(j.rid, list(j.prompt_ids), j.seed, arrival=j.arrival) for j in jobs}
        streams, snapshots, last = {}, {}, {}
        log = dict(policy=cfg.policy, total_blocks=self.total_blocks, prompt_transfer_tokens=0, recompute_tokens=0,
                   recompute_s=0., gather_bytes=0, relocations=0, sleep_s=0.)
        iterations = []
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
            if not sched.queue and not sched.running:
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
            entry = dict(start=now(), admitted=[], prefill_tokens=0, recompute_tokens=0, resumed=[])
            prefill_tick = perf_counter()
            while True:
                got = sched.admit_next()
                if got is None:
                    break
                rid, size = got
                result = results[rid]
                if result.admitted is None:
                    result.status, result.admitted = 'running', now()
                    if mode == 'sample':
                        streams[rid] = torch.Generator(device=self.device).manual_seed(spec[rid].seed)
                else:
                    result.status = 'running'
                    entry['resumed'].append(rid)
                    if mode == 'sample':
                        result.rng_roundtrip.append(bool(torch.equal(streams[rid].get_state(), snapshots.pop(rid))))
                result.rows.append((len(iterations), sched.running.index(rid)))
                ids = list(spec[rid].prompt_ids) + result.generated_ids
                tock = perf_counter()
                logits = self._prefill(ids, sched.pool.tables[rid])
                if observe is not None:
                    observe(rid, len(result.generated_ids), logits[0])
                values, = select(logits, [rid])
                if result.generated_ids:
                    entry['recompute_tokens'] += size
                    log['recompute_tokens'] += size
                    log['recompute_s'] += perf_counter() - tock
                entry['admitted'].append(rid)
                entry['prefill_tokens'] += size
                log['prompt_transfer_tokens'] += size
                last[rid] = int(values[0])
                done = emit(rid, values)
                sched.emitted(rid, done, decoded=False)
                if done:
                    result.status, result.finished = 'finished', now()
            entry['prefill_s'] = perf_counter() - prefill_tick
            poison()
            if not sched.running:
                iterations.append(dict(entry, width=0))
                tick[0] += 1
                continue
            plan_tick = perf_counter()
            rows, preempted = sched.prepare_decode()
            for rid in preempted:
                results[rid].status = 'preempted'
                results[rid].preemptions += 1
                if mode == 'sample':
                    snapshots[rid] = streams[rid].get_state().clone()
            entry['plan_s'] = perf_counter() - plan_tick
            entry['preempted'] = preempted
            poison()
            if not rows:
                iterations.append(dict(entry, width=0))
                tick[0] += 1
                continue
            rids = [r for r, _ in rows]
            positions = [p for _, p in rows]
            decode_tick = perf_counter()
            logits, window, gathered = self._decode([last[r] for r in rids], positions,
                                                    [sched.pool.tables[r] for r in rids])
            if observe is not None:
                for j, r in enumerate(rids):
                    observe(r, len(results[r].generated_ids), logits[j])
            values = select(logits, rids)
            entry.update(sched.snapshot(), decode_s=perf_counter() - decode_tick, window=window,
                         gather_bytes=gathered)
            log['gather_bytes'] += gathered
            for r, v in zip(rids, values, strict=True):
                last[r] = int(v[0])
                done = emit(r, v)
                sched.emitted(r, done, decoded=True)
                if done:
                    results[r].status, results[r].finished = 'finished', now()
            poison()
            iterations.append(entry)
            tick[0] += 1
        log.update(iterations=iterations, makespan=now(), violations=sched.violations,
                   preemptions=sum(s.preemptions for s in sched.state.values()),
                   final_check=sched.pool.check(), free_at_end=sched.pool.free_count())
        return results, log
