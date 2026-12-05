"""Phase 9A inference-only continuous-batching prototype (eager, no CUDA graphs, no paging).

One engine runs all four scheduling policies of simulator.POLICIES with the same model operations, so the
comparison isolates scheduling:
  * KV cache: one preallocated slot per row, [slots, kv_heads, length, head_dim] per layer (FP32). Rows in use
    are kept contiguous at [0, w). A request reserves one whole slot (prompt + max_tokens <= length) for its
    lifetime; that reservation is exactly the fragmentation that paged KV caches remove (Phase 9B).
  * Prefill: each admitted request is prefilled alone, B = 1, with the qualified DynamicCache geometry of
    phase7a/batched.py (so its first-token distribution is bitwise the serial one), then its K/V are copied into
    positions [0, P) of its row. Prefills run between decode iterations (no chunked or mixed prefill).
  * Decode: one forward over the w rows in use, each row at its own position. RowLayer writes the new K/V of
    row b at position pos[b]; attention reads the first T = max(pos) + 1 positions of every row under a
    per-row boolean 4-D mask (keys at or beyond a row's own length are masked, so stale K/V of earlier owners
    are never attended to). A 4-D mask reaches SDPA unchanged (the Phase 8B path).
  * Sampling: the qualified eager sampler of batched.decode: one torch.Generator per request seeded with the
    request seed, one torch.multinomial on a [1, V] probability row per request and token, behavior log
    probability from that exact tensor. A request's random stream therefore never depends on its neighbours.
  * Leaving: a finished or cancelled row is swap-removed (the last row's valid prefix is copied into its row:
    the cache-movement cost of contiguous slots). Under the `static` policy finished rows stay as padding rows,
    fed the pad token at a fixed position, until the whole batch has finished (their outputs are discarded and
    they consume no random draws).
Admission, batch formation and budgets are simulator.admissible / simulator.batch_open, shared with the
simulator. The historical serial, Phase 7 batched, Phase 8 graph and training backends are not modified.
"""

from dataclasses import dataclass, field
from time import perf_counter, sleep

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.cache_utils import Cache, StaticLayer

import batched
import simulator

MODES = ('sample', 'greedy', 'forced')


@dataclass
class Job:
    rid: str
    prompt_ids: list
    max_tokens: int
    seed: int = None
    arrival: float = 0.
    cancel: float = None
    ignore_eos: bool = False     # forced-length scheduling diagnostics: stop only at max_tokens
    forced: list = None          # forced token replay (validation only)


@dataclass
class Result:
    rid: str
    prompt_ids: list
    seed: int
    status: str = 'queued'
    generated_ids: list = field(default_factory=list)
    behavior_logp: list = field(default_factory=list)
    phase1_logp: list = field(default_factory=list)
    truncated: bool = False
    arrival: float = None
    admitted: float = None
    token_times: list = field(default_factory=list)
    finished: float = None
    rows: list = field(default_factory=list)    # (iteration, row) whenever the request (re)takes a row


class RowLayer(StaticLayer):
    """A StaticLayer over one layer's slot buffers that writes each row's new K/V at that row's own position and
    returns the first `window` positions of the first `width` rows."""

    def __init__(self, keys, values):
        super().__init__(keys.shape[2])
        self.max_batch_size, self.num_heads, _, self.head_dim = keys.shape
        self.dtype, self.device = keys.dtype, keys.device
        self.keys, self.values = keys, values
        self.full_keys, self.full_values = keys, values
        self.is_initialized = True
        self.rows = self.positions = None
        self.width = self.window = None

    def update(self, key_states, value_states, cache_kwargs=None):
        self.full_keys[self.rows, :, self.positions] = key_states[:, :, 0]
        self.full_values[self.rows, :, self.positions] = value_states[:, :, 0]
        return self.full_keys[:self.width, :, :self.window], self.full_values[:self.width, :, :self.window]


class SlotEngine:
    def __init__(self, model, slots, length, eos, pad):
        config = model.config
        self.model, self.slots, self.length, self.eos, self.pad = model, slots, length, set(eos), pad
        self.device = next(model.parameters()).device
        heads = config.num_key_value_heads
        dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        dtype = next(model.parameters()).dtype
        with torch.inference_mode():
            shape = (slots, heads, length, dim)
            self.keys = [torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(config.num_hidden_layers)]
            self.values = [torch.zeros(shape, dtype=dtype, device=self.device)
                           for _ in range(config.num_hidden_layers)]
            self.arange = torch.arange(length, device=self.device)
            self.zero_position = torch.zeros(1, dtype=torch.long, device=self.device)
        self.layers = [RowLayer(k, v) for k, v in zip(self.keys, self.values)]
        self.cache = Cache(layers=self.layers)
        self.kv_bytes = 2 * sum(t.numel() * t.element_size() for t in self.keys)

    @torch.inference_mode()
    def fill(self, value):
        """Set every slot to `value` (0 for hygiene; a large value poisons free and stale slots in tests)."""
        for t in self.keys + self.values:
            t.fill_(value)

    # ------------------------------------------------------------------------------------------ model operations

    def _prefill(self, prompt, row):
        cache = DynamicCache(config=self.model.config)
        ids = torch.tensor([list(prompt)], device=self.device)
        ones = torch.ones_like(ids)
        logits = batched._forward(self.model, ids, ones, ones.cumsum(-1) - 1, cache, 0)
        size = ids.shape[1]
        for index, layer in enumerate(cache.layers):
            self.keys[index][row, :, :size].copy_(layer.keys[0])
            self.values[index][row, :, :size].copy_(layer.values[0])
        return logits

    def _decode(self, tokens, positions):
        width = len(positions)
        window = max(positions) + 1
        rows = torch.arange(width, device=self.device)
        position = torch.tensor(positions, device=self.device)
        for layer in self.layers:
            layer.rows, layer.positions, layer.width, layer.window = rows, position, width, window
        mask = (self.arange[:window].unsqueeze(0) <= position.unsqueeze(1)).view(width, 1, 1, window)
        out = self.model(input_ids=torch.tensor(tokens, device=self.device).view(width, 1), attention_mask=mask,
                         position_ids=position.view(width, 1), past_key_values=self.cache,
                         cache_position=self.zero_position, use_cache=True, logits_to_keep=1)
        # The same float32 copy of the last position that batched._forward takes.
        return out.logits[:, -1, :].to(copy=True, dtype=torch.float32), window

    def _move(self, source, target, size):
        """Copy row `source`'s valid prefix [0, size) into row `target` (swap-remove)."""
        for keys, values in zip(self.keys, self.values):
            keys[target, :, :size].copy_(keys[source, :, :size])
            values[target, :, :size].copy_(values[source, :, :size])

    # ------------------------------------------------------------------------------------------ scheduling loop

    @torch.inference_mode()
    def run(self, jobs, cfg, *, mode='sample', clock='wall', observe=None, sync_moves=True):
        """Serve `jobs` under `cfg` (simulator.Config). clock='wall' uses seconds since the start (arrival and
        cancel times in seconds); clock='iteration' advances one unit per iteration (deterministic validation).
        observe(rid, step, logits_row) sees every float32 logits row used for selection (validation only).
        Returns (results by rid, log)."""
        if mode not in MODES:
            raise ValueError(mode)
        if cfg.max_active > self.slots:
            raise ValueError('More active requests than slots')
        if len({j.rid for j in jobs}) != len(jobs):
            raise ValueError('Request identities must be unique')
        for j in jobs:
            if (mode == 'sample') != (j.seed is not None) or (mode == 'forced') != (j.forced is not None):
                raise ValueError('Seeds belong to sampling and token lists to forced replay')
        self.model.eval()
        jobs = sorted(jobs, key=lambda j: (j.arrival, j.rid))
        spec = {j.rid: j for j in jobs}
        results = {j.rid: Result(j.rid, list(j.prompt_ids), j.seed, arrival=j.arrival) for j in jobs}
        streams = {}
        pending, queue = list(jobs), []
        rows = []            # rid per row, contiguous
        padding = set()      # static: finished rids still holding their row
        lengths = {}         # tokens in the cache per running rid
        last = {}            # last sampled token per running rid
        reserved = 0
        iterations, log = [], dict(policy=cfg.policy, slots=self.slots, length=self.length, moves=0, move_s=0.)
        start = perf_counter()
        tick = [0]

        def now():
            return perf_counter() - start if clock == 'wall' else float(tick[0])

        def head(job):
            return simulator.Request(job.rid, job.arrival, len(job.prompt_ids), job.max_tokens)

        def arrive():
            while pending and pending[0].arrival <= now():
                job = pending.pop(0)
                if len(job.prompt_ids) + job.max_tokens > self.length or job.max_tokens < 1 or \
                        len(job.prompt_ids) + job.max_tokens > cfg.memory_tokens:
                    results[job.rid].status = 'rejected'
                else:
                    queue.append(job)

        def remove_row(rid):
            index = rows.index(rid)
            tail = len(rows) - 1
            if index != tail:
                moved = rows[tail]
                tock = perf_counter()
                self._move(tail, index, lengths[moved] if moved in lengths else self.length)
                if sync_moves:
                    torch.cuda.synchronize() if self.device.type == 'cuda' else None
                log['moves'] += 1
                log['move_s'] += perf_counter() - tock
                rows[index] = moved
                results[moved].rows.append((len(iterations), index))
            rows.pop()

        def release(rid, status):
            nonlocal reserved
            result = results[rid]
            result.status, result.finished = status, now()
            reserved -= len(spec[rid].prompt_ids) + spec[rid].max_tokens
            if cfg.policy == 'static' and status == 'finished':
                padding.add(rid)     # keeps its row until the whole batch has finished (drain_static)
                return
            remove_row(rid)
            lengths.pop(rid, None)
            last.pop(rid, None)

        def drain_static():
            if padding and all(r in padding for r in rows):
                for rid in list(rows):
                    rows.remove(rid)
                    lengths.pop(rid, None)
                    last.pop(rid, None)
                padding.clear()

        def select(logits, rids, step_of):
            """Selection and capture for the rows of `logits` that belong to `rids` (in order)."""
            if mode == 'sample':
                probs = F.softmax(logits, dim=-1)
                tokens = torch.cat([torch.multinomial(probs[j:j + 1], 1, generator=streams[r])
                                    for j, r in enumerate(rids)])
                behavior = probs.gather(1, tokens).log()
                phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
                return torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1).tolist()
            if mode == 'greedy':
                return [[float(t)] for t in logits.argmax(dim=-1).tolist()]
            return [[float(spec[r].forced[step_of(r)])] for r in rids]

        def emit(rid, values):
            """Record one token; returns True when the request is done."""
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

        while pending or queue or rows:
            arrive()
            current = now()
            for job in [q for q in queue if q.cancel is not None and q.cancel <= current]:
                queue.remove(job)
                results[job.rid].status, results[job.rid].finished = 'cancelled', current
            for rid in [r for r in rows if r not in padding and spec[r].cancel is not None
                        and spec[r].cancel <= current]:
                release(rid, 'cancelled')
            drain_static()
            live = [r for r in rows if r not in padding]
            if not queue and not live and not padding:
                if not pending:
                    break
                if clock == 'wall':
                    wait = pending[0].arrival - now()
                    if wait > 0:
                        sleep(wait)
                else:
                    tick[0] = max(tick[0], int(pending[0].arrival))
                continue
            entry = dict(start=now(), admitted=[], prefill_tokens=0)
            prefill_tick = perf_counter()
            opened = simulator.batch_open(cfg, len(rows), live)
            while queue:
                free = list(range(len(rows), cfg.max_active))
                if not simulator.admissible(cfg, head(queue[0]), free, opened, entry['prefill_tokens'],
                                            entry['admitted'], reserved):
                    break
                job = queue.pop(0)
                row = len(rows)
                rows.append(job.rid)
                result = results[job.rid]
                result.status, result.admitted = 'running', now()
                result.rows.append((len(iterations), row))
                reserved += len(job.prompt_ids) + job.max_tokens
                entry['admitted'].append(job.rid)
                entry['prefill_tokens'] += len(job.prompt_ids)
                if mode == 'sample':
                    streams[job.rid] = torch.Generator(device=self.device).manual_seed(job.seed)
                logits = self._prefill(job.prompt_ids, row)
                if observe is not None:
                    observe(job.rid, 0, logits[0])
                values, = select(logits, [job.rid], lambda r: 0)
                lengths[job.rid] = len(job.prompt_ids)
                last[job.rid] = int(values[0])
                if emit(job.rid, values):
                    release(job.rid, 'finished')
            entry['prefill_s'] = perf_counter() - prefill_tick
            drain_static()
            live = [r for r in rows if r not in padding]
            if not live:
                iterations.append(dict(entry, width=0, live=0))
                tick[0] += 1
                continue
            if len(set(rows)) != len(rows) or any(results[r].status != ('finished' if r in padding else 'running')
                                                  for r in rows):
                raise RuntimeError('Row ownership violated')
            positions = [lengths[r] for r in rows]
            tokens = [last[r] if r not in padding else self.pad for r in rows]
            decode_tick = perf_counter()
            logits, window = self._decode(tokens, positions)
            index = [j for j, r in enumerate(rows) if r not in padding]
            selected = logits if len(index) == len(rows) else logits[torch.tensor(index, device=self.device)]
            live = [rows[j] for j in index]
            if observe is not None:
                for j, r in enumerate(live):
                    observe(r, len(results[r].generated_ids), selected[j])
            values = select(selected, live, lambda r: len(results[r].generated_ids))
            entry.update(decode_s=perf_counter() - decode_tick, width=len(rows), live=len(live), window=window,
                         kv_tokens=sum(lengths[r] + 1 for r in live),
                         kv_reserved=sum(len(spec[r].prompt_ids) + spec[r].max_tokens for r in live))
            finished = []
            for r, v in zip(live, values, strict=True):
                lengths[r] += 1
                last[r] = int(v[0])
                if emit(r, v):
                    finished.append(r)
            move_before = log['move_s']
            for r in finished:
                release(r, 'finished')
            entry.update(finished=finished, move_s=log['move_s'] - move_before)
            iterations.append(entry)
            tick[0] += 1
        log.update(iterations=iterations, makespan=now(), streams=len(streams))
        return results, log


def to_records(results):
    """simulator.Record view of live results (for simulator.summarize and simulator.check)."""
    out = {}
    for rid, r in results.items():
        rec = simulator.Record(rid, r.arrival, len(r.prompt_ids), len(r.generated_ids), status=r.status,
                               admitted=r.admitted, token_times=list(r.token_times), finished=r.finished,
                               slot=r.rows[0][1] if r.rows else None)
        out[rid] = rec
    return out
