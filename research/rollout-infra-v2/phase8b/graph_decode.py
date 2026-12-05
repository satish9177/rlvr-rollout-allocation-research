"""Phase 8B: opt-in CUDA-graph decoding for shared-prefill fixed4 training groups (B <= 4).

Design (after vLLM's and SGLang's CUDA-graph runners, Transformers' StaticCache and gpt-fast):
  * Prefill stays eager and is the qualified shared prefill: one B = 1 forward of the prompt, logits repeated
    per row, exactly as phase7a/batched.py does it (so the first sampled distribution is bitwise serial).
  * Static preallocated KV buffers per layer, [ROWS, kv_heads, length, head_dim]. The prompt's K/V are copied
    into positions [0, P) of every row. For each active width w in 1..ROWS there is a Transformers Cache whose
    StaticLayers are views of the first w rows (contiguous, same base address), so every captured graph reads and
    writes fixed addresses. StaticLayer.update writes the new token with index_copy_ at cache_position.
  * One captured decode forward per width, largest first, all in one shared memory pool (as vLLM does). The
    graph inputs are static buffers: token ids [w, 1], position ids [w, 1], cache_position [1] and a boolean
    4-D attention mask [w, 1, 1, length]; a 4-D mask goes to SDPA unchanged, which avoids Transformers'
    padding_mask.all() host synchronization (the Phase 8A capture blocker). Positions >= the current length
    are masked, so stale K/V from earlier groups or capture warmup are never attended to.
  * Selection, behavior capture, EOS handling and compaction are the qualified eager code of batched.decode,
    line for line: per-request torch.Generator streams and one torch.multinomial on a [1, V] row per request
    and token. Compaction gathers the surviving rows into the first k rows of the buffers and switches to the
    width-k graph.
  * Graphs read parameter storage by address. In-place updates (AdamW, adapter8.reload's copy_) are visible to
    replay; replacing a parameter's storage is not, so the decoder fingerprints every parameter and buffer
    address and recaptures before decoding when the fingerprint changed.

Numerics: unlike the eager path (no mask at decode, SDPA with enable_gqa over exactly the cached length), the
graph path attends over the full static length with a mask and repeated K/V heads. Results are therefore NOT
bitwise equal to batched.decode or to the historical serial path; they must pass the numerical gates of
phase8b/PROTOCOL.md. The historical serial and Phase 7 batched backends are unchanged.

graphs=False runs the same static-cache decoder eagerly (no capture): CPU tests and bitwise lifecycle
references use it.
"""

from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.cache_utils import Cache, StaticLayer

import batched

ROWS = 4
MODES = ('sample', 'greedy', 'forced')


def _view_layer(keys, values):
    layer = StaticLayer(keys.shape[2])
    layer.max_batch_size, layer.num_heads, _, layer.head_dim = keys.shape
    layer.dtype, layer.device = keys.dtype, keys.device
    layer.keys, layer.values = keys, values
    layer.is_initialized = True
    return layer


class GraphDecoder:
    def __init__(self, model, length, *, graphs=True, rows=ROWS):
        config = model.config
        device = next(model.parameters()).device
        if graphs and device.type != 'cuda':
            raise ValueError('CUDA graphs need a CUDA model')
        self.model, self.length, self.rows, self.use_graphs = model, length, rows, graphs
        self.device = device
        heads = config.num_key_value_heads
        dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        dtype = next(model.parameters()).dtype
        with torch.inference_mode():
            shape = (rows, heads, length, dim)
            self.keys = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(config.num_hidden_layers)]
            self.values = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(config.num_hidden_layers)]
            self.ids = torch.zeros(rows, 1, dtype=torch.long, device=device)
            self.positions = torch.zeros(rows, 1, dtype=torch.long, device=device)
            self.cache_position = torch.zeros(1, dtype=torch.long, device=device)
            self.mask = torch.zeros(rows, 1, 1, length, dtype=torch.bool, device=device)
        self.caches = {w: Cache(layers=[_view_layer(k[:w], v[:w]) for k, v in zip(self.keys, self.values)])
                       for w in range(1, rows + 1)}
        self.graphs, self.outputs, self.pool, self.fingerprint = {}, {}, None, None
        self.stats = dict(captures=0, capture_s=[], recaptures=0, replays=0, compactions=0)

    # ------------------------------------------------------------------------------------------ graph lifecycle

    def signature(self):
        """Storage addresses (and shapes) of every parameter and buffer the captured forward can read."""
        return tuple((t.data_ptr(), tuple(t.shape), t.dtype)
                     for t in list(self.model.parameters()) + list(self.model.buffers()))

    def _forward(self, w):
        out = self.model(input_ids=self.ids[:w], attention_mask=self.mask[:w], position_ids=self.positions[:w],
                         past_key_values=self.caches[w], cache_position=self.cache_position, use_cache=True,
                         logits_to_keep=1)
        # The same float32 copy of the last position that batched._forward (and GenerationMixin._sample) takes.
        return out.logits[:, -1, :].to(copy=True, dtype=torch.float32)

    @torch.inference_mode()
    def capture(self):
        """(Re)capture one decode forward per width, largest first, in one shared pool. Writes K/V at the last
        cache slot during warmup and capture; that slot is masked until a real decode step overwrites it."""
        if not self.use_graphs:
            return
        tick = perf_counter()
        self.graphs, self.outputs = {}, {}
        self.pool = torch.cuda.graph_pool_handle()
        self.ids.zero_()
        self.positions.fill_(self.length - 1)
        self.cache_position.fill_(self.length - 1)
        self.mask.fill_(True)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for w in range(self.rows, 0, -1):
                for _ in range(2):
                    self._forward(w)
        torch.cuda.current_stream().wait_stream(side)
        for w in range(self.rows, 0, -1):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, capture_error_mode='thread_local'):
                self.outputs[w] = self._forward(w)
            self.graphs[w] = graph
        self.mask.fill_(False)
        torch.cuda.synchronize()
        self.fingerprint = self.signature()
        self.stats['captures'] += 1
        self.stats['capture_s'].append(perf_counter() - tick)

    def ensure(self):
        """Capture on first use; recapture when any parameter or buffer storage moved (e.g. a re-attached adapter)."""
        if not self.use_graphs:
            return False
        if self.fingerprint is None:
            self.capture()
            return True
        if self.fingerprint != self.signature():
            self.stats['recaptures'] += 1
            self.capture()
            return True
        return False

    def release(self):
        self.graphs, self.outputs, self.pool, self.fingerprint = {}, {}, None, None

    @torch.inference_mode()
    def reset(self):
        """Phase 8C: clear every static K/V slot and the mask before a group (hygiene: slots beyond the current
        length are masked anyway, which Phase 8B L3 verified bitwise; buffer addresses do not change)."""
        for t in self.keys + self.values:
            t.zero_()
        self.mask.fill_(False)

    def fingerprint_sha(self):
        import hashlib
        return hashlib.sha256(repr(self.signature()).encode()).hexdigest()

    # -------------------------------------------------------------------------------------------- decoding

    def _step(self, w, tokens, offset):
        self.ids[:w].copy_(tokens)
        self.positions[:w].fill_(offset)
        self.cache_position.fill_(offset)
        self.mask[:w, :, :, offset] = True
        if self.use_graphs:
            self.graphs[w].replay()
            self.stats['replays'] += 1
            return self.outputs[w]
        return self._forward(w)

    def _load_prompt(self, prompt, w, trace):
        cache = DynamicCache(config=self.model.config)
        ids = torch.tensor([list(prompt)], device=self.device)
        ones = torch.ones_like(ids)
        logits = batched._forward(self.model, ids, ones, ones.cumsum(-1) - 1, cache, 0)
        size = ids.shape[1]
        for index, layer in enumerate(cache.layers):
            self.keys[index][:w, :, :size].copy_(layer.keys.expand(w, -1, -1, -1))
            self.values[index][:w, :, :size].copy_(layer.values.expand(w, -1, -1, -1))
        self.mask[:w].fill_(False)
        self.mask[:w, :, :, :size] = True
        trace.prefill_rows, trace.prefill_tokens = 1, size
        return logits.repeat(w, 1), size

    def _compact(self, index, k):
        for keys, values in zip(self.keys, self.values):
            keys[:k].copy_(keys.index_select(0, index))
            values[:k].copy_(values.index_select(0, index))
        self.mask[:k].copy_(self.mask.index_select(0, index))
        self.stats['compactions'] += 1

    @torch.inference_mode()
    def decode(self, prompts, cap, eos, pad, *, mode='sample', seeds=None, forced=None, capture=True,
               observe=None):
        """batched.decode's contract for one shared prompt (B <= ROWS). Returns (rows, trace)."""
        if mode not in MODES or not prompts or not all(prompts) or cap < 1:
            raise ValueError('Decoding requires a known mode, nonempty prompts and a positive cap')
        if len(prompts) > self.rows or len({tuple(p) for p in prompts}) != 1:
            raise ValueError('The graph decoder serves shared-prompt groups of at most ROWS requests')
        if len(prompts[0]) + cap > self.length:
            raise ValueError('Prompt plus cap exceeds the static cache length')
        if (mode == 'sample') != (seeds is not None) or (mode == 'forced') != (forced is not None):
            raise ValueError('Seeds belong to sampling and token lists to forced replay')
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError('Every request needs its own seed')
        if forced is not None and (len(forced) != len(prompts) or not all(forced)
                                   or any(len(f) > cap for f in forced)):
            raise ValueError('Forced histories must be nonempty and within the cap')
        self.model.eval()
        self.ensure()
        device = self.device
        streams = batched.generators(seeds, device) if mode == 'sample' else None
        rows = [batched.Row() for _ in prompts]
        trace = batched.Trace()
        logits, offset = self._load_prompt(prompts[0], len(prompts), trace)
        active = list(range(len(prompts)))
        while True:
            trace.steps += 1
            trace.row_steps += len(active)
            trace.widths.append(len(active))
            if observe is not None:
                observe(len(rows[active[0]].generated_ids), active, logits)
            if mode == 'sample':
                probs = F.softmax(logits, dim=-1)
                tokens = torch.cat([torch.multinomial(probs[j:j+1], 1, generator=streams[r])
                                    for j, r in enumerate(active)])
            elif mode == 'greedy':
                tokens = logits.argmax(dim=-1, keepdim=True)
            else:
                step = len(rows[active[0]].generated_ids)
                tokens = torch.tensor([[forced[r][step]] for r in active], device=device)
            if capture and mode == 'sample':
                behavior = probs.gather(1, tokens).log()
                phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
                host = torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1).tolist()
            else:
                host = [[float(t)] for t in tokens.flatten().tolist()]
            keep = []
            for j, (r, values) in enumerate(zip(active, host, strict=True)):
                row = rows[r]
                token = int(values[0])
                row.generated_ids.append(token)
                if len(values) > 1:
                    row.behavior_logp.append(values[1])
                    row.phase1_logp.append(values[2])
                done = (len(row.generated_ids) == len(forced[r]) if mode == 'forced'
                        else token in eos or len(row.generated_ids) == cap)
                if mode != 'forced':
                    row.truncated = done and token not in eos
                if not done:
                    keep.append(j)
            if not keep:
                return rows, trace
            if len(keep) < len(active):
                index = torch.tensor(keep, device=device)
                self._compact(index, len(keep))
                tokens = tokens[index]
                active = [active[j] for j in keep]
            logits = self._step(len(active), tokens, offset)
            offset += 1


class GroupTimer:
    """Phase 8C: CUDA-event and host timing of one decoder's prompt loads, replay steps and compactions, collected
    per group (read after the group's last host synchronization). Wraps the instance's methods; decoding is
    unchanged."""

    NAMES = dict(load='_load_prompt', step='_step', compact='_compact')

    def __init__(self, decoder):
        self.items = {name: [] for name in self.NAMES}
        for name, attribute in self.NAMES.items():
            setattr(decoder, attribute, self._wrap(name, getattr(decoder, attribute)))

    def _wrap(self, name, fn):
        def run(*args):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            tick = perf_counter()
            value = fn(*args)
            host = perf_counter() - tick
            stop.record()
            self.items[name].append((start, stop, host))
            return value
        return run

    def collect(self):
        torch.cuda.synchronize()
        out = {}
        for name, items in self.items.items():
            out[f'{name}_count'] = len(items)
            out[f'{name}_gpu_ms'] = sum(a.elapsed_time(b) for a, b, _ in items)
            out[f'{name}_host_ms'] = 1e3 * sum(h for _, _, h in items)
            items.clear()
        return out
