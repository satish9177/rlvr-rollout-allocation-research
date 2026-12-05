"""Phase 8A: an instrumented copy of phase7a/batched.decode (sample and greedy modes) for step decomposition.

The decode logic is the qualified one, line for line; it only adds, at every section boundary, a CUDA event on
the current stream and a host perf_counter reading. Sections of one decode step, in execution order:
  select   softmax + per-request multinomial launches (or argmax)
  capture  behavior/phase-1 gathers and the host-copy tensor
  sync     .tolist(): the host blocks until the GPU has produced this step's tokens
  host     per-row Python bookkeeping (EOS/cap checks)
  compact  KV-cache row selection when a row finished, mask/position updates
  forward  the next decode forward (one token per active row)
For each section, `cpu` is host time and `gpu` is the span between its two events on the GPU timeline (kernel
time plus any GPU idle while waiting for launches). Events add a little launch overhead, so these runs are
profiling runs; throughput comes from the uninstrumented benchmark. The harness checks that this copy returns
exactly the rows of batched.decode.

Also here: decode_deferred (one host synchronization per decode instead of one per step) and Windows (GPU
execution time of the decoder stack with launch gaps removed), both for the controlled synchronization
experiments of the `sync` section.
"""

from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache

import batched

SECTIONS = ('select', 'capture', 'sync', 'host', 'compact', 'forward')


NEXT = dict(zip(('start',) + SECTIONS[:-1], SECTIONS))


class Marks:
    """Section boundaries of one step. With nvtx=True each section is also an NVTX range (for Nsight Systems)."""

    def __init__(self, nvtx=False):
        self.points, self.nvtx, self.open = [], nvtx, False

    def __call__(self, label):
        if self.open:
            torch.cuda.nvtx.range_pop()
            self.open = False
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.points.append((label, perf_counter(), event))
        if self.nvtx and label in NEXT:
            torch.cuda.nvtx.range_push(NEXT[label])
            self.open = True

    def close(self):
        if self.open:
            torch.cuda.nvtx.range_pop()
            self.open = False

    def spans(self):
        out = []
        for (_, cpu0, ev0), (label, cpu1, ev1) in zip(self.points, self.points[1:]):
            out.append((label, cpu1 - cpu0, ev0.elapsed_time(ev1) / 1e3))
        return out


@torch.inference_mode()
def decode_timed(model, prompts, cap, eos, pad, *, mode='sample', seeds=None, prefill='separate',
                 nvtx=False):
    if mode not in ('sample', 'greedy') or (mode == 'sample') != (seeds is not None):
        raise ValueError('Instrumented decoding covers seeded sampling and greedy decoding')
    model.eval()
    device = next(model.parameters()).device
    streams = batched.generators(seeds, device) if mode == 'sample' else None
    rows = [batched.Row() for _ in prompts]
    trace = batched.Trace()
    cache = DynamicCache(config=model.config)
    torch.cuda.synchronize()
    begin = perf_counter()
    head = Marks()
    head('start')
    if nvtx:
        torch.cuda.nvtx.range_push('prefill')
    logits, mask = batched._prefill(model, prompts, pad, cache, trace, prefill)
    head('prefill')
    if nvtx:
        torch.cuda.nvtx.range_pop()
    positions = (mask.cumsum(-1) - 1)[:, -1:]
    active = list(range(len(prompts)))
    offset = mask.shape[1]
    steps = []
    while True:
        marks = Marks(nvtx)
        marks('start')
        trace.steps += 1
        trace.row_steps += len(active)
        trace.widths.append(len(active))
        if mode == 'sample':
            probs = F.softmax(logits, dim=-1)
            tokens = torch.cat([torch.multinomial(probs[j:j+1], 1, generator=streams[r])
                                for j, r in enumerate(active)])
        else:
            tokens = logits.argmax(dim=-1, keepdim=True)
        marks('select')
        if mode == 'sample':
            behavior = probs.gather(1, tokens).log()
            phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
            values = torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1)
        else:
            values = tokens
        marks('capture')
        host = values.tolist() if mode == 'sample' else [[float(t)] for t in values.flatten().tolist()]
        marks('sync')
        keep = []
        for j, (r, item) in enumerate(zip(active, host, strict=True)):
            row = rows[r]
            token = int(item[0])
            row.generated_ids.append(token)
            if len(item) > 1:
                row.behavior_logp.append(item[1])
                row.phase1_logp.append(item[2])
            done = token in eos or len(row.generated_ids) == cap
            row.truncated = done and token not in eos
            if not done:
                keep.append(j)
        marks('host')
        width = len(active)
        if not keep:
            marks.close()
            steps.append((width, marks))
            break
        compacted = len(keep) < len(active)
        if compacted:
            index = torch.tensor(keep, device=device)
            cache.batch_select_indices(index)
            mask, positions, tokens = mask[index], positions[index], tokens[index]
            active = [active[j] for j in keep]
        mask = torch.cat((mask, mask.new_ones(len(active), 1)), dim=1)
        positions = positions + 1
        marks('compact')
        logits = batched._forward(model, tokens, mask, positions, cache, offset)
        offset += 1
        marks('forward')
        steps.append((width, marks, compacted))
    torch.cuda.synchronize()
    wall = perf_counter() - begin
    (_, prefill_cpu, prefill_gpu), = head.spans()
    records = _records(steps)
    return rows, trace, dict(wall_s=wall, prefill_cpu_s=prefill_cpu, prefill_gpu_s=prefill_gpu, steps=records)


@torch.inference_mode()
def decode_deferred(model, prompts, cap, pad, seeds, *, prefill='separate', single_draw=False):
    """Controlled synchronization experiment: uniform-length seeded sampling (no EOS, so no compaction) that keeps
    tokens and captured values on the device and copies them to the host once, after the last step.

    With single_draw=False it returns exactly what batched.decode(..., eos=set()) returns; the harness checks
    that. single_draw=True replaces the per-request [1, V] draws with one torch.multinomial over [B, V] from one
    generator: a different random stream, used only to bound the per-row sampling cost, never compared."""
    device = next(model.parameters()).device
    streams = batched.generators(seeds, device)
    trace = batched.Trace()
    cache = DynamicCache(config=model.config)
    logits, mask = batched._prefill(model, prompts, pad, cache, trace, prefill)
    positions = (mask.cumsum(-1) - 1)[:, -1:]
    offset = mask.shape[1]
    out = []
    for step in range(cap):
        trace.steps += 1
        trace.row_steps += len(prompts)
        trace.widths.append(len(prompts))
        probs = F.softmax(logits, dim=-1)
        if single_draw:
            tokens = torch.multinomial(probs, 1, generator=streams[0])
        else:
            tokens = torch.cat([torch.multinomial(probs[j:j+1], 1, generator=streams[j]) for j in range(len(prompts))])
        behavior = probs.gather(1, tokens).log()
        phase1 = logits.gather(1, tokens) - logits.logsumexp(dim=-1, keepdim=True)
        out.append(torch.cat((tokens.double(), behavior.double(), phase1.double()), dim=1))
        if step + 1 == cap:
            break
        mask = torch.cat((mask, mask.new_ones(len(prompts), 1)), dim=1)
        positions = positions + 1
        logits = batched._forward(model, tokens, mask, positions, cache, offset)
        offset += 1
    host = torch.stack(out, dim=1).tolist()  # [B, cap, 3]: the only host synchronization after the prefill
    rows = []
    for values in host:
        row = batched.Row()
        for token, behavior_logp, phase1_logp in values:
            row.generated_ids.append(int(token))
            row.behavior_logp.append(behavior_logp)
            row.phase1_logp.append(phase1_logp)
        row.truncated = True
        rows.append(row)
    return rows, trace


def _records(steps):
    records = []
    for item in steps:
        width, marks = item[0], item[1]
        spans = marks.spans()
        records.append(dict(width=width, compacted=item[2] if len(item) > 2 else False,
                            cpu={label: c for label, c, _ in spans}, gpu={label: g for label, _, g in spans}))
    return records


class Windows:
    """CUDA events and host clocks around the decoder stack, from the first layer's forward pre-hook to the
    lm_head's forward hook (or around chunks of layers plus the final norm and lm_head).

    With sleep_cycles > 0, a GPU spin-sleep (torch.cuda._sleep) is queued at the start of every window, so the
    host enqueues the window's kernels while the GPU is still asleep; the event span after the sleep is then the
    window's GPU execution time without launch gaps. The measurement is valid only when the host finished
    enqueuing the window before the sleep ended (checked by the caller). The windows start after Transformers'
    mask construction, whose padding_mask.all() blocks the host once per forward."""

    def __init__(self, model, chunk=None, sleep_cycles=0):
        layers = list(model.model.layers)
        if chunk is None or chunk >= len(layers):
            spans = [(layers[0], model.lm_head)]
        else:
            spans = [(layers[i], layers[min(i + chunk, len(layers)) - 1]) for i in range(0, len(layers), chunk)]
            spans.append((model.model.norm, model.lm_head))
        self.cycles, self.records, self.pending = sleep_cycles, [], None
        self.handles = []
        for first, last in spans:
            self.handles.append(first.register_forward_pre_hook(self.open))
            self.handles.append(last.register_forward_hook(self.close))

    def open(self, *_):
        asleep = None
        if self.cycles:
            asleep = torch.cuda.Event(enable_timing=True)
            asleep.record()
            torch.cuda._sleep(self.cycles)
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.pending = (perf_counter(), asleep, event)

    def close(self, *_):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        tick, asleep, start = self.pending
        self.records.append((perf_counter() - tick, asleep, start, event))

    def remove(self):
        for handle in self.handles:
            handle.remove()

    def spans(self):
        """(host enqueue seconds, GPU seconds, GPU sleep seconds or None) per window; call after synchronizing."""
        return [(host, start.elapsed_time(stop) / 1e3, asleep.elapsed_time(start) / 1e3 if asleep else None)
                for host, asleep, start, stop in self.records]
