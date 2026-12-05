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
"""

from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache

import batched

SECTIONS = ('select', 'capture', 'sync', 'host', 'compact', 'forward')


class Marks:
    def __init__(self):
        self.points = []

    def __call__(self, label):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.points.append((label, perf_counter(), event))

    def spans(self):
        out = []
        for (_, cpu0, ev0), (label, cpu1, ev1) in zip(self.points, self.points[1:]):
            out.append((label, cpu1 - cpu0, ev0.elapsed_time(ev1) / 1e3))
        return out


@torch.inference_mode()
def decode_timed(model, prompts, cap, eos, pad, *, mode='sample', seeds=None, prefill='separate'):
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
    logits, mask = batched._prefill(model, prompts, pad, cache, trace, prefill)
    head('prefill')
    positions = (mask.cumsum(-1) - 1)[:, -1:]
    active = list(range(len(prompts)))
    offset = mask.shape[1]
    steps = []
    while True:
        marks = Marks()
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
    records = []
    for item in steps:
        width, marks = item[0], item[1]
        spans = marks.spans()
        records.append(dict(width=width, compacted=item[2] if len(item) > 2 else False,
                            cpu={label: c for label, c, _ in spans}, gpu={label: g for label, _, g in spans}))
    return rows, trace, dict(wall_s=wall, prefill_cpu_s=prefill_cpu, prefill_gpu_s=prefill_gpu, steps=records)
