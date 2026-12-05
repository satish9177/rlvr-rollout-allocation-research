"""Phase 7A batched FP32 decoding with one CUDA generator per request and exact categorical-draw capture.

The serial reference (phase4c/reference.draw) seeds the device generator with the request seed and lets
Transformers call torch.multinomial on a [1, V] probability row once per token. Here every request owns a
torch.Generator seeded identically and receives its own [1, V] multinomial call per token, so its random stream
is the serial one whatever the batch geometry; only the probabilities can differ (by FP32 kernel geometry).
Rows that emit EOS or reach the cap leave the batch (KV-cache compaction); a group sharing one prompt is
prefilled once and the cache is replicated, which makes the first token's distribution identical to serial.
Distinct prompts are prefilled one at a time and their caches left-aligned (default), because a joint
left-padded prefill moved FP32 log probabilities by up to 3e-4 on development prompts (diagnose_geometry.py).
"""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F
from transformers import DynamicCache

MODES = ('sample', 'greedy', 'forced')


@dataclass
class Row:
    generated_ids: list = field(default_factory=list)
    behavior_logp: list = field(default_factory=list)
    phase1_logp: list = field(default_factory=list)
    truncated: bool = False


@dataclass
class Trace:
    """Geometry counters: decode steps, row-steps actually computed and the batch size at each step."""
    steps: int = 0
    row_steps: int = 0
    widths: list = field(default_factory=list)
    prefill_rows: int = 0
    prefill_tokens: int = 0


def generators(seeds, device):
    return [torch.Generator(device=device).manual_seed(seed) for seed in seeds]


def _forward(model, ids, mask, positions, cache, offset):
    cache_position = torch.arange(offset, offset + ids.shape[1], device=ids.device)
    out = model(input_ids=ids, attention_mask=mask, position_ids=positions, past_key_values=cache,
                cache_position=cache_position, use_cache=True, logits_to_keep=1)
    # The same float32 copy of the last position that GenerationMixin._sample takes.
    return out.logits[:, -1, :].to(copy=True, dtype=torch.float32)


def _prefill(model, prompts, pad, cache, trace, prefill):
    device = next(model.parameters()).device
    if prefill == 'separate' and len({tuple(p) for p in prompts}) > 1:
        return _prefill_separate(model, prompts, cache, trace)
    if len({tuple(p) for p in prompts}) == 1:
        ids = torch.tensor([list(prompts[0])], device=device)
        mask = torch.ones_like(ids)
        logits = _forward(model, ids, mask, mask.cumsum(-1) - 1, cache, 0)
        cache.batch_repeat_interleave(len(prompts))
        trace.prefill_rows, trace.prefill_tokens = 1, ids.shape[1]
        return logits.repeat(len(prompts), 1), mask.repeat(len(prompts), 1)
    width = max(map(len, prompts))
    ids = torch.tensor([[pad] * (width - len(p)) + list(p) for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    positions = (mask.cumsum(-1) - 1).masked_fill_(mask == 0, 1)
    trace.prefill_rows, trace.prefill_tokens = len(prompts), int(mask.sum())
    return _forward(model, ids, mask, positions, cache, 0), mask


def _prefill_separate(model, prompts, cache, trace):
    """Prefill every distinct prompt alone (the serial prefill geometry), then left-align the caches."""
    device = next(model.parameters()).device
    width = max(map(len, prompts))
    distinct = list(dict.fromkeys(tuple(p) for p in prompts))
    parts = {}
    for prompt in distinct:
        own = DynamicCache(config=model.config)
        ids = torch.tensor([list(prompt)], device=device)
        ones = torch.ones_like(ids)
        parts[prompt] = (_forward(model, ids, ones, ones.cumsum(-1) - 1, own, 0), own)
    for index in range(len(parts[distinct[0]][1].layers)):
        keys, values = [], []
        for prompt in prompts:
            layer = parts[tuple(prompt)][1].layers[index]
            left = width - len(prompt)
            keys.append(F.pad(layer.keys, (0, 0, left, 0)))
            values.append(F.pad(layer.values, (0, 0, left, 0)))
        cache.update(torch.cat(keys), torch.cat(values), index)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    trace.prefill_rows, trace.prefill_tokens = len(distinct), sum(map(len, distinct))
    return torch.cat([parts[tuple(p)][0] for p in prompts]), mask


@torch.inference_mode()
def decode(model, prompts, cap, eos, pad, *, mode='sample', seeds=None, forced=None, capture=True,
           observe=None, multinomial=None, prefill='separate'):
    """Decode every prompt together. Returns (rows, trace) with rows in request order.

    mode='sample' draws with torch.multinomial(probs[j:j+1], 1, generator=generator[j]) per row and records
    log(probs[token]) of the tensor actually passed to that call (behavior) and the log-softmax of the same
    logits (phase1), exactly as the serial capture does. mode='greedy' takes argmax of the float32 logits.
    mode='forced' replays the given token lists (identical histories in any geometry); observe(step, rows,
    logits) sees the float32 logits of every active row before selection (diagnostics only).
    prefill='separate' prefills each distinct prompt alone and left-aligns the caches, so only decode steps run
    in the padded geometry; 'joint' left-pads distinct prompts into one masked prefill (diagnostic only).
    """
    if prefill not in ('joint', 'separate'):
        raise ValueError(prefill)
    if mode not in MODES or not prompts or not all(prompts) or cap < 1:
        raise ValueError('Decoding requires a known mode, nonempty prompts and a positive cap')
    if (mode == 'sample') != (seeds is not None) or (mode == 'forced') != (forced is not None):
        raise ValueError('Seeds belong to sampling and token lists to forced replay')
    if seeds is not None and len(seeds) != len(prompts):
        raise ValueError('Every request needs its own seed')
    if forced is not None and (len(forced) != len(prompts) or not all(forced)
                               or any(len(f) > cap for f in forced)):
        raise ValueError('Forced histories must be nonempty and within the cap')
    model.eval()
    device = next(model.parameters()).device
    draw = multinomial or torch.multinomial
    streams = generators(seeds, device) if mode == 'sample' else None
    rows = [Row() for _ in prompts]
    trace = Trace()
    cache = DynamicCache(config=model.config)
    logits, mask = _prefill(model, prompts, pad, cache, trace, prefill)
    positions = (mask.cumsum(-1) - 1)[:, -1:]
    active = list(range(len(prompts)))
    offset = mask.shape[1]
    while True:
        trace.steps += 1
        trace.row_steps += len(active)
        trace.widths.append(len(active))
        if observe is not None:
            observe(len(rows[active[0]].generated_ids), active, logits)
        if mode == 'sample':
            probs = F.softmax(logits, dim=-1)
            tokens = torch.cat([draw(probs[j:j+1], 1, generator=streams[r]) for j, r in enumerate(active)])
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
            cache.batch_select_indices(index)
            mask, positions, tokens = mask[index], positions[index], tokens[index]
            active = [active[j] for j in keep]
        mask = torch.cat((mask, mask.new_ones(len(active), 1)), dim=1)
        positions = positions + 1
        logits = _forward(model, tokens, mask, positions, cache, offset)
        offset += 1


def exponential_choice(probs, seed, step):
    """Reconstruct torch.multinomial(probs, 1, generator) at decode step `step` of the request `seed`.

    PyTorch 2.8 draws a single sample as argmax(probs / q), q ~ Exp(1) from empty_like(probs).exponential_;
    replaying the generator yields the q of that step, so two geometries can be compared on one random stream.
    Returns (choice, q) with probs and q of shape [1, V].
    """
    generator = torch.Generator(device=probs.device).manual_seed(seed)
    for _ in range(step + 1):
        q = torch.empty_like(probs).exponential_(1, generator=generator)
    return int((probs / q).argmax(dim=-1)), q


def score_group(model, prompts, responses):
    """Batched teacher forcing: left-padded prompts, right-padded responses, one forward without cache.

    Causal attention keeps right padding out of every scored position; left padding is masked. Returns one
    float32 tensor of response-token log probabilities per row (EOS included), as score_response does.
    """
    if not prompts or len(prompts) != len(responses) or not all(prompts) or not all(responses):
        raise ValueError('Scoring requires aligned nonempty prompts and responses')
    device = next(model.parameters()).device
    pad = 0
    width = max(map(len, prompts))
    length = max(len(r) for r in responses)
    ids, mask = [], []
    for p, r in zip(prompts, responses, strict=True):
        left, right = width - len(p), length - len(r)
        ids.append([pad] * left + list(p) + list(r) + [pad] * right)
        mask.append([0] * left + [1] * (len(p) + len(r) + right))
    ids = torch.tensor(ids, device=device)
    mask = torch.tensor(mask, device=device)
    positions = (mask.cumsum(-1) - 1).masked_fill_(mask == 0, 1)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    out = []
    for i, r in enumerate(responses):
        scored = logits[i, width - 1:width - 1 + len(r), :].float()
        target = ids[i, width:width + len(r)]
        out.append(F.log_softmax(scored, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1))
    return out
