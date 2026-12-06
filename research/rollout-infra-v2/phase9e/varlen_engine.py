"""Phase 9E engine: the unchanged Phase 9B paged engine with K1 (or K0) decode attention.

Everything except the decode attention call is the Phase 9B engine, inherited unmodified (phase9b/paged_engine.py):
reservation scheduler (blocks.PagedScheduler), 256 x 16-token pool, historical B = 1 full prefill and its K/V
transfer, projections, q/k norms, rotary embeddings, MLP, output projection, sampling, capture, poisoning.

The per-layer cache write is A1's two statements, unchanged (`flat[slots] = new K/V`). Instead of gathering a padded
window, VarlenLayer.update returns the inputs untouched, and the model's attention call is routed (only for the
duration of a decode forward) to the registered attention function `phase9e_varlen`, which reads the pool directly
through each row's block table:
    K1  varlen.k1_attention (Triton, FP32, no padded window, no KV-head repetition)
    K0  varlen.k0_attention (unpadded gather + jagged SDPA), when supported
Prefill keeps transformers' sdpa path: the attention implementation is switched back after every decode forward.
"""

from pathlib import Path
import sys

import torch
from transformers import AttentionInterface

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase9a'), str(HERE.parent / 'phase9b'), str(HERE)]
import paged_engine  # noqa: E402
from blocks import BLOCK, blocks_for  # noqa: E402
import varlen  # noqa: E402

NAME = 'phase9e_varlen'
KERNELS = ('k1', 'k0')
_ACTIVE = []          # the engine whose decode forward is running (attention functions are a global registry)


class VarlenLayer(paged_engine.PagedLayer):
    def update(self, key_states, value_states, cache_kwargs=None):
        self.flat_keys[self.slots] = key_states[:, :, 0]
        self.flat_values[self.slots] = value_states[:, :, 0]
        return key_states, value_states


def varlen_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    engine = _ACTIVE[-1]
    layer = engine.layers[module.layer_idx]
    q = query[:, :, 0, :]                                    # [rows, Hq, D] (a strided view, no copy)
    if engine.kernel == 'k1':
        out = varlen.k1_attention(q, layer.pool_keys, layer.pool_values, engine.tables, engine.lens, scaling)
    else:
        out = varlen.k0_attention(q, layer.pool_keys, layer.pool_values, engine.tables, engine.lens, scaling,
                                  meta=engine.k0_meta, gqa=engine.k0_gqa)
    if engine.probe is not None:
        engine.probe(module.layer_idx, q, layer.pool_keys, layer.pool_values, engine.tables, engine.lens, scaling, out)
    return out.unsqueeze(1), None                            # [rows, 1, Hq, D], as sdpa_attention_forward returns


AttentionInterface.register(NAME, varlen_attention)


class VarlenEngine(paged_engine.PagedEngine):
    def __init__(self, model, total_blocks, eos, pad, *, kernel='k1', k0_gqa='enable', profile=False):
        if kernel not in KERNELS:
            raise ValueError(kernel)
        super().__init__(model, total_blocks, eos, pad, profile=profile)
        self.layers = [VarlenLayer(k, v, None) for k, v in zip(self.keys, self.values)]
        self.cache = paged_engine.Cache(layers=self.layers)
        self.kernel, self.k0_gqa = kernel, k0_gqa
        self.tables = self.lens = self.k0_meta = None
        self.probe = None
        self.base_attention = model.config._attn_implementation

    def _decode(self, tokens, positions, tables):
        width = len(positions)
        window = max(positions) + 1
        need = [blocks_for(p + 1) for p in positions]
        widest = max(need)
        table = torch.tensor([t[:n] + [t[0]] * (widest - n) for t, n in zip(tables, need)], device=self.device,
                             dtype=torch.int32)
        position = torch.tensor(positions, device=self.device)
        slots = table.gather(1, (position // BLOCK).unsqueeze(1)).to(torch.int64).squeeze(1) * BLOCK + position % BLOCK
        self.tables, self.lens = table, (position + 1).to(torch.int32)
        self.k0_meta = varlen.flat_slots(self.tables, self.lens) if self.kernel == 'k0' else None
        for layer in self.layers:
            layer.slots = slots
        mask = torch.ones((width, 1, 1, 1), dtype=torch.bool, device=self.device)   # unused by the kernel
        _ACTIVE.append(self)
        self.model.config._attn_implementation = NAME
        try:
            out = self.model(input_ids=torch.tensor(tokens, device=self.device).view(width, 1), attention_mask=mask,
                             position_ids=position.view(width, 1), past_key_values=self.cache,
                             cache_position=self.zero_position, use_cache=True, logits_to_keep=1)
        finally:
            self.model.config._attn_implementation = self.base_attention
            _ACTIVE.pop()
        read = 2 * self.layers_count * sum(p + 1 for p in positions) * self.heads * self.dim * self.element
        return out.logits[:, -1, :].to(copy=True, dtype=torch.float32), window, (read if self.kernel == 'k0' else 0)
