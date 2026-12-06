"""Phase 9E decode attention over the Phase 9B block pool (one query position per decoding request).

K1  native Triton kernel, correctness first. One program per (request row, KV head):
      - loads the row's GROUP query heads that share this KV head (query head h uses KV head h // GROUP, the
        mapping of transformers' repeat_kv), so KV is read once per group and never repeated physically;
      - walks the row's block table b = 0 .. ceil(len / 16) - 1, reading each physical page
        pool[table[row, b], 0:16, kv_head, :] directly (no gather, no padded window);
      - masks positions >= len inside the final partial page: masked lanes are never loaded and their scores are
        -inf, so stale, poisoned or future positions cannot reach the output;
      - online softmax in FP32: running max m, running denominator l, rescaled accumulator.
    Scores and the probability-weighted sum use elementwise multiply and tl.sum (FP32 FMA/adds). There is no
    tl.dot, so no tensor-core MMA and no TF32 path exists (Triton 3.4 defaults f32 tl.dot to TF32); the
    compiled PTX is checked for mma/tf32 instructions by `ptx_report`.
    Launch configuration (frozen): grid (rows, kv_heads), num_warps 4, num_stages 1. No split-KV, no autotuning.

K0  no custom kernel: each row's own window gathered unpadded (index_select of its valid slots) and attended with
    PyTorch SDPA on nested jagged tensors (torch 2.8). Feasibility is probed, never forced: no precision change.

A1  the unchanged Phase 9B path, used by the synthetic comparisons through the real phase9b PagedLayer.update
    (gather into a padded window) and transformers' sdpa_attention_forward (repeat_kv + masked SDPA).

Layouts: q [rows, Hq, D] (any strides, last dim contiguous); pools [blocks, 16, Hkv, D] contiguous; tables
[rows, max_blocks] int32 (entries beyond a row's ceil(len / 16) are never read); lens [rows] int32 (>= 1);
out [rows, Hq, D] contiguous FP32.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:          # CPU environments without Triton (the CPU tests require it)
    triton = tl = None

BLOCK = 16
NUM_WARPS = 4
NUM_STAGES = 1

if triton is not None:
    @triton.jit
    def _varlen_decode_kernel(Q, K, V, Out, Tables, Lens, scale,
                              stride_qr, stride_qh, stride_kb, stride_kt, stride_kh,
                              stride_vb, stride_vt, stride_vh, stride_or, stride_oh, stride_tr,
                              GROUP: tl.constexpr, BLOCK_T: tl.constexpr, HEAD_DIM: tl.constexpr):
        row = tl.program_id(0)
        kv_head = tl.program_id(1)
        offs_g = tl.arange(0, GROUP)
        offs_t = tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, HEAD_DIM)
        heads = kv_head * GROUP + offs_g
        q = tl.load(Q + row * stride_qr + heads[:, None] * stride_qh + offs_d[None, :])        # [G, D]
        length = tl.load(Lens + row)
        m = tl.full([GROUP], float('-inf'), tl.float32)
        l = tl.zeros([GROUP], tl.float32)
        acc = tl.zeros([GROUP, HEAD_DIM], tl.float32)
        for b in range(0, tl.cdiv(length, BLOCK_T)):
            page = tl.load(Tables + row * stride_tr + b).to(tl.int64)
            valid = b * BLOCK_T + offs_t < length
            k = tl.load(K + page * stride_kb + offs_t[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
                        mask=valid[:, None], other=0.)                                         # [T, D]
            v = tl.load(V + page * stride_vb + offs_t[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
                        mask=valid[:, None], other=0.)
            s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale                          # [G, T]
            s = tl.where(valid[None, :], s, float('-inf'))
            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
            m = m_new
        tl.store(Out + row * stride_or + heads[:, None] * stride_oh + offs_d[None, :], acc / l[:, None])


def check_inputs(q, keys, values, tables, lens):
    rows, hq, dim = q.shape
    blocks, block, hkv, kdim = keys.shape
    if values.shape != keys.shape or kdim != dim or block != BLOCK:
        raise ValueError('pool layout must be [blocks, 16, kv_heads, head_dim] for K and V')
    if hq % hkv or (hq // hkv) & (hq // hkv - 1) or dim & (dim - 1):
        raise ValueError('query heads per KV head and head_dim must be powers of two')
    if q.dtype != torch.float32 or keys.dtype != torch.float32 or values.dtype != torch.float32:
        raise ValueError('K1 is FP32 only')
    if not (keys.is_contiguous() and values.is_contiguous()) or q.stride(-1) != 1:
        raise ValueError('pools must be contiguous and q contiguous in head_dim')
    if tables.dtype != torch.int32 or lens.dtype != torch.int32 or tables.shape[0] != rows or lens.shape != (rows,):
        raise ValueError('tables [rows, max_blocks] and lens [rows] must be int32')
    return rows, hq, hkv, dim


def k1_attention(q, keys, values, tables, lens, scale, out=None):
    """K1: returns out [rows, Hq, D] (FP32). Launch handle of the last call is kept in `k1_attention.last`."""
    rows, hq, hkv, dim = check_inputs(q, keys, values, tables, lens)
    if out is None:
        out = torch.empty((rows, hq, dim), dtype=torch.float32, device=q.device)
    handle = _varlen_decode_kernel[(rows, hkv)](
        q, keys, values, out, tables, lens, float(scale),
        q.stride(0), q.stride(1), keys.stride(0), keys.stride(1), keys.stride(2),
        values.stride(0), values.stride(1), values.stride(2), out.stride(0), out.stride(1), tables.stride(0),
        GROUP=hq // hkv, BLOCK_T=BLOCK, HEAD_DIM=dim, num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    k1_attention.last = handle
    return out


k1_attention.last = None


def ptx_report(handle):
    """Instruction evidence that the compiled K1 uses no tensor-core MMA and no TF32 conversion."""
    if handle is None or not hasattr(handle, 'asm') or 'ptx' not in handle.asm:
        return dict(available=False)
    ptx = handle.asm['ptx']
    lines = ptx.splitlines()
    return dict(available=True, lines=len(lines), mma=sum('mma' in x for x in lines),
                tf32=sum('tf32' in x for x in lines), fma_f32=sum('fma.rn.f32' in x for x in lines),
                ex2=sum('ex2.approx' in x for x in lines), target=next((x for x in lines if '.target' in x), None))


def kernel_identity(handle):
    """Identity of the compiled K1 actually executed: PTX and cubin SHA-256, kernel name, launch parameters, and
    the FP32 instruction evidence of ptx_report."""
    import hashlib
    if handle is None or not hasattr(handle, 'asm'):
        return dict(available=False)
    asm = handle.asm
    digest = {k: hashlib.sha256(v if isinstance(v, bytes) else str(v).encode()).hexdigest()
              for k, v in asm.items() if k in ('ptx', 'cubin', 'ttir', 'ttgir', 'llir')}
    meta = getattr(handle, 'metadata', None)
    return dict(available=True, sha256=digest, name=getattr(meta, 'name', None),
                num_warps=getattr(meta, 'num_warps', None), num_stages=getattr(meta, 'num_stages', None),
                target=str(getattr(meta, 'target', None)), ptx=ptx_report(handle))


# ------------------------------------------------------------------------------------------------ K0

def flat_slots(tables, lens):
    """Valid physical slot index of every (row, position), concatenated in row order, and the row offsets."""
    device = tables.device
    lens64 = lens.to(torch.int64)
    offsets = torch.zeros(len(lens64) + 1, dtype=torch.int64, device=device)
    offsets[1:] = lens64.cumsum(0)
    rows = torch.repeat_interleave(torch.arange(len(lens64), device=device), lens64)
    pos = torch.arange(int(offsets[-1]), device=device) - offsets[rows]
    slots = tables.to(torch.int64)[rows, pos // BLOCK] * BLOCK + pos % BLOCK
    return slots, offsets


def k0_attention(q, keys, values, tables, lens, scale, meta=None, gqa='enable'):
    """K0: unpadded gather + jagged SDPA. gqa 'enable' uses SDPA's enable_gqa; 'repeat' repeats KV heads.
    meta: (slots, offsets) shared by all layers of one decode step."""
    rows, hq, hkv, dim = check_inputs(q, keys, values, tables, lens)
    slots, offsets = meta if meta is not None else flat_slots(tables, lens)
    k = keys.view(-1, hkv, dim).index_select(0, slots)
    v = values.view(-1, hkv, dim).index_select(0, slots)
    if gqa == 'repeat':
        k = k.repeat_interleave(hq // hkv, dim=1)
        v = v.repeat_interleave(hq // hkv, dim=1)
    nk = torch.nested.nested_tensor_from_jagged(k, offsets).transpose(1, 2)
    nv = torch.nested.nested_tensor_from_jagged(v, offsets).transpose(1, 2)
    q_offsets = torch.arange(rows + 1, device=q.device, dtype=torch.int64)
    nq = torch.nested.nested_tensor_from_jagged(q.contiguous(), q_offsets).transpose(1, 2)
    kwargs = dict(enable_gqa=True) if gqa == 'enable' and hq != hkv else {}
    out = torch.nn.functional.scaled_dot_product_attention(nq, nk, nv, scale=scale, **kwargs)
    return out.transpose(1, 2).values().view(rows, hq, dim)


# ------------------------------------------------------------------------------------------------ A1

class _Module:
    """The attributes transformers' sdpa_attention_forward reads from an attention module."""

    def __init__(self, groups):
        self.num_key_value_groups, self.is_causal, self.training = groups, True, False


def _a1_parts():
    if not _A1:
        from pathlib import Path
        import sys
        root = Path(__file__).resolve().parent.parent
        for sub in ('phase9a', 'phase9b'):
            if str(root / sub) not in sys.path:
                sys.path.insert(0, str(root / sub))
        from paged_engine import PagedLayer
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        _A1.extend((PagedLayer, sdpa_attention_forward))
    return _A1


_A1 = []


def a1_attention(q, keys, values, tables, lens, scale):
    """A1 on synthetic inputs through the real Phase 9B code: PagedLayer.update gathers the padded window (its
    write is made a no-op by writing each row's current last K/V back to its own slot) and transformers'
    sdpa_attention_forward runs repeat_kv + SDPA under the Phase 9A/9B per-row mask."""
    PagedLayer, sdpa_attention_forward = _a1_parts()
    rows, hq, hkv, dim = check_inputs(q, keys, values, tables, lens)
    positions = (lens.to(torch.int64) - 1).tolist()
    window = max(positions) + 1
    nblocks = -(-window // BLOCK)
    host = tables.tolist()
    table = torch.tensor([t[:nblocks] + [t[0]] * (nblocks - len(t[:nblocks])) for t in host], device=q.device)
    position = torch.tensor(positions, device=q.device)
    slots = table.gather(1, (position // BLOCK).unsqueeze(1)).squeeze(1) * BLOCK + position % BLOCK
    layer = PagedLayer(keys, values)
    layer.slots, layer.table, layer.window = slots, table, window
    current_k = layer.flat_keys[slots].unsqueeze(2)          # [rows, Hkv, 1, D]: rewriting it changes nothing
    current_v = layer.flat_values[slots].unsqueeze(2)
    k, v = layer.update(current_k, current_v)
    mask = (torch.arange(window, device=q.device).unsqueeze(0) <= position.unsqueeze(1)).view(rows, 1, 1, window)
    out, _ = sdpa_attention_forward(_Module(hq // hkv), q.unsqueeze(2), k, v, mask, dropout=0.0, scaling=scale)
    return out[:, 0]                                         # [rows, Hq, D]
