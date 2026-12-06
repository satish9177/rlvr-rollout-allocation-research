"""Phase 9E synthetic attention cases (deterministic; shared by the CPU tests and the GPU development checks).

Every case: q [rows, Hq, D], pools [blocks, 16, Hkv, D] (FP32), tables [rows, max_blocks] int32 with arbitrarily
permuted, non-contiguous physical pages (no page shared by two rows), lens [rows] int32, scale = D ** -0.5.
Unused pool positions (pages owned by nobody, and positions >= len inside a row's last page) hold their own random
data, so a kernel that reads them gives a wrong answer; `poisoned` variants overwrite them with 1e3 or NaN.

Gated cases (the frozen per-layer gate applies): `GATED`. Diagnostic only (reported, never gated): `extreme_logits`,
whose |scores| near 1e3 exceed what FP32 represents to 1e-5 relative after exponentiation, for any FP32 kernel.
"""

import torch

BLOCK = 16
QWEN3 = (16, 8, 128)            # query heads, KV heads, head_dim of Qwen3-0.6B
EDGE_LENS = (1, 15, 16, 17, 31, 32, 33)


def _gen(seed):
    g = torch.Generator().manual_seed(seed)
    return g


def make(name, lens, *, heads=QWEN3, blocks=None, logit_scale=1., seed=0, outlier=False, device='cpu'):
    hq, hkv, dim = heads
    g = _gen(seed)
    need = [-(-n // BLOCK) for n in lens]
    blocks = blocks or max(sum(need) + 7, 16)
    if sum(need) > blocks:
        raise ValueError('pool too small')
    keys = torch.randn((blocks, BLOCK, hkv, dim), generator=g)
    values = torch.randn((blocks, BLOCK, hkv, dim), generator=g)
    if outlier:                       # Qwen3-like key outlier channels (|k| up to ~500), small matching q channels
        keys[..., :4] *= 120.
    q = torch.randn((len(lens), hq, dim), generator=g) * logit_scale
    if outlier:
        q[..., :4] /= 120.
    perm = torch.randperm(blocks, generator=g).tolist()
    tables, k = [], 0
    for n in need:
        tables.append(perm[k:k + n])
        k += n
    widest = max(need)
    table = torch.tensor([t + [t[0]] * (widest - len(t)) for t in tables], dtype=torch.int32)
    lens_t = torch.tensor(lens, dtype=torch.int32)
    scale = dim ** -0.5
    return dict(name=name, q=q.to(device), keys=keys.to(device), values=values.to(device), tables=table.to(device),
                lens=lens_t.to(device), scale=scale, owned=[p for t in tables for p in t])


def poisoned(case, value):
    """The same case with every position a correct kernel must not read (unowned pages, and positions >= len in a
    row's pages) set to `value`."""
    keys, values = case['keys'].clone(), case['values'].clone()
    blocks = keys.shape[0]
    mask = torch.ones((blocks, BLOCK), dtype=torch.bool)
    tables = case['tables'].tolist()
    for r, n in enumerate(case['lens'].tolist()):
        for p in range(n):
            mask[tables[r][p // BLOCK], p % BLOCK] = False
    keys[mask.to(keys.device)] = value
    values[mask.to(values.device)] = value
    return dict(case, name=f"{case['name']}+poison{value}", keys=keys, values=values)


def suite(device='cpu', large=True):
    """The gated synthetic suite. `large` adds the maximum-window cases (whole 256-block pool)."""
    out = [
        make('edge_lens_qwen3', list(EDGE_LENS), seed=1, device=device),
        make('edge_lens_single_rows', [1], seed=2, device=device),
        make('mixed_heterogeneous', [1, 448, 17, 260, 33, 5, 129, 64], seed=3, device=device),
        make('uniform_w8_448', [448] * 8, seed=4, device=device),
        make('gqa1_heads_4_4_64', list(EDGE_LENS), heads=(4, 4, 64), seed=5, device=device),
        make('gqa4_heads_16_4_64', list(EDGE_LENS), heads=(16, 4, 64), seed=6, device=device),
        make('large_logits_100', [33, 300, 17, 1], logit_scale=8., seed=7, device=device),
        make('qwen3_like_outliers', [64, 200, 31], outlier=True, seed=8, device=device),
        make('max_score_last_block', [97, 160], seed=9, device=device),
    ]
    c = out[-1]                                   # place each row's dominant key in its last valid position
    for r, n in enumerate(c['lens'].tolist()):
        p = n - 1
        page = int(c['tables'][r, p // BLOCK])
        c['keys'][page, p % BLOCK] = c['q'][r].view(c['keys'].shape[2], -1, c['keys'].shape[3])[:, 0] * 4.
    if large:
        out.append(make('max_window_4096', [4096], blocks=256, seed=10, device=device))
        out.append(make('width32_window448', [448] * 32, blocks=32 * 28, seed=11, device=device))
    return out


def extreme(device='cpu'):
    return make('extreme_logits', [33, 300], logit_scale=80., seed=12, device=device)


def reuse_sequence(device='cpu'):
    """Two consecutive batches over one pool: batch 2 reuses pages freed by batch 1 (stale data left in place and
    beyond its lengths), with different, permuted tables."""
    first = make('reuse_first', [40, 70, 16], blocks=24, seed=13, device=device)
    g = _gen(14)
    keys, values = first['keys'].clone(), first['values'].clone()
    freed = first['owned']
    lens = [23, 49, 1]
    need = [-(-n // BLOCK) for n in lens]
    pages = [freed[i] for i in torch.randperm(len(freed), generator=g).tolist()][:sum(need)]
    tables, k = [], 0
    for n in need:
        tables.append(pages[k:k + n])
        k += n
    for r, n in enumerate(lens):                      # batch 2 writes only its own valid positions
        for p in range(n):
            keys[tables[r][p // BLOCK], p % BLOCK] = torch.randn(keys.shape[2:], generator=g).to(device)
            values[tables[r][p // BLOCK], p % BLOCK] = torch.randn(keys.shape[2:], generator=g).to(device)
    widest = max(need)
    second = dict(first, name='reuse_second', keys=keys, values=values,
                  q=torch.randn(first['q'].shape[0], *first['q'].shape[1:], generator=g).to(device),
                  tables=torch.tensor([t + [t[0]] * (widest - len(t)) for t in tables], dtype=torch.int32).to(device),
                  lens=torch.tensor(lens, dtype=torch.int32).to(device), owned=[p for t in tables for p in t])
    return first, second
