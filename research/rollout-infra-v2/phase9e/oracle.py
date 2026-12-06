"""Phase 9E independent FP64 attention oracle (CPU) and the frozen per-layer attention-output gate.

The oracle shares no code with K1/K0/A1. For each row r and query head h:
  kv = h // (Hq / Hkv)                         (transformers repeat_kv mapping)
  for logical position p in 0 .. len_r - 1:    physical page = table[r][p // 16], offset = p % 16
  scores = (q . k_p) * scale in float64; probabilities by an ordinary two-pass softmax (max-subtracted);
  out = sum_p prob_p * v_p in float64.
Positions >= len_r are never read, so their contents cannot matter.

Gate (frozen before any formal qualification), per (row, query head), never pooled across rows or heads:
  max_abs_error(row, head) <= 1e-6 + 1e-5 * max_abs_reference(row, head)
Reported alongside: max absolute, relative (max abs / max |ref|), RMS errors, and per-head maxima.
"""

import math

import torch

BLOCK = 16
GATE_ABS = 1e-6
GATE_REL = 1e-5


def oracle(q, keys, values, tables, lens, scale):
    """q [rows, Hq, D]; keys/values [blocks, 16, Hkv, D]; tables [rows, *]; lens [rows]. Returns float64 CPU."""
    q = q.detach().to('cpu', torch.float64)
    keys = keys.detach().to('cpu', torch.float64)
    values = values.detach().to('cpu', torch.float64)
    tables = [list(map(int, t)) for t in tables.tolist()]
    lens = [int(x) for x in lens.tolist()]
    rows, hq, dim = q.shape
    hkv = keys.shape[2]
    group = hq // hkv
    out = torch.zeros((rows, hq, dim), dtype=torch.float64)
    for r in range(rows):
        pages = torch.tensor([tables[r][p // BLOCK] for p in range(lens[r])])
        offsets = torch.tensor([p % BLOCK for p in range(lens[r])])
        k_row, v_row = keys[pages, offsets], values[pages, offsets]                    # [L, Hkv, D]
        for h in range(hq):
            kv = h // group
            s = (k_row[:, kv] @ q[r, h]) * scale
            e = torch.exp(s - s.max())
            out[r, h] = (e / e.sum()) @ v_row[:, kv]
    return out


def errors(candidate, reference):
    """Per (row, head) and summary error statistics of an FP32 candidate against a reference."""
    c = candidate.detach().to('cpu', torch.float64)
    r = reference.detach().to('cpu', torch.float64)
    diff = (c - r).abs()
    finite = bool(torch.isfinite(c).all())
    max_abs = diff.amax(dim=-1)                       # [rows, heads]
    ref_mag = r.abs().amax(dim=-1)
    rms = diff.pow(2).mean(dim=-1).sqrt()
    bound = GATE_ABS + GATE_REL * ref_mag
    passed = finite and bool((max_abs <= bound).all())
    worst = (max_abs / bound).max().item() if finite else math.inf
    return dict(passed=passed, finite=finite, max_abs=diff.max().item(),
                max_rel=(max_abs / ref_mag.clamp_min(1e-300)).max().item(), max_rms=rms.max().item(),
                worst_fraction_of_bound=worst, rows=int(c.shape[0]), heads=int(c.shape[1]),
                per_head_max_abs=max_abs.amax(dim=0).tolist(),
                min_ref_magnitude=ref_mag.min().item(), max_ref_magnitude=ref_mag.max().item())
