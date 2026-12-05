# Phase 9B — Paged KV-cache research protocol (PROPOSED, not started)

**Status:** a draft for approval. Nothing here has run. It must be frozen, committed and pushed before any formal GPU measurement, exactly as in Phase 9A.

## Motivation (from Phase 9A, measured)

| Phase 9A finding | Detail | Implication for 9B |
| --- | --- | --- |
| Slot reservation wastes memory | Each request held a 512-token slot. Under continuous batching only 26–29% of slot KV held live tokens on average (53% at peak) | Allocate KV in small blocks, on demand |
| Slots, not memory, cap concurrency | 8 slots, with about 1.7 GiB of headroom left under the 5.17 GiB cap | At the mean of about 226 live tokens per request, block allocation could fit about 2.2× more requests in the same memory |
| The padded attention window is the hidden cost | A decode step over 8 rows rose from 31 to 49 ms at window 448: every row attends over the longest row's window | Attention should read each row's own tokens |
| Row copies (swap-remove) were negligible here | Under 0.1% of the makespan | Copies matter less than the window, but paging removes them entirely |

The prefill-interleaving tail-latency failure (P3) is **out of scope**: chunked prefill is a separate change. Phase 9B changes **one thing**, the KV layout.

## Scope and constraints

**Kept from Phase 9A:**
- local RTX 5050 on AC, one GPU process;
- **at most 30 GPU minutes** including smoke;
- the 5.17 GiB cap, with no deliberate exhaustion;
- inference only, no training, no held-out arithmetic data;
- no package or driver upgrades, no HF Jobs or Qualia, no paid resources;
- no modification of any qualified backend or of the Phase 9A engine (a new module).

**Excluded:**
- CUDA graphs, chunked prefill, prefix caching and speculative decoding (each a later, separate change);
- vLLM or SGLang kernels;
- Triton or FlexAttention, except as the optional arm A2 below.

## Design to implement

**Block pool.**
- `[num_blocks, kv_heads, 16, head_dim]` per layer, FP32, block size 16 tokens.
- A free list and a per-request block table.
- Blocks are allocated at admission (prompt) and then one at a time as decoding crosses a block boundary.
- They are freed on finish or cancel, with no copies.

**Attention arms:**

| Arm | Method | Status |
| --- | --- | --- |
| A1 (primary) | Gather each row's blocks into a contiguous `[w, H, T_row_max, D]` view with `index_select`, then SDPA under the per-row mask (Phase 9A geometry). Attends only up to the batch's longest *live* row; measures gather cost explicitly. | Primary |
| A2 (optional) | PyTorch 2.8 FlexAttention with a block mask over the paged pool, compiled with the Phase 3 `gcc` | Only if its CPU tests pass and it fits in the budget |

**Admission policies:**

| Policy | Rule |
| --- | --- |
| Reservation | Admit while free blocks cover prompt + cap (Orca-like); never preempts |
| Optimistic | Admit while free blocks cover the prompt plus a fixed headroom. When a decode step cannot get a block, preempt the most recently admitted running request by **recompute** (vLLM-like): free its blocks, requeue it at the front with its generated tokens, and save and restore its `torch.Generator` state so its random stream continues exactly |

**Reused unchanged:** the qualified B = 1 prefill (first token bitwise serial), the per-request sampler and Phase 9A's simulator policies. The simulator gains a block-granular memory model.

## Validation gates (to freeze)

**N1–N7** of Phase 9A are unchanged, with the same tolerances.

**New gates:**

| Gate | Requirement |
| --- | --- |
| B1 block ownership | No block is owned by two live requests; every allocated block is in exactly one table |
| B2 conservation | Free + allocated = total at every iteration; all blocks are free at the end |
| B3 stale blocks | Poisoning freed blocks (1e3) leaves results bitwise unchanged |
| B4 equivalence to Phase 9A | Same jobs and schedule: tokens identical to the slot engine; logits within the N3 tolerances |
| B5 preemption and resume | A preempted, recomputed request's tokens are identical to an unpreempted run, or every divergence is attributed on its own random stream (N4); its generator state round-trips bitwise |
| B6 zero copies | No KV copy on leave or join |

## Benchmark and measurements

**Traces:** the frozen Phase 9A traces, plus one new memory-pressure trace frozen with this protocol: many concurrent long-cap requests that exceed the slot engine's capacity at equal memory.

**Comparisons at equal KV memory:**
- the Phase 9A slot engine with 8 slots (0.875 GiB);
- paged A1 under reservation and under optimistic admission, at the same 0.875 GiB;
- paged A1 at the largest pool that keeps peak reserved under the cap (headroom measured, not assumed).

**Measurements** (as Phase 9A):
- throughput, requests/s;
- TTFT, ITL and end-to-end latency at p50, p95 and p99;
- makespan, occupancy;
- **maximum concurrent requests**, blocks used vs allocated (internal fragmentation);
- gather time per step;
- preemptions and recompute time;
- peak memory, board readings;
- simulator a-priori and post-hoc predictions.

## Decision criteria (proposed, to be frozen before measurement)

**Capacity GO:** at equal KV memory, paged reservation sustains ≥ 1.5× the concurrent requests of the slot engine on the memory-pressure trace.

**Performance GO** on `sampled_steady_4` and the memory-pressure trace, paged (best admission policy) vs the slot engine at equal memory:
- throughput ≥ 1.15×;
- p95 end-to-end ≤ 1.00×;
- p99 ITL ≤ 1.25×;
- peak reserved ≤ 1.05× and under the cap.

**Overhead bound:** gather time ≤ 15% of decode time at width 8. Otherwise A1 is reported as the limitation that motivates a block-table attention kernel (A2 or an external kernel, separately approved).

**Outcome:** NO-GO if any numerical gate fails, with the simulator preserved and the blocker reported. No criterion may be tuned after measurement.

## Deliverables (if approved)

- `PHASE_09B_PAGED_KV_REPORT.md`;
- `phase9b/` paged engine, block allocator, CPU tests and the frozen memory-pressure trace;
- the frozen protocol;
- numerical and performance evidence and the simulator comparison;
- a GO/NO-GO decision and the next bounded step (likely chunked prefill, or a block-table attention kernel).
