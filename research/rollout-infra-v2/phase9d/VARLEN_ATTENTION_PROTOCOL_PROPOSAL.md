# Proposed protocol — native variable-length, block-table-aware decode attention (Phase 9E candidate)

**Status: PROPOSAL ONLY. Nothing here is implemented, compiled or run.** It needs separate explicit approval.
Thresholds below are proposals, to be frozen (with any changes) at approval and never after results.

**Basis:** Phase 9D, a CPU-only simulator study ([`PHASE_09D_SCHEDULER_FEASIBILITY_REPORT.md`](../PHASE_09D_SCHEDULER_FEASIBILITY_REPORT.md)).
- The largest predicted effect in Phase 9D is not a scheduler change. It is varlen decode attention on the
  unchanged Phase 9B scheduler (C0-varlen): +9–22% throughput and 0.69–0.80× p95 end-to-end on the primary traces.
- The cause is that 19–20% of measured C0 decode time is padded-window attention, a model estimate on the measured
  Phase 9C schedules.
- That prediction rests on an additive cost model that may over-credit attention savings in host-bound steps
  (Phase 8A: GPU busy only 27–50% of a decode step). Testing it is the cheapest decisive GPU experiment available.
- A mixed prefill/decode forward needs the same kernel extended to query lengths > 1. It is staged after this one,
  because Phase 9D predicts it reaches the Phase 9C criteria only at its optimistic ceiling.

## A. Question

Does attention that reads each row's own KV blocks directly, with no padded window, reduce the paged decode step
enough to matter end to end? Answered on the unchanged Phase 9B scheduler, numerically safe, within the 30-minute
local budget.

## B. Arms

| Arm | Attention in the paged decode step | Scheduler |
| --- | --- | --- |
| **A1** (control) | Phase 9B: gather every row's blocks into a padded `[w, T_max]` window, eager attention with mask | Phase 9B reservation (C0), unchanged |
| **K0** (no custom kernel) | Gather each row's own window **unpadded** into a jagged layout; PyTorch SDPA on nested (jagged) tensors, FP32, if supported on sm_120 under torch 2.8. If unsupported, K0 is recorded as not applicable, not fixed | C0 |
| **K1** (native kernel) | Triton kernel: one query per row, iterates the row's block-table entries directly from the 256 × 16 pool, online softmax, FP32 with `input_precision="ieee"` (no TF32) | C0 |

**Unchanged:**
- Model: Qwen3-0.6B FP32 with the v024 adapter.
- KV pool, block size, allocator, reservation admission, `max_active` 32.
- Projections, MLP, sampling, and the prefill path (B = 1 full prefill).

**Scope:**
- Only the decode attention call is replaced.
- Prompt chunks and mixed forwards are out of scope. They belong to Stage E2 below, under separate approval.

**Tooling:**
- Triton 3.4.0 compiles once `CC` points at the existing Phase 3 sysroot gcc (Phase 8A).
- No package, driver or CUDA change. No FlexAttention, CUDA graphs, cloud or training.

## C. Gates before any timed run (any failure means BLOCKED)

| Gate | Requirement |
| --- | --- |
| V1 kernel parity | Per-layer attention output vs A1 on recorded decode states: max abs ≤ 1e-5 relative to output magnitude, over widths {1, 4, 8, 16, 32} × window mixes drawn from the Phase 9C schedules, including rows at block boundaries (15/16/17, 31/32/33 tokens) and single-token rows |
| V2 logits | Decode logits vs A1 on the Phase 9A/9C validation requests: chosen ≤ 1e-4, TV ≤ 1e-4 (the frozen N3 tolerances) |
| V3 histories | Sampled and greedy histories token-identical to the serial references, with divergences only at documented near-ties (the N4/N5 rules) |
| V4 block safety | Poisoned stale and future positions (1e3) never affect outputs, bitwise vs unpoisoned. Reused blocks are covered |
| V5 ledger | Phase 9B B1/B2/B6 audits unchanged: 0 violations, all blocks free |
| V6 memory | Peak reserved under the 5.17 GiB cap |

## D. Measurements

**Microbenchmark** (diagnostic; CUDA events; attention call only):
- A1 gather + padded attention vs K0 vs K1;
- shapes replayed from the Phase 9C C0 decode steps (width, per-row windows), plus the 9B grid (1–32 rows × windows 64/256/448).

**End to end** (decision; uninstrumented):
- `sampled_bursty` and `sampled_steady_4`;
- 4 repetitions × {A1, K1}, plus K0 if applicable;
- Williams-style alternating order, one warmup per arm, AC checked before every run;
- token timestamps at sampling synchronization (the Phase 9C rules).

**Secondary** (budget permitting): `sampled_steady_1` and `pressure_sampled`, one run each.

## E. Proposed decision (K1 vs A1, both primary traces, median of 4 paired ratios)

| Criterion | Proposed requirement | Phase 9D prediction (simulator, not a target) |
| --- | --- | --- |
| E-1 throughput | ≥ 1.05 | 1.09–1.22 |
| E-2 p95 end-to-end | ≤ 0.95 | 0.69–0.80 |
| E-3 p99 ITL | ≤ 1.05 (no regression) | 0.72–1.02 |
| E-4 p95 TTFT | ≤ 1.05 or ≤ +50 ms | about −0.5 to 0 s |
| E-5 peak reserved | ≤ 1.05, every run under the cap | not predicted |

**Outcomes:**
- **GO:** all gates and criteria pass.
- **NO-GO:** any criterion fails.
- **BLOCKED:** any gate fails.
- **INCOMPLETE:** a primary pair is missing.

**Reported** whatever the outcome: measured vs predicted, and the share of the decode step that is attention at each shape. A host-bound result would show as small savings at narrow widths.

## F. Budget and stop rule

- 30 GPU minutes in total, development included, on the local RTX 5050 on AC with one GPU process.
- Estimated use: development and compile about 5 min; gates about 4 min; microbenchmark about 2 min; 16–24 primary runs about 8 min; secondary about 3 min.
- Frozen per-run estimates are checked before each run. Skipped runs are recorded.

## G. Staged follow-up (not part of this proposal; separate approval)

**E2 — query length > 1.** Extend K1 to per-sequence query lengths with causal masking over the block table (prompt chunks).
- Gate: chunked-vs-full K/V and first-token N4 contract as in Phase 9C.

**E3 — mixed forward.** Prototype decode rows plus one prompt chunk in one forward under the 128-token budget (D1 schedule).
- Proceed only if E1 is GO and E2 shows that adding a 128-token chunk to a decode step costs close to nothing.
- Phase 9D, measured against a varlen C0:
  - scenarios whose effective κ is about −0.15 to 0.05 (M-opt) meet the Phase 9C criteria;
  - those at 0.12–0.32 (M-int) do not.
