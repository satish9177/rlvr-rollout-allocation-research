# Phase 9B protocol — paged KV-cache allocation (frozen before formal GPU measurement)

**Approval:** the user approved [`PHASE_09B_PAGED_KV_PROTOCOL.md`](../PHASE_09B_PAGED_KV_PROTOCOL.md) with clarifications, all applied here. Phase 9A is closed and is not tuned.

**Formal run:** `phase9b-local-001`, from the source archive of the commit that adds this file.

**Constraints:**
- local RTX 5050 on AC, checked before every measured run;
- one GPU process;
- **≤ 30 GPU minutes including smoke**;
- the 5.17 GiB cap;
- inference only;
- no CUDA-graph change, chunked prefill, prefix caching or package change;
- no qualified backend or Phase 9A engine modified.

**Stage 1 review:** [`ARCHITECTURE_REVIEW.md`](ARCHITECTURE_REVIEW.md). Paged *allocation* (implemented) is not native PagedAttention (not implemented).

## What is built

**Block pool** ([`blocks.py`](blocks.py)):
- 256 blocks of 16 tokens, a FIFO free list and per-request block tables;
- **4,096 tokens in total, byte-identical to the Phase 9A slot engine's 8 × 512.**

**`PagedScheduler`** (one object drives both the simulator and the engine):

| Rule | Frozen behavior |
| --- | --- |
| Rejection | At arrival, if blocks(P + cap − 1) > 256, i.e. the request cannot finish even with the whole pool |
| Queue | Arrival order; FIFO, no skipping. A preempted request rejoins at its arrival position |
| `reservation` | Admit when total − Σ reservations ≥ blocks(P + cap − 1); never preempts |
| `optimistic` | Admit when free − blocks(P + g) ≥ 4 (watermark), or into an empty engine when blocks(P + g) ≤ free. Grow on demand |
| Victim (optimistic) | The running request with the **latest** arrival order, excluding the running request with the **earliest** arrival order, which is never preempted. So the oldest always progresses: **no endless preempt and readmit cycle, and every finite workload finishes** |
| Preemption | The victim's blocks are freed immediately; it is recomputed on readmission by a B = 1 prefill of prompt + generated tokens |
| Random stream | The victim's `torch.Generator` is the same object, untouched while preempted. Its state is snapshotted at preemption and compared at resumption |

**Simulator:** [`paged_sim.py`](paged_sim.py) produces **predictions only**, from a calibrated cost model.

**Engine A1:** [`paged_engine.py`](paged_engine.py), gather-based. **This is not PagedAttention.**
- Each layer writes the new K/V into the request's own block slot.
- It then **materializes** every row's blocks with `index_select` into a `[w, blocks(T) × 16, H, D]` copy, and runs ordinary SDPA over the longest live row's window under the per-row mask (Phase 9A geometry).
- **A1 does not remove padded-attention work.**
- The prompt K/V transfer into blocks is counted.
- No live request's KV is ever relocated: arrival, departure, cancellation and preemption only change tables.

**Reused unchanged:** the model, FP32, the qualified B = 1 prefill, the per-request sampler and every numerical tolerance.

## Stage 5 gates (all required)

**Phase 9A N1–N7** are unchanged and use the same tolerances:

| Gate | Requirement |
| --- | --- |
| N1 | Capture ≤ 1e-5 |
| N2 | Teacher ≤ 1e-4 |
| N3 | Identical-history chosen ≤ 1e-4 and TV ≤ 1e-4 |
| N4 | Random-stream attribution; first token bitwise for fresh prefills |
| N5 | Greedy flips only at near-ties |
| N6 | Cancellation prefixes, capacity rejection, duplicate refusal, policy unchanged |
| N7 | Memory under the cap |

**Paging lifecycle gates:**

| Gate | Requirement |
| --- | --- |
| B1 / B2 | Ownership and conservation audited every iteration; all blocks free at the end of every run |
| B3 | Replay bitwise, and bitwise with every block poisoned at start and every freed block poisoned on release |
| B4 | Same jobs and schedule as the Phase 9A slot engine: tokens identical; logits within N3 |
| B5 | Preemption actually occurs; every random-generator state round trip is exact; emitted tokens are neither duplicated nor lost. Preempted histories are judged against serial by N1–N4 |
| B6 | Zero relocations |

**Validation runs**, on the 16 Phase 9A validation requests with iteration-clock arrivals:

| Run | Configuration | Covers |
| --- | --- | --- |
| PV1 | Reservation, 4 rows | Cross-block decoding, partial final blocks, uneven lengths, joining a running batch; full numerics vs serial; B4 vs the slot engine |
| PV2 | Optimistic, **21-block pool (the smallest that fits the longest request), watermark 0** | Forced memory-pressure preemption; full numerics vs serial |
| PV3 | As PV2 | Replay and poisoning |
| PV4 | Reservation | Reversed order |
| PV5 | As PV2 | Cancellation (queued and running) under pressure |
| PV6 | Reservation | Greedy vs serial |
| PV7 | 8-block pool | Rejection of a 9-block request; duplicate refusal |

PV2, PV3 and PV5 use watermark 0 only to *force* preemption. The performance arms use the frozen watermark of 4.

## Benchmark (frozen)

**Phase 9A traces, unchanged:**
- forced: `forced_uniform`, `forced_uneven`;
- sampled: `sampled_simultaneous`, `sampled_bursty`, `sampled_steady_1`, `sampled_steady_2`, `sampled_steady_4`.

**New memory-pressure traces** ([`pressure.json`](pressure.json), [`freeze.py`](freeze.py)):
- 32 chat requests with short prompts (30–33 tokens) and long-response instructions, all at t = 0, cap 128;
- `pressure_sampled` (EOS ends a request) and `pressure_forced` (exactly 128 tokens; diagnostic).

**Why this trace allows a capacity comparison:**
- Every reservation is 10 blocks, so reservation can hold 25 requests where slots hold 8.
- At full length the requests need 320 blocks against 256, so optimistic admission must preempt.

**Forced-length and sampled results are reported separately.**

## Arms

| Arm | KV pool | Rows |
| --- | --- | --- |
| `slot` | Phase 9A engine, continuous, 8 × 512 tokens | 8 |
| `paged_reservation` | 256 × 16 tokens | ≤ 32 |
| `paged_optimistic` | 256 × 16 tokens, watermark 4 | ≤ 32 |
| `paged_eq8` (diagnostic) | 256 × 16 tokens, reservation | 8 (equal concurrency: same admissions and widths as `slot`, isolating paging overhead from concurrency) |

**Physical KV pools are exactly equal** (2 × 28 × 4,096 × 8 × 128 × 4 bytes = 0.875 GiB). Each run builds only its own engine. Total process memory is reported too:
- baseline (model and adapter);
- the pool;
- peak allocated minus baseline minus pool (gather buffers, temporary attention tensors, logits);
- peak reserved (allocator).

Page metadata is on the host plus a `[w, blocks]` index tensor per step.

**Run order** (frozen, `qualify_paged.plan`):
1. Every trace with the three main arms, the order rotating across runs.
2. **The primary traces `sampled_steady_4` and `pressure_sampled` three times each**, with three different rotations.
3. `paged_eq8` on `forced_uneven`, `sampled_steady_4` and `pressure_sampled`.
4. One separately **profiled** run (CUDA events around every gather; excluded from decisions) of `paged_reservation` on `pressure_sampled`.

Each engine gets one unmeasured warmup first.

**Measured:**
- throughput and request rate;
- TTFT, ITL and end-to-end latency (p50, p95, p99);
- makespan and queue wait;
- **capacity:**
  - maximum admitted (requests holding KV at a decode step);
  - maximum simultaneously decoding;
  - mean live concurrency (decode rows; **queued or preempted requests never count**);
  - requests completed without preemption;
  - mean and peak live KV tokens;
  - blocks held and reserved;
  - internal fragmentation;
- gather bytes;
- prefill, decode, planning and host-overhead time;
- preemptions, recompute tokens and recompute time;
- memory;
- board power, temperature and utilization.

**Calibration (before any trace):**
- slot and paged decode steps and **gather alone** at widths 1–32 × windows 64, 256 and 448;
- prefill plus K/V transfer;
- decode workspace memory.

Calibration tables reuse block ids modulo 256 when width × blocks exceeds the pool. Attention time is the fitted width × window term.

## Decisions (four, independent; thresholds from the approved proposal, unchanged)

Primary metrics are **medians of the three repeats**.

| # | Decision | Rule |
| --- | --- | --- |
| 1 | **Numerical and lifecycle** | N1–N7 and B1–B6 all pass |
| 2 | **Capacity** | On `pressure_sampled`, `paged_reservation` vs `slot`: mean live concurrency ≥ 1.5× **and** maximum simultaneously decoding ≥ 1.5× |
| 3 | **End-to-end performance** | For each policy separately, against `slot` on **both** `sampled_steady_4` and `pressure_sampled`: throughput ≥ 1.15×, p95 end-to-end ≤ 1.00×, p99 ITL ≤ 1.25×, peak reserved ≤ 1.05× and under the cap. Performance GO if either policy passes. Both policies are reported. Naming a "best policy" (the higher product of the two throughput ratios, among passing policies) is **exploratory**: it is chosen on the same data and not independently confirmed |
| 4 | **Gather-overhead bound** | Gather alone ≤ 15% of the paged decode step at width 8 at **every** calibrated window (64, 256, 448). If it fails, the allocator is kept and a native block-table-aware kernel is evaluated as the justified next step |

**Capacity GO does not imply performance GO.** No criterion may change after formal results.

## Development before the freeze

These used about 3.1 GPU minutes and are not evidence:
- `smoke-db59811`: 4 validation requests, 8-request subsets of two traces. It found two validation-design flaws:
  1. no preemption occurred on the 24-block validation pool at watermark 4;
  2. the rejection probe fit its pool.
- `smoke-36bd4a8`: validation only, after the fix (PV2/PV3/PV5 on 21 blocks at watermark 0; a 9-block probe). Every gate passed.

No decision threshold, workload or scheduling rule changed.
