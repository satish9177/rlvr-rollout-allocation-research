# Phase 9B — Paged KV-cache allocation

## Four independent decisions (frozen rules, unchanged)

| # | Decision | Result | Key evidence |
| --- | --- | --- | --- |
| 1 | Numerical and lifecycle qualification | **GO** | N1–N7 and B1–B6 all pass. 32/32 sampled and 16/16 greedy validation requests are token-identical to the historical serial path. Logits are **bitwise** equal to the Phase 9A slot engine's on the same schedule. 6 forced preemptions, each with an exact random-generator round trip and no lost or duplicated tokens |
| 2 | Memory-capacity improvement | **GO** | On `pressure_sampled`, paged reservation holds **2.0×** the slot engine's mean live concurrency (16.0 vs 8) and **3.1×** its maximum simultaneously decoding requests (25 vs 8), from the same 0.875 GiB KV pool (bar 1.5×) |
| 3 | End-to-end performance improvement | **NO-GO** for both policies | At 4 requests/s, throughput is **1.12×** (bar 1.15×) for both. Peak reserved memory is **1.10–1.13×** (bar 1.05×). On `pressure_sampled`, p99 ITL is **1.46×** (reservation) and **2.45×** (optimistic) (bar 1.25×) |
| 4 | Gather-overhead bound | **GO** | Gather alone is **2.7%, 4.0% and 5.3%** of the paged decode step at width 8, windows 64, 256 and 448 (bar 15%) |

**Capacity GO does not imply performance GO.** Paging fit 2–3× more concurrent requests and raised throughput 1.36–1.62× on the memory-bound trace. It did not meet the frozen performance rule:
- at moderate load the gain is 1.12×;
- per-token latency and allocator-reserved memory both grew with the wider batches.

No "best policy" is named: neither passed.

**Run details:**
- Protocol frozen and pushed before measurement: [`phase9b/PROTOCOL.md`](phase9b/PROTOCOL.md), commit `011d2b3`.
- Formal run `phase9b-local-001`, 18:25–18:40 UTC, AC checked before every run.
- **About 17.9 GPU minutes** in total: 14.8 formal and 3.1 smoke.
- Inference only. No CUDA-graph, chunked-prefill, prefix-caching or package change. No qualified backend and no Phase 9A code modified.

## 1. Stage 1 — Architecture

The full review, with pinned files and SHA-256s, is [`phase9b/ARCHITECTURE_REVIEW.md`](phase9b/ARCHITECTURE_REVIEW.md). Sources: vLLM 0.11.0 and SGLang v1.0.0 `168f85b`.

| Source | Allocation | Running out of memory |
| --- | --- | --- |
| vLLM | `BlockPool` of reference-counted blocks with an LRU-ordered free queue (cached hashes kept until reuse); `allocate_slots` takes only the blocks scheduled tokens need, else returns `None` | The scheduler preempts the newest running request **by recompute**: frees its blocks, resets computed tokens, requeues it at the front |
| vLLM worker | Block tables and slot mapping; FlashAttention varlen and the PagedAttention v1/v2 kernels **read K/V in place through the block table**, each request over its own length | — |
| SGLang | `ReqToTokenPool` plus a token-granular `TokenToKVPoolAllocator` (a paged variant for pages larger than 1); index-aware kernels | Retraction keeps at least one request |

**Four distinct things:**
1. paged allocation, *built*;
2. gather-based attention over paged storage, *built as A1*;
3. native block-table-aware kernels, *not built*;
4. prefix caching, *not built*.

**A1 is not PagedAttention.** It materializes a gathered copy every step, and it still pads every row to the longest live row.

## 2. Stage 2 — Block allocator, policy and simulator

**[`blocks.py`](phase9b/blocks.py):** 16-token blocks, a FIFO free list (freed pages are reused after older free pages) and per-request tables. One `PagedScheduler` drives both the simulator ([`paged_sim.py`](phase9b/paged_sim.py)) and the GPU engine, so their decisions are identical by construction.

**Frozen deterministic policy:**

| Rule | Behavior |
| --- | --- |
| Rejection | blocks(P + cap − 1) > pool |
| Queue | Arrival order; a preempted request rejoins at its arrival position |
| Reservation | Whole-life reservation; never preempts |
| Optimistic | Watermark of 4 blocks; on-demand growth |
| Victim | The latest-arrived running request, **never the earliest**, so the oldest always progresses and no endless preempt and readmit cycle is possible |
| Resume | Recompute of prompt + generated tokens, with the same generator object |

**CPU tests:** [`test_phase9b.py`](phase9b/test_phase9b.py), 14 tests, all passing; the Phase 9A suite also passes.

| Area | What is tested |
| --- | --- |
| Pool | Ownership, conservation, reuse of freed pages, exhaustion |
| Blocks | Boundaries: 16 vs 17 tokens; growth exactly at position 16 |
| Fragmentation | Under one block per request |
| Rejection | Requests that cannot finish even with the whole pool |
| Reservation | Never preempts; concurrency limited by the budget |
| Optimistic | Admits more; preempts the youngest; the oldest is never preempted; recompute accounted |
| Progress | 25 random high-pressure traces × both policies: every request finishes or is cancelled or rejected, with exact token counts |
| Determinism | Repeat runs identical |
| Random state | Generator state round trip |
| Engine (tiny Qwen3) | Matches the slot engine and the batched decoder; preemption with recompute gives tokens identical to the unpreempted run with exact random-generator continuation; poisoned blocks bitwise; reordering; cancellation; rejection; **engine and simulator produce identical decode widths and preemption counts** |

## 3. Stage 3 — A1 gather engine

[`paged_engine.py`](phase9b/paged_engine.py):

**Pool.** Per layer `[256 blocks, 16, 8 heads, 128]` FP32 for K and for V: **0.875 GiB, byte-identical to the slot engine's 8 × 512**.

**Each decode step, per layer:**
1. Write each row's new K/V into its own block slot.
2. `index_select` the rows' block lists into a **materialized** `[w, blocks(T) × 16, H, D]` copy.
3. Run SDPA over the longest live row's window T under the per-row mask.

**Prefill.** The qualified B = 1 DynamicCache prefill, then a counted K/V transfer into blocks.

**Lifecycle.**
- Arrival, departure, cancellation and preemption **never relocate any live request's KV**: B6, zero relocations.
- A preempted request is recomputed (prompt + generated tokens).
- Its generator is untouched while it waits, and its state is compared at resumption.

## 4. Stage 5 — Numerical and lifecycle validation

The 16 Phase 9A validation requests were used, with iteration-clock arrivals.

| Run | Configuration and result |
| --- | --- |
| PV1 | Reservation, 4 rows. Requests join running batches; cross-block decoding; partial final blocks |
| PV2, PV3, PV5 | Optimistic on a 21-block pool at watermark 0, which forces preemption. **6 preemptions, 716 recomputed tokens** |

| Gate | Result |
| --- | --- |
| N1 capture ≤ 1e-5 | max **1.91e-6** (61 rows) |
| N2 teacher ≤ 1e-4 | max **7.53e-5**, worst-row mean 1.07e-5 |
| N3 identical history ≤ 1e-4 | chosen max **1.69e-5**, TV max **6.8e-6**, including the recomputed resumption steps |
| N4 random stream | **0 divergences**; first-token distributions bitwise serial (including the 16 PV2 rows) |
| N5 greedy | 16/16 identical to serial, 0 flips |
| N6 lifecycle | 1 running and 2 queued requests cancelled with prefix outputs; others finished; 9-block request rejected from an 8-block pool; duplicate identity refused; policy unchanged |
| B1/B2 ownership and conservation | Audited every iteration in all 8 runs: 0 violations; all blocks free at the end |
| B3 stale blocks | Replay bitwise; **bitwise with every block poisoned (1e3) at start and on every release** |
| B4 equivalence to the slot engine | Tokens 16/16; logits **bitwise** 16/16 |
| B5 preemption and resume | 6 preemptions, 6 exact random-generator round trips; tokens identical to the unpreempted run for all 16; no duplicates |
| B6 zero relocation | 0 in every run |
| N7 memory | Peak reserved under the 5.17 GiB cap |

**Reported, not gated:** the reversed order and post-cancellation runs (29 rows) were token-identical to their references.

## 5. Stage 6 — Capacity, memory and performance

**Run conditions:**
- Identical traces across arms.
- Primary traces (`sampled_steady_4`, `pressure_sampled`) three times each with rotated arm order; the medians are shown, and their spread was 1% or less.
- All other traces once.
- **All 1,112 requests in the 42 measured runs finished** (1,144 including the profiled run).
- Across all 43 runs: 0 block-audit violations, 0 relocations, every random-generator round trip exact, capture error at most 2.15e-6.

### Capacity (`pressure_sampled`, 32 requests at t = 0, cap 128)

| | Slot (8 × 512) | Paged reservation | Paged optimistic |
| --- | --- | --- | --- |
| Maximum admitted / simultaneously decoding | 8 / 8 | **25 / 25** | **32 / 32** |
| Mean live concurrency (decode rows only) | 8.0 | **16.0** | **25.7** |
| Completed without preemption | 32 | 32 | 25 (7 preempted, 951 tokens recomputed in 0.37 s) |
| Mean live KV tokens | 763 | 1,510 | 2,421 |
| Blocks held (mean of 256) | 256 (slots pin everything) | 103 (160 reserved) | 165 |
| Unused allocated KV (mean) | **3,333 tokens (81%)** | 137 tokens | 219 tokens |

The forced variant (`pressure_forced`) shows the same pattern: 8 / 16.0 / 25.7 live rows, 7 preemptions under optimistic admission.

### Performance on the primary traces (medians; ratios against `slot`)

| Trace | Arm | tok/s | p95 e2e (s) | p95 TTFT (s) | ITL p50 / p99 (ms) | Peak reserved |
| --- | --- | --- | --- | --- | --- | --- |
| sampled_steady_4 | slot | 124.6 | 11.11 | 6.71 | 46 / 126 | 3.45 GiB |
| | reservation | 140.1 (**1.12×**) | 10.88 (0.98) | **0.34** | 62 / 152 (1.21) | 3.81 GiB (**1.10**) |
| | optimistic | 140.0 (**1.12×**) | 10.94 (0.98) | **0.18** | 66 / 164 (**1.30**) | 3.91 GiB (**1.13**) |
| pressure_sampled | slot | 230.2 | 17.79 | 13.58 | 32 / 55 | 3.15 GiB |
| | reservation | 312.0 (**1.36×**) | 13.13 (0.74) | 8.83 | 55 / 80 (**1.46**) | 3.53 GiB (**1.12**) |
| | optimistic | 371.9 (**1.62×**) | 10.98 (0.62) | 1.08 | 64 / 134 (**2.45**) | 3.55 GiB (**1.13**) |

Ratios marked in bold are those that fail a frozen bound.

**Other traces** (one run each; throughput vs `slot`):

| Trace | Reservation | Optimistic |
| --- | --- | --- |
| forced_uniform | 1.11× | 1.14× (5 preemptions) |
| forced_uneven | 1.07× | 1.10× |
| sampled_simultaneous | 1.13× | 1.20× |
| pressure_forced | 1.32× | 1.56× |
| sampled_bursty | 0.98× | 0.98× |
| sampled_steady_1 | 0.95× | 0.97× |
| sampled_steady_2 | 0.98× | 0.94× |

Paging pays only when the 8 slots are the bottleneck. At light or bursty load, when mean live concurrency is 5 or less in every arm, it costs 2–6%.

### Equal-concurrency diagnostic (`paged_eq8` vs `slot`: same admissions, same widths)

| Trace | Throughput | Mean decode step |
| --- | --- | --- |
| forced_uneven | 0.87× | 43.3 vs 38.1 ms (+14%) |
| sampled_steady_4 | 0.89× | 43.8 vs 38.0 ms (+15%) |
| pressure_sampled | 0.91× | 36.2 vs 32.7 ms (+11%) |

Isolating paging from concurrency, **A1 is 9–13% slower per token at equal concurrency**.

**Where the overhead comes from:**
- **Gather** is 2.7–5.3% of the step (calibration), and 4.2% of decode GPU time in the profiled live run: 0.55 s of 13.3 s.
- **In isolation**, a paged step is 4.6–6.8% slower than a slot step at width 8.
- **The remaining 5–9%** in live runs was not separately timed. The likely sources are the per-step host-side construction of the block-index and slot tensors and the non-contiguous gathered K/V layout. This attribution is a hypothesis.

### Where the time goes at higher concurrency

The decode step grows with width × window because A1 still pads to the longest row:

| Width × window | Paged step | Gather part |
| --- | --- | --- |
| 32 × 64 | 47 ms | 1.6 ms |
| 32 × 256 | 91 ms | 8.8 ms |
| 32 × 448 | 137 ms | 13.0 ms |

The same effect shows in per-token latency: ITL p50 rises from 32 ms (8 rows) to 55–64 ms (16–26 rows).

**Tail inter-token latency:**
- At 4 requests/s, **all of the slowest 1% of inter-token gaps span a prefill** in every arm, slot included. Prefill interference remains the tail driver under steady arrivals.
- On the pressure trace, admission happens in synchronized waves. The tail comes from the wider steps, plus recompute prefills under optimistic admission: 7 of the 41 slowest gaps.

### Memory (total process, not only KV)

| Component | Size |
| --- | --- |
| Model and adapter (allocated before any engine) | 2.22 GiB |
| KV pool | 0.875 GiB in both engines (identical bytes) |
| Page metadata | Host tables, plus a `[w, blocks]` int64 index per step (≤ 7 KiB) |

**Decode workspace** (peak allocated − baseline − pool):

| Engine | Live runs | Calibration |
| --- | --- | --- |
| Slot | 25–92 MiB | 56 MiB at 8 × 448 |
| Paged | 111–184 MiB (gathered K/V, repeated K/V heads, logits for up to 32 rows) | 84 MiB at 8 × 448; 337 MiB at 32 × 448 |

**Allocator-reserved memory** grew further: paged peak reserved was 3.53–3.94 GiB vs the slot engine's 3.15–3.45 GiB. The caching allocator keeps blocks for every gathered shape it has seen, adding 0.3–0.7 GiB above peak allocated. **This, not the KV pool, is why the frozen memory criterion fails.** Everything stayed under the 5.17 GiB cap.

### Board, thermal and simulator

**Board** (200 ms samples):
- utilization 52–81%;
- median power 47–69 W;
- maximum temperature 71–88 °C;
- AC throughout.

The SM clock column is unusable under WSL, as in Phase 9A. Slot throughput this session was higher than in Phase 9A on the same traces (machine state), so **no cross-phase comparison is made**.

**Simulator**, a priori from calibrated costs:
- makespan error median about −5% (−16% to +1%);
- most optimistic for the preemption-heavy optimistic arm on pressure traces.

## 6. Stage 7 — Decisions and next step

1. **Numerical and lifecycle: GO.** The paged allocator and the A1 engine are valid within the tested scope: FP32, 256 × 16-token blocks, up to 32 rows, both policies, preemption with recompute.
2. **Capacity: GO.** At equal KV memory, paging removes the 81% slot waste and doubles to triples concurrency.
3. **Performance: NO-GO.** The added concurrency turns into large gains only when slots are the bottleneck (1.36–1.62× on the pressure trace). The rule required both primary traces:
   - at 4 requests/s the gain is 1.12×;
   - the wider steps raise per-token latency;
   - gather workspace and allocator caching add 10–13% reserved memory.
4. **Gather bound: GO.** Gathering does **not** dominate (≤ 5.3% at width 8, ≤ 10% at width 32). A native block-table kernel is therefore **not justified by gather cost**.
   - What would justify one is the **padded attention window**: every row pays for the longest row, which takes a 32-row step from 47 to 137 ms. A varlen, block-table-aware kernel removes that cost too.
   - That is a separate experiment, not a conclusion of this one.

**Proposed next bounded experiment: Phase 9C, chunked prefill** (not started; needs approval). Prefill interference remains the inter-token tail driver under steady arrivals, and it caused Phase 9A's P3 failure.
- Keep the paged reservation allocator and A1 unchanged.
- Add a running-first per-iteration token budget (vLLM-style): decode tokens first, then prompt chunks of at most C tokens, attending causally to the request's already-written blocks.
- Validate chunked-prefill logits against the B = 1 prefill with the frozen N3 tolerances. The first sampled token can no longer be bitwise serial, so this must be stated and gated as a tolerance, not assumed.
- Measure p99 ITL and TTFT on the Phase 9A steady and bursty traces at 2–3 budgets frozen in advance, under the same 30-minute local constraints.

A varlen or block-table attention kernel (FlexAttention, or an external kernel under separate approval) would follow only after that. Phase 9C is not started.

## 7. Evidence and code

**Code:** `phase9b/`:
- `blocks.py`, `paged_sim.py`, `paged_engine.py`, `test_phase9b.py`, `freeze.py`, `pressure.json`;
- `qualify_paged.py`, `analyze_paged.py`, `run_local.sh`;
- `PROTOCOL.md`, `ARCHITECTURE_REVIEW.md`.

**Also changed:** `phase5c/stage_source.sh` stages these files.

**Evidence:** `phase9b/evidence/`, 12 MB.

| Directory | Contents |
| --- | --- |
| `phase9b-local-001/` | `campaign.txt`, `environment.txt` (AC before and after), `board.csv`, `phase9b.json` (decisions, medians, capacity, memory, equal-concurrency diagnostic, calibration, simulator comparison), `qualify/qualify.json`, `qualify/validation_receipts.json`, `qualify/perf/*.json` (every run: tokens, token times, per-iteration block accounting, timing, memory), console logs |
| `smoke-db59811/`, `smoke-36bd4a8/` | Development smokes, not evidence |
