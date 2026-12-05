# Phase 9A protocol — continuous batching and inference scheduling (frozen before formal GPU measurement)

**Scope.** Inference only.

**Constraints:**
- No RL training, no held-out arithmetic data, no changes to the qualified serial, batched, graph or training backends.
- Local RTX 5050 on AC power, one GPU process at a time.
- At most 30 GPU minutes in total, smoke included.
- The 5.17 GiB process memory cap.

**Formal run:** `phase9a-local-001`, from the source archive of the commit that adds this file.

## Components

**Simulator.** [`simulator.py`](simulator.py) is a deterministic CPU simulator with four policies:

| Policy | Behavior |
| --- | --- |
| `serial` | One request at a time |
| `static` | A batch is formed only into an empty engine; finished rows stay as padding until the batch drains |
| `static_compact` | As `static`, but finished rows leave at once, with no refill until the batch drains |
| `continuous` | Free slots are refilled between decode iterations |

All policies use FIFO admission, a slot limit, prefill-token and KV-memory budgets, cancellation and capacity rejection. Its outputs are **predictions** from a cost model calibrated on the GPU before any trace is served. The simulator never stands in for a measurement.

**Engine.** [`engine.py`](engine.py) is an eager, slot-based prototype that runs all four policies with the same model operations, so the comparison isolates scheduling:
- one preallocated KV slot per request of 512 tokens; 8 slots;
- B = 1 prefill with the qualified DynamicCache geometry, copied into the slot;
- decode over all rows in use, each at its own position under a per-row 4-D mask;
- the qualified per-request sampler (one generator per request, one `[1, V]` multinomial per token);
- swap-remove compaction.

No paging, CUDA graphs, chunked prefill or prefix caching.

**Benchmark.** [`benchmark.json`](benchmark.json), frozen by [`freeze.py`](freeze.py):

| Request set | Contents |
| --- | --- |
| 24 sampled requests | 6 per (short or long prompt) × (one-sentence or detailed response) cell; prompts 20–278 tokens; caps 32 and 160; EOS ends a request |
| 24 forced-length requests | EOS ignored |
| 16 validation requests | Caps 24 and 48 |

Seeds are SHA-256 derived. The audit found no overlap with the 1,125 tracked arithmetic bank questions.

**Traces** (identical across arms):

| Trace | Arrivals | Lengths |
| --- | --- | --- |
| `forced_uniform` | All at t = 0 | 64 tokens each |
| `forced_uneven` | All at t = 0 | 18 × 16 and 6 × 192 tokens |
| `sampled_simultaneous` | All at t = 0 | Sampled |
| `sampled_bursty` | 3 bursts of 8, at 0, 5 and 10 s | Sampled |
| `sampled_steady_1`, `_2`, `_4` | Poisson at 1, 2 and 4 requests/s, fixed gaps | Sampled |

Forced-length traces are scheduling diagnostics. They are reported apart from sampled generation, whose lengths are not assumed equal across arms.

**Policy.** The frozen trained adapter of Phase 6B seed 84121 v024 is attached once. Its identity and parameter checksum are recorded at start and end.

## Stage 5 gates (all required; none relaxed)

These run on the 16 validation requests in a 4-slot engine, with staggered iteration arrivals.

| Gate | Requirement |
| --- | --- |
| **N1** capture | Behavior vs phase-1 log probability, max and mean ≤ 1e-5, for every sampled row in every validation run |
| **N2** teacher | The historical singleton teacher vs behavior, max and mean ≤ 1e-4 |
| **N3** identical history | Chosen-token log probability ≤ 1e-4 and total variation ≤ 1e-4 against the serial replay of the same tokens (sampled and greedy) |
| **N4** random stream | Every token divergence from the historical serial sample is reconstructed on that request's own seed stream in both geometries, and the first-token distribution is bitwise serial |
| **N5** greedy near-ties | A greedy flip is allowed only where the serial top-2 gap is ≤ 1e-4 and the two tokens are the serial top 2 |
| **N6** lifecycle | Replay bitwise; poisoned free and stale slots (1e3) bitwise; slot reuse with moves and requests joining a running batch; cancelled requests (queued and running) cancelled with outputs that are prefixes of the uncancelled run; all others finished; over-capacity rejection; duplicate-identity and over-slot refusals; policy parameters unchanged |
| **N7** memory | Peak reserved ≤ 0.65 × 8,546,484,224 bytes |

**Also run and reported** (not gates):
- token identity under reversed arrival order;
- token identity under reseeded neighbours;
- the other three policies of the same engine;
- the Phase 7 batched decoder.

## Performance decision (frozen)

**Comparison.** Candidate `continuous` against the control `static_compact` (the stronger static control), on the primary traces `forced_uneven`, `sampled_bursty` and `sampled_steady_4`, one measured run each after an unmeasured warmup. Arm order rotates per trace.

| Criterion | Requirement on every primary trace |
| --- | --- |
| **P1** throughput | Output tokens/s ratio ≥ 1.20 |
| **P2** request latency | p95 end-to-end ratio ≤ 1.00 and p95 time-to-first-token ratio ≤ 1.00 |
| **P3** inter-token tail | p99 inter-token latency ratio ≤ 2.00 |
| **P4** memory | Peak reserved ratio ≤ 1.05, and under the cap |

**Outcome** (from `analyze.py`):

| Outcome | Condition | Exit |
| --- | --- | --- |
| **GO** | N1–N7 and P1–P4 | 0 |
| **CONDITIONAL** | N1–N7, P1, P2 and P4 hold but P3 fails. Throughput and request latency improve, but no streaming-latency superiority is claimed | 50 |
| **NO-GO** (performance) | Any of P1, P2 or P4 fails | 51 |
| **NO-GO** (prototype) | Any of N1–N7 fails | 49 |

These thresholds were committed in `analyze.py` (commit `d8fcb30`) before any GPU process ran, and they are unchanged.

**Reported, not gated:**
- every trace and arm, including slower ones;
- offered load vs achieved throughput, and requests/s;
- time to first token, inter-token latency, end-to-end latency and queue wait at p50, p95 and p99;
- makespan, active-slot occupancy, padding rows, KV used vs reserved;
- prefill, decode and row-move time;
- startup, warmup and steady-state throughput;
- peak allocated and reserved memory;
- board utilization, power, temperature and clocks;
- simulator a-priori predictions (forced lengths, or caps as an upper bound) and post-hoc replays (realized lengths) against live results, with arm-ranking agreement.

## Development before the freeze

Two smoke runs used reduced request sets in their own run IDs. These are development checks, not evidence:
- `smoke-d8fcb30`: validation on 4 requests passed every gate; a calibration bug was found.
- `smoke-4acdc21`: calibrate, predict and perf on 8-request subsets of two traces.

They used about 3 GPU minutes. They changed no criterion, trace or engine behavior; the only fix was the calibration fit table.
