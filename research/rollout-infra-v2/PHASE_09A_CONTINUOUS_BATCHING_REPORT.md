# Phase 9A — Continuous batching and inference scheduling

## Decisions

| Question | Decision |
| --- | --- |
| Is the continuous-batching prototype numerically valid? | **GO.** All gates N1–N7 passed. Every validation request produced the historical serial tokens, sampled and greedy. |
| Does continuous batching beat the frozen static control within every frozen bound? | **NO-GO** under the frozen rule (exit 51). |

**Why the performance rule failed:**
- **P1 (throughput).** On the bursty trace, continuous reached only **1.07×** the compaction static control (bar 1.20×).
- **P3 (p99 inter-token latency).** The ratio was **2.19×** on the bursty trace and **2.29×** at 4 requests/s (bar 2.00×).

**What passed.** Continuous batching improved throughput on 6 of 7 traces and improved every primary trace's p95 end-to-end latency and p95 time to first token (P2). Memory was equal (P4).

**Run details:**
- Protocol frozen and pushed before measurement: [`phase9a/PROTOCOL.md`](phase9a/PROTOCOL.md), commit `7971821`. The thresholds were committed in `analyze.py` at `d8fcb30`, before any GPU process.
- Formal run `phase9a-local-001`, 17:19–17:38 UTC.
- Local RTX 5050 on AC (70 W limit), checked before every trace.
- **About 21.3 GPU minutes** in total: 18.3 formal, plus 3.0 for two development smokes.
- No training, no held-out arithmetic data, no change to any qualified backend.

## 1. Stage 1 — Production scheduler review

The full review, with pinned revisions and file SHA-256s, is [`phase9a/ARCHITECTURE_REVIEW.md`](phase9a/ARCHITECTURE_REVIEW.md). It covers:
- **vLLM 0.11.0**, the local wheel;
- **SGLang v1.0.0**, commit `168f85b`;
- **Orca** (OSDI 2022), from the paper.

| Engine | Scheduling | KV memory | Prefill vs decode | CUDA graphs |
| --- | --- | --- | --- | --- |
| **Orca** | Iteration-level, with selective batching (flattened non-attention ops) | Worst-case reservation | Mixed in one iteration | — |
| **vLLM V1** | One token budget per step; running requests first, then FCFS waiting requests | Paged blocks; preemption by recomputation; hashed prefix caching | No prefill or decode phase; chunked prefill | Full graphs for uniform decode, piecewise otherwise; batches padded to captured sizes |
| **SGLang** | Prefill batch first, else one decode step | Token-granular pool; `new_token_ratio` estimate with retraction feedback; radix-tree prefix reuse | Alternating batches; mixing opt-in | Decode graphs per batch-size bucket |

**Continuous batching vs the other techniques.** Continuous batching decides *when* requests join and leave. It is distinct from:
- paged attention, *where* KV lives;
- prefix caching, *whether* a prefix is recomputed;
- chunked prefill, *how much* prefill one iteration carries;
- speculative decoding, *how many* tokens one step emits.

The review gives the interactions.

## 2. Stage 2 — Deterministic scheduler simulator

[`phase9a/simulator.py`](phase9a/simulator.py) is CPU-only, with no model.

**Policies:**

| Policy | Behavior |
| --- | --- |
| `serial` | One request at a time |
| `static` | A batch forms only into an empty engine; finished rows stay as padding until it drains |
| `static_compact` | Finished rows leave at once; no refill until the batch drains |
| `continuous` | Free slots are refilled between decode iterations |

**Features:**
- FIFO admission with no skipping;
- independent request identities;
- maximum active requests;
- a per-iteration prefill-token budget and a KV-memory reservation budget;
- capacity rejection;
- cancellation while queued or running;
- queue-wait accounting.

The cost model is injected and calibrated on the GPU. Its outputs are labeled **predictions** and are compared with live runs, never substituted for them.

**CPU tests:** [`phase9a/test_phase9a.py`](phase9a/test_phase9a.py), 7 simulator tests.

| Test | What it checks |
| --- | --- |
| Invariants on random traces under all policies and budgets | No lost or duplicated requests; terminal states; exact token counts; cancelled outputs partial; causal times; FIFO; slot ownership; slot limit; no starvation |
| Hand-computed schedule | Makespans 7, 6, 6 and 5 with the exact decode widths |
| Deterministic replay | Identical results on repeat |
| Token accounting | Totals match the trace |
| Cancellation | Queued and running cases |
| Budgets | Prefill budget without FIFO skipping; memory-budget concurrency |

## 3. Stage 3 — Frozen benchmark

[`phase9a/benchmark.json`](phase9a/benchmark.json), frozen by [`freeze.py`](phase9a/freeze.py):
- general chat requests from fixed templates, with no arithmetic;
- no overlap with the 1,125 tracked bank questions;
- SHA-256 seeds;
- the pinned Qwen3-0.6B tokenizer's chat template, with thinking off.

**Request sets:**
- **24 sampled requests:** 6 per (short or long prompt) × (one-sentence or detailed) cell; prompts 20–278 tokens; caps 32 and 160; EOS ends a request.
- **24 forced-length requests:** EOS ignored, used as scheduling diagnostics.
- **16 validation requests.**

The policy is the frozen Phase 6B seed-84121 v024 adapter, with its identity and parameter checksum unchanged from start to end.

**Traces** (identical across arms):

| Trace | Arrivals | Offered rate (nominal / realized) |
| --- | --- | --- |
| `forced_uniform` (64 tokens each) | All at 0 | — |
| `forced_uneven` (18 × 16, 6 × 192 tokens) | All at 0 | — |
| `sampled_simultaneous` | All at 0 | — |
| `sampled_bursty` | 8 at 0, 5 and 10 s | 2.4 /s over 10 s |
| `sampled_steady_1` | Poisson | 1 / 0.89 requests/s |
| `sampled_steady_2` | Poisson | 2 / 1.91 requests/s |
| `sampled_steady_4` | Poisson | 4 / 4.13 requests/s |

## 4. Stage 4 — Minimal continuous-batching prototype

[`phase9a/engine.py`](phase9a/engine.py) is inference only and eager, and it is new code: no qualified backend was modified. One engine runs all four policies with identical model operations, so the arms differ only in scheduling.

**KV slots.**
- One preallocated slot per request: 8 slots × 512 tokens, FP32, 0.875 GiB.
- Rows in use are kept contiguous.

**Prefill.**
- B = 1 with the qualified DynamicCache geometry, so the first-token distribution is bitwise serial.
- The K/V are then copied into the slot.
- Admission happens between decode iterations, prefill first; there is no chunking.

**Decode.**
- One forward over all rows in use, each at its own position. `RowLayer` writes each row's K/V at that row's own position.
- Attention reads the first T = max(position) + 1 positions under a per-row 4-D boolean mask, so stale K/V of earlier owners are never attended to.

**Sampling.** The qualified per-request sampler: one generator per request, one `[1, V]` multinomial per token, and actual behavior-probability capture.

**Leaving.**
- Swap-remove: the last row's valid prefix is copied into the freed row. This is the cache-movement cost of contiguous slots.
- `static` keeps finished rows as padding rows that consume no random draws.

**Also handled:** explicit cancellation (queued or running), capacity rejection, duplicate-identity and over-slot refusals, and row-ownership checks every iteration.

**CPU tests** (8, tiny Qwen3):

| Test | What it checks |
| --- | --- |
| Agreement with the qualified B = 1 decoder | Tokens; first logits bitwise; logits within 1e-5 |
| Stale slots | Poisoned slots and replay bitwise |
| Orderings and random streams | Reversed orderings and reseeded neighbours leave tokens unchanged |
| Policies | All four give identical tokens |
| Cancellation | Prefix outputs; others unaffected |
| Capacity and identity | Rejection and refusals |
| Forced replay | Matches `batched.decode` |
| Simulator agreement | The engine's per-iteration decode widths **equal the simulator's** under every policy |

## 5. Stage 5 — Numerical and lifecycle validation

**Setup.**
- 16 validation requests in a 4-slot engine, with iteration-clock arrivals staggered so requests join running batches.
- 11 iterations admitted into a running batch, with 14 swap-remove moves.
- 5 EOS stops and 11 cap stops.

**Gates:**

| Gate | Requirement | Result |
| --- | --- | --- |
| N1 capture | ≤ 1e-5 | max **1.91e-6** (101 sampled rows) |
| N2 singleton teacher | ≤ 1e-4 | max **7.53e-5**, worst-row mean 1.09e-5 |
| N3 identical history (sampled and greedy) | chosen ≤ 1e-4, TV ≤ 1e-4 | chosen max **1.69e-5**, TV max **4.1e-6** (full-vocabulary max 5.7e-5) |
| N4 random stream | Every divergence attributed; first token bitwise | **0 divergences**; every first-token distribution bitwise serial |
| N5 greedy near-ties | Flips only at near-ties | **0 flips**; 16/16 identical to serial greedy |
| N6 lifecycle | Replay, poison, reuse, cancellation, capacity, refusals, policy | All passed (details below) |
| N7 memory | ≤ 5.17 GiB | Peak reserved 3.47 GiB |

**N6 details:**
- replay bitwise, and poisoned slots (1e3) bitwise;
- one request cancelled while running, after 5 tokens, with output a prefix of the uncancelled run;
- two cancelled while queued, with 0 tokens;
- all others finished;
- over-capacity rejection; duplicate-identity and over-slot refusals;
- policy parameters unchanged.

**Token identity:**
- 32 of 32 sampled rows were **token-identical to the historical serial path**: 16 in the base run and 16 with reversed arrival order. None was bitwise in log probabilities, as expected: the decode attends with a different, masked geometry.
- The reseeded-neighbour, post-cancellation and other-policy runs (69 rows) were token-identical to the base run.
- The Phase 7 batched decoder was token-identical on 16 of 16.

**Supported configurations.** No configuration had to be reported as unsupported. The tested scope:
- FP32, B ≤ 8 slots, 512-token slots;
- prompts up to 280 tokens;
- caps up to 192;
- one frozen adapter.

## 6. Stage 6 — Performance

**Run conditions:**
- One measured run per trace and arm, after an unmeasured warmup (0.7–2.4 s per arm).
- Arm order rotated per trace.
- Model startup 4.9 s.
- All 672 requests across the 28 arm runs (24 each) completed. Capture error stayed at most 2.03e-6 in every run.

### Primary criteria (continuous vs `static_compact`)

| Trace | Throughput | p95 e2e | p95 TTFT | p99 ITL | Memory | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `forced_uneven` | **1.25×** | 0.77 | 0.48 | 1.14 | 1.00 | All pass |
| `sampled_bursty` | **1.07×** ✗ | 0.87 | 0.80 | **2.19** ✗ | 1.00 | P1, P3 fail |
| `sampled_steady_4` | **1.20×** | 0.74 | 0.69 | **2.29** ✗ | 1.00 | P3 fails |

Ratios are continuous ÷ `static_compact`; a ratio below 1.00 means lower latency.

### All traces and arms

| Trace | Arm | tok/s | req/s | Makespan (s) | TTFT p50 / p95 (s) | ITL p50 / p99 (ms) | e2e p50 / p95 (s) | Mean live rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| forced_uniform | serial | 30.3 | 0.47 | 50.6 | 23.2 / 46.5 | 32 / 40 | 25.2 / 48.5 | 1.0 |
| | static | **148.9** | 2.33 | 10.3 | 3.7 / 7.2 | 47 / 169 | 6.9 / 10.3 | 8.0 |
| | static_compact | 147.7 | 2.31 | 10.4 | 3.7 / 7.3 | 47 / 178 | 6.9 / 10.4 | 8.0 |
| | continuous | 145.1 | 2.27 | 10.6 | 3.7 / 7.5 | 48 / 175 | 7.1 / 10.6 | 8.0 |
| forced_uneven | serial | 29.8 | 0.50 | 48.3 | 29.0 / 41.0 | 32 / 50 | 29.5 / 47.6 | 1.0 |
| | static | 70.1 | 1.17 | 20.6 | 10.3 / 11.7 | 48 / 247 | 11.3 / 20.6 | 3.6 (1,760 padding row-steps) |
| | static_compact | 93.8 | 1.56 | 15.3 | 7.7 / 9.1 | 35 / 255 | 8.7 / 15.3 | 3.6 |
| | continuous | **117.0** | 1.95 | 12.3 | 1.5 / 4.4 | 46 / 291 | 3.2 / 11.8 | 5.6 |
| sampled_simultaneous | serial | 38.2 | 0.42 | 57.0 | 17.7 / 52.1 | 25 / 35 | 21.9 / 56.1 | 1.0 |
| | static | 83.8 | 0.92 | 26.0 | 8.8 / 17.7 | 50 / 64 | 10.0 / 26.0 | 4.5 |
| | static_compact | 111.5 | 1.23 | 19.5 | 6.3 / 13.0 | 37 / 78 | 7.5 / 19.5 | 4.5 |
| | continuous | **125.8** | 1.39 | 17.3 | 1.8 / 11.2 | 51 / 161 | 9.5 / 17.2 | 6.3 |
| sampled_bursty | serial | 35.1 | 0.39 | 62.0 | 15.2 / 45.7 | 26 / 41 | 17.2 / 50.9 | 1.0 |
| | static | 76.2 | 0.84 | 28.6 | 4.7 / 9.5 | 55 / 90 | 9.4 / 18.6 | 4.5 |
| | static_compact | 105.6 | 1.17 | 20.6 | 2.0 / 3.8 | 39 / 103 | 5.3 / 10.6 | 4.5 |
| | continuous | **112.9** | 1.25 | 19.3 | 0.24 / 3.1 | 40 / 225 | 4.6 / 9.3 | 4.8 |
| sampled_steady_1 | serial | 36.9 | 0.41 | 59.0 | 7.7 / 29.0 | 26 / 35 | 10.6 / 33.1 | 1.0 |
| | static | 62.5 | 0.69 | 34.8 | 2.8 / 5.0 | 40 / 66 | 5.0 / 12.9 | 2.5 |
| | static_compact | 62.1 | 0.69 | 35.0 | 2.3 / 5.8 | 34 / 52 | 5.3 / 10.3 | 2.1 |
| | continuous | **72.0** | 0.79 | 30.2 | **0.08 / 0.15** | 36 / 116 | 1.5 / 7.2 | 2.9 |
| sampled_steady_2 | serial | 36.2 | 0.40 | 60.1 | 14.5 / 43.6 | 27 / 35 | 18.8 / 47.9 | 1.0 |
| | static | 67.6 | 0.75 | 32.2 | 8.1 / 15.8 | 54 / 71 | 13.2 / 22.7 | 3.4 |
| | static_compact | 90.2 | 1.00 | 24.1 | 4.3 / 9.8 | 39 / 60 | 8.7 / 14.7 | 3.4 |
| | continuous | **107.0** | 1.18 | 20.3 | 0.12 / 2.4 | 57 / 162 | 4.3 / 10.0 | 5.2 |
| sampled_steady_4 | serial | 36.1 | 0.40 | 60.2 | 13.8 / 49.1 | 26 / 40 | 18.8 / 53.9 | 1.0 |
| | static | 65.2 | 0.72 | 33.4 | 11.2 / 19.9 | 55 / 82 | 13.9 / 28.3 | 3.4 |
| | static_compact | 89.5 | 0.99 | 24.3 | 6.2 / 12.9 | 40 / 70 | 8.9 / 19.3 | 3.4 |
| | continuous | **107.6** | 1.19 | 20.2 | 0.16 / 8.9 | 57 / 160 | 7.8 / 14.3 | 5.2 |

**Throughput by trace.** Continuous ran at 2.0–4.8× serial and 0.98–1.25× `static_compact`. Every request produced the same tokens in all four arms of every trace (2,176 tokens per sampled trace): the per-request random streams make the outputs independent of the schedule, so throughput differences are pure scheduling.

**Offered vs achieved:**
- At a realized 0.89 requests/s, every arm is arrival-limited except serial, which saturates at about 0.40 requests/s on this mix.
- At 1.91 and 4.13 requests/s, every arm is saturated. Achieved completion rates were 0.72–1.19 requests/s for the batched arms (static lowest, continuous highest) and 0.40 for serial.

**Steady state** (tokens/s between the 4th completion and the last arrival): at 1 request/s, 69.0 (continuous) vs 65.9 (`static_compact`); at 2 requests/s, 116.7 vs 83.8. At 4 requests/s the window is empty: the last arrival comes too early.

**Costs inside the runs:**
- **Prefill:** 1.3–1.7 s per run, 5–15% of the makespan.
- **Row moves (swap-remove):** 10–22 per run at about 0.84 ms each, under 0.1% of the makespan, so cache movement was **negligible** at this scale.
- **Idle:** the remainder is arrival waits.

**Calibrated costs** (median of repeats):
- **Prefill:** 38 ms (20 tokens) to 77 ms (256 tokens).
- **Decode step:** 29–32 ms for widths 1–8 at window 64, but **49 ms at 8 rows × 448 positions**. The padded attention window makes every row pay for the longest row.
- **Sampling:** 0.36 ms for 1 row, 1.7 ms for 8.

**Memory.**
- Peak allocated and reserved are identical across arms (3.47 GiB reserved): the slots are preallocated.
- On sampled traces under continuous batching, KV *used* averaged 1,084–1,175 of 4,096 slot tokens (26–29%), *reserved* (prompt + cap) 35–38%, and peak use 53%.

**Board.**
- Mean utilization: serial 41–51%; batched arms 57–82%.
- `static` showed the *highest* utilization (65–82%) while being the slowest batched arm: utilization counts padding work.
- Median power 41–53 W; maximum temperature 86–90 °C.
- The SM clock column read a constant 180 MHz under WSL, so it is unusable.

### Simulator vs live

**A priori** (calibrated before any trace):

| Traces | Makespan error | Direction |
| --- | --- | --- |
| Forced-length | median **10.1%** | Optimistic by 2–13% on every batched arm |
| Sampled | Predicted with caps as an upper bound | — |

**Post hoc** (each arm's realized lengths and arrivals):

| Metric | Error |
| --- | --- |
| Makespan | median **10.7%** |
| p95 end-to-end | median 11.7% |
| Serial arm | Pessimistic by 9–18%: its live B = 1 step was faster than the calibrated one on short-window requests |

- **p99 ITL** was under-predicted by 4–59%: the model has no host or thermal jitter.
- **The simulator ranked the four arms by throughput correctly on 6 of 7 traces.** The miss is `sampled_steady_1`, where `static` and `static_compact` differ by 0.7% live.

The simulator is a good *relative* predictor and a ±10–20% *absolute* one. It never replaces measurement.

## 7. Research decision

**Where continuous batching gives measurable benefits:**
- **Uneven output lengths:** forced_uneven 1.25× throughput, p95 TTFT halved.
- **Steady arrivals:**
  - throughput 1.15–1.20× the best static arm;
  - p95 TTFT cut 1.5–40×, from 5.8 s to 0.15 s at 1 request/s;
  - p95 end-to-end latency 12–32% lower on every trace except forced_uniform (2% higher).

Refilling a slot lets a queued request start immediately instead of waiting for the batch to drain. Occupancy rose from 3.4 to 5.2 live rows at 2 and 4 requests/s.

**Where the benefit disappears:**
1. **Equal lengths** (forced_uniform): nothing to refill. Continuous is 2% *slower* (row-move and host overhead).
2. **Bursts the size of the batch** (`sampled_bursty`, 8 arrivals per burst, 8 slots): a static batch already admits each burst whole, so refilling gains only 7%.
3. **Prefill interleaving.** Every admission runs a 38–77 ms prefill while every running request waits. Continuous batching admits *during* decoding, so its p99 inter-token latency is 2.2–2.3× the control's on the bursty and 4 requests/s traces. That is the frozen P3 failure. This prototype has no chunked prefill (vLLM's remedy) or running-first token budget.
   - The simulator (prediction only) says a per-iteration prefill budget of 128 tokens would cut the bursty p99 ITL from 0.19 to 0.13 s at under 0.5% throughput cost.
4. **Cache movement** did *not* erase benefits here (under 0.1% of the makespan). The hidden cost of contiguous slots is the **padded attention window** (31 → 49 ms per step at 8 × 448), not the copies.

**Numerical validity.** Yes, within the tested scope. Every gate passed, with margins from 1.3× (teacher, 7.5e-5 against 1e-4) to 24× (total variation), and outputs were token-identical to the historical serial path in every validation case.

**Memory limits that motivate paged KV:**
- Each request reserves a 512-token slot. Under continuous batching, the slots held 26–29% live tokens on average and 53% at peak.
- The slot count, not memory, capped concurrency at 8. The process still had about 1.7 GiB of headroom under the 5.17 GiB cap.
- At the observed mean of about 226 live tokens per request, block-granular allocation would fit roughly 2.2× more concurrent requests in the same KV memory.
- Leaving and joining would need no row copies, and attention could read only each row's own tokens rather than a padded window.

A simulator extrapolation (uncalibrated beyond 8 rows, so a prediction only) puts 16 slots at +30% throughput at 4 requests/s.

**How production engines address the remaining limits:**

| Limit | vLLM | SGLang |
| --- | --- | --- |
| Reserved slots and moves | Paged blocks with block tables | Token-pool indices |
| Prefill stalls | Running-first token budget and chunked prefill | Optional mixed chunks |
| Optimistic memory | Preemption by recompute | `new_token_ratio` retraction |
| Repeated prefixes | Hashed prefix caching | Radix tree |
| Launch overhead | Bucketed CUDA graphs | Bucketed CUDA graphs |

**Not claimed:**
- that continuous batching is superior for streaming latency;
- any result beyond this GPU, FP32, eight 512-token slots, these traces, and one run per trace and arm;
- any measured paged-KV benefit (extrapolation only).

**Phase 9B** (paged KV cache) is proposed in [`PHASE_09B_PAGED_KV_PROTOCOL.md`](PHASE_09B_PAGED_KV_PROTOCOL.md) and **not started**.

## 8. Evidence and code

**Code:** `phase9a/` contains the scheduler and engine code, the benchmark and the protocol:
- `simulator.py`, `engine.py`, `test_phase9a.py` (15 tests), `freeze.py`, `benchmark.json`;
- `qualify.py`, `analyze.py`, `run_local.sh`;
- `PROTOCOL.md`, `ARCHITECTURE_REVIEW.md`.

**Also changed:** `phase5c/stage_source.sh` stages these files.

**Evidence:** `phase9a/evidence/`, 12 MB.

| Directory | Contents |
| --- | --- |
| `phase9a-local-001/` | `campaign.txt`, `environment.txt` (AC before and after), `board.csv` (200 ms GPU samples), `phase9a.json` (decision, criteria, per-run metrics, simulator comparison, calibration), `qualify/qualify.json`, `qualify/validation_receipts.json` (every validation row), `qualify/perf/*.json` (every run: tokens, token times, arrivals, admissions, per-iteration log, memory), console logs |
| `smoke-d8fcb30/`, `smoke-4acdc21/` | Development smokes (not evidence for the decision) |

This report also corrects the Phase 8D report's gate-count description: 11 gates per batched run and 16 per graph run, plus 2 campaign gates, for 164.
