# Phase 9C — Chunked prefill and decode-first scheduling

## Decisions (frozen rules, unchanged)

| Question | Result | Key evidence |
| --- | --- | --- |
| Numerical and lifecycle qualification | **GO** | All 14 gates pass. 176/176 validation rows (112 sampled, 64 greedy) are token-identical to the historical serial path; 49 rows had multi-chunk prompts, with first-token chosen error ≤ 1.2e-5 and TV ≤ 3.9e-6 (contract 1e-4). 0 audit violations, 0 relocations, every block free after every run |
| C2 (chunked, budget 128) vs C0 (Phase 9B engine) | **NO-GO** (analyzer exit 54) | P1 and P2 pass on both primary traces. **P3 fails on both**: p95 TTFT 2.98× / +1.04 s (bursty) and 1.75× / +0.55 s (steady_4), against 1.20× or +150 ms. **P4 fails on bursty**: p95 end-to-end 1.09× (bar 1.05) |

**Chunking does what it was designed to do for inter-token latency.** It cuts p99 ITL to 0.43× (bursty) and 0.66× (steady_4) of the Phase 9B engine, with throughput at 0.96–0.98×. It pays for this in time to first token, which the frozen rule does not allow. ITL improvement alone is never a GO.

**What limits it** (post-hoc, from CUDA events):
- About **three quarters** of the added prompt latency is serialization: decode-first, one prompt-work item per iteration, one prefilling request, so each extra chunk also waits for a full decode step.
- About **one quarter** is the extra cost of running a prompt as several forwards instead of one.

**Run details:**
- Protocol frozen and pushed before measurement: [`phase9c/PROTOCOL.md`](phase9c/PROTOCOL.md), commit `60e25c5`. Checkpoint 2 was approved explicitly before any formal GPU work.
- Formal run `phase9c-local-001`, 05:53–06:10 UTC, from the source archive of `60e25c5` (every file verified against its Git blob).
- Local RTX 5050 on AC before and after; one GPU process.
- **1,041 GPU seconds** for the formal process (stop-rule budget 1,500 s; no run skipped). Phase total: 1,247 s of the 1,800 s cap ([`phase9c/gpu_budget.json`](phase9c/gpu_budget.json)).
- Inference only. No implementation, workload, token budget, tolerance or threshold changed. No earlier backend modified. The Phase 9B performance NO-GO stands.

## 1. What was compared

| Arm | Scheduling | Prompt execution |
| --- | --- | --- |
| **C0** | Phase 9B engine unchanged: prefill-first, admits every admissible request each iteration | One full B = 1 prefill per prompt |
| **C1** | Decode-first; at most one whole FIFO prompt per iteration | One full prefill |
| **C2** (primary) | Decode-first chunked; token budget 128 shared with decode rows | Full prefill if the prompt fits the allowance, else chunks |
| **C3** (secondary) | As C2, budget 64 | As C2 |

**Common substrate:**
- Qwen3-0.6B FP32 with the frozen v024 adapter.
- 256 × 16-token blocks (0.875 GiB KV pool), A1 gather attention.
- Reservation admission, `max_active` 32.

**Workload:**
- Primary traces: `sampled_bursty` and `sampled_steady_4`, 4 repetitions per arm in the frozen Williams order.
- Then 3 instrumented runs (`sampled_steady_4`; C0, C2, C3).
- Then one run per arm of `sampled_steady_1` and `pressure_sampled`.

**Prompt lengths:** 12 of the 24 requests in each primary trace have prompts of 249–278 tokens. Those are chunked: 3 chunks in C2, 5–6 in C3. The other prompts (≈20–60 tokens) always run as a single full prefill.

## 2. Numerical and lifecycle validation (formal, before any timed run; 205 s)

| Gate | Result |
| --- | --- |
| N1 capture ≤ 1e-5 | max **2.1e-6** |
| N2 singleton teacher ≤ 1e-4 | max **7.4e-5** |
| N3 identical history ≤ 1e-4 | chosen max **3.8e-5**, TV max **8.4e-6** (all arms, sampled and greedy) |
| N4 random stream | 0 divergences to reconstruct |
| N4 first token, full prefill | **Bitwise** serial (C0, C1, single-shot prompts in C2/C3; 127 rows) |
| N4 first token, multi-chunk (amended contract) | chosen max **1.2e-5**, TV max **3.9e-6** (49 rows) |
| N5 greedy near-tie | 0 flips; 64/64 greedy rows identical |
| N6 cancellation and capacity | Pass. A 257-token request cancelled after it started chunking emits 0 tokens; a queued request emits 0; a decoding request keeps a 5-token prefix of the uncancelled run; all others finish. A 9-block request is rejected from an 8-block pool, a duplicate is refused, and the policy is unchanged |
| L | Generator untouched before the first sample (all rows) |
| B1/B2 + ledger | 0 violations in 18 validation runs; all blocks free at the end |
| B3 replay and poisoning (C2, C3) | Bitwise, including stale blocks (1e3 on release), future positions (1e3 at start) and reused blocks |
| B6 | 0 relocations |
| Reference spot check | 2/2 recomputed sampled references bitwise. 178 reference cache hits, 0 references recomputed, 44 history replays computed in-process |
| Coverage | C2 chunked the 129–257-token boundary prompts (2–3 chunks); C3 the 65–257-token ones (2–5 chunks) |
| N7 memory | Validation peak reserved 3.59 GiB < 5.17 GiB cap |

**Diagnostic, not gated:** chunked-vs-full prompt K/V differ by at most **2.2e-3** (keys) and **6.3e-4** (values) absolute. Key magnitudes reach 518, so the relative difference is ≤ **4.2e-6**. The differences come from a different reduction order, not from wrong positions or masks, which B3 and N3 rule out.

**Timed runs:** every one of the 43 had 0 audit violations, ownership and conservation true at the end, and capture error ≤ 2.2e-6.

## 3. Frozen decision: C2 vs C0

Each criterion is the median of the 4 paired ratios (repetition k vs repetition k, same trace); the range is across the 4 pairs.

| Criterion | sampled_bursty | sampled_steady_4 |
| --- | --- | --- |
| P1 p99 ITL ≤ 0.80 | **0.43** ✓ (0.41–0.47) | **0.66** ✓ (0.65–0.67) |
| P2 throughput ≥ 0.95 | **0.958** ✓ (0.94–1.00) | **0.983** ✓ (0.97–1.00) |
| P3 p95 TTFT ≤ 1.20 or ≤ +150 ms | **2.98 / +1.04 s ✗** (2.69–3.14 / +0.95–1.08 s) | **1.75 / +0.55 s ✗** (1.45–1.85 / +0.44–0.59 s) |
| P4 p95 end-to-end ≤ 1.05 | **1.095 ✗** (1.03–1.15) | **1.017** ✓ (0.99–1.03) |
| P5 peak reserved ≤ 1.05, every run < 5.17 GiB | **1.0499** ✓ (1.03–1.06; at the bound) | **1.026** ✓ (0.99–1.03) |

**Outcome: NO-GO.** P3 fails on every pair on both traces, and P4 fails on bursty. P5 passes on bursty only at the fourth decimal: two of four pairs exceed 1.05, and the median of four is their mean.

## 4. Measured versus predicted

The simulator predictions were published before the freeze ([`phase9c/predictions.json`](phase9c/predictions.json)). They used the checkpoint-1 calibration and assumed no jitter.

**C2 ratios against C0** (predicted → measured):

| Trace | P1 p99 ITL | P2 throughput | P3 p95 TTFT (ratio / increase) | P4 p95 e2e |
| --- | --- | --- | --- | --- |
| sampled_bursty | 0.48 → **0.43** | 0.96 → **0.96** | 3.27 / +0.96 s → **2.98 / +1.04 s** | 1.09 → **1.09** |
| sampled_steady_4 | 0.65 → **0.66** | 0.96 → **0.98** | 4.05 / +0.66 s → **1.75 / +0.55 s** | 1.05 → **1.02** |
| sampled_steady_1 (1 run) | 0.80 → 0.74 | 0.99 → 1.01 | 2.00 / +0.12 s → 1.90 / +0.12 s | 1.03 → 0.98 |
| pressure_sampled (1 run) | 1.49 → 1.35 | 0.96 → 0.95 | 1.01 / +0.04 s → 1.02 / +0.15 s | 1.04 → 1.05 |

**The predicted outcome was right.** Seven of the eight C2 primary verdicts (P1–P4 on both traces) matched; only steady_4 P4, predicted at the 1.05 boundary, passed when measured (1.02). The predicted mechanism was only partly right; see section 7. C1 and C3 ratios were predicted about as well: for example C3 bursty P1 0.44 → 0.39 and P2 0.94 → 0.94, and C1 bursty P3 +0.39 → +0.44 s.

**Where the simulator was wrong:**
- **Absolute speed.** Measured C0 throughput was 6% (bursty), 13% (steady_4) and 8% (pressure) below the prediction. The GPU ran at its thermal limit this session (section 10), slower than during calibration.
- **TTFT ratios on steady_4.** At 4 requests/s the engine is close to saturation. On the slower machine, C0's own p95 TTFT came out at 0.76 s against a predicted 0.22 s, so ratios with C0 in the denominator were far off (4.05 predicted, 1.75 measured). The absolute increase was predicted well (+0.66 vs +0.55 s). Ratios with a queueing-sensitive denominator are fragile near saturation.

## 5. Arm-by-arm effects (medians of 4 runs)

| Trace | Arm | tok/s | TTFT p50 / p95 (ms) | ITL p50 / p95 / p99 (ms) | e2e p95 (s) | Queue mean (ms) | Prompt span mean (ms) | Prompt interruptions per request | Peak reserved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bursty | C0 | 114.8 | 240 / 536 | 43 / 81 / **276** | 9.85 | 206 | 64 | 0.3 | 3.40 GiB |
| | C1 | 114.2 | 409 / 981 | 44 / 94 / **166** | 9.71 | 386 | 64 | 5.8 | 3.62 GiB |
| | C2 | 112.7 | 537 / 1543 | 48 / 106 / **118** | 10.27 | 544 | 135 | 12.8 | 3.59 GiB |
| | C3 | 108.7 | 649 / 2177 | 50 / 99 / **109** | 10.98 | 705 | 206 | 19.3 | 3.56 GiB |
| steady_4 | C0 | 126.7 | 112 / 756 | 74 / 112 / **189** | 12.51 | 250 | 63 | 5.7 | 3.62 GiB |
| | C1 | 126.7 | 165 / 762 | 74 / 118 / **182** | 12.45 | 332 | 64 | 7.0 | 3.75 GiB |
| | C2 | 123.0 | 375 / 1323 | 74 / 115 / **126** | 12.89 | 503 | 137 | 14.5 | 3.71 GiB |
| | C3 | 116.8 | 627 / 2447 | 77 / 112 / **118** | 13.45 | 754 | 216 | 22.5 | 3.71 GiB |

**Column definitions:**
- **Queue:** arrival to the first prompt work.
- **Prompt span:** first prompt work to the first token.
- **Interruptions:** prompt-work iterations that fall between a request's first and last token.

### C1 vs C0: decode-first ordering and admission throttling

**Bursty** (8 requests arrive together, three times):
- C0 prefills a whole burst in one iteration, about 0.42 s during which every decoding request stalls; that is its 276 ms p99 gap.
- C1 admits one prompt per iteration. That removes the long stall: p99 ITL **0.61×**, throughput 0.99×, e2e 1.01×.
- The cost is queueing. The eighth request of a burst now waits behind seven decode steps plus seven prefills: queue mean 206 → 386 ms, p95 TTFT **1.83× (+0.44 s)**. The prompt span itself is unchanged at 64 ms.

**Steady_4:**
- C1 changes almost nothing: p99 ITL **0.95×** (it would fail P1), TTFT +5 ms, throughput 1.01×.
- At 4 requests/s arrivals rarely coincide, so C0 already admits about one prompt per iteration. The remaining tail gap is a decode step plus one ≈ 90 ms full prefill of a 250–280-token prompt, and only splitting the prompt addresses that.

**Pressure** (32 requests at t = 0):
- C1 is **worse** than C0: p99 ITL 1.29×, throughput 0.95×, 14.8 prompt interruptions per request against 0.
- C0's one large admission followed by pure decode suits a single burst better than 32 iterations each carrying a prefill.

**Memory:** C1 reserved 3.6–6.4% more than C0 (section 9). As a primary arm it would have failed P5 on bursty (1.064).

### C2 vs C1: the incremental effect of chunking

| Trace | p99 ITL | Throughput | p95 TTFT | p95 e2e |
| --- | --- | --- | --- | --- |
| sampled_bursty | **0.71×** | 0.974× | 1.63× | 1.06× |
| sampled_steady_4 | **0.70×** | 0.979× | 1.66× | 1.04× |

(Medians of paired ratios from `phase9c.json`; e2e from the per-arm medians.)

**Benefit:**
- Prompt work per iteration is capped at ≤ 128 tokens. The worst gap becomes a decode step plus one ≈ 45 ms chunk, instead of a decode step plus a ≈ 90 ms full prefill.
- This is the only arm that improves the steady_4 ITL tail (189 → 126 ms).

**Costs:**
- A long prompt takes 3 iterations instead of 1. Its prompt span grows from ≈ 89 ms to **≈ 233 ms**, and every request queued behind it waits for those iterations too: queue mean +158 ms (bursty) and +171 ms (steady_4).
- Its three chunks cost 43% more GPU time than one full prefill (section 7), which shows up as 2–3% lower throughput.
- p50 ITL is unchanged on steady_4 (74 ms) and 4 ms higher on bursty.

### C3: smaller chunks, more dispatch overhead

Halving the budget doubles the item count: **62 chunk items** per steady_4 run against 36. Each item still costs ≈ 33 ms on the GPU against ≈ 45 ms for a 128-token chunk, so per-item fixed cost dominates.

**Against C2:**
- p99 ITL improves only 7–8% further (bursty 118 → 109 ms, steady_4 126 → 118 ms).
- Per long prompt, dispatch overhead doubles (+38 → +82 ms) and serialization doubles (106 → 209 ms).

**Against C0:**
- Throughput **0.94×** on both traces (P2 fails).
- p95 TTFT +1.6–1.7 s; p95 e2e 1.14× (bursty) and 1.05× (steady_4).

C3 is dominated by C2 on every metric except a small ITL gain.

## 6. TTFT–ITL trade-off

Change against C0 in milliseconds (medians of absolute values):

| Trace | Arm | Δ p99 ITL | Δ p95 TTFT | TTFT ms paid per ITL ms saved |
| --- | --- | --- | --- | --- |
| sampled_bursty | C1 | −110 | +445 | 4.0 |
| | C2 | −158 | +1007 | 6.4 |
| | C3 | −167 | +1641 | 9.8 |
| sampled_steady_4 | C1 | −7 | +6 | — |
| | C2 | −62 | +567 | 9.1 |
| | C3 | −71 | +1691 | 23.8 |
| sampled_steady_1 (1 run) | C2 | −29 | +124 | 4.3 |
| pressure_sampled (1 run) | C2 | +30 | +147 | — (both worse) |

**The marginal price of ITL rises steeply:**
- On bursty, most of the ITL gain is already captured by C1's throttling: 110 of the 158 ms.
- C2 buys the steady-arrival gain (62 ms) for 0.57 s of p95 TTFT.
- C3 buys a further 9 ms for another 1.1 s.

**What the remaining tail is:** in every arm and trace, all of the top 1% of inter-token gaps contain prompt work (instrumented steady_4: 22/22 for C0, C2 and C3). The remaining tail is still prompt interference, just smaller. Under this iteration structure the ITL tail cannot fall below a decode step plus one prompt item.

## 7. Bottleneck: single-prefill serialization vs repeated dispatch

**Method** (post-hoc: [`phase9c/posthoc.py`](phase9c/posthoc.py) → [`posthoc.json`](phase9c/evidence/phase9c-local-001/posthoc.json)):
- The data come from the instrumented `sampled_steady_4` runs: CUDA events around every decode and prompt-work item, matched to iterations in order.
- For each of the 12 multi-chunk requests:
  - its chunks' GPU time is compared with **the same prompt's** full-prefill item in the four C1 runs (repeated-dispatch overhead);
  - the decode steps that ran between its first and final chunk are the serialization cost.
- Host time per chunk is **not** usable for this. A non-final chunk does not synchronize, so its host time is only launch time, and the rest lands in the next decode step.

| Per multi-chunk request (steady_4) | C2 | C3 |
| --- | --- | --- |
| Chunks | 3 | 5–6 |
| Chunk GPU time | 127 ms (45 ms per item) | 171 ms (33 ms per item) |
| Same prompt as one full prefill (C1) | 89 ms | 89 ms |
| **Repeated-dispatch overhead** | **+38 ms** | **+82 ms** |
| **Serialization** (k − 1 interleaved decode steps) | **+106 ms** | **+209 ms** |
| Serialization share of the added span | **74%** | **72%** |
| Check: chunk + serialization vs measured host span | 233 vs 233 ms | 379 vs 395 ms |

**Answer: the single-prefill / one-item-per-iteration serialization is the larger bottleneck, about 2.6–2.8× the dispatch overhead.** The two costs act differently:
- **Serialization moves latency rather than wasting work.** The interleaved decode steps produce other requests' tokens, so this cost lands almost entirely on TTFT: the chunked request's own and every follower's in the FIFO queue.
- **Dispatch overhead is real extra GPU work.** It roughly accounts for the throughput loss: 12 × 38 ms ≈ 0.46 s per 17.8 s run (2.6%), against the measured C2/C1 throughput of 0.979.

**Correction to the simulator's mechanism:** the predictions said chunks were dispatch-bound at ≈ 30 ms each, so a 278-token prompt would cost "3 × (decode + chunk) instead of one 67 ms prefill".
- The **serialization** part is confirmed and dominant.
- **Dispatch is smaller than implied**, because a full prefill of these prompts costs ≈ 89 ms in the live engine rather than the calibrated 67 ms. Each chunk still carries ≈ 15–20 ms of fixed per-item cost (45 ms at a mean 87 tokens, 33 ms at 51), which is why C3 is worse than C2.

## 8. Secondary traces (one run per arm)

| Trace | Arm | tok/s | p95 TTFT (ms) | p99 ITL (ms) | p95 e2e (s) |
| --- | --- | --- | --- | --- | --- |
| sampled_steady_1 | C0 | 72.3 | 138 | 113 | 6.95 |
| | C1 | 72.7 | 167 | 111 | 6.75 |
| | C2 | 72.9 | 262 | 84 | 6.80 |
| | C3 | 71.3 | 417 | 82 | 7.48 |
| pressure_sampled | C0 | 310.3 | 8905 | 87 | 13.20 |
| | C1–C3 | 294.7–295.3 | 9009–9052 | 112–119 | 13.85–13.88 |

**`sampled_steady_1`:** at light load chunking costs nothing in throughput and still lowers the ITL tail (0.74×). TTFT rises +124 ms, which would just pass P3's absolute allowance.

**`pressure_sampled`:** every prompt fits the allowance, so C1, C2 and C3 behave identically, as predicted. All three are worse than C0 (throughput 0.95×, p99 ITL 1.29–1.37×) for the reason given under C1.

## 9. Memory

| Trace | C0 | C1 | C2 | C3 |
| --- | --- | --- | --- | --- |
| Peak reserved, bursty | 3.40 GiB | 3.62 | 3.59 | 3.56 |
| Peak reserved, steady_4 | 3.62 GiB | 3.75 | 3.71 | 3.71 |
| Workspace (peak allocated − baseline − pool), bursty / steady_4 | 121 / 129 MiB | 121 / 128 | 116 / 129 | 114 / 129 |
| Allocator cache (peak reserved − peak allocated), bursty / steady_4 | 185 / 397 MiB | 410 / 529 | 377 / 490 | 352 / 494 |

**Chunking adds no working memory:** peak allocated workspace is the same in every arm. The 3–6% reserved increase over C0 is allocator caching. When prompt-shaped and decode-shaped allocations alternate every iteration, as they do in C1–C3, the caching allocator keeps more blocks than C0's prefill-then-decode pattern.
- C2 caches slightly less than C1, because its chunk tensors are smaller.
- The largest peak reserved in any run was 3.80 GiB, under the 5.17 GiB cap. The KV pool is unchanged (0.875 GiB).

## 10. Board and thermal state

**Board** (200 ms samples):
- utilization 57–81%;
- maximum temperature **86–90 °C** in every run;
- AC before and after.

**Thermal drift:** over the 13 minutes of timed runs, median board power fell from 59 W to 49–52 W, and the median SM clock reported by `nvidia-smi` under WSL fell from 2,535 to about 2,060–2,150 MHz. The GPU was thermally limited for the whole session.
- The Williams order spreads every arm across early and late positions, and every decision ratio is paired within a repetition.
- Absolute numbers are not comparable with earlier phases. C0 on steady_4 ran at 126.7 tok/s here against 140.1 for the same engine in Phase 9B; on pressure it was 310 vs 312. No cross-phase conclusion is drawn.

**Power limit:** the preflight check read an enforced power limit of 68.42 W; `environment.txt` recorded 70.00 W at the start of the run.

## 11. Conclusions and recommended next direction

1. **Numerically, chunked prefill on the paged allocator is valid** within the tested scope (FP32, budgets 64 and 128, up to 32 rows):
   - token-identical to serial on all 176 validation rows;
   - multi-chunk first tokens within 1.2e-5;
   - exact lifecycle and block accounting, including cancellation mid-prefill.
2. **As a scheduling policy under this iteration structure it is NO-GO.** It trades about 6–9 ms of p95 TTFT for every millisecond of p99 ITL it saves. The frozen rule requires both.
3. **The measured bottleneck is structural, not the chunk kernel:**
   - about 3/4 of the added prompt latency comes from serializing chunks against separate decode forwards, one item per iteration, one prefilling request;
   - about 1/4 comes from ≈ 15–20 ms of fixed cost per extra forward.
   - Smaller chunks (C3) make both worse. A faster chunk kernel alone would recover at most the minority share.

**Recommended next direction** (not started; needs approval):
- **A. Scheduler-only, CPU first.** Evaluate in the existing calibrated simulator:
  - packing several prompt items per iteration up to the token budget, so short prompts are no longer queued behind a long prompt's chunks;
  - chunking only when decoding rows exist.

  This targets the queueing half of the TTFT cost at no GPU cost. The simulator matched seven of eight C2 verdicts and the bursty ratios to within about 10%. Its steady_4 ratios against C0 are unreliable near saturation, so it can rank variants but not decide them.
- **B. Fused mixed iteration.** Run the decode rows and the prompt chunk in one forward under one token budget (the vLLM-style unified batch). That removes the separate decode step between chunks, the dominant cost measured here, and one forward's worth of per-item fixed cost.
  - It needs varlen, block-table-aware attention for mixed query lengths. That is the same kernel Phase 9B identified for the padded-window cost, so one kernel experiment would address both.
  - It is a larger engineering step and would need its own protocol and GPU budget.

I recommend A as a bounded CPU study, followed by B only if A shows the scheduling ceiling is high enough to justify a kernel. Neither is started, and Phase 9D has not begun.

## 12. Evidence and code

**Code** (`phase9c/`, frozen at `60e25c5`):
- `chunked.py`, `chunked_sim.py`, `chunked_engine.py`, `test_phase9c.py`, `freeze.py`, `validation.json`, `references.json`;
- `qualify_chunked.py`, `analyze_chunked.py`, `predict.py`, `predictions.json`, `run_local.sh`, `PROTOCOL.md`.

**Added after the formal run:** `posthoc.py`, a descriptive analysis that does not affect the decision.

**Evidence** (`phase9c/evidence/`):

| Directory | Contents |
| --- | --- |
| `phase9c-local-001/` | `SOURCE_REVISION` (`60e25c5`), `campaign.txt`, `environment.txt` (AC before and after), `tests.console.log` (9C 15, 9B 14, 9A 15, 8B 9, 7A 13 tests pass), `board.csv`, `qualify.console.log`, `analyze.console.log`, `phase9c.json` (frozen decision, medians, pairs, spreads, secondary arms, every run's summary, attribution and board), `posthoc.json`, `qualify/qualify.json`, `qualify/identity.json`, `qualify/validation_receipts.json` (176 rows), `qualify/perf/*.json` (43 runs: tokens, token times, per-request timing, per-iteration accounting, memory, CUDA-event profiles for the instrumented runs) |
| `cp1-refs-calib-f2e35e9/`, `smoke-6a61f49/` | Checkpoint 1: references, calibration and development smoke (not decision evidence). The smoke `phase9c.json` predates the attribution correction |

**GPU budget:** 63 + 143 + 1,041 = **1,247 s** of 1,800 s. Phase 9C is closed; the remaining 553 s is not carried forward.
