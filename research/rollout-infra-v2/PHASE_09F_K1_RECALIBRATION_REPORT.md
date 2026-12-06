# Phase 9F — K1 cost-model recalibration and architecture selection (CPU only)

**Status: complete. CPU only: 0 GPU seconds.**
- Plan, code, tests and sensitivity traces were frozen and pushed as `a509b4d` before any cost model was fitted to Phase 9E data.
- Every performance number below is a **simulator prediction or a descriptive statistic of committed evidence**, never a new measurement.
- Phase 9E's frozen decisions and evidence are unchanged.

## Answers

| Question | Answer |
| --- | --- |
| Does a recalibrated model predict the measured K1 and A1 workloads? | **Yes, under the frozen reliability rule.** Held out by workload family (H2): makespan within **1–4%** on both primary traces in both arms, and K1/A1 throughput and e2e ratios within **0.045**. Steps: 5–11% MAPE. It reproduces the burst-completion threshold (A1: 3 and 4 requests still decoding at the burst boundaries; K1: 0 and 0), which the Phase 9D models and the development-grid fit both miss |
| What is K1's remaining bottleneck? | **A fixed per-step cost.** The K1 step is about **20 ms + 0.53 ms·rows + 1.24 µs·live tokens** (in-sample; correlated features). The intercept is 76–85% of K1's decode time on the primary traces, and decode is 79–87% of their makespan |
| Can prefill scheduling help now? | **No.** Against the K1 baseline, none of C1/C2/C3/D1 meets P1–P4 on any of 20 traces. Faster decoding already ends isolated bursts before the next arrives, so decode-first variants now *worsen* bursty ITL (2.3–3.8×). Where arrivals overlap they still trade lower ITL for TTFT |
| Is mixed prefill/decode justified? | **Defer.** On bursty traces even free prompt work (κ = 0) fails P1: there is no ITL tail left to cut. On steady_4 it needs κ ≤ 0.5 (≤ about 22 ms per mixed iteration); the intermediate scenario (κ 0.67) fails and only the optimistic bound passes there |
| Which next experiment? | **K1 + CUDA graphs** (proposed protocol: [`phase9f/PROPOSED_PHASE_9G_GRAPH_K1_PROTOCOL.md`](phase9f/PROPOSED_PHASE_9G_GRAPH_K1_PROTOCOL.md)). It targets the measured dominant cost; it is required before K1 can help RL rollouts, where eager K1 is slower than the qualified Phase 8B graph decoder |

**Disclosure:**
- One numerical-robustness fix was made to `fit.py` after the frozen commit and before any result was produced: the first evaluation crashed on a rank-deficient active set during a floor-model fit. On such a set, the refit at that h now keeps its last estimate.
- The models, grid, holdouts and selection rule are unchanged.
- Module names were also changed in the frozen commit before evaluation (`workloads.py`, `sim9f.py`, `evaluate9f.py`) to avoid import collisions with Phase 9D.

## 1. Stage 1 — Phase 9E evidence, with its distinctions kept

| Quantity | What it is | Phase 9E value |
| --- | --- | --- |
| Attention-call latency | One layer's attention (development microbenchmark) | K1 0.15–0.59 ms vs A1 0.25–3.85 ms (synchronized host) |
| Complete decode forward | 28 layers, development grid | K1/A1 0.44–0.70 on recorded shapes; about 1.0 at width 1 |
| Kernel effect in formal runs | Decode steps compared at matched shapes | 0.63–0.70 (posthoc bins by width and max window/32: approximate. Phase 9F now reconstructs exact per-row lengths) |
| Scheduling change | Realized concurrency | K1 runs 11–17% more decode steps at 0.85–0.90× mean width; bursts finish before the next arrival |
| End to end | Frozen E1–E5 | Throughput 1.22 / 1.51; e2e 0.55 / 0.50; bursty ITL 0.14 is mostly the threshold effect |
| Memory | Reconstructed maximum | Validation 3.28 GiB. Per-run integrity peaks: A1 up to **3.77 GiB**, K1 up to **3.28 GiB**. The campaign-level 3.28 GiB understated A1's runs because of per-run resets |
| Gather bytes | **Logical materialization volume** | A1 about 185 GB per primary run (logical; physical traffic was never measured); K1 0 |

## 2. Stage 2 — Reconstruction and recalibrated costs

**Reconstruction:** **8,463 of 8,463** formal decode steps were rebuilt with exact per-row lengths.
- Each step's rows match the recorded width, maximum window, live KV tokens and allocated blocks.
- Every run's token total matches.
- No step was excluded.

**Prefill:** the formal B = 1 prefills fit **27.4 ms + 0.183 ms/token** (pooled; per-arm fits agree within 0.15 ms; MAE 6.1 ms per iteration).

**Residual:** 0.08 ms per iteration.

**Chunks:** the Phase 9D FIT9C model, unchanged. K1 changes decode only.

| Model (in-sample, all formal steps of the arm) | Fixed | Per row | Per feature unit | Floor | Step MAE / MAPE |
| --- | --- | --- | --- | --- | --- |
| A1-pad: a + b·w + c·W (W = rows × max length) | 18.3 ms | 0.77 ms | 8.42 µs per padded position | — | 2.12 ms / 5.8% |
| **A1-floor** (selected) | 17.3 ms | 0.78 ms | 8.73 µs per padded position | 25.25 ms | 1.83 ms / 4.8% |
| **K1-sum** (selected): a + b·w + c·S (S = Σ lengths) | 20.0 ms | 0.53 ms | 1.24 µs per live token | — | 1.55 ms / 6.2% |
| K1-pages: a + b·w + c·N (N = Σ pages) | 20.0 ms | 0.52 ms | 19.9 µs per page | — | 1.55 ms / 6.2% |
| K1-floor | 19.0 ms | 0.53 ms | 1.77 µs per live token | 22.5 ms | 1.46 ms / 5.8% |

**How the models were chosen:**
- **Selection** follows the frozen rule: the lowest median held-out MAPE (H2), with models within 1 point tied and the simpler one winning. K1-floor (6.40%) tied with K1-sum (7.03%), so K1-sum was selected. A1-floor (6.00%) beat A1-pad (7.20%).
- **Correlation:** rows, live tokens, pages and padded positions are strongly correlated, so these coefficients describe the data and are not independently identified causal costs. For example, K1-sum and K1-pages are indistinguishable.
- **Reading:** K1's per-token cost is about 1/7 of A1's per padded position, and K1 no longer pays for padding at all. The fixed term dominates.

## 3. Stage 3 — Held-out predictive checks

**Step level** (MAPE, mean signed error):

| Model | H1 dev → formal | H2 bursty | H2 steady_4 | H2 pressure | H2 uniform | H3 reps 2–3 | In-sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1-floor | 10.1% (+0.3 ms) | 5.1% | 6.9% | 8.6% (−2.6 ms) | 2.7% | 3.7% | 4.8% |
| K1-sum | 19.5% (+3.9 ms) | 7.4% | 6.7% | 10.3% (+2.7 ms) | 5.8% | 5.6% | 6.2% |

**The development grid (H1) does not transfer well.** It was measured in a different machine state, with pages repeated across rows. It over-predicts formal K1 steps by about 4 ms.

**Workload level** (C0 scheduler; H2 costs never fitted on the predicted family; measured = median of repetitions):

| Trace / arm | Makespan (meas → pred) | Throughput | p99 ITL | p95 e2e | Decode steps | Mean live | Decoding at 5 s / 10 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bursty A1 | 17.38 → 17.53 s | 125.2 → 124.2 | 236 → 223 ms | 7.78 → 7.91 s | 430 → 426 | 5.0 → 5.1 | 3/4 → **3/4** |
| bursty K1 | 14.28 → 14.43 s | 152.3 → 150.8 | 33 → 27 ms | 4.28 → 4.43 s | 477 → 477 | 4.5 → 4.5 | 0/0 → **0/0** |
| steady_4 A1 | 15.33 → 15.23 s | 142.0 → 142.9 | 158 → 171 ms | 10.68 → 10.61 s | 289 → 282 | 7.4 → 7.6 | — |
| steady_4 K1 | 10.15 → 9.80 s | 214.3 → 222.2 | 108 → 103 ms | 5.39 → 5.07 s | 339 → 345 | 6.3 → 6.2 | — |
| pressure K1 | 8.67 → 9.36 s (+8%) | 472 → 437 | 44 → 41 ms | 8.67 → 9.36 s | 254 → 254 | 16 → 16 | — |
| uniform K1 | 4.86 → 4.89 s | 316 → 314 | 215 → 233 ms | 4.86 → 4.89 s | 126 → 126 | 12 → 12 | — |

**Reliability rule** (frozen): makespan ≤ 10% and K1/A1 throughput and e2e ratios within ±0.10 on both primary traces with H2 costs. **Passed:** makespan errors ≤ 3.5%, ratio errors ≤ 0.045.

**Burst threshold:**
- H2 and in-sample costs reproduce the burst-completion threshold exactly.
- The H1 development fit predicts K1 still decoding 4 requests at 10 s, so it misses the threshold.
- So do all four Phase 9D legacy models (CP1/FIT9C, padded or varlen), each predicting 3/4.
- The Phase 9D "C0-varlen" control predicted 1.09–1.22× throughput; the recalibrated model predicts the measured 1.22 / 1.51.

**Limitations:**
- No host or thermal jitter: tails are slightly under-predicted (bursty K1 p99 ITL 27 vs 33 ms).
- Pressure is the weakest family, at 8–10% error.
- Rankings are reliable only within the measured shape range: widths ≤ 25, lengths ≤ 437.

## 4. Stage 4 — Prefill scheduling against the K1 baseline (diagnostic, not a search)

C0-K1 is the unchanged Phase 9B scheduler with recalibrated K1 decode costs; prompt costs are the measured prefill and FIT9C chunks. Ratios vs C0-K1 (P1 p99 ITL ≤ 0.80, P2 throughput ≥ 0.95, P3 p95 TTFT ≤ 1.20 or ≤ +150 ms, P4 p95 e2e ≤ 1.05):

| Trace group | C1 (whole, 1/iteration) | C2 (chunk 128) | C3 (chunk 64) | D1 (FIFO packing) |
| --- | --- | --- | --- | --- |
| Isolated bursts (bursty, hol_*, burst_gap_6/8) | ITL **2.3–3.9×**, TTFT +158–163 ms | ITL **2.6–2.8×**, TTFT +444–541 ms | ITL 2.2–2.3×, TTFT +812–964 ms | ITL **2.7–2.8×**, TTFT +372–477 ms |
| Overlapping bursts (burst_gap_3/4) | ITL 0.51, TTFT +187–207 ms | ITL 0.36, TTFT +598–620 ms | ITL 0.31, TTFT ≈ +1 s | ITL 0.36–0.37, TTFT +524–525 ms |
| Steady and rate sweeps (steady_4, mixed_steady_3, burst_then_steady, load_1_5/2_0, rate_1_5–3_0) | ITL 0.94–1.00, TTFT +8–71 ms | ITL 0.69–0.72, TTFT +108–535 ms, e2e 1.06–1.21 | ITL 0.60–0.63, worse TTFT | ITL 0.69–0.88, TTFT +108–536 ms |
| Light (steady_1, load_1_0) | ≈ C0 | ITL 1.15–1.19 | worse | ITL 1.15–1.20 |
| Pressure | ITL 1.86–3.36 | ITL 1.86–2.45 | — | ITL 2.45–3.56 |

**Traces passing all four of P1–P4: 0 of 20** for every arm.

**The C0-A1 context row:** C0-A1 vs C0-K1 is 1.08–8.5× p99 ITL and 1.5–2.7× e2e. The decode kernel, not scheduling, was the larger lever.

**Interpretation:**
- **With K1, prefill-first admission (C0) is now favourable on isolated bursts:** the burst's prefills finish, then K1 decodes them out before the next burst.
- **Where arrivals overlap,** chunking still lowers the ITL tail by about 30–64%, but always at TTFT and e2e costs that fail P3/P4.
- **The Phase 9C/9D conclusion holds against the K1 baseline:** scheduler-only changes do not resolve the TTFT/ITL trade-off. It is not reopened as a tuning campaign.

## 5. Stage 5 — Mixed-forward feasibility against K1

**κ sweep** (a mixed iteration costs the K1 step plus κ × the separate prompt-item costs; schedules C2 and D1):
- **bursty:** P1 fails for every κ ≥ 0. At κ = 0, p99 ITL is 0.99× C0-K1, because the baseline's tail is already one decode step. No ITL reduction is left to buy there.
- **steady_4:** all four criteria pass up to **κ = 0.5** (C2 and D1). The median separate prompt-item cost of a mixed iteration is 44–46 ms, so the budget is about **22 ms of added cost per mixed iteration**.

**Scenarios** (Δ over the K1 step):

| Scenario | Effective κ | bursty | steady_4 |
| --- | --- | --- | --- |
| M-cons | 1.00 | fails P1, P3, P4 | fails P3, P4 |
| M-int | 0.67 | fails P1, P3 | **fails P3** (+169–176 ms) |
| M-opt (**bound**) | 0.34–0.35 | fails P1 | passes |

**Conclusion:**
- A mixed forward would need to add no more than about 22 ms (half of a separate prompt item) to the decode step just to pass the steady trace.
- Only the optimistic bound does so, and it still cannot satisfy the bursty P1.

**Uncertainties not modelled:**
- prompt attention at query length > 1, which cannot be extrapolated from the q = 1 kernel;
- extra projection and MLP rows;
- KV writes for chunks;
- metadata;
- register pressure and occupancy;
- sampling and delivery.

**Mixed execution is deferred.**

## 6. Stage 6 — Alternatives

### A. K1 + CUDA graphs (recommended)

**Measured headroom:**
- The K1 intercept (about 20 ms per step) is 76–85% of decode time.
- Phase 8A: an eager forward issues about 1,700 launches with about 21 ms of host dispatch. The weight-streaming floor is 7.4–9.0 ms.
- Phase 8B: graph replay of a comparable forward ran 9.9–13.3 ms GPU at widths 1–4.

**Bound, not a prediction:** if graphs removed host dispatch and kept about 10–13 ms of GPU work, recorded K1 steps (about 22–30 ms) would fall to about 12–20 ms.
- K1's own GPU-only step time has not been measured.
- Historical speedups are not multiplied together here.

**Compatibility review** (Phase 8B design × K1):

| Concern | Assessment |
| --- | --- |
| Dynamic block tables and lengths | Static `[32, 256]` int32 table and `[32]` length buffers written in place. K1 reads lengths at run time; its grid (w, 8) is fixed per width |
| Stable addresses | The KV pool and model parameters are engine-owned and fixed; Phase 8B's fingerprint recapture covers storage changes |
| Metadata updates | Slots, positions, ids and tables are copied into static buffers before replay. All host-side scheduling stays eager |
| Variable widths | One graph per width 1–32, largest first, in one shared pool. 32 captures instead of 8B's 4; capture time and pool size must be measured |
| Cache lifecycle and poisoning | Allocation, release, reuse and poisoning are in-place pool writes between replays. K1 never reads positions ≥ len |
| Triton in capture | The launch uses the current stream and is capturable once compiled and warmed. To verify: no host synchronization or allocation in the launcher path under capture |
| Host synchronization | The 4-D dummy mask avoids `padding_mask.all()`; the attention-implementation switch must happen outside the captured region |

The smallest controlled experiment is the proposed protocol: per-width capture of the eager K1 forward, with a **bitwise** identity gate against eager K1.

### B. K1 in the RL rollout path (not recommended now)

**Training workload** (Phase 7–8 qualified scope):
- shared-prompt groups of at most 4 rows;
- prompt ≤ 71 plus cap 32 (≤ 128 positions);
- rows of nearly equal length.

**Why paged K1 helps little here:**
- Padding waste is small (development: K1/A1 about 0.88 at w8 × 64 and about 0.92–1.07 at width 1).
- An **eager K1 step (about 21–23 ms predicted by K1-sum at these shapes; 30–35 ms measured at width 1 on the development grid) is slower than the qualified Phase 8B graph decoder (about 10–13 ms replay)** already used for training.

**Integration would also have to re-establish:**
- behavior-log-probability capture and the independent teacher;
- in-place policy-update visibility;
- stale-KV prevention across updates;
- the Phase 8C/8D training gates.

**Smallest meaningful experiment:** only after A succeeds, an opt-in K1-graph rollout backend run against the Phase 8D gates on one seed. It is not proposed now.

### Mixed prefill/decode

Deferred (section 5).

## 7. Decision

**Exactly one next bounded GPU experiment is recommended: Phase 9G, CUDA-graph capture of the K1 paged decode forward.**

| Criterion | Assessment |
| --- | --- |
| Measured bottleneck | The fixed per-step cost: 76–85% of K1 decode time |
| Headroom | Bounded at about 1.3–2× per decode step; uncertain because K1's GPU-only step time is unmeasured. The first development measurement resolves that |
| Complexity | Moderate: reuses the qualified Phase 8B graph discipline and the qualified K1 path; no new kernel |
| Numerical and lifecycle risk | Low to moderate. The gate is bitwise identity to eager K1 (same kernels), plus the Phase 9E lifecycle gates |
| RL relevance | It is the prerequisite for any K1 benefit in rollouts |
| Infrastructure learning | Graphs with dynamic paged metadata are the standard production pattern (vLLM, SGLang) |

Proposed protocol: [`phase9f/PROPOSED_PHASE_9G_GRAPH_K1_PROTOCOL.md`](phase9f/PROPOSED_PHASE_9G_GRAPH_K1_PROTOCOL.md). **Not implemented, not approved, not run.**

## 8. Files (`phase9f/`)

| File | Content |
| --- | --- |
| `PLAN.md` | Frozen evaluation plan (`a509b4d`) |
| `data.py` | Read-only data preparation: per-row reconstruction with four-way verification, development grid, prefill observations |
| `fit.py` | Five models; OLS and floor fits; step errors |
| `sim9f.py` | C0 and scheduler simulators with per-row costs (equivalence-tested against `paged_sim` and `chunked_sim`) |
| `workloads.py`, `traces.json` | 8 frozen sensitivity traces |
| `evaluate9f.py`, `results.json` | Full evaluation (48 s CPU) |
| `test_phase9f.py` | 9 CPU tests |
| `PROPOSED_PHASE_9G_GRAPH_K1_PROTOCOL.md` | The recommended next experiment (proposal) |

Phase 9E evidence, all historical backends and `main` are unchanged. GPU time used in Phase 9F: **0**.
