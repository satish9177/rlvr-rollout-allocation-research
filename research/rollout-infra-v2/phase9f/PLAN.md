# Phase 9F plan — K1 cost-model recalibration and architecture selection (frozen before any fitting)

**Status:** frozen together with the code and tests in the commit that adds this file. No cost model is fitted to
Phase 9E data before that commit; nothing below changes after results are seen.

**Approval:** a bounded CPU-only study. No GPU inference, training, Triton compilation, cloud resource, package
change, historical backend change or threshold relaxation. All outputs are simulator predictions or descriptive
statistics of committed evidence. Phase 9E's frozen decisions and evidence are read, never modified.

## A. Data (read-only)

**Formal** (`phase9e/evidence/phase9e-local-001/qualify/perf`, 24 runs):

| Kind | Runs |
| --- | --- |
| Primary | `sampled_bursty`, `sampled_steady_4` × {A1, K1} × 4 reps |
| Identical-history forced replay | 2 traces × 2 arms |
| `pressure_sampled` | 2 runs |
| `forced_uniform` | 2 runs |

**Development grid** (`phase9e/evidence/dev-0ede8e5/dev/dev.json`, section `decode`):
- 20 shapes × {A1, K1}: the median synchronized host time of a complete 28-layer decode forward.
- The exact per-row lengths are rebuilt from the frozen shape definitions in `phase9e/dev_gpu.py`.
- Pages may repeat across rows (timing only).

**Prompt costs** (K1 changes decode attention only):
- **Full B = 1 prefill:** fitted to the formal Phase 9E prefill time per iteration, `prefill_s = k · p0 + p1 · ΣP` over the k prefills of the iteration. Pooled over A1 and K1, whose prefill path is identical; per-arm fits are reported.
- **Prompt chunks:** the Phase 9D FIT9C chunk model (Phase 9C CUDA events), unchanged.

**Per-iteration residual:** `(makespan − Σ prefill − Σ decode − sleep) / iterations`, the median of the formal runs.

## B. Per-row reconstruction (data preparation, not fitting)

**Method:** for each decode iteration, decode starts at `start + prefill_s + plan_s`. Request r is a row if it has emitted `1 ≤ g < n_r` tokens by then. Its attended length is `T_r = P_r + g`.

**Each step is kept only if all of these match the record:**
- the width;
- `window = max T`;
- `kv_tokens = ΣT − w`;
- `allocated_blocks = Σ ceil(T / 16)`.

**Per run:** `Σ tokens = output_tokens`. Excluded steps are counted and reported.

**Features** per step:
- w (rows);
- S = ΣT (live KV tokens attended);
- M = max T;
- N = Σ ceil(T / 16) (physical pages K1 reads per KV head per layer);
- W = w · M (padded positions A1 attends);
- heterogeneity W − S.

**Gather bytes** from Phase 9E are reported only as cumulative **logical materialization volume**; physical memory traffic was never measured.

## C. Models (five; small and interpretable)

d is the host decode-step time (synchronized).

| Model | Arm | Form |
| --- | --- | --- |
| `A1-pad` | A1 | d = a + b·w + c·W |
| `A1-floor` | A1 | d = max(h, a + b·w + c·W) |
| `K1-sum` | K1 | d = a + b·w + c·S |
| `K1-pages` | K1 | d = a + b·w + c·N |
| `K1-floor` | K1 | d = max(h, a + b·w + c·S) |

**Fitting:**
- Ordinary least squares by normal equations (pure Python).
- Floor models: grid over h from 10 to 40 ms in 0.25 ms steps; for each h, Gauss–Newton on (a, b, c) from the OLS start; keep the minimum squared error.
- Coefficients are reported with the caveat that w, S, N, M and W are correlated. **No coefficient is claimed as an independently identified causal cost.**

**Selection** (per arm, frozen): the lowest median held-out step MAPE over the H2 folds.
- Models within 1 percentage point count as tied; ties go to the simpler model (order: sum/pad < pages < floor).

## D. Predictive checks (grouped; never random step splits)

**Holdouts:**

| Holdout | Fit on | Test on |
| --- | --- | --- |
| **H1** dev → formal | The 20 development shapes (per arm) | Every reconstructed formal step of that arm |
| **H2** workload family | Three families' formal steps | The held-out family. Families: bursty (primary + forced), steady_4 (primary + forced), pressure, uniform |
| **H3** repetition | Primary reps 0–1 | Primary reps 2–3 (in-distribution; reported separately) |
| **In-sample** | All formal steps | Reported only as in-sample, never as validation |

**Step metrics:** MAE (ms), MAPE, mean signed error, p90 absolute error.

**Workload checks:** each formal workload is simulated with:
- H2 costs (never fitted on that family);
- H1 costs;
- in-sample costs (labelled in-sample);
- the original CP1 / FIT9C padded C0 and the Phase 9D C0-varlen control, for comparison.

Measured values are medians over repetitions. Compared quantities:
- makespan, throughput;
- TTFT p95/p99, ITL p50/p99, e2e p95;
- decode-step count, mean concurrency;
- requests decoding at the `sampled_bursty` burst boundaries (5 s, 10 s);
- predicted vs measured K1/A1 ratios for E1–E4.

**Reliability rule (frozen):** the recalibrated model is "reliable for ranking" only if, with H2 costs, on both primary traces and both arms:
- makespan error ≤ 10%;
- every predicted K1/A1 ratio for throughput and p95 e2e is within ±0.10 of measured.

Otherwise every ranking derived from it is labelled weak.

## E. Simulator (`phase9f/sim9f.py`)

**C0** (the unchanged Phase 9B reservation scheduler, 256 × 16 blocks, 32 rows):
- a loop identical to `phase9b/paged_sim.simulate`;
- per-row decode costs and the prefill model.

**Chunked and packed schedules:**
- the unchanged `phase9c/chunked.ChunkedScheduler` (C1 whole; C2 chunked 128; C3 chunked 64);
- `phase9d/packed.PackedScheduler` (D1);
- per-row decode costs, prefill and chunk item costs, separate forwards, and the residual per iteration.

**Equivalence tests:** with a width/window cost, the loops reproduce `paged_sim` and `chunked_sim` exactly.

## F. Prefill-scheduling re-evaluation (Stage 4; diagnostic, not a search)

**Arms:**
- **C0-K1** (baseline);
- C0-A1 (context);
- C1, C2, C3, D1, all with K1 decode costs.

**K1 costs:** the selected K1 model refitted on all formal steps (stated as such).

**Traces:**
- the 4 historical;
- the 8 Phase 9D synthetic traces (frozen);
- **8 new sensitivity traces** in `phase9f/traces.json` (generated by `workloads.py` with fixed seeds, frozen here):

| Trace | Definition |
| --- | --- |
| `rate_1_5`, `rate_2_0`, `rate_2_5`, `rate_3_0` | 48 requests from the 24 sampled prompts (cycled; Phase 9B realized lengths), Poisson 1.5 / 2.0 / 2.5 / 3.0 req/s, around K1's measured service capacity (about 2.4 req/s: 214 tok/s ÷ 91 tokens per request on steady_4) |
| `burst_gap_3`, `burst_gap_4`, `burst_gap_6`, `burst_gap_8` | The `sampled_bursty` requests in 3 bursts of 8, spaced 3 / 4 / 6 / 8 s (historical: 5 s) |

**Targets:** Phase 9C P1–P4, now relative to C0-K1. The historical Phase 9C NO-GO is not reopened.

## G. Mixed-forward feasibility (Stage 5)

**κ sweep** against C0-K1:
- A mixed iteration costs `K1_step(rows) + κ · Σ separate item costs`. Prompt-only iterations pay the full item costs.
- Schedules: C2 and D1.
- κ = 0, 0.05, …, 1.

**Reported:**
- the largest κ with P1–P4 passing on both primary traces (and for every κ below it);
- the absolute budget κ · median item cost (ms per mixed iteration).

**Scenarios**, an increment Δ over the K1 step for the iteration's prompt items. c = chunk tokens; terms from FIT9C:

| Scenario | Δ |
| --- | --- |
| **M-cons** | 0.5·chunk_base + τ_prefill·c + 1.5·attn_p + 3.5 ms (metadata and dispatch) |
| **M-int** | 0.25·chunk_base + τ_chunk·c + attn_p + 1.25 ms |
| **M-opt** (bound) | max(0, 0.93·τ_chunk·c + attn_p − 0.3·h_K1) + 0.3 ms |

M-opt assumes prompt GPU work hides under 30% of K1's host floor. It is never a prediction.

Each scenario's effective κ and P1–P4 outcome are reported. Uncertainty in register pressure, occupancy, KV writes, sampling and delivery is stated, not modelled. A pass under M-opt alone is never a recommendation.

## H. Alternatives and decision

**Alternative A** (K1 + CUDA graphs): headroom is bounded using measured quantities:
- the K1 step and its fitted host floor;
- Phase 8B replay GPU time.

Graph compatibility is reviewed: dynamic tables and lengths, static addresses, metadata updates, variable widths, cache lifecycle, Triton launches inside capture.

**Alternative B** (K1 in the RL rollout path): reviewed against the Phase 7/8 qualified training path. Workload shapes, padded waste, policy updates, capture, teacher, stale KV and memory are covered.

**Mixed prefill/decode:** from G.

**Decision:** exactly one next bounded GPU experiment is recommended. The criteria are measured bottlenecks, predicted headroom with uncertainty, engineering complexity, numerical and lifecycle risk, relevance to RL post-training, and relevance to learning infrastructure. If mixed execution needs bound-only assumptions, it is deferred. A protocol is proposed and nothing is run.
