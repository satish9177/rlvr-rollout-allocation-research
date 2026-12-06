# Phase 9E protocol — native varlen, block-table-aware decode attention (K1 vs A1)

**Status: PROPOSED FREEZE — awaiting approval checkpoint 2. No formal validation or timed comparison has run.**

**History:**
- **Base:** `75e95ff`; Phase 9D closed.
- **Checkpoint 1:** approved and completed. It covered the architecture review, the K1 kernel, the FP64 oracle, CPU tests, development GPU work (325 s) and this protocol.
- **Checkpoint 2:** formal qualification and timed comparison. Needs separate explicit approval.

**One open decision for checkpoint 2:** the V1 gate (section E). Everything else below is frozen as written once approved.

## A. Fixed substrate (all arms)

**Model:**
- Qwen3-0.6B FP32; TF32 off (`torch.backends.cuda.matmul.allow_tf32 = False`, cudnn likewise; asserted in every report).
- The frozen Phase 6B v024 adapter (receipt and checksum verified), pinned model and tokenizer.

**Engine:**
- Unchanged Phase 9B reservation scheduler: 256 blocks × 16 tokens (0.875 GiB physical KV), `max_active` 32.
- Historical B = 1 full prefill and its K/V transfer.
- Historical projections, q/k norms, rotary embeddings, MLP and output projection.
- Per-request generators; actual behavior-probability capture.

**Software:** torch 2.8.0+cu128, transformers 4.57.1, Triton 3.4.0 (`CC` set to the Phase 3 sysroot gcc). No package, driver or limit change.

**Source:** from the archive of the commit that adds the final version of this file (Git-blob verified). Historical backends unmodified.

## B. Arms

| Arm | Decode attention | Role |
| --- | --- | --- |
| **A1** | Phase 9B `PagedEngine` unchanged: gather into a padded window, `repeat_kv`, masked SDPA | Control |
| **K1** | `phase9e/varlen_engine.VarlenEngine(kernel='k1')`: the same engine with the same cache write; the decode attention call routed to `varlen.k1_attention` | **Primary candidate** |
| **K0** | Same engine, decode attention as unpadded gather + PyTorch jagged SDPA (FP32), with physical KV-head repetition: `enable_gqa` is unsupported for nested tensors on this torch | Diagnostic only; after all mandatory and diagnostic runs, budget permitting |

**Only K1 vs A1 is confirmatory.**

**K1 launch configuration (frozen):**
- Triton kernel `_varlen_decode_kernel`; grid `(rows, kv_heads)` = (≤ 32, 8); `num_warps = 4`, `num_stages = 1`.
- Page tile 16; GROUP = 2 query heads per program; head_dim 128; FP32 throughout.
- No `tl.dot`. Development PTX for sm_120a: 0 `mma`, 0 `tf32` instructions.
- No split-KV, autotuning, CUDA graphs or fusion.
- Fresh Triton cache per run directory; compilation happens in the warmup.

## C. Validation workloads (formal)

**Sets:**
- Phase 9A validation requests (16; staggered: two arrivals every three iterations; 4 rows).
- Phase 9C boundary requests (12; prompts 63–257 tokens, each alone 40 iterations apart, cap 24).

**Serial references:** `phase9c/references.json`, keyed by full identity and reused (identity unchanged).
- Two sampled references are recomputed and must match bitwise.
- Serial replays of each realized history are computed in-process.

**Runs (K1):**
- boundary sampled;
- staggered sampled, with the V1 probe;
- staggered greedy;
- staggered replay;
- staggered poisoned (every pool position 1e3 at start, every freed block 1e3 on release);
- cancellation: the last staggered request cancelled at iteration 2 (queued), the first at iteration 6 (decoding);
- capacity: a 9-block request in an 8-block pool, and duplicate-identity refusal.

## D. Gates (formal; any failure means BLOCKED and no timed run)

| Gate | Requirement |
| --- | --- |
| **V1** attention output | See section E |
| N1 capture | Actual capture max and mean ≤ 1e-5 |
| N2 teacher | Independent singleton teacher max and mean ≤ 1e-4 |
| N3 identical history | Chosen-token error ≤ 1e-4 and TV ≤ 1e-4 for every row (sampled and greedy) |
| N4 first token | **Bitwise** historical serial for every row (unchanged full prefill) |
| N4 random stream | Every sampled divergence reconstructed on that request's own generator (serial and batched). Sampled divergences are governed by this rule, **not** by the greedy near-tie rule |
| N5 greedy | Greedy divergences only under the historical near-tie rule (serial top-2 gap ≤ 1e-4; both tokens are the serial top-2) |
| N6 lifecycle | Queued cancellation emits 0 tokens; decoding cancellation keeps a prefix of the uncancelled run; others finish; 9-block request rejected from the 8-block pool; duplicate refused; adapter checksum unchanged |
| B1/B2 | 0 ownership, conservation or ledger violations; all blocks free at the end of every run |
| B3 | Replay bitwise and poisoned run bitwise (tokens, behavior and phase-1 log-probabilities, statuses) |
| B6 | Zero live-KV relocation |
| References | Spot check bitwise |
| K1 path | 0 gather bytes in every K1 run |
| N7 | Peak reserved under the 5.17 GiB cap |

## E. V1 — per-layer attention-output gate (decision required at checkpoint 2)

**Rule** (as suggested; applied per (row, query head), never pooled across rows or heads):

```
max_abs_error(row, head) <= 1e-6 + 1e-5 * max_abs_reference(row, head)
```

**Reported alongside:** maximum absolute, relative and RMS errors, and per-head maxima.

**Proposed (recommended), Option A:**
- **Gated:** K1 against the independent FP64 oracle (`phase9e/oracle.py`) on every 4th decode step of every one of the 28 layers in the staggered validation run.
- **Reported, not gated:** K1 vs A1 on every decode attention call; A1 vs FP64 on the oracle calls; the count of calls where K1 is closer to FP64 than A1.

**Option B:** additionally gate K1 vs A1 under the same rule.

**Why A — development evidence, all preserved:**
- The first smoke defined V1 as K1 vs A1 and was **BLOCKED** by it: 2 of 1,400 calls over the bound, worst 1.042, both in layer 26.
- The attribution run checked every call three ways:

  | Comparison | Worst (fraction of bound) | Median | Calls over the bound |
  |---|---|---|---|
  | K1 vs FP64 | 0.55 | 0.13 | 0 |
  | A1 vs FP64 | 1.01 | 0.26 | 1 |

- K1 is closer to FP64 than A1 in 1,358 of 1,400 calls.
- In both K1-vs-A1 exceedances, A1's FP64 error (2.8–3.3e-5) is 3–4× K1's (8.7e-6).
- A K1-vs-A1 gate at the FP64 tolerance therefore charges A1's own FP32 error to K1, and would likely block a correct kernel.

Choosing B keeps that risk knowingly. The synthetic suite (section I) and the full-model gates N1–N5 apply in both options.

## F. Performance plan (formal)

**Warmup:** one unmeasured warmup per arm (two short forced-length requests). K1 compiles here (about 1.3 s, recorded).

**Primary:** `sampled_bursty` and `sampled_steady_4` (24 requests each; frozen Phase 9A arrivals and caps; sampled).
- 4 repetitions × an A1/K1 pair. The traces alternate which runs first.
- Within each trace, the pair order alternates A1-first / K1-first, so each trace gets two of each:

| Rep | Order |
| --- | --- |
| 0 | bursty A1, K1; steady_4 K1, A1 |
| 1 | steady_4 A1, K1; bursty K1, A1 |
| 2 | bursty A1, K1; steady_4 K1, A1 |
| 3 | steady_4 A1, K1; bursty K1, A1 |

**Diagnostics** (in this order, budget permitting, never decision evidence):
1. **Identical-history forced replay:** both arms replay A1 rep 0's realized tokens per primary trace (bursty A1 first, steady_4 K1 first), with the original caps. This isolates the kernel when sampled trajectories differ.
2. `pressure_sampled` (K1, A1).
3. `forced_uniform`, uniform-length (A1, K1).
4. K0: its reduced validation (staggered sampled set: V1 vs FP64, N1–N4, ledger, replay, poisoning), then one run per primary trace if it passes.

**Measurement rules:**
- **Timed runs are uninstrumented:** no probes, no CUDA events.
- Each run builds a fresh engine.
- Wall clock is `perf_counter`; token timestamps are taken at the sampling synchronization.
- Metrics come from `phase9a/simulator.summarize`: TTFT, ITL (pooled gaps), e2e and realized output tokens/s. Peak reserved memory is recorded per run.

**Workload accounting** (reported):
- per pair, the fraction of requests with identical generated tokens and the output-token ratio;
- if trajectories diverge, performance differences are not attributed solely to the kernel, and the forced replay is the kernel-isolating diagnostic.

**Cooling and thermal safeguards** (symmetric):
- Before every timed run of every arm, wait until the GPU is ≤ **70 °C**, at most **60 s**.
- Before each GPU process (outside it), the runner cools to ≤ 60 °C, at most 180 s.
- Thermal stop at **88 °C**; AC checked before every run.
- Temperature, power, SM clock and clocks-event reasons are recorded before and after every run, plus a 200 ms `board.csv`.
- Development cooling curve: 82 → 66 °C in 4 s, 60 °C in about 30 s.
- No power or temperature limit is changed.

**Stop rule:** before each run, the remaining budget must cover the frozen estimate plus the 60 s cooling allowance.

| Run | Estimate |
| --- | --- |
| Primary | 25 s |
| Forced | 25 s |
| Pressure | 20 s |
| Uniform | 20 s |
| K0 validation | 120 s (no cooling allowance) |
| K0 run | 75 s |

- Primary runs go first. Skipped runs are recorded.
- A missing primary pair means INCOMPLETE.

## G. Decision (K1 vs A1, both primary traces; median of the 4 paired ratios, rep k vs rep k)

| Criterion | Requirement |
| --- | --- |
| E1 | Throughput (realized output tokens/s) ≥ 1.05 |
| E2 | p95 end-to-end latency ≤ 0.95 |
| E3 | p99 ITL ≤ 1.05 |
| E4 | p95 TTFT ≤ 1.05, **or** median paired absolute p95 TTFT increase ≤ 50 ms |
| E5 | Peak reserved ≤ 1.05, and every run under 5.17 GiB |

E3 and E4 **permit small ITL and TTFT regressions**; they are not zero-regression criteria.

**Outcomes:**

| Outcome | Condition |
| --- | --- |
| **GO** | All gates and all criteria pass on both traces |
| **NO-GO** | Any criterion fails |
| **BLOCKED** | Any gate fails |
| **INCOMPLETE** | A primary pair is missing |

The analysis is `phase9e/analyze_varlen.py` (exit 0 GO, 54 NO-GO, 55 INCOMPLETE, 53 BLOCKED). Nothing changes after formal results are seen.

## H. Budget

The Phase 9E cap is 30 GPU minutes in total.
- Development used **325 s** (ledger: `gpu_budget.json`); remaining 1,475 s.
- **Proposed formal process:** hard timeout and stop-rule budget **1,400 s** (75 s margin).

| Item | Expected |
| --- | --- |
| Validation | About 3–4 min |
| 16 primary runs plus cooling | About 6–7 min |
| Diagnostics | About 2–3 min |
| K0 | About 3–4 min |

Local RTX 5050 on AC only, one GPU process.

Excluded: query length > 1, mixed prefill/decode, scheduler changes, CUDA graphs, FlexAttention, split-KV, autotuning, package upgrades, paid resources, HF Jobs, Qualia, RL training, and changes to main or any historical backend.

## I. Checkpoint-1 evidence

See [`CHECKPOINT_1.md`](CHECKPOINT_1.md): development only, never decision evidence.
