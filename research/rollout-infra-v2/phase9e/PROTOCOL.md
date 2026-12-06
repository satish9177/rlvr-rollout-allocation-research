# Phase 9E protocol — native varlen, block-table-aware decode attention (K1 vs A1)

**Status: FROZEN for formal execution (checkpoint 2 approved by Satish).** This file and the code of the commit that
adds this version are the formal source; the archive is verified against that commit's Git blobs.

**History:**
- **Base:** `75e95ff`; Phase 9D closed.
- **Checkpoint 1:** approved and completed. It covered the architecture review, the K1 kernel, the FP64 oracle, CPU tests, development GPU work (325 s) and this protocol.
- **Checkpoint 2:** approved, with three decisions:
  1. **V1 Option A**: the independent FP64 oracle is the gated reference.
  2. **K0 omitted** from the formal GPU campaign. Its implementation, CPU tests and development evidence are kept.
  3. **Enforcement corrections** to the harness before the freeze (section J). No numerical or performance tolerance changed.

**Reference-contract change, stated explicitly:**
- The development V1 gate was first defined as K1 vs A1, and the first smoke was **BLOCKED** by it.
- After the attribution evidence (A1's own FP32 error; `CHECKPOINT_1.md` section 4), the gated reference was changed to the FP64 oracle, **before any formal execution**.
- The development history is not an uninterrupted pass. The BLOCKED smoke, the attribution run and the later smoke are all preserved in `evidence/`.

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
| **K0** | Unpadded gather + PyTorch jagged SDPA (FP32) with physical KV-head repetition (`enable_gqa` unsupported for nested tensors on this torch) | **Omitted from the formal campaign** (checkpoint-2 decision). Implementation, CPU tests and development evidence are kept; the harness runs it only with `--k0`, which the formal run does not pass |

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

## E. V1 — per-layer attention-output gate (**Option A approved**)

**Rule** (as suggested; applied per (row, query head), never pooled across rows or heads):

```
max_abs_error(row, head) <= 1e-6 + 1e-5 * max_abs_reference(row, head)
```

**Reported alongside:** maximum absolute, relative and RMS errors, and per-head maxima.

**Approved, Option A:**
- **Gated:** K1 against the independent FP64 oracle (`phase9e/oracle.py`) on every 4th decode step (steps 0, 4, 8, …) of every one of the 28 layers in the staggered validation run, with at least one oracle call.
- **Reported, not gated:** K1 vs A1 on every decode attention call; A1 vs FP64 on the oracle calls; the count of calls where K1 is closer to FP64 than A1; per-head maxima.

**Option B** (also gating K1 vs A1) was not chosen. **Development evidence for the choice, all preserved:**
- The first smoke defined V1 as K1 vs A1 and was **BLOCKED** by it: 2 of 1,400 calls over the bound, worst 1.042, both in layer 26.
- The attribution run checked every call three ways:

  | Comparison | Worst (fraction of bound) | Median | Calls over the bound |
  |---|---|---|---|
  | K1 vs FP64 | 0.55 | 0.13 | 0 |
  | A1 vs FP64 | 1.01 | 0.26 | 1 |

- K1 is closer to FP64 than A1 in 1,358 of 1,400 calls.
- In both K1-vs-A1 exceedances, A1's FP64 error (2.8–3.3e-5) is 3–4× K1's (8.7e-6).
- A K1-vs-A1 gate at the FP64 tolerance therefore charges A1's own FP32 error to K1, and would likely block a correct kernel.

The full-model gates N1–N7 are unchanged. FP32 execution is never described as bitwise mathematically equivalent to FP64 or to A1.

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
K0 is not run.

**Measurement rules:**
- **Timed runs are uninstrumented:** no probes, no CUDA events.
- Each run builds a fresh engine.
- Wall clock is `perf_counter`; token timestamps are taken at the sampling synchronization.
- Metrics come from `phase9a/simulator.summarize`: TTFT, ITL (pooled gaps), e2e and realized output tokens/s. Peak reserved memory is recorded per run.

**Workload accounting** (reported):
- per pair, the fraction of requests with identical generated tokens and the output-token ratio;
- if trajectories diverge, performance differences are not attributed solely to the kernel, and the forced replay is the kernel-isolating diagnostic.

**Cooling and thermal safeguards** (symmetric; enforced):
- **Before every timed run** of every arm, wait until a *valid* reading is ≤ **70 °C**, at most **60 s**. If it is not reached, or telemetry is unavailable, the campaign stops; missing primary pairs make it INCOMPLETE.
- **Before the GPU process** (outside it), the runner requires ≤ 60 °C within 180 s; otherwise the process is not started.
- **Unavailable telemetry is never read as 0 °C.**
- **External watchdog** (`run_local.sh`, a separate process polling once a second; it never instruments a model forward). On **≥ 88 °C**, AC loss, or 3 consecutive telemetry failures it writes the stop file and sends SIGTERM to the GPU process. The harness also checks the stop file and AC before every run.
- Completed runs are written as each ends, so evidence survives a stop.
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

- Primary runs go first. Skipped runs are recorded.
- A missing primary pair means INCOMPLETE.

**Timed-run integrity** (every run; a failure in a mandatory run stops the campaign and makes it BLOCKED):
- every expected request present and finished;
- token accounting: tokens equal timestamps, 1 ≤ tokens ≤ cap, and the totals agree; forced replays reproduce the forced tokens;
- 0 ownership, conservation or ledger violations; all 256 blocks free at the end;
- capture error ≤ 1e-5;
- 0 gather bytes for K1;
- peak reserved ≤ the 5.17 GiB cap.

**Before perf:** validation must pass with its own peak reserved under the cap and the adapter checksum unchanged.

**At the end:** campaign memory gate and adapter checksum.

**Also recorded per run:** decode-step latency (median, p95, mean), prefill and decode time, forward counts (decode steps, prefills), mean live concurrency, gather bytes.
- Attention-only time is not measured in timed runs (they are uninstrumented). Its scale comes from the development microbenchmarks.

## G. Decision (K1 vs A1, both primary traces; median of the 4 paired ratios, rep k vs rep k)

| Criterion | Requirement |
| --- | --- |
| E1 | Throughput (realized output tokens/s) ≥ 1.05 |
| E2 | p95 end-to-end latency ≤ 0.95 |
| E3 | p99 ITL ≤ 1.05 |
| E4 | p95 TTFT ≤ 1.05, **or** median paired absolute p95 TTFT increase ≤ 50 ms |
| E5 | Peak reserved ≤ 1.05, and every run under 5.17 GiB |

E3 and E4 **permit small ITL and TTFT regressions**; they are not zero-regression criteria.

**Outcomes** (precedence BLOCKED > INCOMPLETE > NO-GO > GO; `analyze_varlen.evaluate`):

| Outcome | Condition |
| --- | --- |
| **BLOCKED** | A validation gate, the validation memory or adapter check, the campaign memory gate or adapter check, or any mandatory run's integrity fails or is missing |
| **INCOMPLETE** | Validation not completed, the final verifications missing (process stopped), or a primary pair missing |
| **NO-GO** | Any E1–E5 criterion fails on either trace |
| **GO** | Only when all of the above hold and every criterion passes on both traces |

Diagnostic runs never change the outcome; their integrity is reported.

The analysis is `phase9e/analyze_varlen.py` (exit 0 GO, 54 NO-GO, 55 INCOMPLETE, 53 BLOCKED). Nothing changes after formal results are seen.

## H. Budget

The Phase 9E cap is 30 GPU minutes in total.
- Development used **325 s** (ledger: `gpu_budget.json`); remaining 1,475 s.
- **Formal process:** hard wall limit **1,400 s** including the 10 s kill grace (`timeout 1390 --kill-after=10`). The in-process stop-rule budget is 1,375 s.
- In-process cooling waits count against it; the pre-launch cooldown happens with no GPU process alive and is reported separately.
- Worst case total: 325 + 1,400 = 1,725 s ≤ 1,800 s.

| Item | Expected |
| --- | --- |
| Validation | About 3–4 min |
| 16 primary runs plus cooling | About 6–7 min |
| Diagnostics | About 2–3 min |

Local RTX 5050 on AC only, one GPU process.

Excluded: query length > 1, mixed prefill/decode, scheduler changes, CUDA graphs, FlexAttention, split-KV, autotuning, package upgrades, paid resources, HF Jobs, Qualia, RL training, and changes to main or any historical backend.

## I. Checkpoint-1 evidence

See [`CHECKPOINT_1.md`](CHECKPOINT_1.md): development only, never decision evidence.

## J. Enforcement corrections made before the freeze (checkpoint 2; no tolerance changed)

| Area | Before | Now |
| --- | --- | --- |
| Pre-run cooling | Waited up to 60 s, then ran regardless | Must reach ≤ 70 °C on a valid reading, else stop |
| Telemetry | A missing reading could count as 0 °C | Missing is None; never counts as cool; fails safe |
| 88 °C stop | Checked only between runs | External watchdog terminates the process at any time; stop file checked between runs |
| AC | Checked before each run | Also monitored continuously by the watchdog |
| Pre-process cooling | Waited, then launched regardless | Launch refused unless ≤ 60 °C within 180 s |
| Timed-run correctness | Lifecycle violations only | Full integrity record (section F); a failure stops the campaign as BLOCKED |
| Validation memory and adapter | Checked only at the end | Required before perf |
| Analyzer | Could report GO on ratios alone | GO only if every integrity condition holds; strict precedence |
| Timeout grace | 10 s kill grace outside the budget | Inside the 1,400 s limit |

`test_phase9e.py` covers cooling, telemetry loss, the stop file, every integrity failure, failed receipts, missing pairs, memory and adapter failures, unfinished campaigns, outcome precedence and diagnostic isolation (27 CPU tests).
