# Phase 9C protocol — chunked prefill and decode-first scheduling

**Status: PROPOSED FREEZE — awaiting approval checkpoint 2. No formal validation or timed measurement has run.**

**Base:** `77c7638` on `research/v2-rollout-infra`. The Phase 9A and 9B conclusions are final and are not reopened.

**Approval history:**
- The amended protocol (eight review amendments, P3 alternative of 150 ms, the multi-chunk first-token contract) was approved for **checkpoint 1**: implementation, CPU tests, bounded development smoke, GPU calibration, serial references, simulator predictions.
- **Checkpoint 2** (this freeze, then formal GPU qualification and the timed comparison) needs separate explicit approval.

## A. Fixed substrate (all arms)

- Qwen3-0.6B FP32, the frozen Phase 6B seed-84121 v024 adapter, pinned model and tokenizer.
- 256 blocks of 16 tokens: a 0.875 GiB KV pool.
- A1 gather attention; reservation admission only; `max_active` 32.
- Per-request generators and actual behavior-probability capture.
- New code lives in [`phase9c/`](.). Phase 9B and every earlier backend are unmodified.

## B. Arms

| Arm | Code | Scheduling | Prompt execution |
| --- | --- | --- | --- |
| **C0** | `phase9b/paged_engine.py` (unchanged) | Phase 9B: prefill-first, admits every admissible request each iteration | Historical B = 1 full prefill |
| **C1** | `chunked_engine.py`, mode `whole` | Decode-first; at most one whole FIFO prompt per iteration, any length | Historical B = 1 full prefill |
| **C2** (primary) | mode `chunked`, budget 128 | Decode-first chunked | Full prefill if the prompt fits the allowance, else chunks |
| **C3** (secondary) | mode `chunked`, budget 64 | As C2 | As C2 |

**Comparisons:**
- C0 → C1: decode-first ordering plus admission throttling.
- C1 → C2: chunking under a token budget.

C1 and C3 are reported separately and never substitute for C2.

## C. Scheduler semantics (`chunked.py`, shared by the simulator and the engine)

**Iteration order:** arrivals → cancellations → one decode token per decoding request → at most one prompt-work item → emissions.

**Prompt allowance (C2, C3):**
- `allowance = budget − decoding rows`, or the whole budget when nothing decoded.
- A partially prefilled request continues with `chunk = min(remaining, allowance)`.
- Otherwise the FIFO head is admitted:
  - if its whole prompt fits the allowance, it gets the **historical full prefill**;
  - if not, it becomes the single prefilling request and its first chunk is `allowance` tokens.
- A budget greater than `max_active` is enforced, so prompt work always progresses.

**Admission:**
- A row must be free: decoding + prefilling < 32.
- Free reservation must cover blocks(P + cap − 1).
- The whole-life reservation is held from the first prompt work, and all prompt blocks are allocated then.
- Requests with blocks(P + cap − 1) > 256 are rejected at arrival. FIFO, no skipping. No preemption.

**Ledger:**
- Non-final chunks emit nothing and touch no generator.
- The first token is sampled from the final prompt work's logits; then g = 1 and L = P.
- Decoding requests satisfy L = P + g − 1. This is audited every iteration with ownership, conservation, the reservation bound, the single-prefill rule and `max_active`.

**Chunk forward:** B = 1, query length c at absolute positions [s, s + c).
- Each layer writes the chunk's K/V into the request's blocks.
- It gathers [0, s + c) and applies a causal [1, 1, c, s + c] mask.
- Decode and prefill stay separate eager forwards. Decode steps are bit-for-bit the Phase 9B operations.

## D. Validation workload (frozen)

- **Phase 9A validation requests** (16; caps 24 and 48): staggered iteration arrivals, so requests join during decoding and the allowance varies.
- **Boundary requests** ([`validation.json`](validation.json), 12; cap 24, namespace `phase9c-validation`):
  - prompts of exactly 63/64/65 (C3 allowance), 127/128/129 (C2 allowance), 143/144/145 (9-block boundary) and 255/256/257 tokens (multi-chunk across a 16-block boundary);
  - each arrives alone, 40 iterations apart, so routing sits exactly at the boundary.
- **Serial references** ([`references.json`](references.json)): 28 sampled (`reference.draw`) and 28 greedy references.
  - Generated once at checkpoint 1.
  - Keyed by the SHA-256 of their full identity: model digest, adapter receipt, prompt-token hash, seed, cap, sampling configuration, reference function, Transformers and torch versions.
  - The formal run recomputes two sampled references and requires them bitwise.
  - Serial replays of each generated history are computed once per (prompt, history) inside the formal process. A reference is never reused for a different history.

## E. Numerical and lifecycle gates (formal, before any timed run)

| Gate | Requirement |
| --- | --- |
| N1 | Capture ≤ 1e-5 |
| N2 | Singleton teacher ≤ 1e-4 |
| N3 | Identical history over the whole response: chosen ≤ 1e-4, TV ≤ 1e-4 (all arms, sampled and greedy) |
| N4 random stream | Every divergence reconstructed on the request's own stream |
| N4 first token, full prefill (C0, C1, single-shot prompts in C2/C3) | **Bitwise** serial |
| N4 first token, multi-chunk prompts (**amended contract**) | First-step chosen ≤ 1e-4 and TV ≤ 1e-4; divergences attributed |
| N5 | Greedy near-tie rule (all arms) |
| N6 | Cancellation (mid-prefill request cancelled with 0 tokens after it started chunking; a queued and a decoding request; prefixes of the uncancelled run; others finished); a 9-block request rejected from an 8-block pool; duplicate refusal; policy unchanged |
| L | Generator untouched until the first sample |
| B1/B2 + ledger | 0 audit violations; all blocks free at the end of every run |
| B3 | Replay bitwise and poisoning bitwise (every position 1e3 at start, which covers future and not-yet-written active-block positions; every freed block 1e3 on release; reused blocks) for C2 and C3 |
| B6 | Zero relocation |
| Reference spot check | Bitwise |
| Coverage | The chunked path was exercised |
| N7 | Memory under the cap |
| B4, B5 | **Not applicable**: C0 *is* the 9B engine, and there is no preemption |

**Diagnostics, not gated:** per-layer max |Δ| between chunked and full-prefill K/V for every multi-chunk boundary prompt.

**Any failure is BLOCKED, and no timed run starts.**

## F. Performance plan (formal)

**Primary traces:** `sampled_bursty` and `sampled_steady_4`, 4 repetitions per arm, in the Williams order below. The traces alternate which runs first in each repetition.

| Rep | Order |
| --- | --- |
| 1 | C0, C1, C3, C2 |
| 2 | C1, C2, C0, C3 |
| 3 | C2, C3, C1, C0 |
| 4 | C3, C0, C2, C1 |

**Then:**
- 3 instrumented attribution runs on `sampled_steady_4` (C0, C2, C3), excluded from decisions. C0 records gather events; C2 and C3 record CUDA events around every decode and prompt-work item, read afterwards.
- Secondary traces, budget permitting: `sampled_steady_1` and `pressure_sampled`, one run per arm.

**Measurement rules:**
- Every timed run is **uninstrumented**.
- Token timestamps are host times at the sampling synchronization in every arm.
- Each run builds its own engine after one unmeasured warmup per arm.
- AC is checked before every run.

**Recorded and reported:**
- TTFT, ITL and end-to-end latency at p50, p95 and p99 (pooled gaps), plus per-request p99 gaps;
- throughput and requests/s; queue delay; partial-prefill duration; prompt-work items;
- prefill interruptions per request; live concurrency;
- slow-gap attribution (prompt work, wider decode, other);
- memory, board readings, every repetition and its spread.

**Stop rule:** before each run, compare the remaining budget with a frozen conservative estimate:

| Run | Estimate |
| --- | --- |
| Primary | 25 s |
| Instrumented | 25 s |
| `sampled_steady_1` | 40 s |
| `pressure_sampled` | 30 s |

Primary runs go first. Every skipped run is recorded with its reason. A missing primary pair means INCOMPLETE.

## G. Frozen decision (C2 vs C0, BOTH primary traces)

Each metric is the median of the 4 paired ratios (rep k vs rep k, same trace).

| Criterion | Requirement |
| --- | --- |
| P1 | p99 ITL (pooled gaps) ≤ 0.80 |
| P2 | Throughput ≥ 0.95 |
| P3 | p95 TTFT ≤ 1.20, **or** a median paired absolute p95 TTFT increase ≤ 150 ms (an engineering allowance, not a production SLO) |
| P4 | p95 end-to-end ≤ 1.05 |
| P5 | Peak reserved ≤ 1.05, and every run under 5.17 GiB |

**Outcomes:**

| Outcome | Condition |
| --- | --- |
| **GO** | All criteria and all gates pass |
| **NO-GO** | Any criterion fails |
| **BLOCKED** | A gate fails |
| **INCOMPLETE** | A mandatory primary pair is missing |

ITL improvement alone is never a GO. Nothing changes after formal results are seen, and the Phase 9B performance NO-GO is not reversed by any outcome here.

## H. Budget

The cap is **30 GPU minutes in total**, development included.
- Checkpoint 1's use is recorded in [`gpu_budget.json`](gpu_budget.json).
- The formal process receives the remainder minus a 1-minute margin, both as its timeout and as its stop-rule budget.
- Only the local RTX 5050 on AC is used, with one GPU process.

Excluded: CUDA graphs, native paged attention, FlexAttention, Triton, prefix caching, speculative decoding, package upgrades, paid resources and RL training.

## I. Checkpoint-1 results (development; not decision evidence)

### CPU

`test_phase9c.py` has 15 tests, all passing; the Phase 9B, 9A, 8B and 7A suites also pass.

| Area | What is tested |
| --- | --- |
| Chunk sequence | Exact sequence and ledger |
| Allowance routing | Boundaries of allowance − 1, allowance and allowance + 1 |
| Allowance | Shrinks with decoding rows; the budget is never exceeded |
| C1 | One whole prompt per iteration, FIFO |
| Blocks | Allocation at 15–17 and 31–33 tokens, and growth past the prompt |
| Cancellation | During partial prefill |
| Random traces | 30 traces × 3 modes: progress, ownership, release, exact token counts, rejection |
| Determinism | Repeat runs identical |
| Config guard | A budget no greater than `max_active` is refused |
| Tiny Qwen3 engine | C1 matches C0 and serial (first logits bitwise); C2 chunked prompts give the serial tokens with logits within 1e-5; chunked K/V match full prefill; poisoned blocks and future positions bitwise; cancellation mid-prefill; **engine and simulator events identical** for C1 and for budgets 6 and 9 |

### GPU (all on AC at 70 W; 206 s in total, ledger in [`gpu_budget.json`](gpu_budget.json))

**`cp1-refs-calib-f2e35e9` (63 s):**
- 56 serial references generated in 44.5 s ([`references.json`](references.json)).
- Calibration took 9.9 s. Fit residuals are within ±5 ms.

| Operation | Cost |
| --- | --- |
| Full prefill | 34, 35, 43, 67 ms for 20, 64, 128, 256 tokens |
| Prompt chunk | **29–42 ms, nearly flat in chunk size (32–128) and prefix (0–256)**: dispatch-bound |
| Paged decode step | 27–28 ms at widths ≤ 8 and window 64; 53 ms at 8 × 448; 137 ms at 32 × 448 |

**`smoke-6a61f49` (143 s):** 4 + 4 validation requests and one repetition of 8-request subsets.
- **Every gate passed**: 12 multi-chunk rows, first-token chosen error ≤ 1.9e-6 and TV ≤ 1.8e-6; 48 of 48 rows token-identical to serial; 50 reference cache hits with 0 recomputed; spot check bitwise; 0 audit violations.
- Chunked-vs-full prompt K/V differ by up to 2.2e-3 absolute. The magnitude scale is recorded in the formal run.
- The reduced timed runs executed for all four arms. Their analysis correctly returned INCOMPLETE.

**Development changes after the smoke** (no threshold changed):
1. The slow-gap attribution was corrected to follow each engine's iteration order: C0 runs prompt work before decode, C1–C3 after.
2. A relative K/V magnitude was added to the diagnostics.

### Simulator predictions ([`predictions.json`](predictions.json); published before the freeze; thresholds unchanged)

**Basis:**
- the checkpoint-1 calibration;
- Phase 9B's realized output lengths for the same frozen requests;
- no host or thermal jitter, so tails are under-predicted.

| Trace | Arm | p99 ITL ratio (P1 ≤ 0.80) | Throughput (P2 ≥ 0.95) | p95 TTFT ratio / increase (P3 ≤ 1.20 or ≤ 150 ms) | p95 e2e (P4 ≤ 1.05) |
| --- | --- | --- | --- | --- | --- |
| sampled_bursty | C1 | 0.62 ✓ | 0.99 ✓ | 1.92 / +0.39 s ✗ | 1.02 ✓ |
| | **C2** | **0.48 ✓** | **0.96 ✓** | **3.27 / +0.97 s ✗** | **1.09 ✗** |
| | C3 | 0.44 ✓ | 0.94 ✗ | 4.66 / +1.56 s ✗ | 1.18 ✗ |
| sampled_steady_4 | C1 | 0.84 ✗ | 1.00 ✓ | 1.27 / +0.06 s ✓ | 1.01 ✓ |
| | **C2** | **0.65 ✓** | **0.96 ✓** | **4.05 / +0.66 s ✗** | **1.05 ✗ (borderline)** |
| | C3 | 0.61 ✓ | 0.91 ✗ | 9.12 / +1.76 s ✗ | 1.10 ✗ |
| sampled_steady_1 | C2 | 0.80 | 0.99 | 2.00 / +0.12 s | 1.03 |
| pressure_sampled | C1–C3 | 1.49 | 0.96 | 1.01 / +0.04 s | 1.04 |

On the pressure trace every prompt fits the allowance, so C1–C3 behave identically there.

**The simulator predicts a C2 NO-GO on P3 and P4.** P1 is satisfied with a wide margin. The mechanism has two parts:
1. Each chunk costs the dispatch-bound base of about 30 ms, so a 278-token prompt costs 3 × (decode + chunk) instead of one 67 ms prefill.
2. The single-prefill rule serializes the prompts of a burst.

The 4-request smoke run agreed in direction: TTFT p95 2.3–2.6× and ITL p99 0.44–0.69×.

Under the approved rules, the thresholds are not changed because of these predictions. The formal experiment tests them.

### Proposed formal budget

- Used so far: 206 s. Remaining: 1,594 s.
- **Proposed formal process:** hard timeout and stop-rule budget of **1,500 s**, leaving a 94 s margin.

| Item | Expected |
| --- | --- |
| Validation | About 4 minutes |
| 32 primary runs | About 9–10 minutes |
| 3 instrumented runs | About 1 minute |
| Secondary runs | About 3.5 minutes |
| **Total** | **About 18 minutes** |
