# Phase 9E — Native varlen, block-table-aware decode attention (K1 vs A1)

## Decision: **GO**

**Verdicts** (frozen protocol [`phase9e/PROTOCOL.md`](phase9e/PROTOCOL.md), commit `cad31bf`; analyzer exit 0):
- All 13 numerical and lifecycle gates passed before any timed run.
- All 16 primary runs completed with every integrity check passing.
- All five frozen criteria pass on both primary traces by wide margins.

| Criterion (median of 4 paired K1/A1 ratios) | sampled_bursty | sampled_steady_4 | Requirement |
| --- | --- | --- | --- |
| E1 throughput | **1.216** (1.215–1.222) | **1.509** (1.505–1.512) | ≥ 1.05 |
| E2 p95 end-to-end | **0.552** (0.539–0.556) | **0.505** (0.503–0.508) | ≤ 0.95 |
| E3 p99 ITL | **0.141** (0.132–0.148) | **0.679** (0.638–0.726) | ≤ 1.05 |
| E4 p95 TTFT | **0.994** (0.966–1.033); +0.015 to −0.016 s | **0.427** (0.402–0.446); −0.16 to −0.20 s | ≤ 1.05 or ≤ +50 ms |
| E5 peak reserved | **0.936** (all pairs) | **0.883** (0.870–0.885) | ≤ 1.05; every run < 5.17 GiB |

**E3/E4 note:** these criteria permit small regressions and are not zero-regression criteria. None occurred.

**What the numbers mean:**
- **Per-step kernel effect, at matched decode shapes:** K1's decode step is **0.63–0.70×** A1's on the primary traces, reaching about 0.45 at width 12 and about 0.9 at width 1. Decode time falls 30–37% per run; prefill time is unchanged.
- **The bursty ITL ratio (0.14) is mostly a scheduling consequence.** It is not a per-gap kernel effect: faster decoding lets each burst finish before the next one arrives, so no request sits through the next burst's prefill stall (section 5).

**Run details:**
- Formal run `phase9e-local-001`, 08:58–09:07 UTC, from the Git-blob-verified archive of `cad31bf`.
- Local RTX 5050 on AC before and after; one GPU process; external watchdog active, never triggered.
- **533 GPU seconds** formal; **858 s** for the phase (325 s development), of the 1,800 s cap.
- K0 was omitted, as decided at checkpoint 2.
- No scheduler, prefill, projection, cache-write or package change. Main and every historical backend are untouched.

## 1. What changed between development and the formal run (not an uninterrupted pass)

1. **Development smoke 1 was BLOCKED** (`phase9e/evidence/dev-0ede8e5`). V1 was then defined as K1 vs A1, and 2 of 1,400 real decode attention calls exceeded the bound (worst 1.042).
2. **The attribution run** (`evidence/dev-9f81cb7-v1diag`) traced the failure to A1's own FP32 error.

   | Over the same 1,400 calls | Worst (fraction of bound) | Calls over the bound |
   |---|---|---|
   | K1 vs FP64 | 0.55 | 0 |
   | A1 vs FP64 | 1.01 | 1 |

3. **At checkpoint 2, Satish approved Option A.** The independent FP64 oracle became the gated reference, with the unchanged per-(row, query head) tolerance `max_abs ≤ 1e-6 + 1e-5·max|ref|`. K1 vs A1 and A1 vs FP64 stay reported.

   **The reference contract was therefore changed after development evidence and before formal execution.**
4. **Smoke 2** (`evidence/smoke-b3c97e2`) passed under the FP64 gate.
5. **Enforcement corrections** were made before the freeze, with no tolerance changed (PROTOCOL section J):
   - cooling must actually reach target on valid telemetry;
   - pre-launch cooling is enforced;
   - an external 88 °C / AC / telemetry watchdog;
   - per-run integrity records;
   - validation memory and adapter checks before perf;
   - analyzer precedence BLOCKED > INCOMPLETE > NO-GO > GO;
   - the kill grace inside the 1,400 s limit.

   They are covered by 27 CPU tests (14 new safeguard tests).
6. K0 (jagged SDPA) was omitted. Its code, CPU tests and development evidence are kept.

## 2. Formal numerical qualification (validation: 111 s, before any timed run)

| Gate | Result |
| --- | --- |
| **V1** K1 vs FP64 (gated) | **1,120 / 1,120 calls pass**: every 4th decode step × all 28 layers of the staggered validation run; worst **0.55** of the bound, max \|Δ\| 2.1e-5 |
| A1 vs FP64 (reported) | **3 of 1,120 calls over the bound**, worst 1.43 |
| K1 vs A1 (reported) | 4,480 calls; worst 1.54 of the bound, max \|Δ\| 5.5e-5 |
| K1 closer to FP64 than A1 | 1,087 of 1,120 calls |
| N1 capture | max 2.1e-6 (≤ 1e-5) |
| N2 singleton teacher | max 7.9e-5 (≤ 1e-4) |
| N3 identical history | chosen max 1.1e-5, TV max 4.3e-6 (≤ 1e-4); 44 rows (28 sampled, 16 greedy) |
| N4 first token | **44 / 44 bitwise** serial (unchanged full prefill) |
| N4 random stream / N5 greedy | 0 sampled divergences, 0 greedy flips: **44 / 44 rows token-identical to serial** |
| N6 lifecycle | Queued request cancelled with 0 tokens; decoding request cancelled after 7 tokens, a prefix of its uncancelled run; others finished; 9-block request rejected from an 8-block pool; duplicate refused; adapter checksum unchanged |
| B1/B2/B6 | 0 violations, all blocks free, 0 relocations in 7 validation runs |
| B3 | Replay and 1e3 poisoning (all positions at start, freed blocks on release) **bitwise** |
| References | Spot check 2/2 bitwise; 46 cache hits, 0 recomputed, 44 history replays |
| K1 path | 0 gather bytes |
| N7 memory | Validation peak reserved 3.28 GiB < 5.17 GiB. Across all 24 timed runs the per-run integrity peaks reach at most 3.77 GiB (an A1 run), every one under the cap |

**FP32 instruction evidence** (the compiled kernel actually executed):
- `_varlen_decode_kernel`, `num_warps 4`, `num_stages 1`, target sm_120.
- cubin SHA-256 `77c0f864…c997`, PTX `58524121…2608` (full hashes in `qualify.json`).
- PTX: **0 `mma`, 0 `tf32`**, 65 `fma.rn.f32`, 36 `ex2.approx`. TF32 is off in torch.

**Not claimed:** K1 is an FP32 computation with a different reduction order. It is not claimed to be bitwise equal to A1 or mathematically equal to FP64. Its outputs are within the frozen tolerance of the FP64 oracle; A1's were not always.

## 3. Primary performance (formal; uninstrumented)

| Trace | Arm | tok/s | TTFT p95 | ITL p50 / p99 | e2e p95 | Makespan | Decode time | Prefill time | Decode steps | Mean live |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sampled_bursty | A1 | 125.0 | 458 ms | 36.5 / 236 ms | 7.88 s | 17.4 s | 16.0 s | 1.30 s | 430 | 5.0 |
| | K1 | 152.7 | 455 ms | 22.8 / 35 ms | 4.25 s | 14.3 s | 11.3 s | 1.33 s | 477 | 4.5 |
| sampled_steady_4 | A1 | 141.8 | 320 ms | 61.6 / 159 ms | 10.70 s | 15.4 s | 14.0 s | 1.29 s | 289 | 7.4 |
| | K1 | 214.4 | 143 ms | 28.3 / 105 ms | 5.39 s | 10.2 s | 8.8 s | 1.29 s | 339 | 6.3 |

Rep-0 absolute values; decode and prefill time, steps and concurrency are medians over the 4 repetitions.

**Per repetition:**
- Every pair's ratios are in `phase9e.json`. Spread across pairs: throughput ≤ 0.7%, p95 e2e ≤ 3%, p99 ITL ≤ 14%, p95 TTFT ≤ 11%.
- Run times varied by ≤ 0.1 s across repetitions in each arm.

**Workload accounting:**
- **Every pair had identical generated tokens** (identical-request fraction 1.000, output-token ratio 1.000). The realized workload was the same in both arms.
- **Forward counts differ:** K1 runs 11–17% more decode steps (477 vs 430; 339 vs 289) at lower mean concurrency (0.90× and 0.85×). Faster steps change when requests overlap. Run-level throughput therefore combines the kernel's per-step saving with this changed scheduling, which section 5 separates.

**Memory:**
- Peak allocated: 3.23–3.24 GiB (A1) vs 3.19–3.20 GiB (K1).
- Peak reserved: 3.48 / 3.71 GiB vs 3.26 / 3.28 GiB.
- A1 gathered **185 GB** per run; K1 gathered 0.

## 4. Diagnostics (budget permitting; all completed, all integrity checks passed; not decision evidence)

| Diagnostic | Throughput | p95 e2e | p99 ITL | p95 TTFT | Peak reserved | Decode step (matched shapes) |
| --- | --- | --- | --- | --- | --- | --- |
| Identical-history forced replay, bursty | 1.222 | 0.547 | 0.138 | 0.943 | 0.933 | 0.66 |
| Identical-history forced replay, steady_4 | 1.518 | 0.490 | 0.809 | 0.531 | 0.871 | 0.62 |
| pressure_sampled (32 at t = 0) | 1.435 | 0.697 | 0.576 | 0.660 | 0.899 | 0.70 |
| forced_uniform (uniform lengths) | 1.738 | 0.576 | 0.902 | 0.533 | 0.873 | 0.49 |

**Forced replay:** both arms replayed A1 rep 0's tokens. It reproduces the sampled results almost exactly. As expected, because the sampled trajectories were already identical, the measured differences are not an artefact of different generated sequences.

**pressure_sampled and forced_uniform:** these have identical schedules in both arms (decode steps 254/254 and 126/126; same live concurrency). Their ratios are therefore a pure execution effect: 1.43× and 1.74× throughput.

## 5. Kernel effect vs scheduling effect

**Kernel effect** (`phase9e/posthoc.py` → `evidence/phase9e-local-001/posthoc.json`):
- Decode steps of all repetitions are binned by (width, window/32), and the K1/A1 ratio of median host step time is taken per bin.
- Weighted medians: **0.70** (bursty), **0.63** (steady_4), 0.66 / 0.62 in the forced replays, 0.70 (pressure), 0.49 (uniform).
- By width on steady_4: 0.91 (w1), 0.80 (w3), 0.66 (w5), 0.49 (w8), 0.45 (w12).
- **The gain grows with batch width and window, and nearly vanishes at width 1**, where a step is host-launch-bound (Phase 8A).
- The per-layer development microbenchmarks agree: K1's attention call is 0.15–0.59 ms against A1's 0.25–3.85 ms.

**Scheduling effect (bursty):**
- With A1, **3 and 4 requests are still decoding** when bursts 2 and 3 arrive (5 s and 10 s). The Phase 9B prefill-first scheduler then prefills the 8 new prompts (about 0.4 s) while those requests wait, which is A1's 236 ms p99 gap.
- With K1, every burst's requests have **finished before the next burst** (0 decoding at 5 s and 10 s, in all four repetitions). That stall never hits a decoding request.
- The 0.14 bursty ITL ratio is this threshold effect of faster decoding on a bursty arrival pattern. It is real for this workload but will not generalize as a per-gap speed-up.
- **On steady_4**, where arrivals overlap continuously, p99 ITL is 0.68×. That is closer to the per-step effect.

**TTFT:**
- On bursty, p95 TTFT is unchanged (0.99): the burst's own prefills, unchanged by K1, dominate it.
- On steady_4 it falls to 0.43×, because shorter decode steps shorten the queue ahead of each admission.

## 6. Measured vs predicted

The Phase 9D simulator predicted varlen decode attention on the unchanged scheduler (its post-hoc "C0-varlen" control) with additive cost models:

| | Predicted CP1 / FIT9C | **Measured K1/A1** |
| --- | --- | --- |
| Throughput, bursty | 1.09 / 1.14 | **1.22** |
| Throughput, steady_4 | 1.15 / 1.22 | **1.51** |
| p95 e2e, bursty | 0.79 / 0.69 | **0.55** |
| p95 e2e, steady_4 | 0.79 / 0.75 | **0.50** |
| p99 ITL, bursty | 0.96 / 0.95 | **0.14** |
| p99 ITL, steady_4 | 0.72 / 1.02 | **0.68** |
| p95 TTFT, bursty | 0.96 / 1.00 | **0.99** |
| p95 TTFT, steady_4 | 0.76 / 0.29 | **0.43** |

**The direction was predicted correctly; the size was under-predicted, by a lot.** The model priced only the padded window: (rows × max window − Σ windows) × a calibrated per-row-token coefficient, about 19–20% of decode time.

The measured per-step saving (30–37% of decode time; 0.63–0.70 at matched shapes) is larger. A1's attention path also pays for things K1 removes:
- the gather copy itself;
- the physical `repeat_kv` copy;
- the mask;
- several launches per layer, where K1 has one.

The simulator also could not predict the bursty threshold effect.

**Lesson:** the Phase 9D cost models must be recalibrated with K1 measurements before they are used to rank any further variant. Their mixed-execution conclusions rest on the same additive decomposition.

## 7. Thermal, power and budget

**Cooling:**
- Every timed run started at **70 °C** after the enforced cooling rule (waits 1–6 s).
- The pre-launch cooldown found 55 °C (no wait).

**During runs:**
- Runs ended at 81–86 °C: A1 85–86 °C over its longer runs, K1 81–83 °C.
- **No watchdog stop; 88 °C was never reached.**
- The clocks-event reason at the end of every run was `0x4` (software power cap); no thermal-slowdown bits.
- Power at the end of runs was 53–67 W; the SM clock was 2.5–2.7 GHz.

**AC:** on before and after the campaign and before every run.

**Measurement limitation (memory):** the end-of-campaign `memory_gate` in `qualify.json` reads 3.28 GiB, which understates the campaign maximum.
- It reads `max_memory_reserved()` after the harness's per-run peak resets, so it reflects only the last reset window.
- The authoritative values are the per-run peaks in each run's integrity record (all ≤ 3.77 GiB < 5.17 GiB) and the validation section's own peak (3.28 GiB).
- No conclusion changes, but the campaign-level gate should take the maximum over runs in any future harness.

**GPU budget:** 325 s development + **533 s formal** = **858 s** of 1,800 s. Formal limit 1,400 s; no run skipped.

## 8. Recommended next bounded experiment

K1 is qualified as a decode attention path for the Phase 9B paged engine, within the tested scope:
- FP32, Qwen3-0.6B, ≤ 32 rows, 256 × 16 blocks, reservation admission;
- sampled, greedy and forced decoding.

**Recommended next (not started; needs approval):** a **CPU-only recalibration of the Phase 9D simulator with K1 measurements.**
- Inputs: the K1 decode-step costs from this run's iterations and the development grid.
- Then re-evaluate, against a **K1 baseline**, the scheduling and mixed-execution questions Phase 9D answered against padded A1: chunked prefill C2 and the hypothetical mixed forward.
- It costs no GPU time, and it will show whether any prefill/decode work (query length > 1 in K1, or a mixed forward) has headroom left now that decode steps are 30–55% cheaper.

**Alternatives, not recommended first:**
- **Integrating K1 into the RL rollout path.** This needs its own qualification against the training-loop gates.
- **Combining K1 with the Phase 8B CUDA-graph decode** for the host-launch-bound width-1 regime. A separate protocol is needed: graphs plus variable block tables.

Phase 9F and mixed prefill/decode were not started.

## 9. Evidence and code

**Code** (`phase9e/`):
- `varlen.py` (K1, K0, A1 adapter, kernel identity), `oracle.py`, `varlen_engine.py`, `cases.py`;
- `qualify_varlen.py`, `analyze_varlen.py`, `board.py`, `run_local.sh`;
- `test_phase9e.py` (27 CPU tests), `shapes.py`/`shapes.json`, `dev_gpu.py`, `posthoc.py` (post-hoc, descriptive);
- documents: `ARCHITECTURE_REVIEW.md` (+ `ARCHITECTURE_SOURCES.json`), `CHECKPOINT_1.md`, `PROTOCOL.md` (frozen at `cad31bf`).

**Also changed:** `phase5c/stage_source.sh` (stages phase9e), plus the Phase 9D sensitivity clarification.

**Evidence** (`phase9e/evidence/`):

| Directory | Contents |
| --- | --- |
| `phase9e-local-001/` | **Formal.** `SOURCE_REVISION` (`cad31bf`), `campaign.txt`, `environment.txt`, `tests.console.log` (9E 27, 9C 15, 9B 14, 9A 15, 8B 9, 7A 13 pass), `board.csv`, `qualify.console.log`, `qualify/qualify.json` (gates, V1 summary, kernel identity, memory, adapter), `qualify/validation_receipts.json` (44 rows), `qualify/perf/*.json` (24 runs: tokens, token times, per-iteration timing, integrity, cooling and board readings), `phase9e.json` (decision), `posthoc.json` |
| `dev-0ede8e5/` | Development: compile, synthetic, K0, microbenchmarks, decode calibration, cooling; smoke 1 (**BLOCKED**) |
| `dev-9f81cb7-v1diag/` | Development: V1 attribution |
| `smoke-b3c97e2/` | Development: smoke 2 (FP64 V1, reduced perf, K0) |
