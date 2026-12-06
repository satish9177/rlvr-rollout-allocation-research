# Phase 9E checkpoint 1 — K1 implementation, correctness and development measurements

**Status: checkpoint 1 complete. Recommendation: GO for checkpoint 2**, with one decision for Satish (the V1 gate,
[`PROTOCOL.md`](PROTOCOL.md) section E).

**Scope of this checkpoint:**
- No formal numerical qualification and no formal timed comparison has run.
- Every GPU number below is development evidence (separate development run directories), never decision evidence.

**GPU use:** **325 s** of the 480 s development cap; 1,475 s of the 1,800 s Phase 9E cap remain.

## 1. Stage 1 — Phase 9D correction

`PHASE_09D_SCHEDULER_FEASIBILITY_REPORT.md` and `phase9d/analysis.py` now state explicitly:
- The sensitivity counts, including **8/11 for D1 + M-opt**, are against the **padded** C0.
- The post-hoc C0-varlen control was evaluated under **CP1 and FIT9C only**.

The 8/11 therefore does not establish robustness against the stricter varlen baseline. No frozen decision or result changed.

## 2. Stage 2 — architecture review

[`ARCHITECTURE_REVIEW.md`](ARCHITECTURE_REVIEW.md), with hashes in [`ARCHITECTURE_SOURCES.json`](ARCHITECTURE_SOURCES.json).
- **Sources:** vLLM 0.11.0 (local wheel), SGLang `168f85b`, the Triton v3.4.0 tutorial, Transformers 4.57.1 and torch 2.8 jagged SDPA.
- **Topics covered:** logical vs physical positions, GQA mapping, block-table lookup, coalescing, online softmax, partial-block masking, and why direct block-table access differs from A1's gather.

**Findings that shaped K1:**
- **A1 repeats KV heads physically.** Its 4-D mask disables SDPA's `enable_gqa`, so it pads every row to the longest window.
- **A1's padded window is 1.62–1.64× the needed positions** on the recorded Phase 9C bursty and steady_4 decode steps (1.02× on pressure). This comes from the 940 of 940 decode steps rebuilt in `shapes.json`.
- **Triton 3.4's `tl.dot` defaults to TF32 for FP32 inputs.** vLLM's and SGLang's grouped and unified kernels would therefore silently run in TF32 here; K1 uses no `tl.dot`.

## 3. Implementation (`phase9e/`)

| File | Content |
| --- | --- |
| `varlen.py` | **K1** Triton kernel (details below); **K0** (unpadded gather + jagged SDPA); an A1 adapter that runs the real Phase 9B `PagedLayer` + Transformers SDPA path on synthetic inputs |
| `oracle.py` | Independent FP64 CPU oracle (explicit page/offset lookup, two-pass softmax) and the per-(row, head) gate `max_abs ≤ 1e-6 + 1e-5·max|ref|` with max / relative / RMS / per-head errors |
| `varlen_engine.py` | The Phase 9B engine subclassed. Its cache layer keeps A1's write statements and skips the gather; the decode attention call is routed to K1/K0 only for the duration of each decode forward. Prefill, projections, RoPE, MLP, sampling and capture are untouched; the attention implementation is restored after every forward |
| `cases.py`, `test_phase9e.py` | Synthetic suite and **13 CPU tests**, including the tiny-Qwen3 engine tests |
| `shapes.py`, `shapes.json` | Per-row decode lengths of every recorded Phase 9C C0 step, verified against the recorded width and kv_tokens |
| `dev_gpu.py`, `qualify_varlen.py`, `analyze_varlen.py`, `board.py`, `run_local.sh` | Development measurements; the formal harness (smoke mode used here); analysis; telemetry and cooling |

**K1 kernel:**
- One program per (row, KV head) loads that KV head's 2 query heads.
- It walks the row's block table one 16-position page at a time, reading physical pages directly.
- Positions ≥ L in the final page are masked in the load and as −∞.
- FP32 online softmax; elementwise products and sums only (no `tl.dot`).
- Frozen launch: grid (rows, 8), `num_warps 4`, `num_stages 1`.

**CPU tests** (WSL venv, no GPU visible; K1 runs in Triton's CPU interpreter): all 13 pass, including the large cases (one 4,096-token row over all 256 permuted pages; 32 × 448). Coverage:
- **Synthetic suite:** lengths 1/15/16/17/31/32/33, mixed and heterogeneous rows, the maximum window, permuted non-contiguous pages, head configurations 16/8, 4/4 and 16/4, logits up to about ±100, Qwen3-like key outliers, and the dominant score in the first or last block (online-softmax rescaling).
- **Poisoning:** 1e3, NaN and inf in every unread position, bitwise.
- **Page reuse** across sequential batches; strided query views; the input contract.
- **Tiny Qwen3 engine:** K1 tokens identical to A1; first-token logits bitwise (prefill unchanged); logits within 1e-5; restored attention implementation; poisoning and replay bitwise; cancellation and rejection; every real decode attention call within the FP64 gate.

The Phase 9C/9B/9A/8B/7A suites also pass in every development run.

## 4. Triton compilation and numerical status (GPU, development)

**Compilation:**
- First K1 launch (compile with the Phase 3 gcc) **1.25 s**; subsequent launches 0.25 ms of host time.
- The launcher build prints harmless `_POSIX_C_SOURCE` redefinition warnings.
- PTX (`sm_120a`): **0 `mma`, 0 `tf32`**, 65 `fma.rn.f32`, 36 `ex2.approx`.

**Synthetic suite on the GPU** (all gated cases, worst fraction of the per-(row, head) bound):

| Comparison | Worst | Gate |
| --- | --- | --- |
| K1 vs FP64 | **0.00–0.08** | passes in every case |
| A1 vs FP64 | 0.02–0.20 | passes |
| K1 vs A1 | 0.02–0.17 | passes |

- K1 is closer to FP64 than A1 in every gated case.
- Poisoning (1e3, NaN, inf) is bitwise harmless; page reuse passes.
- Extreme-logit diagnostic (not gated; |scores| near 1e3): K1 0.29, A1 0.18 of the bound. A1 is the closer one there.

**Real model states — V1 history (preserved):**
1. **Smoke 1** (`evidence/dev-0ede8e5`) gated V1 as **K1 vs A1** and was **BLOCKED**: 2 of 1,400 calls over the bound, worst **1.042**, layer 26. Every other gate passed:
   - N1–N6, B1–B6, first token bitwise, references reproduce;
   - 12/12 rows identical to serial; capture ≤ 1.9e-6; teacher ≤ 4.2e-5; history chosen ≤ 8.2e-6, TV ≤ 2.9e-6.
2. **Attribution** (`evidence/dev-9f81cb7-v1diag`, every one of the 1,400 calls three ways):

   | Comparison | Worst (fraction of bound) | Median | Calls over the bound |
   |---|---|---|---|
   | K1 vs FP64 | **0.55** | 0.13 | **0** |
   | A1 vs FP64 | **1.01** | 0.26 | **1** |

   - K1 is closer to FP64 in 1,358 of 1,400 calls.
   - Both K1-vs-A1 exceedances come from A1's own error: A1 2.8–3.3e-5 against FP64, K1 8.7e-6.
   - The result is deterministic: the same 1.0422 in both runs.
3. **Smoke 2** (`evidence/smoke-b3c97e2`, V1 gated vs FP64 on every 4th step of every layer):
   - **all 13 gates pass**;
   - K1 vs FP64 worst 0.46 over 364 calls; A1 vs FP64 worst 0.66; K1 closer in 351/364.

## 5. K0 feasibility (torch 2.8.0, RTX 5050, FP32)

| SDPA backend | `enable_gqa` | KV heads repeated |
| --- | --- | --- |
| default | ✗ `RuntimeError: matmul: For nested tensors, batch dimensions must have the same sizes, no broadcasting is currently performed` | ✓ (passes the oracle gate) |
| math | ✗ same | ✓ |
| efficient | ✗ `No viable backend` | ✓ |
| flash | ✗ (FP16/BF16 only) | ✗ |
| cuDNN | ✗ | ✗ |

**K0 is supported only with physical KV-head repetition.**
- Its outputs were bitwise equal to A1's on the smoke states.
- It passed its reduced validation in smoke 2.
- It is **slow**: 1.1–15.7× A1's attention-call time, and 0.30–0.33× A1's throughput in the smoke timed runs.
- It stays a diagnostic arm, run last.

## 6. Development measurements (not formal evidence)

### One attention layer (complete call, synchronized host time; ranges over shapes)

| Shapes | K1 / A1 call time | K1 kernel / (A1 gather + attention), GPU | A1 gather workspace |
| --- | --- | --- | --- |
| Uniform 1–32 × 64–448 (15) | 0.15–0.65 | 0.13–0.48 | 2–336 MiB |
| Heterogeneous (4) | 0.07–0.33 | 0.04–0.24 | 43–336 MiB |
| Recorded bursty (12) | 0.13–0.42 | 0.09–0.28 | 22–117 MiB |
| Recorded steady_4 (12) | 0.16–0.57 | 0.11–0.36 | 1–118 MiB |
| Recorded pressure (12) | 0.17–0.41 | 0.13–0.26 | 6–96 MiB |

- K1 adds 0 MiB.
- Per-step metadata construction is equal within ±0.14 ms.
- K1's call is 0.15–0.59 ms against A1's 0.25–3.85 ms.

### Complete 28-layer decode forward (real model, same pool, alternating arms)

| Shape | A1 | K1 | K1 / A1 |
| --- | --- | --- | --- |
| Recorded bursty, w5 / w12 | 32.9 / 64.0 ms | 21.9 / 28.2 ms | **0.67 / 0.44** |
| Recorded steady_4, w9 / w14 | 54.3 / 65.5 ms | 26.3 / 30.0 ms | **0.49 / 0.46** |
| Recorded pressure, w25 | 39.2 / 65.6 ms | 27.3 / 31.9 ms | **0.70 / 0.49** |
| Uniform w8 × 448 / w32 × 448 | 51.5 / 141.6 ms | 27.1 / 41.5 ms | 0.53 / 0.29 |
| Width 1 (64 / 256 / 448) | 32.3 / 33.0 / 30.4 ms | 34.6 / 30.5 / 29.8 ms | 1.07 / 0.92 / 0.98 |

- Peak allocated is lower with K1, by up to 0.29 GiB (no gather workspace). Peak reserved is equal in the shared process.
- At width 1 the step is host-dispatch-bound and K1 brings no gain (one shape 7% slower). The gains grow with width and window, as predicted by the cost model's attention term, but larger.
- The Phase 9D simulator predicted a +9–22% end-to-end throughput gain for varlen decode. These development step times suggest the per-step gain on recorded shapes is larger than that model's additive attention term implied. Only the formal comparison can say what it is end to end.

### Smoke-2 timed runs (8-request subsets, 1 repetition)

| Trace | K1 / A1 throughput | p95 e2e |
| --- | --- | --- |
| bursty | 1.37 | 0.73 |
| steady_4 | 1.07 | 0.92 |

- Sampled trajectories were identical (100%), and peak reserved was equal.
- **This is not evidence.** The subsets are small, there is one repetition, and the analysis correctly reports INCOMPLETE.

### Thermal and power

- Decode calibration heated the GPU from 64 to 82 °C. It cooled to 66 °C in 4 s and 60 °C in about 30 s.
- In the smoke timed runs the 70 °C rule waited about 1 s.
- Clocks-event reason `0x4` (software power cap) was active under load; no thermal-slowdown bits were seen.
- The enforced power limit read 65.9–70 W.

## 7. Recommendation for checkpoint 2

**GO.** On the evidence so far:
1. K1 is numerically sound. It meets the FP64 gate on every synthetic and real call checked, is more accurate than A1, is immune to poisoning, and passes every full-model gate.
2. The formal harness has run end to end (smoke 2).
3. The formal plan fits the remaining budget: a 1,400 s timeout against about 15 expected minutes.

**Decision needed at approval:**
1. **V1 gate:**
   - **Option A (recommended):** gate K1 against the FP64 oracle; report K1 vs A1.
   - **Option B:** additionally gate K1 vs A1 at the FP64 tolerance. Development data say this is likely to block on A1's own FP32 error.
   - The harness currently implements A. B is a two-line addition before the freeze.
2. **K0:** keep it as the last, budget-guarded diagnostic (as proposed), or drop it to save about 3–4 minutes. It cannot affect the decision.

**Known risks for the formal run:**
- Thermal/power-cap variation (mitigated by the symmetric cooling rule and paired, counterbalanced order).
- Possible sampled-trajectory divergence (mitigated by identical-history forced replay).
- Width-1 steps show no gain, so light-load phases dilute the end-to-end effect.
