# Phase 8A — GPU systems profiling and bottleneck investigation

**Status: complete. Diagnostic only: nothing was promoted, no optimization or training campaign was started.**

**Scope:**
- Local RTX 5050 Laptop GPU (8 GB, sm_120) under Ubuntu WSL2, on AC power.
- Qwen3-0.6B FP32 with TF32 off, frozen zero and trained (Phase 6B seed 84121, v024) adapters.
- Development prompts only. No held-out data, no reward-driven training, no allocator tuning, no gate changes.

**Main run:** `phase8a-local-001`, source archive `83e6644`.

**GPU time:** about 17 of the 30 allowed minutes.

| Item | Minutes |
| --- | --- |
| Battery probes and smoke | 4.5 |
| AC sanity check | 0.6 |
| Nsight probe and two AC smokes | 2.4 |
| Bounded run | 8.7 |
| Nsight capture | 0.4 |

## Summary

**1. The decode loop is host-launch-bound, and CUDA graphs remove about half of a decode step.**
- A decode step issues about 1,700 kernel launches; 1,610–1,690 of them are the forward.
- Two independent methods give the GPU kernel time of one forward at B = 4:
  - 11.8 ms summed from the Nsight Systems kernel trace;
  - 12.6 ms by replaying the forward from a CUDA graph.
- The same forward takes 25.7 ms uninstrumented, so the GPU is idle about half the time, waiting for launches.
- Nsight measures the GPU busy 27–50% of each decode step's wall time (median per case).

**2. CUDA-graph decode is the only candidate with a large ceiling.**
- The forward ceiling is 2.35× at B = 1, 2.04× at B = 4 and 1.59× at B = 8.
- On the Phase 7C batched training loop the Amdahl bound is about **1.28–1.37×**.
- Capture works on this GPU under WSL2, with one blocker: Transformers' mask builder calls `padding_mask.all()` on every forward. That is a host synchronization, and capture fails on it.
- **Recommended for a bounded Phase 8B protocol** (below; not started).

**3. Host synchronization, the sampler and the KV-cache copies are small.**
- Deferring the per-step host sync saves 0.03–1.1% of decode.
- A single batched draw (a different random stream, diagnostic only) would save 0.8–4.3%.
- Cache concatenation and compaction kernels are 4–7% of kernel time on an otherwise idle GPU.
- Not worth a campaign on their own.

**4. Long contexts are GPU-bound, not host-bound.**
- At B = 8 with 490-token prompts the forward's GPU span is 44 ms against 21 ms of host dispatch.
- Separate prefill of 490-token prompts costs about 120 ms per prompt.
- CUDA graphs would not help there; FP32 attention kernels would.

**5. Tooling.**
- PyTorch's CUPTI 12.8 still fails (`CUPTI_ERROR_INVALID_DEVICE`).
- Nsight Systems 2026.5.2, unpacked in isolation, traces CUDA kernels and NVTX under WSL2 on this GPU.
- Triton compiles kernels once pointed at the existing Phase 3 sysroot gcc.
- No driver, CUDA, PyTorch or Triton version was changed.

## 1. Environment and power

**Battery evidence is kept apart.** The first smoke (`smoke-42c01ab`) ran on battery:
- the GPU was capped at 35 W in P4;
- decode ran at 62–67 ms per step and serial decoding at 81 ms/token, about 2.7× slower.

It is archived as diagnostic evidence only, in `phase8a/evidence/battery-diagnostic/`. None of its numbers appear in the results below.

**Before the AC run:**

| Check | Result |
| --- | --- |
| Power | Windows battery status 2 (AC), WSL `power_supply online = 1` |
| GPU power limit | 70 W enforced (default 60 W, max 80 W); 35 W on battery |
| Idle state | 48–50 °C, P4, no GPU processes, WSL load average 0.00 |
| During the run | median 54 W (max 94 W), median 73 °C (max 82 °C); P2 for 85% of samples |
| Sanity vs Phase 7A (same trained bench, 428 tokens) | serial 12.79 s (7A trials 10.73–14.54 s), B = 4 shared 4.40 s (7A 3.67–4.41 s): comparable |

**Device references.** Uncertainty comes from memory clocks, which vary with the P-state.
- Copy bandwidth was 264.5 GB/s in the run and 320.8 GB/s in the sanity check.
- FP32 GEMM ran at 8.87 TFLOPS.
- The model streams 2.386 GB of weights per decode step (596.4 M parameters; the 155.6 M-parameter embedding is gathered, not streamed; the lm_head is tied).
- So the weight-streaming floor is **7.4–9.0 ms per decode step**.

## 2. Tool compatibility (Stage 2)

| Tool | Result | Use here |
| --- | --- | --- |
| PyTorch Profiler / Kineto CUDA activities | **Fails**: `CUPTI_ERROR_INVALID_DEVICE` with CUPTI 12.8.90, also with Triton's bundled copy; 0 device events | CPU-side op counts and a CPU-only Kineto trace |
| Legacy `torch.autograd.profiler` (CUDA events per op) | Works, but per-op "device time" is the GPU-timeline span between events and includes idle time: view ops get milliseconds | Op and call counts only, never kernel time; overhead 4.1–5.4× |
| **Nsight Systems 2026.5.2** | **Works**: CUDA kernel, memcpy, runtime-API and NVTX tracing under WSL2 on sm_120 (its own newer CUPTI) | Kernel attribution |
| Nsight Compute | Not installed, not attempted | Nsight Systems answered the attribution question. Per-kernel hardware counters on a Windows host also depend on a driver-level GPU performance-counter permission, which was not changed. |
| NVTX | Callable; collected under Nsight Systems | Per-section ranges in the instrumented decoder |
| CUDA events | Work | Step decomposition and all uninstrumented timing |
| CUDA graphs | Capture and replay work (B = 1/4/8 decode forward without a 2-D mask) | Kernel-time reference and feasibility |
| Triton 3.4.0 | Compiles **after** `CC` points at the Phase 3 sysroot gcc 15.2 wrapper (`$ROOT/bin/gcc`), set only in the profiling process; failed before (no compiler) | Feasibility of fused kernels |
| nvcc | Not installed; not needed | — |

**Isolation:**
- Nsight Systems was downloaded from NVIDIA's CUDA apt repository (`nsight-systems-2026.5.2_2026.5.2.323-1_amd64.deb`, SHA-256 `ff51b505…db678`, matching the repository index).
- It was unpacked with `dpkg-deb -x` into `~/phase8a-tools/`. It is not installed system-wide and not on `PATH`.
- The Phase 3 compiler was reused as it was; nothing new was installed for it.
- The qualified virtual environment is unchanged.

## 3. Method

**Harness:**
- `phase8a/profile_gpu.py` (v2) runs one GPU process with a time budget per section.
- `phase8a/run_local.sh` runs it from a SHA-256-verified source archive, then runs the Nsight capture as a **separate process**, so tracing overhead never reaches the uninstrumented numbers.

| Section | What it measures | Instrumentation |
| --- | --- | --- |
| `bench` | Qualified paths: serial, B = 1, B = 4 shared, B = 8 separate (sampled and greedy), singleton teacher, qualification, forward/backward/AdamW (synthetic advantages, discarded), publication | None (CUDA events around whole calls); warmup plus 3 trials |
| `steps` | Per-step decomposition: select, capture, sync, host, compact, forward | CUDA events in `phase8a/instrumented.py`, a line-for-line copy of `batched.decode`. Outputs are **identical to `batched.decode` in all 12 cases** |
| `ops` | ATen call counts and scalar synchronizations | Legacy profiler; traces exported |
| `matrix` | 84 cells: B ∈ {1, 2, 4, 8} × 47- or 490-token prompts × cap 32/64/128 × shared/separate prefill × EOS/uniform lengths | None; global warmup plus 2 trials |
| `sync` | Controlled synchronization experiments (section 6) | CUDA events; CUDA graph replay |
| `graph` | Capture probe with and without the 2-D attention mask | — |
| `nsys` | One instance each of serial, B = 4 sampled, B = 8 sampled, greedy and uniform, teacher (4 rows), update; NVTX per section | Nsight Systems, capture range only |

**Analysis:**
- `phase8a/analyze.py` summarizes `profile.json`.
- `phase8a/nsys_analyze.py` attributes each kernel to the NVTX section in which its launch call ran, using runtime-API correlation IDs, not time windows.

## 4. Uninstrumented results (bench, AC)

**Training-geometry decode** (8 development requests, cap 32), trained adapter:

| Path | ms/token | Speedup vs serial |
| --- | --- | --- |
| HF serial | 29.2 | 1.00× |
| Batched B = 1 | 28.7 | 1.02× |
| B = 4 shared prefill | 7.5 | **3.91×** (zero adapter: 2.31×; fewer tokens) |

**Evaluation geometry** (8 prompts, cap 64, B = 8 separate prefill):

| Mode | Speedup vs serial |
| --- | --- |
| Sampled | 2.67× (zero adapter: 3.19×) |
| Greedy | 3.64× (zero adapter: 3.59×) |

**Teacher, qualification and update:**

| Component | Result |
| --- | --- |
| Singleton teacher | 284 ms for 8 rows (about 36 ms per row) |
| Group teacher (NO-GO in 7A, timing only) | 1.92× faster |
| Qualification, B = 4 plus serial teacher | 0.544 s vs serial 1.128 s (2.07×) |
| Forward/backward/AdamW (4 rows, 32 tokens) | 220 ms: autograd forward 146 ms, backward 70 ms, AdamW 3 ms |
| Publish and reload | 13 ms |

These match Phase 7A: the AC environment is comparable.

## 5. Where the time goes

### 5.1 Decode step decomposition (CUDA events, AC, trained adapter, medians)

| Case | Step | Forward (host) | Forward (GPU span) | Select | Sync wait | Sync share |
| --- | --- | --- | --- | --- | --- | --- |
| B = 1 train, cap 32 | 23.9 ms | 21.2 ms | 22.9 ms | 0.28 ms | 1.7 ms | 9% |
| B = 4 shared, cap 32 | 26.0 ms | 21.7 ms | 24.1 ms | 0.62 ms | 2.9 ms | 14% |
| B = 8 separate sampled, cap 64 | 29.3 ms | 24.9 ms | 28.0 ms | 0.66 ms | 1.7 ms | 11% |
| B = 8 separate greedy, cap 64 | 28.5 ms | 22.9 ms | 28.6 ms | 0.04 ms | 4.7 ms | 17% |
| B = 8 uniform, cap 128 | 33.4 ms | 22.9 ms | 30.9 ms | 1.20 ms | 8.0 ms | 25% |

**How to read the columns.**
- "Sync wait" is host time blocked in `.tolist()`, i.e. how far the GPU trails the host at the end of a step.
- Host dispatch of the forward (21–25 ms) is almost flat in B.
- The GPU span grows with B and context, so at B = 8 the GPU starts to trail: forward CPU/GPU ratio 0.77–0.82, against 0.91–0.94 at B ≤ 4.

**The bottleneck is per-launch host work, not synchronization.**
- An idle round trip costs only 0.11 ms (launch plus `.tolist()`); a bare `synchronize` costs 0.01 ms.
- **Prefill:** a separate prefill of one 47-token prompt costs 26–32 ms, about one decode step. B = 8 separate prefill costs 246–272 ms, about half of a B = 8 greedy evaluation call with short answers.

### 5.2 Kernel attribution (Nsight Systems, separate traced process)

| Case | Wall | Kernels | Kernel time | GPU busy |
| --- | --- | --- | --- | --- |
| Serial HF B = 1, cap 32 | 272 ms | 14,417 | 93.0 ms | 34% |
| B = 4 shared sampled, cap 32 | 281 ms | 14,441 | 103.1 ms | 37% |
| B = 8 separate sampled, cap 64 | 897 ms | 41,858 | 341.0 ms | 38% |
| B = 8 separate greedy, cap 64 | 599 ms | 27,722 | 259.7 ms | 43% |
| B = 8 separate uniform, cap 64 | 2,701 ms | 125,855 | 1,299.3 ms | 48% |
| Singleton teacher, 4 rows | 159 ms | 7,620 | 76.4 ms | 48% |
| Forward/backward/AdamW | 262 ms | 11,249 | 104.5 ms | 40% |

**Per decode step** (B = 4 shared):

| Quantity | Value |
| --- | --- |
| Kernels per step | 1,764 (forward 1,690, select 54, capture 17, compact about 3) |
| Kernel time per step | 12.1 ms |
| Wall per step (traced) | 32.7 ms |
| GPU busy | 37% |

At B = 8 uniform the step is 35.8 ms, with 18.4 ms of kernels (50% busy).

**Launch cost.** `cudaLaunchKernel` has a median host cost of 6.6 µs (p90 9.1 µs; 243,162 calls) under tracing. That is about 11 ms of pure launch-API time per forward, before Python and ATen dispatch (6,400 ATen calls per step, 46% of them view ops).

**Kernel categories** (share of kernel time):

| Case | GEMM/GEMV | Attention (`fmha_cutlassF_f32`) | Copy/cat/index | Elementwise | Sampling and softmax |
| --- | --- | --- | --- | --- | --- |
| B = 4 shared | 82% | no `fmha` kernels in the trace | 5.1% | 9.2% | 0.4% |
| B = 8 uniform cap 64 | 66% | 19% | 7.4% | 5.4% | 0.1% |
| Teacher | 87% | no `fmha` kernels in the trace | 2% | 7.5% | 0.3% |
| Update | 86% | no `fmha` kernels in the trace | 1.7% | 8.8% | — |

**What the kernel time says about the GPU itself:**
- The heaviest kernel is cuBLAS's strided-batched GEMV (`gemmSN_TN`, 38% of all kernel time).
- The decode forward's 11.8–12.6 ms of kernel time is 1.3–1.7× the 7.4–9.0 ms weight-streaming floor. **The GPU side is reasonably efficient; the waste is idle time between launches.**

### 5.3 Sensitivity matrix (uninstrumented, 84 cells, two trials, spread mostly under 7%)

| Finding | Evidence (ms/step, tok/s) |
| --- | --- |
| Step cost is nearly flat in B with short prompts (host-bound), so throughput scales almost linearly | Shared, cap 128, uniform: B = 1 24.8 ms (40 tok/s), B = 2 24.5 (82), B = 4 25.2 (159), B = 8 28.2 (283) |
| Cap does not change per-step cost | B = 4 short shared uniform: 25.2 / 25.1 / 25.2 ms at caps 32/64/128 |
| Long context is GPU-bound at larger B | 490-token shared, uniform: B = 1 25.5, B = 4 32.6, B = 8 53.2 ms |
| Separate prefill of long prompts dominates short answers | B = 8, 490 tokens, separate, EOS: 1.41–1.61 s per call, of which the prefill is about 1 s |
| Uneven lengths leave slots idle | Occupancy (row-steps / (steps × B)): B = 8 separate short cap 64: 0.41; B = 8 shared short cap 128: 0.55; 7A training B = 4: 0.71–0.74 |
| Shared vs separate prefill at equal geometry | B = 8 short uniform cap 128: 28.2 vs 35.8 ms/step (separate rows are left-aligned and padded) |

## 6. Controlled synchronization experiments

**1. Deferred host synchronization.** `decode_deferred` keeps tokens and captured values on the device and copies once, after the last step. It covers uniform length, cap 64.
- Its rows are **identical to `batched.decode(eos=set())` in all three plans**.

| Plan | Per-step sync | Deferred | Saving | Plus single [B, V] draw (diagnostic) |
| --- | --- | --- | --- | --- |
| B = 1 | 1.597 s | 1.582 s | 0.9% (0.23 ms/step) | further 0.8% |
| B = 4 shared | 1.630 s | 1.612 s | 1.1% (0.28 ms/step) | further 2.4% |
| B = 8 separate | 2.253 s | 2.253 s | 0.03% | further 4.3% |

**2. Sampler block on real logits.** Per-request `[1, V]` draws (qualified) cost:

| B | Host | GPU |
| --- | --- | --- |
| 1 | 0.34 ms | 0.39 ms |
| 4 | 0.73 ms | 0.88 ms |
| 8 | 1.24 ms | 1.46 ms |

- One `[B, V]` draw costs 0.31–0.36 ms of host time; greedy argmax costs 0.02 ms.
- Validity: every sampler timing had the host finish enqueuing within the GPU sleep.

**3. Decoder-stack windows** (forward hooks from the first layer to the lm_head):

| Case | Host dispatch | Eager GPU span | Reading |
| --- | --- | --- | --- |
| Decode B = 1 | 20.9 ms | 22.6 ms | host-bound |
| Decode B = 4 | 21.0 ms | 22.8 ms | host-bound |
| Decode B = 8 | 20.6 ms | 23.6 ms | host-bound |
| Decode B = 8, 490 tokens | 21.1 ms | 44.4 ms | **GPU-bound** |
| Prefill, 490 tokens | 56 ms | 121 ms | **GPU-bound** |
| Teacher, 79 tokens | 26 ms | 42 ms | partly GPU-bound |

**The GPU-sleep "packing" method was invalid here, so no packed number is used.** It queues a GPU sleep so the host can enqueue the whole stack first. In every case the host needed 1.2–1.5× the sleep duration to enqueue the stack, so it was blocked while the GPU slept. The cause is not established (a WSL2 submission limit is plausible). CUDA graph replay is used as the kernel-time reference instead.

**4. CUDA graph replay of one decode forward** (shared prompt, 47-token cache, no 2-D mask):

| B | Eager forward | Replay (GPU) | Launch-overhead share | Forward ceiling |
| --- | --- | --- | --- | --- |
| 1 | 26.5 ms | 11.3 ms | 57% | 2.35× |
| 4 | 25.7 ms | 12.6 ms | 51% | 2.04× |
| 8 | 26.9 ms | 16.9 ms | 37% | 1.59× |
| 8, 490-token cache | not measured | — | — | — |

**Why the long-context row is missing.** Its capture hit the process's memory cap (out of memory under the 5.17 GiB limit, with earlier graph pools still allocated). Section 5.1 shows that case is GPU-bound anyway.

**Limits of the replay numbers.** Replay does not advance the cache, so these are kernel-time diagnostics, not a decoder.

**The capture blocker.** Capture **with** the attention mask fails ("operation failed due to a previous error during capture"). The cause is Transformers' `_ignore_causal_mask_sdpa` → `padding_mask.all()`, the one `aten::is_nonzero` scalar synchronization per forward seen in the op counts.

## 7. Bottleneck attribution, with uncertainty

**Shares of the Phase 7C batched training loop.** Five seeds; 84121 is excluded because the machine was slow during its run.

| Component | Share of loop |
| --- | --- |
| Generation | 49.5% |
| Post-update qualification | 24.8% (about 26% of it teacher, about 22% separate prefill, the rest decode) |
| Teacher forward | 14.0% |
| Update | 9.9% |
| Publication | 1.7% |

**Generation and decoding (about 62% of the loop).**
- About 85–90% of a decode step at B ≤ 4 is the forward (25.7 ms eager, 1,610–1,690 launches).
- Of that forward, 51–57% is GPU idle caused by host launch and dispatch overhead:
  - graph replay: 12.6 ms of kernels at B = 4;
  - Nsight: 11.8 ms of kernels per forward, 37% busy over the step.
- **Confidence high:** two independent methods agree within 7%.

**Host synchronization.**
- About 1% of decode at B ≤ 4, under 0.1% at B = 8.
- The "sync wait" in the step table is the GPU trailing the host, not overhead.
- **Confidence high:** direct A/B with identical outputs.

**Sampler.**
- 2.5–4% of a decode step (per-request draws). The GPU-side kernels are about 0.1–0.4% of kernel time; the cost is host dispatch of about 13 kernels per draw.
- **Confidence high.**

**Teacher and update (about 30% of the loop).**
- Both are partly GPU-bound and partly host-bound:
  - teacher: 48% busy; GPU span 42 ms against 26 ms of host per forward;
  - update: 40% busy.
- Their GEMMs are FP32 SIMT kernels with small M.
- **Confidence medium:** the teacher numbers come from different response lengths in the stack and Nsight measurements (79 vs about 60 tokens).

**Long contexts and long prefills.**
- GPU-bound in `fmha_cutlassF_f32` attention and SIMT GEMM. Not part of the qualified workload (cap 32/64, short prompts).

**Uncertainty to carry:**
- One laptop and one run per measurement.
- Memory-clock variation: copy bandwidth was 264 vs 321 GB/s across runs.
- WSL2 GPU paravirtualization adds launch latency; native Linux would likely show less host overhead.
- Traced runs inflate host time: a forward is 28.9 ms traced vs about 22 ms uninstrumented.
- Amdahl numbers below are ceilings, not predictions.

## 8. Optimization candidates (Stage 5)

**Amdahl bound:** against the Phase 7C batched loop, assuming the measured overhead is removed completely.

### 1. CUDA graphs / static-shape decode forward — **ranked 1, selected**

- **Bottleneck addressed:** host launch and dispatch overhead of the decode forward.
- **Amdahl:**
  - forward 2.0× at B = 4;
  - decode step about 1.8× (12.6 ms forward + about 1.2 ms sampler/host vs 25.2 ms);
  - generation 1.5–1.8×;
  - **loop 1.28–1.37×**.
- **Complexity:** medium to high. It needs:
  - a preallocated static KV cache, so shapes and addresses are fixed;
  - a mask-free path, or a precomputed mask, to avoid the `.all()` synchronization;
  - one graph per active width (1–4 for training, since compaction changes the width);
  - the sampler kept eager outside the graph, so per-request generators are unchanged.
- **Numerical risk:** **real**.
  - Attending over a fixed-length static cache with masked tail positions changes FP32 attention reduction geometry.
  - B = 1 bitwise identity with the historical path will likely be lost.
  - The capture (≤ 1e-5) and teacher (≤ 1e-4) gates are unchanged. The teacher path is not touched.
- **RTX 5050 / WSL2:** capture and replay demonstrated at B = 1/4/8. Memory: graph pools sit inside the process's 5.17 GiB cap; the long-context capture ran out of memory after several pools.
- **Validation:** Phase 7A gates G1–G6 against `batched.decode`, plus a speed gate and a bounded end-to-end run (section 9).
- **Production designs worth studying:**
  - vLLM's CUDA-graph capture per batch-size bucket;
  - SGLang's `cuda_graph_runner`;
  - Transformers `StaticCache` with `torch.compile(mode="reduce-overhead")`;
  - gpt-fast (static KV cache plus compile);
  - TensorRT-LLM.

### 2. Slot refill / continuous batching — **ranked 2, not selected now**

- **Bottleneck addressed:** idle row slots after EOS. Step cost is nearly flat in B, so idle slots are wasted time.
- **Amdahl:**
  - training occupancy 0.71–0.74, so at most about 26–29% fewer generation steps: **loop ≤ about 1.12×**;
  - evaluation (outside the loop) occupancy 0.41–0.55: up to about 2× fewer steps.
- **Complexity:** high. It needs:
  - joining rows into a running batch, with a separate prefill and left alignment per join;
  - scheduling;
  - it breaks the frozen fixed4 group geometry.
- **Numerical risk:** changing batch geometry every step changes GEMV reduction shapes. It must pass the same gates.
- **Validation:** as for candidate 1.
- **Production designs:** vLLM, SGLang, TGI (Orca-style iteration-level scheduling).
- **Recommendation:** evaluation-only, after candidate 1.

### 3. Fused sampling (Triton) — **ranked 3, not selected**

- **Bottleneck addressed:** host dispatch of about 13 kernels per request draw.
- **Amdahl:**
  - decode 2.4–4.3% (measured with a single draw);
  - **loop about 1–2%**.
- **Complexity:** medium (Triton now compiles).
- **Numerical risk:** **high for the contract.**
  - Matching `torch.multinomial`'s per-generator Philox stream bit for bit is required by the random-stream attribution gate G5.
  - A different sampler changes every sampled token.
- **Production designs:** FlashInfer sampling kernels; vLLM's sampler.

### 4. Cheaper teacher scoring — **ranked 4, blocked by gates**

- **Bottleneck addressed:** teacher forward plus qualification teacher, about 20% of the loop.
- **Amdahl:** ≤ 1.26× only if the teacher were free; realistic variants are far less.
- **Why it is blocked:**
  - **Group teacher:** 1.92× faster, but already NO-GO (1.96e-4).
  - **Cached or prefix-shared scoring:** sits at 9.79e-5 against the 1e-4 gate.
  - **TF32 or other kernels:** would change reduction order next to that gate.
  - **CUDA graphs of the teacher:** need per-length graphs, and the teacher is partly GPU-bound.
- **Complexity:** low to medium.
- **Numerical risk:** high.
- **Production designs:** prefix caching (vLLM, SGLang RadixAttention), fused log-prob kernels.

### 5. KV-cache operations — **folded into candidate 1**

- **Bottleneck addressed:** `torch.cat` growth (`CatArrayBatchedCopy`, 2 per layer per step) and compaction.
- **Amdahl:**
  - copy/cat/index kernels are 4–7% of kernel time on an idle GPU;
  - compaction costs 0.1 ms host per step;
  - host share about 3% of launches;
  - **loop under 2%**.
- A static cache removes the concatenation as part of candidate 1.

### 6. Reducing host synchronization — **rejected**

- **Bottleneck addressed:** the per-step `.tolist()`.
- **Amdahl:** measured directly, 0.03–1.1% of decode; **loop under 0.5%**.
- Early stopping and compaction need per-step host knowledge anyway.

**Update step (not a listed candidate).** About 10% of the loop and 40% busy. A fused AdamW is only 3 ms of 220 ms; most of the time is autograd forward/backward dispatch. Ceiling about 1.05×. Noted, not pursued.

## 9. Proposed bounded protocol for the next optimization (not started)

**Phase 8B — opt-in static-shape CUDA-graph decode forward for `fixed4` training groups.** It is to be frozen in a protocol commit before any GPU work.

**1. Scope.**
- Shared-prefill training groups only (B ≤ 4, no padding, so no 2-D mask is needed). Separate prefill, evaluation and the teacher are out of scope.
- Opt-in `--decode-graphs`. `hf-serial` stays the default and the exact-reproduction reference; `batched` (Phase 7) stays the fallback.

**2. Implementation (CPU-testable).**
- A static KV buffer sized prompt + cap.
- One captured forward per active width 1–4.
- Sampler, capture and compaction stay eager and unchanged.
- No synchronization inside the captured region (asserted by capture).

**3. Gates, all unchanged** (Phase 7A, measured against `batched.decode` and serial):

| Gate | Requirement |
| --- | --- |
| Capture | ≤ 1e-5 |
| Teacher | ≤ 1e-4 |
| G4 identical-history replay | Δlog p ≤ 1e-4, TV ≤ 1e-4 |
| G5 | Any divergence explained by one exponential race |
| G6 | Greedy flips only between near ties |

- Loss of B = 1 bitwise identity is expected and will be reported, not hidden.
- Any gate failure is a NO-GO, with no tuning.

**4. Speed gate**, prespecified, on the Phase 7A trained bench workload, uninstrumented, on AC, after a sanity check: decode wall ≥ 1.4× over B = 4 shared `batched.decode` (the ceiling is about 1.8×).

**5. Then, only with new approval:** one Phase 7B-style bounded end-to-end seed. A multi-seed learning check would need its own protocol.

**6. Budget and constraints.**
- At most 30 minutes of local GPU per stage.
- No HF Jobs or Qualia.
- No held-out evaluation until the end-to-end stage.
- No allocator tuning; one GPU process at a time.

**7. Stop conditions:**
- capture is impossible without a synchronization;
- any numerical gate fails;
- speed is below 1.4×;
- graph memory does not fit in the 5.17 GiB process cap.

## 10. Evidence

Everything is under `phase8a/evidence/`. Raw `.sqlite` exports are regenerable from the `.nsys-rep` and are not committed.

The `.nsys-rep` embeds the profiled process's environment. It was checked before committing: it holds no token, key or password variables.

| Directory | Contents |
| --- | --- |
| `phase8a-local-001/` (AC, the results above) | `environment.txt`, `campaign.txt`, `profile.json.gz`, `summary.json`, `board.csv.gz` (200 ms GPU samples with P-state, power, temperature), console logs |
| `phase8a-local-001/traces/` | Legacy per-op chrome traces and a Kineto CPU trace |
| `phase8a-local-001/nsys/` | `phase8a.nsys-rep` (12 MB), Nsight CSV summaries, `nsys_summary.json` (per-case, per-section and per-step attribution), `nsys-section.json` |
| `ac-sanity/` | The Phase 7A comparison before the run |
| `ac-smoke/smoke-9643862/` | AC smoke of the sync and graph sections |
| `battery-diagnostic/smoke-42c01ab/` | **Battery-powered, 35 W cap: diagnostic only**, never combined with AC results |

**Code** (`phase8a/`):
- `profile_gpu.py`, `instrumented.py`, `run_local.sh`;
- `analyze.py`, `nsys_analyze.py`, `archive_evidence.sh`.

**Commits:**
- harness `42c01ab` (v1), `750bada`, `9643862`, `83e6644` (v2; the run's source archive);
- analysis and report in the commit that adds this file.
