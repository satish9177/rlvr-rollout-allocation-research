# Phase 9D plan — CPU-only scheduler and mixed-execution feasibility (frozen before evaluation)

**Status:** frozen together with the scheduler, simulator, cost models, tests and synthetic traces, in the commit
that adds this file. Nothing below changes after results are seen.

**Disclosure:** before this commit, the CPU tests (invariants only) and one smoke of the evaluation harness ran.
The smoke covered one trace (`sampled_bursty`, CP1) for C2, D1, D1 + M-int and D2 + κ 0.5, to check the
harness. No definition, constant or trace was changed after it.

**Approval:** a bounded CPU-only study. No GPU execution, kernel implementation, Triton compilation, package
change, cloud resource or training. Phase 9A–9C decisions are not reopened. All outputs are **simulator
predictions**, never GPU measurements, and never a memory, numerical or performance qualification.

## A. Controls (unchanged code)

| Arm | Simulator | Notes |
| --- | --- | --- |
| C0 | `phase9b/paged_sim.py` (reservation, 256 blocks, 32 rows) | Phase 9B engine |
| C1, C2, C3 | `phase9c/chunked_sim.py` | whole / chunked 128 / chunked 64 |

**Reproduction gate:** `phase9c/predict.py` with the checkpoint-1 calibration must reproduce
`phase9c/predictions.json` exactly (it does, bitwise).

**Equivalence gate:** mode `C2` of the new scheduler must give events and token times identical to
`phase9c/chunked.py` on every trace.

## B. Scheduler variants (`phase9d/packed.py`; the only three)

Shared by all variants:
- Iteration order: arrivals → cancellations → one decode token per decoding request → prompt work → emissions.
- Token budget 128; `allowance = 128 − decoding rows` (the whole budget when nothing decoded).
- Reservation admission over the 256 × 16-token pool, `max_active` 32, whole-life reservations held from the
  first prompt work.
- No preemption. Rejection at arrival when blocks(P + cap − 1) > 256.
- A prompt that fits the remaining allowance runs as one full B = 1 prefill item; otherwise it is chunked.
- A long FIFO head may start chunking only as the **first** prompt item of an iteration. This avoids degenerate
  leftover chunks that would still pay a whole forward's fixed cost.
- Under separate execution every item is its own forward, charged its calibrated cost.

| Variant | Rule |
| --- | --- |
| **D1** FIFO packing | After the partial request's chunk (if any), keep packing FIFO heads as whole prompts while each fits the remaining allowance; stop at the first head that does not fit. Nothing behind a partially prefilled request gets prompt work (strict FIFO on prompt work). |
| **D2** bounded bypass | D1, plus: while a request L is in partial prefill, queued requests whose **whole** prompt fits may run before L's chunk in the same iteration. L is guaranteed ≥ ⌈allowance / 2⌉ tokens per iteration (or its remainder), and at most **8** requests may bypass L over its life. Bypassers come from the FIFO head in order; queue skipping among queued requests is never allowed. At most one request is in partial prefill. |
| **D3** idle whole prompts | D1, plus: when no request is decoding at the start of an iteration, the first prompt item (a partial request's remainder or the FIFO head) runs whole, whatever its length. Packing then continues under the normal allowance. Over-budget work therefore never stalls a decoding request. |

The bypass constants (floor ½, limit 8) are fixed here and not tuned.

## C. Execution models (`phase9d/sim.py`, `phase9d/costs.py`)

**Separate** (as the Phase 9C engine): one decode forward, then each prompt item as its own forward.

**Mixed** (hypothetical, not implemented anywhere): decode rows and every prompt item of the iteration share one
forward. All tokens of the iteration are emitted at the end of that forward. A decode-only iteration costs
exactly the separate decode step unless the scenario's attention term differs.

**Planning order:**
- Separate execution plans prompt work after the decode emissions, as the Phase 9C engine does.
- Mixed execution must plan before its single forward, so rows finishing in that forward still hold their
  blocks and rows for that iteration.

**V-sep** (control for the varlen effect alone): separate forwards, with decode attention priced on the sum of
row windows instead of rows × maximum window (α_d 0.95).

Mixed cost:
- `F · φ` (one forward's fixed cost; F = calibrated decode `step_base`), charged only when the forward carries prompt work.
- `step_per_row · w` (decode rows) and sampling for every row that emits.
- `τ` per prompt token (shared projection and MLP).
- Decode attention: padded `w · T_max` or varlen `Σ T_i`, at the calibrated per-row-token coefficient times `α_d`.
- Prompt attention: calibrated chunk window and pair terms times `α_p`.
- Metadata: `μ₀` per mixed forward plus `μ₁` per prompt item.

| Scenario | φ | τ (ms/token) | Decode attention | α_d | α_p | μ₀ / μ₁ (ms) | Host/GPU overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **M-cons** | 1.25 | base full-prefill slope (CP1 0.148) | padded | 1.0 | 1.5 | 3.0 / 0.5 | none |
| **M-int** | 1.10 | base chunk slope (CP1 0.107) | varlen | 1.0 | 1.0 | 1.0 / 0.25 | none |
| **M-opt** (ceiling) | 1.00 | 0.93 × base chunk slope (CP1: the FP32 GEMM floor, 0.88 GFLOP/token at the measured 8.87 TFLOPS = 0.099) | varlen | 0.95 (no gather copy) | 1.0 | 0.3 / 0.0 | prompt work hidden in the decode step's idle GPU time, up to 45% of the decode fixed cost (Phase 8A: GPU busy 27–50%) |
| **M-pad** (no new kernel) | 1.10 | base chunk slope | dense block-diagonal mask over all gathered keys | — | — | 1.0 / 0.25 | none |

**M-pad attention:** `(CP1 pair · N_tok · ΣK + CP1 window · ΣK)`, scaled by the base model's chunk slope relative
to CP1. CP1's pair and window terms are the only calibrated dense-attention coefficients.

**Slopes and the machine state:** the per-token slopes follow the base cost model, so FIT9C runs are priced at
FIT9C's slower state. Jitter applies to every forward, mixed ones included.

M-opt is a **ceiling**, never a prediction.

**Required-performance sweep:** `mixed_κ = decode step + κ · Σ(separate prompt item costs)`, κ = 0, 0.05, …, 1.0.
It answers how much of a separate prompt forward's cost a mixed forward may keep while still meeting P1–P4.

## D. Cost models

| Model | Source |
| --- | --- |
| **CP1** | The checkpoint-1 calibration, unchanged (the basis of the Phase 9C predictions) |
| **FIT9C** | Fitted by `phase9d/fit_costs.py` to the Phase 9C formal measurements, reported separately: decode steps from C0/C1 primary iterations (host times, synchronized); full prefill from C1 items (synchronized); chunks from the instrumented C2/C3 CUDA events |

**Sensitivity** (on FIT9C), with the range taken from the Phase 9C machine-state variation:
- uniform ×0.90 and ×1.15;
- fixed per-forward costs ×0.85 and ×1.15;
- per-token and attention costs ×0.85 and ×1.15;
- multiplicative per-forward jitter (lognormal, σ from the FIT9C decode residuals), seeds 1–5.

## E. Workloads

**Historical** (frozen): `sampled_bursty`, `sampled_steady_4`, `sampled_steady_1`, `pressure_sampled`, with the
Phase 9B realized output lengths (as in `phase9c/predict.py`).

**Synthetic** ([`traces.json`](traces.json), generated by `traces.py` with fixed seeds, frozen here):

| Trace | Shape |
| --- | --- |
| `hol_long_first` | 3 bursts (t = 0, 5, 10 s) of 4 long prompts (250–280 tokens) **then** 4 short ones (20–40) |
| `hol_short_first` | The same requests, short prompts first in each burst |
| `mixed_steady_3` | 36 requests, Poisson 3 req/s, prompts uniform 20–300, outputs 16–160 |
| `burst_then_steady` | 12 requests at t = 0 (mixed lengths), then 24 at 2 req/s |
| `pressure_long` | 32 requests at t = 0, prompts 200–260, output 128: admission limited by blocks, not rows |
| `load_1_0`, `load_1_5`, `load_2_0` | 48 requests from the 24 sampled prompts (cycled, Phase 9B realized lengths), Poisson 1.0 / 1.5 / 2.0 req/s, around this engine's sustained capacity (about 1.4 req/s at 125 tok/s and 91 tokens per request) |

## F. Metrics and comparison targets

**Recorded per run:**
- TTFT p95 and p99; ITL p99; throughput; e2e p95;
- queue (arrival → first prompt work) and prompt span (→ first token);
- fairness: TTFT max, queue p99 and max, first-token order inversions, maximum bypasses of one request;
- concurrency (mean and max decoding rows), peak reserved blocks;
- forward counts (decode, prompt, mixed);
- predicted fixed-cost (dispatch) seconds, attention seconds, and padded-attention waste.

**Comparison targets:** Phase 9C P1–P4 against C0, under the same cost model.
- P1 p99 ITL ≤ 0.80.
- P2 throughput ≥ 0.95.
- P3 p95 TTFT ≤ 1.20 or +150 ms.
- P4 p95 e2e ≤ 1.05.

These are comparison targets for predictions, not qualifications.

**Head-of-line measures for D1:**
- iterations with more than one prompt item;
- extra items packed;
- iterations in which the FIFO head did not fit while a later queued request would have.

## G. Decision questions

These are answered in `PHASE_09D_SCHEDULER_FEASIBILITY_REPORT.md`:
- Can scheduling alone resolve the TTFT/ITL conflict?
- Does packing separate forwards recreate stalls?
- How much does bounded bypass help?
- What mixed-forward cost is required?
- Would a native varlen kernel address both the Phase 9B and Phase 9C problems?
- What is the smallest meaningful GPU experiment?

If the variants show little robust headroom, close scheduler-only optimization.
