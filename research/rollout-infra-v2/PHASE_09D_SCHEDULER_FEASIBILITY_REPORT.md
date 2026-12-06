# Phase 9D — Scheduler and mixed-execution feasibility (CPU only)

**Status: complete.**
- CPU-only simulator study: no GPU process, kernel, Triton compilation, package change, cloud resource or training.
- **Every performance number below is a simulator prediction unless it is labelled *measured*.** Nothing here
  qualifies memory, numerics or performance.
- Phase 9A–9C decisions are not reopened.

## Answers

| # | Question | Answer (predictions) |
| --- | --- | --- |
| 1 | Can scheduler-only changes resolve the TTFT/ITL conflict? | **No. Close scheduler-only optimization.** None of D1–D3 meets P1–P4 on both primary traces under any of 13 cost conditions. The best gain is D1's −160 ms of p95 TTFT on bursty, against C2's +965 ms excess, and D1 is *worse* than C2 on steady_4. Even with prompt work made free (κ = 0 below), the bursty P3 still fails by +268 ms: the frozen 128-token budget, not execution speed, limits a burst |
| 2 | Does packing separate prompt forwards recreate stalls? | **Yes.** D1 runs up to 4 prompt forwards in one iteration. Max ITL on bursty rises from 100 to 177 ms; p99 ITL rises from 103 to 121 ms on steady_4 and from 99 to 162 ms on pressure_sampled (2.46× C0). Under a mixed forward the same packing is harmless (ITL p99 flat at 63–65 ms) |
| 3 | How much does bounded short-prompt bypass help? | **Little, and it costs ITL.** Against D1: bursty p95 TTFT +43 ms *worse* and p99 ITL +17 ms, with 8 first-token inversions. On `hol_long_first` it fails P1 (1.23×). It only shortens the *maximum* queue wait at light load (load_1_0: 267 → 156 ms) |
| 4 | How much acceleration does a mixed forward need? | **Near-total.** With padded attention (the C0 kernel), no κ ≥ 0 passes bursty P3. Against a fair baseline with the same varlen attention, only the optimistic ceiling (M-opt, effective κ −0.15 to +0.05, i.e. a 128-token chunk almost hidden inside the decode step) meets P1–P4 on both primary traces. Its bursty margin is 17–40 ms. Against padded C0 it fails at the slower machine states in 3 of 11 sensitivity variants; against the varlen baseline it was evaluated under CP1 and FIT9C only (see the correction below). The intermediate scenario (κ ≈ 0.12–0.32) does not pass. The ceiling is a bound, not a prediction |
| 5 | Would one native varlen kernel address both the Phase 9B padded window and the Phase 9C mixed-execution need? | **Yes for 9B, and as a prerequisite for 9C.** Padded-window attention is about 19–20% of *measured* C0 decode time on the primary traces (a model estimate on measured schedules). Varlen decode alone on the unchanged C0 scheduler is predicted at **+9–22% throughput and 0.69–0.80× p95 e2e**, the largest effect in this study. The same kernel extended to query length > 1 is required for a mixed forward; without it (M-pad) mixing is weaker and fails bursty P3. It is not sufficient for the Phase 9C criteria, because bursty TTFT is bounded by the token budget |
| 6 | Smallest meaningful GPU experiment? | **Decode-only varlen, block-table-aware attention on the unchanged Phase 9B scheduler.** A no-custom-kernel jagged-SDPA arm and a Triton kernel arm, against A1 gather. It tests the largest predicted effect and the largest modelling uncertainty (host-bound overlap). Protocol proposed in [`phase9d/VARLEN_ATTENTION_PROTOCOL_PROPOSAL.md`](phase9d/VARLEN_ATTENTION_PROTOCOL_PROPOSAL.md); not implemented, not approved |

**Run details:**
- Frozen plan [`phase9d/PLAN.md`](phase9d/PLAN.md), committed and pushed as `9216277` before evaluation.
- That commit also froze the code, tests, cost models and synthetic traces.
- Disclosed in the plan: one harness smoke (`sampled_bursty`, CP1) ran before the freeze. Nothing was changed after it.
- Evaluation: [`results.json`](phase9d/results.json), 169 s of CPU, 0 scheduler violations.
- Post-hoc additions, written after results were seen and disclosed: [`analysis.py`](phase9d/analysis.py) (the C0-varlen control, effective κ) and [`consolidate.py`](phase9d/consolidate.py) (measured evidence).

## 1. Stage 1 — measured components (Phase 9A–9C evidence)

From [`consolidated.json`](phase9d/consolidated.json), computed from committed raw evidence unless marked *reported*.

| Component | Measured | Notes |
| --- | --- | --- |
| Queueing delay (mean; bursty / steady_4) | C0 206 / 250 ms · C1 386 / 332 · C2 544 / 503 · C3 705 / 754 | Arrival → first prompt work (9C) |
| Prompt-processing span (mean) | C0 64 / 63 ms · C2 135 / 137 · multi-chunk prompts: C2 231 / 233, C3 373 / 395 | First prompt work → first token |
| Interleaved decode per multi-chunk prompt (C2, steady_4) | **106 ms** (CUDA events) to **137 ms** (host upper bound) | Host decode time includes the spilled GPU work of the preceding unsynchronized chunk |
| Additional chunk execution per multi-chunk prompt (C2) | **38 ms** (CUDA events) to **4.6 ms** (host lower bound); C3: 82 / 61 ms | Not only launch overhead: per-forward dispatch, extra projection/MLP launches, prefix gather and attention, final sampling |
| Serialization share of the added span | C2 **74–98%**, C3 **72–78%** | Attribution, not a causal estimate: CUDA-event chunk times are compared with synchronized C1 host times |
| Padded-window attention | **19–20%** of C0 decode time (bursty, steady_4), 12% (steady_1), 0.6% (pressure) | FIT9C per-row-token coefficient × (rows × max window − Σ windows) on the measured C0 decode steps. Calibration grid: 32 × 448 step 137 ms vs 32 × 64 48 ms |
| Host dispatch (*reported*, Phase 8A) | Eager forward about 21 ms of host time, flat in B; 1,764 kernels per decode step; decode GPU kernels 11.8–12.6 ms at B = 4; GPU busy 27–50% | Long contexts are GPU-bound (B = 8 × 490: 44 ms GPU vs 21 ms host) |
| KV gather | **4.9%** of C0 decode time (9C instrumented); Phase 9B reported 2.7–5.3% at width 8 | |
| Allocator-reserved memory | Workspace 114–129 MiB in every arm; allocator cache 185–397 MiB (C0) vs 352–529 MiB (C1–C3) | Peak reserved 3.40–3.75 GiB |

## 2. Controls and cost models

**Controls reproduce:**
- `phase9c/predict.py` with the checkpoint-1 calibration regenerates `phase9c/predictions.json` **bitwise** (a test).
- The new scheduler's `C2` mode gives events, admissions and token times identical to the frozen `chunked_sim`, on all 12 traces under both cost models (a test).
- The post-hoc C0 copy used for the varlen control reproduces `phase9b/paged_sim` exactly on all 12 traces.

**Cost models** (CP1 is the original calibration; FIT9C is the fit to the Phase 9C formal measurements, [`costs_fit9c.json`](phase9d/costs_fit9c.json)):

| Parameter | CP1 | FIT9C | FIT9C fit quality |
| --- | --- | --- | --- |
| Decode fixed / per row / per row-token | 24.3 ms / 0.32 ms / 7.2 µs | 19.8 ms / 0.52 ms / 10.5 µs | 7,473 steps, RMSE 3.7 ms, log σ 0.10 |
| Full prefill fixed / per token | 27.8 ms / 0.148 ms | 30.6 ms / 0.222 ms | 248 items, RMSE 6.2 ms |
| Chunk fixed / per token / per window token / per pair | 24.9 ms / 0.107 ms / 0.35 µs / 0.087 µs | 21.2 ms / 0.171 ms / 23.8 µs / 0 | 98 CUDA-event items, RMSE 2.9 ms |

**FIT9C is in-sample.** It reproduces the measured Phase 9C outcomes closely, but it was fitted on them, so this is not independent validation:
- C2 bursty p95 TTFT +1.04 s predicted, +1.04 s measured;
- steady_4 +0.61 s predicted, +0.55 s measured;
- p99 ITL ratios 0.44 / 0.71 predicted, 0.43 / 0.66 measured.

Its per-token costs are 1.5–1.6× CP1's, matching the thermally limited 9C session.

## 3. Scheduler variants (separate forwards, as the Phase 9C engine)

Ratios against C0 under the same cost model. P3 shows the p95 TTFT increase.

| Arm | bursty CP1 | bursty FIT9C | steady_4 CP1 | steady_4 FIT9C |
| --- | --- | --- | --- | --- |
| C2 (control) | ITL 0.48 · **+965 ms** · e2e 1.09 | 0.44 · **+1044** · 1.06 | 0.65 · **+662** · 1.05 | 0.71 · **+606** · 1.03 |
| **D1** FIFO packing | 0.48 · **+805** · 1.09 | 0.45 · **+917** · 1.06 | 0.76 · **+721** · 1.05 | **0.82** · **+718** · 1.04 |
| **D2** bounded bypass | 0.57 · **+848** · 1.08 | 0.52 · **+921** · 1.05 | **0.85** · **+732** · 1.05 | **0.90** · **+755** · 1.03 |
| **D3** idle whole prompts | identical to D1 | identical to D1 | identical to D1 | identical to D1 |

Bold marks a failed criterion. Throughput is 0.96–0.97 in all cases (P2 passes).

**Verdicts:**
- D1–D3 meet P1–P4 on both primary traces in **0 of 13** cost conditions.
- Across all 12 traces they pass 0–1 (CP1) and 3 (FIT9C), all light or long-arrival traces.
- D3 never differs on the primary traces: a long FIFO head never meets an iteration with no decoding rows there. It helps slightly on `sampled_steady_1` (FIT9C +111 vs +127 ms).

### Strict FIFO packing and head-of-line blocking (CP1)

| Trace | Prompt iterations | Multi-item iterations | Extra items | Max items | HOL-blocked iterations | Iterations behind a partial prefill | D1 vs C2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sampled_bursty | 39 | 4 | 9 | 4 | 5 | 5 | p95 TTFT −160 ms, max ITL 100 → 177 ms |
| sampled_steady_4 | 40 | 5 | 8 | 4 | 1 | 4 | p95 TTFT +59 ms, p99 ITL 103 → 121 ms |
| pressure_sampled | 11 | 10 | 21 | 4 | 1 | 0 | p99 ITL 99 → 162 ms |
| hol_long_first | 38 | 3 | 9 | 4 | 8 | 11 | p95 TTFT −144 ms |

**Packing finds only modest extra work**, 2–21 items per run:
- A long head blocks the queue at an iteration boundary (HOL-blocked).
- A partially prefilled long prompt blocks everything behind it for its 3 iterations (behind-partial).

**Head-of-line blocking remains**, and the extra work that packing does find lengthens the iteration, so the decode gap grows by a whole forward per item.

### Bounded bypass

- D2 performed 8–11 bypasses per bursty or HOL trace (at most 4 per partial request; the limit of 8 was never reached) and produced 8–11 first-token inversions.
- With separate forwards, the bypassing prompts run inside the iteration that also carries the long prompt's chunk, which lengthens it. On `hol_long_first` p99 ITL rises from 86 to 135 ms.
- p95 TTFT does not improve: bursty 1.230 → 1.273 s. The long prompts the shorts bypass are themselves the p95 tail.

## 4. Mixed-forward feasibility (hypothetical execution)

### Scenarios (D1 schedule) vs C0

| Scenario | bursty CP1 | bursty FIT9C | steady_4 CP1 | steady_4 FIT9C | Effective κ (median) | Increment per mixed iteration |
| --- | --- | --- | --- | --- | --- | --- |
| M-cons (padded) | 0.43 · **+603** · 1.00 | 0.42 · **+716** · 1.00 | 0.59 · **+350** · 1.00 | 0.67 · **+472** · 1.01 | 0.75 / 0.88 | 29 / 40 ms |
| M-pad (no new kernel) | 0.35 · **+367** · 0.92 | 0.35 · **+417** · 0.88 | 0.47 · **+154** · 0.94 | 0.55 · −167 · 0.94 ✓ | 0.20–0.26 / 0.36–0.41 | 9–11 / 17–19 ms |
| M-int | 0.30 · **+326** · 0.79 | 0.29 · **+323** · 0.69 | 0.41 · **+154** · 0.77 | 0.45 · −224 · 0.73 ✓ | 0.12–0.14 / 0.18–0.32 | 5–10 / 10–17 ms |
| M-opt (ceiling) | 0.23 · +116 · 0.74 ✓ | 0.24 · +109 · 0.65 ✓ | 0.32 · −5 · 0.72 ✓ | 0.37 · −343 · 0.68 ✓ | −0.15 to −0.08 / −0.06 to 0.05 | −5 to −3.5 / −3.5 to +3.4 ms |

**How to read the table:**
- Cells show ITL p99 ratio · p95 TTFT increase · p95 e2e ratio.
- ✓ marks all four of P1–P4 passing.
- Effective κ is the mixed forward's cost above the *padded* decode step, divided by the separate prompt-item costs.

**The comparison with C0 flatters every varlen scenario** (M-int, M-opt), because C0 keeps padded attention.

**Against a C0 with the same varlen decode attention** (post-hoc control; C0-varlen alone gives throughput 1.09–1.22× and p95 e2e 0.69–0.80× vs C0):

| Arm vs C0-varlen | bursty CP1 | bursty FIT9C | steady_4 CP1 | steady_4 FIT9C |
| --- | --- | --- | --- | --- |
| C2 + V-sep (varlen, separate forwards) | **+814 ms**, e2e **1.11** | **+819**, **1.09** | **+382**, **1.07** | **+554**, 1.05 |
| D1 + M-int | **+342**, 1.01 | **+324**, 1.00 | **+207**, 0.97 | **+254**, 0.98 |
| D1 + M-opt (ceiling) | +133 ✓ | +110 ✓ | +47 ✓ | +134 ✓ |

**Only the ceiling passes**, by 16–40 ms on the P3 allowance where it is tightest.

### Required performance (κ sweep: mixed = padded decode step + κ × separate prompt costs)

| Schedule | bursty: passing κ | steady_4 CP1: passing κ | steady_4 FIT9C: passing κ | bursty p95 TTFT increase at κ = 0 |
| --- | --- | --- | --- | --- |
| C2 | none | none | ≤ 0.50 | +417 / +456 ms |
| D1, D2, D3 | none | none | ≤ 0.45 | +268 to +277 ms |

**Why even free prompt work fails bursty P3:**
- Each burst carries 928, 1,402 and 1,182 prompt tokens.
- With at most 128 − w tokens per iteration and a decode step in every iteration, a burst needs ≥ 8–11 decode-interleaved iterations.
- C0 prefills the whole burst in one loop (about 0.42 s) before decoding.
- This is the ITL/TTFT conflict itself, set by the budget. Changing the budget would be a tuning campaign and is not proposed.

### Sensitivity (FIT9C: uniform ×0.90/×1.15, fixed ×0.85/×1.15, variable ×0.85/×1.15, five jitter seeds with σ 0.10)

> **Correction (added in Phase 9E, Stage 1; no result changed).** Every count in this table compares an arm with the
> **padded** C0 (`results.json` → `sensitivity`, summarized by `analysis.py::robustness`). The stricter post-hoc
> C0-varlen comparison (section 4) was evaluated under **CP1 and FIT9C only**, never under the 11 sensitivity
> variants. The 8/11 for D1 + M-opt therefore does **not** establish robustness against the varlen baseline: against
> it, M-opt's ceiling was shown to pass in 2 of 2 evaluated cost conditions, with P3 margins of 16–40 ms, and its
> behaviour under the sensitivity variants is unknown.

| Arm | Both primary traces pass | bursty | steady_4 |
| --- | --- | --- | --- |
| C1, C2, C3, D1, D2, D3 | **0 / 11** | 0 | 0–1 |
| C2 / D1 / D2 + M-int | **0 / 11** | 0 | 11 |
| D1 + M-cons | 0 / 11 | 0 | 0 |
| D1 + M-pad | 0 / 11 | 0 | 11 |
| D1 + M-opt (ceiling) | **8 / 11** | 8 (fails at ×1.15 uniform, fixed and variable) | 11 |

### Synthetic traces (frozen in `traces.json` before evaluation)

Traces passing all of P1–P4 vs C0, out of 12 (CP1 / FIT9C):

| Arm | Pass count |
| --- | --- |
| D1 | 0 / 3 |
| D2 | 1 / 3 |
| D3 | 0 / 3 |
| C2 + V-sep | 3 / 6 |
| D1 + M-cons | 4 / 3 |
| D1 + M-pad | 6 / 7 |
| D1 + M-int | 7 / 8 |
| D1 + M-opt | 10 / 10 |

**Where every arm fails:**
- **Pressure traces fail P1 in every decode-first arm, the ceiling included** (ITL 0.93–0.99×). C0 prefills every admissible request before decoding and then decodes undisturbed. Under mixed execution the decode-first arms trade that ITL for 0.85–0.97× p95 TTFT.
- **The HOL traces fail P3 except under mixed execution.** `hol_long_first` passes with D1 + M-int (+125 ms) and D1 + M-opt; `hol_short_first` only with M-opt.
- **The load sweep (1.0–2.0 req/s) passes with M-int and above.** Scheduler-only arms fail P3 at every load (+193 to +411 ms).

## 5. What is measured and what is simulated

**Measured** (Phase 9A–9C GPU evidence, section 1):
- queueing and span;
- the interleaved-decode and chunk-execution bounds;
- KV gather share;
- allocator memory;
- decode, prefill and chunk timings (FIT9C inputs).

**Simulated:**
- every arm, ratio and verdict in sections 3–4;
- the padded-attention *share* (a coefficient applied to measured schedules);
- every mixed-forward number.

**Mixed-forward costs are assumptions**, grounded in Phase 8A (dispatch, GEMM floor, GPU idle share), the Phase 9B width/window calibration and Phase 9C CUDA events.

**Not modelled:**
- GPU memory, numerics, kernel efficiency, thermal dynamics (beyond scaling and jitter);
- the host-bound floor of a decode step. The additive cost model may credit attention savings that a host-bound step would hide, which is why the proposed GPU experiment measures them.

## 6. Decision and next step

1. **Close scheduler-only optimization.** Packing, bypass and idle-whole rules give at most about 16% of C2's bursty TTFT excess back on one trace and lose ITL elsewhere. No variant passes robustly. No further scheduler tuning is proposed.
2. **Mixed prefill/decode execution is not justified on its own predicted merits** under the frozen 128-token budget. It reaches the Phase 9C criteria only at an optimistic ceiling and only narrowly.
3. **The evidence points to varlen, block-table-aware decode attention.** It addresses the Phase 9B padded-window cost directly; its predicted gains are the largest seen here and depend least on optimistic assumptions. It is also the prerequisite for any later mixed forward.
4. **Proposed next GPU experiment** (not started; needs approval): [`phase9d/VARLEN_ATTENTION_PROTOCOL_PROPOSAL.md`](phase9d/VARLEN_ATTENTION_PROTOCOL_PROPOSAL.md).
   - Decode-only varlen attention on the unchanged Phase 9B scheduler.
   - Arms: A1 gather (control), K0 jagged SDPA (no custom kernel) and K1 Triton block-table kernel (FP32 IEEE).
   - Gates: the frozen N3 tolerances plus block-poisoning.
   - Proposed GO: ≥ 1.05× throughput and ≤ 0.95× p95 e2e on both primary traces, with no ITL or TTFT regression.
   - Mixed execution (query length > 1, then a fused forward) would follow only under separate approval and only if E1 is GO.

## 7. Limitations

- Predictions only. The ratios rely on a linear, additive cost model; host/GPU overlap appears only in the M-opt ceiling.
- FIT9C is fitted on the Phase 9C measurements, so its agreement with them is in-sample. Its chunk window coefficient (23.8 µs per prefix token) is used only within the measured prefix range (≤ 280 tokens).
- The mixed scenarios are prespecified assumptions, not measurements. M-pad's dense-attention coefficient comes from CP1's chunk pair term, scaled to the machine state.
- The C0-varlen control, effective κ and Stage 1 consolidation are post-hoc. They add comparisons; they change no frozen arm or verdict in `results.json`.
- Mixed execution plans before its forward, so rows finishing in that forward still hold their blocks for one more iteration (slightly conservative). Separate execution follows the 9C engine's order exactly.
- The D2 constants (floor ½, limit 8) were fixed in advance and not tuned. Other bypass rules were not explored, by design (at most three variants).

## 8. Files (`phase9d/`)

| File | Content |
| --- | --- |
| `PLAN.md` | Frozen plan: variants, scenarios, cost models, traces, metrics (commit `9216277`) |
| `packed.py` | `PackedScheduler`: modes C2 (equivalence), D1, D2, D3; subclasses the unmodified `phase9c/chunked.py` |
| `sim.py`, `costs.py` | Simulator; CP1/FIT9C costs, scenarios, κ, jitter |
| `fit_costs.py`, `costs_fit9c.json` | FIT9C fit to the Phase 9C formal evidence |
| `traces.py`, `traces.json` | Historical loader (frozen `phase9c/predict.py`) and the 8 frozen synthetic traces |
| `test_phase9d.py` | 14 CPU tests (all pass), including the reproduction and equivalence tests |
| `evaluate.py`, `results.json` | Full evaluation (12 traces × 2 models × 25 arms, κ sweep, 11 sensitivity variants) |
| `analysis.py`, `analysis.json` | Post-hoc: C0-varlen control, effective κ, packing/bypass tables, robustness |
| `consolidate.py`, `consolidated.json` | Stage 1 measured components |
| `VARLEN_ATTENTION_PROTOCOL_PROPOSAL.md` | Proposed next GPU experiment (not approved) |

Historical simulators, backends and evidence are unmodified. GPU time used in Phase 9D: **0**.
