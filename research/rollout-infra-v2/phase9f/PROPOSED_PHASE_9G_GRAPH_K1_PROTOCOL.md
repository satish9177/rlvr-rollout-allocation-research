# Proposed protocol — Phase 9G: CUDA-graph capture of the K1 paged decode forward

**Status: PROPOSAL ONLY. Nothing is implemented, compiled or run.** It needs separate explicit approval.
Thresholds are proposals, to be frozen (with any changes) at approval and never after results.

## A. Question and basis

Can the qualified K1 decode forward of the Phase 9B/9E paged engine be captured as per-width CUDA graphs, with:
- identical numerics to eager K1;
- an unchanged cache lifecycle;
- a material reduction of the fixed per-step cost that now dominates decoding?

**Basis** (Phase 9F, CPU, from Phase 9E formal evidence):
- K1's decode step is predicted to within 6–7% held-out MAPE by `d ≈ 20.0 ms + 0.53 ms·w + 1.24 µs·ΣT` (in-sample coefficients; correlated features, not causal).
- The width- and length-independent intercept is **76–85%** of K1's decode time on the primary traces, and decode is **79–87%** of their makespan.
- The intercept bundles host dispatch (Phase 8A: about 21 ms of host time and about 1,700 launches per eager forward) with width-independent GPU work (Phase 8A roofline 7.4–9.0 ms; Phase 8B graph replay 9.9–13.3 ms GPU at widths 1–4 on a 128-slot static cache).
- **Bound, not a prediction:** if a graph removed host dispatch but kept about 10–13 ms of GPU work per step, a step on recorded shapes would fall from about 22–30 ms to about 12–20 ms.

## B. Arms

| Arm | Decode forward | Everything else |
| --- | --- | --- |
| **K1e** (control) | Phase 9E `VarlenEngine(kernel='k1')` eager, unchanged | Phase 9B reservation scheduler, eager B = 1 prefill, eager sampler and capture |
| **K1g** (candidate) | The same K1 forward captured once per decode width w = 1 … 32 (largest first, one shared pool) and replayed | Identical: prefill, sampling, behavior capture, admission, cancellation are eager and unchanged |

## C. Graph design (to be implemented after approval)

**Static per-engine input buffers** (fixed addresses, written in place before each replay):

| Buffer | Shape |
| --- | --- |
| `ids` | [32, 1] |
| `positions` | [32, 1] |
| `slots` | [32] int64 |
| `tables` | [32, 256] int32 (the full per-request block-table capacity) |
| `lens` | [32] int32 |
| dummy 4-D mask | [32, 1, 1, 1] |

The width-w graph reads the first w rows.

**K1 inside capture:**
- The Triton launch uses the current stream.
- Grid (w, 8) is fixed per graph. The page loop bound comes from `lens` at run time, so no shape changes.
- K1 is compiled and warmed before capture.

**Cache lifecycle:**
- The KV pool is engine-owned and fixed. Block allocation, release, poisoning and table contents change between replays by in-place writes only.
- Positions ≥ len are never read (K1 masks them in the load).

**Policy safety:**
- The parameter and buffer address fingerprint of Phase 8B; recapture on any storage change.
- In-place weight updates are visible to replay.

**Host synchronization:** none inside the captured region. The attention-implementation switch happens outside capture, and the mask is 4-D, so Transformers' `padding_mask.all()` is not reached.

**Out of scope:**
- prefill capture;
- query length > 1 or mixed prefill/decode;
- scheduler changes;
- graphs for A1;
- training integration.

## D. Gates (before any timed run; failure means BLOCKED)

| Gate | Requirement |
| --- | --- |
| G1 identity | K1g vs K1e on the Phase 9C/9E validation sets (staggered sampled, greedy, boundary prompts): tokens, behavior and phase-1 log-probabilities **bitwise**, and every decode logit row bitwise. If cuBLAS algorithm selection under capture prevents bitwise identity, the run stops as BLOCKED; tolerance-based numerics are not substituted without a new decision |
| G2 historical | N1–N7 of Phase 9E unchanged for K1g against the serial references and the FP64 oracle (V1 on the replayed forward via eager re-execution of the same inputs) |
| G3 lifecycle | Width transitions 32 → 1 and 1 → 32; arrival mid-decode; cancellation of queued and decoding requests; capacity rejection; duplicate refusal; 1e3 poisoning of freed blocks; table rewrites between replays; replay after block reuse. Each must be bitwise to K1e, with 0 ledger violations and all blocks free |
| G4 policy | In-place adapter update between replays changes outputs exactly as eager does; storage replacement triggers a recapture (fingerprint); no stale capture is replayed |
| G5 memory | Graph pool plus engine under the 5.17 GiB cap; capture time and pool size recorded |

## E. Measurements and decision (proposed)

**Development** (bounded):
- capture cost per width;
- replay step latency on the Phase 9E development grid and the recorded shapes (`phase9e/shapes.json`);
- the K1e vs K1g step ratio.

**Formal:**
- `sampled_bursty` and `sampled_steady_4`, 4 counterbalanced K1e/K1g pairs (the Phase 9E rules: uninstrumented, symmetric cooling, watchdog, integrity records);
- diagnostics: `pressure_sampled`, `forced_uniform`, identical-history forced replay.

**Proposed criteria** (median of 4 paired K1g/K1e ratios, both primary traces):

| Criterion | Requirement |
| --- | --- |
| R1 | Median decode step at matched reconstructed shapes ≤ 0.80 |
| R2 | Throughput ≥ 1.10 |
| R3 | p95 e2e ≤ 0.92 |
| R4 | p99 ITL ≤ 1.05 |
| R5 | p95 TTFT ≤ 1.05, or ≤ +50 ms |
| R6 | Peak reserved ≤ 1.15 (graph pool), every run under 5.17 GiB |

**Outcomes:** GO, NO-GO, BLOCKED, INCOMPLETE, with Phase 9E's precedence and integrity rules.

**Predicted from Phase 9F (reported before the run):** the step ratio, and throughput from the recalibrated simulator with the K1 intercept reduced by the measured development replay saving.

## F. Budget and safeguards

- 30 GPU minutes in total (development ≤ 8).
- Local RTX 5050 on AC, one GPU process.
- Phase 9E's cooling, watchdog and integrity machinery.
- No package changes, no TF32, no autotuning, no split-KV, no cloud.

## G. Why this experiment

It targets the measured dominant remaining cost (the fixed per-step term), reuses two qualified components (K1 and the Phase 8B graph discipline), and keeps the numerical contract strict (bitwise to eager K1). It is also the necessary step before any K1 use in the RL rollout path: an eager K1 step (about 21–23 ms predicted at training shapes) is slower than the qualified Phase 8B graph decoder (about 10–13 ms replay), so K1 can only help training if it can be graph-captured.
