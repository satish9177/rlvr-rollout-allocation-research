# Phase 8B protocol — numerically qualified CUDA-graph decoding (frozen before formal GPU measurement)

**Approval:** the bounded protocol in `PHASE_08A_GPU_PROFILING_REPORT.md` §9, approved by the user. This file freezes how it is implemented and judged.
**Formal run:** `phase8b-local-001`, from the source archive of the commit that adds this file. Local RTX 5050 only.

## Scope

**In scope.** An opt-in decoder, `phase8b/graph_decode.py` (`GraphDecoder`), for shared-prefill `fixed4` training groups:
- at most 4 requests per group;
- cap 32;
- static cache length 128 (checked at startup to cover every training prompt plus the cap).

**Out of scope:**
- separate prefill, evaluation and the teacher (unchanged);
- integration into `phase5c/run.py` (only after a GO, under a separate end-to-end protocol);
- continuous batching and allocator tuning.

**What the implementation does:**
- **Unchanged from the qualified path.**
  - Prefill is the qualified eager shared prefill.
  - Selection, behavior capture, EOS handling and compaction are `batched.decode`'s code, with per-request generators and one `torch.multinomial` on a `[1, V]` row per request and token. The sampler is never captured.
- **The graph part.**
  - Static K/V buffers `[4, kv_heads, 128, head_dim]` per layer, with one Transformers `Cache` per width 1–4 made of `StaticLayer` views of the first rows.
  - One captured decode forward per width, largest first, in one shared memory pool.
  - Static inputs: ids, position ids, cache position and a boolean 4-D mask.
  - Compaction gathers surviving rows into the first rows of the buffers.
  - A fingerprint of every parameter and buffer address triggers recapture when storage moves.

**Backends that are not changed:** the historical `hf-serial` backend and the Phase 7 `batched` backend. Their tests still pass.

## Historical B = 1 identity vs this backend's qualification

**The two requirements are separate.**
- **Historical gate G1 (B = 1 bitwise identity with serial).** It applies to the historical serial path and the Phase 7 batched decoder at B = 1. Neither changes here.
- **This backend.** It attends over the full static length with a mask and repeated K/V heads, so it is **not expected to be bitwise identical** to serial or to the eager batched decoder at any width. That loss is reported (`b1_bitwise_serial`), not hidden. Its qualification is the numerical gates below.

## Gates (all must pass; none is relaxed)

**Lifecycle (`lifecycle` section).** "Bitwise" means graph replay vs the same static-cache decoder run eagerly, under the adapter state of that moment.

| Gate | Requirement |
| --- | --- |
| L1 | Forced histories of 5/11/19/32 real tokens: width transitions 4→3→2→1 bitwise. Against the qualified `batched.decode`: identical widths, and chosen-token Δlog p ≤ 1e-4 and TV ≤ 1e-4 |
| L2 | Sampled groups with real EOS on 4 prompts: bitwise, and at least one group with a width transition |
| L3 | Every static K/V slot poisoned with 1e3: bitwise equal to the clean result (unused and future slots masked) |
| L4 | Group A, then group B (other prompt, 3 rows), then A again, plus a fresh decoder instance: all equal bitwise (no stale state) |
| L5 | Adapter reload (in-place `copy_`) zero → synthetic: bitwise, no recapture, logits moved > 1e-3 |
| L6 | In-place AdamW step: bitwise, no recapture, logits moved |
| L7 | Publish, load another policy, reload the published one: bitwise and equal to before publication |
| L8 | Parameter storage replaced (as by re-attaching an adapter): a stale replay with the check bypassed differs from current-weight decoding by > 1e-3 (the hazard), and the decoder recaptures and is then bitwise |
| L9 | Trained checkpoint restored: bitwise |

**Numerical qualification (`equivalence` section)**, under the zero, synthetic and trained adapters. Thresholds are as in Phase 7A.

| Gate | Requirement |
| --- | --- |
| Q1 | Behavior capture ≤ 1e-5, max and mean, on every sampled graph row |
| Q2 | Historical singleton teacher vs captured behavior ≤ 1e-4, max and mean, on every sampled row |
| Q3 | Identical history vs the serial replay: chosen-token Δlog p ≤ 1e-4 and TV ≤ 1e-4 at every step, on sampled and greedy rows |
| Q4 | Every token divergence from serial is reconstructed by the same exponential race on both sides; first-step logits bitwise serial for every sampled row |
| Q5 | Greedy flips only between the serial top 2 with gap ≤ 1e-4; the 4 rows of a width-4 greedy group agree |
| Q6 | Policy identity: after each reload, the first graph-replayed step is within 1e-4 of the serial reference, and nonzero adapters move it by > 1e-3 from the zero adapter |

**Memory (M).** Peak reserved memory of every section ≤ 0.65 × device memory (the 5.17 GiB process cap), and no out-of-memory error.

**Speed (S).**
- **Workload:** the frozen Phase 7A trained-adapter `train/b4_shared` requests (32 requests, 8 groups, cap 32, namespace `phase7a`, `bench-train` seeds), identical for both decoders, with admission, capture checks and row validation in both paths.
- **Method:** one warmup round, then five measured rounds alternating the order of eager and graph.
- **Requirement:** median eager wall / median graph wall ≥ **1.4×**.
- **Excluded from the timed rounds, reported separately:** capture (setup) and the first (cold) graph run after capture.

## Inputs (development only, frozen)

| Section | Inputs |
| --- | --- |
| `equivalence` | Per adapter: the 8 development probe prompts × 4 draws, seeds `derived_seed('phase8b', 'equivalence', adapter, id, draw)`, as 8 groups. Width-1 bitwise report: the first draw of each probe. Greedy: all 32 development prompts, widths 1 and 4, cap 32 |
| `lifecycle` | Seeds `derived_seed('phase8b', 'lifecycle'…)`; the first probes |
| `bench` | The Phase 7A frozen requests |

No held-out data. No subset selection after seeing results.

## Decision

**GO** if and only if L1–L9, Q1–Q6, M and S all pass. Otherwise **NO-GO**:
- the evidence is kept;
- the blocking gate is named;
- nothing is re-tuned against the formal results.

A GO only enables drafting a bounded end-to-end protocol. No training, reward-driven run or held-out evaluation happens in Phase 8B.

**Budget and isolation:**
- At most 30 minutes of local GPU in Phase 8B, development smoke included.
- AC power checked before every GPU run.
- One GPU process at a time.
- The Nsight capture runs as a separate process.

## Development disclosure (before this freeze)

**Development smoke** `smoke-660c53a`:
- separate seed namespace `phase8b-smoke`;
- trained adapter only;
- 2 probe groups and 4 greedy prompts;
- AC power, about 1.6 GPU minutes.

**What it showed:**
- Q1–Q6 passed.
- Speed was 1.91× with identical tokens.
- All lifecycle checks except one passed bitwise.

**The one change made from it** is a check definition in L8. The smoke expected a stale replay to reproduce the old adapter's logits exactly, but the eager prefill reads the new storage, so a stale replay is a mixture of old and new weights. The check now requires the stale replay to differ from current-weight decoding.

**Also added before the freeze:**
- the memory gate M;
- an allocated-memory delta in the setup record.

The decoder code is unchanged since the smoke.
