# Phase 8C protocol — end-to-end CUDA-graph fixed4 training qualification (frozen before formal execution)

**Approval:** the bounded Phase 8C experiment proposed in `PHASE_08B_CUDA_GRAPH_REPORT.md` §8, approved by the user.
**Formal run:** `phase8c-local-001`, from the source archive of the commit that adds this file. Local RTX 5050, AC power.

## Integration (frozen)

**`phase5c/run.py --rollout-backend graph`** (opt-in; `hf-serial` stays the default, `batched` unchanged):
- **What runs on the graph.** Training groups only (`fixed4`, shared prefill, 4 requests, cap 32). They decode on one `phase8b/graph_decode.GraphDecoder` per training process:
  - static length 128;
  - the decoder is built after the adapter is attached, so a resumed process captures against its own fresh parameters and a new, empty static cache.
- **What stays as before.**
  - Post-update qualification and evaluation of a graph run use the Phase 7 eager batched decoder.
  - The teacher is the historical singleton B = 1 forward.
  - Sampling: per-request generators, actual behavior-probability capture.
- **Before every group:**
  1. the static K/V cache and mask are reset (zeroed; addresses unchanged);
  2. `decode` checks the parameter-storage fingerprint and recaptures if storage moved.
- **Receipts.**
  - `graph.jsonl` gets one `capture` event per process (seconds, fingerprint, memory), and a `recapture` event for any group that recaptured.
  - Each `groups.jsonl` receipt carries `graph`:
    - steps and widths;
    - reset time;
    - prompt-load, replay and compaction GPU and host time (CUDA events);
    - new captures and recaptures;
    - the fingerprint.
- **Refused:**
  - `until_mixed` and any non-`fixed4` allocation;
  - groups larger than 4;
  - a longest training prompt plus cap beyond 128;
  - every action other than `train` and evaluation.

**Tests (pass before the formal run, run again inside it):**
- `phase8c/test_phase8c.py` (12): refusals, receipts, cache reset, analysis gates;
- the Phase 8B, 7C and 7A suites.

**GPU smoke** `smoke-e2e27a7` (extension seed 91578, training data only): v1, then a resumed process to v2. It produced one capture per process, no recapture, and the graph-tagged training rows passed capture and teacher checks.

## Experiment (Stage 2)

**Seed:** 84143, run sequentially in one session.
1. `batched-84143`: a fresh eager batched reference.
2. `graph-84143`: the graph candidate.

**Identical in both arms:**
- zero initial adapter;
- the frozen training schedule and per-request seeds of `phase7c/workload_c_v2_heldout3.json`;
- model, AdamW, workload and verifier;
- cap 32, at most 96 groups, target 24 qualified updates;
- qualification after every update, with the frozen thresholds.

**Before each arm** `environment.txt` records AC power, P-state, power, temperature, clocks, GPU processes and load average. A run that is not on AC stops.

**Out of scope:** held-out evaluation, teacher changes, adaptive allocation, continuous batching.

## Gates (Stage 3; all must pass for qualification; none is relaxed)

**Every Phase 7B/7C per-run gate on both arms** (`phase7b/analyze.correctness`, with the qualification seeds of seed 84143):

| Gate | Requirement |
| --- | --- |
| Capture | ≤ 1e-5, max and mean |
| Singleton teacher | ≤ 1e-4, max and mean |
| Backend tag | Graph arm: training rows `graph`, qualification rows `batched` |
| Publication | Published and read back, policies v0–v24 |
| Qualification | Fresh after every update |
| Policy | No stale-policy responses |
| Updates | Finite and nonzero |
| Base weights | Frozen weights unchanged (fingerprint) |
| Budget | 24 updates within 96 groups |
| Groups | Complete |

**Graph lifecycle (graph arm):**
- one capture per process;
- no recapture (any recapture fails the gate unless the receipts explain it by a storage change, which the frozen run does not expect);
- a stable fingerprint;
- every group decoded on the graph with one prompt load and steps − 1 replays;
- the cache reset before every group.

**Memory (both arms):** peak reserved memory ≤ 0.65 × 8,546,484,224 bytes (the 5.17 GiB process cap).

## Reported, not gated

- **Token identity** between arms, and the first divergence in:
  - probabilities, tokens, rewards and group decisions;
  - adapter identities (update targets) and qualification results.
- **Reproduction** of the archived Phase 7C `batched-84143` receipts by the fresh batched arm (rows, updates, optimizer hashes, policy identities, qualifications), with any difference recorded.
- **Performance** (Stage 4):
  - cold capture;
  - replay, prompt prefill, sampling/capture/host, reset and compaction (graph receipts);
  - generation, teacher, qualification, update (autograd forward, backward, optimizer) and publication;
  - training-loop and process wall, with and without capture;
  - peak allocated, reserved and board memory.

  These are compared against the fresh and the archived batched references.
- **Prespecified expectation:** training loop ≥ **1.15×** faster than the fresh batched reference. A target, not a gate.
- **If trajectories differ:** generation ms/token and the matched-prefix generation ratio are reported as the controlled measure, beside the realized workload speedup.

## Decision (Stage 5)

**Qualification.** If every gate above passes, the graph backend is qualified for this bounded configuration (seed 84143, `fixed4`, cap 32, Qwen3-0.6B FP32 rank-8 adapter, RTX 5050/WSL2). Otherwise it is not qualified: the evidence is kept and the blocker named, with no re-tuning.

**Performance** is decided separately against the 1.15× target, including whether capture and lifecycle costs erase the benefit.

**What is not claimed:** learning non-inferiority or equivalence (one seed). No multi-seed experiment is launched.

**Budget:** at most 30 GPU minutes for Phase 8C, smoke included.

**Evidence kept:**
- every receipt;
- all 25 adapter checkpoints per run;
- the final (v024) optimizer state per run, which makes each run resumable.

Intermediate optimizer states remain in the local run directories; their SHA-256 values are in `updates.jsonl`.
