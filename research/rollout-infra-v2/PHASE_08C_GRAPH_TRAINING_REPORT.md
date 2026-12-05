# Phase 8C — End-to-end CUDA-graph fixed4 RL training qualification

**Qualification: QUALIFIED for the bounded configuration.** Every frozen correctness, lifecycle and resource gate passed on both arms: seed 84143, `fixed4`, cap 32, 24 updates within 96 groups, Qwen3-0.6B FP32, rank-8 adapter, RTX 5050 under WSL2.

**Performance target: met.**

| Comparison | Speedup |
| --- | --- |
| Training loop vs the fresh eager batched reference | **1.35×** (target 1.15×) |
| Same, counting the cold graph capture | 1.32× |
| Full process wall | 1.25× |

**What this does not show.** No learning non-inferiority or equivalence is claimed from one seed. No multi-seed experiment, held-out evaluation or other campaign was started.

**Run details:**
- Protocol frozen and pushed before execution: [`phase8c/PROTOCOL.md`](phase8c/PROTOCOL.md), commit `ebc5786`.
- Formal run `phase8c-local-001`, 13:27–13:30 UTC, AC power.
- About 3 GPU minutes in total, smoke included.

## 1. Integration (Stage 1)

**`phase5c/run.py --rollout-backend graph`** (opt-in; `hf-serial` stays the default, the `batched` path is unchanged):
- **Training groups** run on one `GraphDecoder` per training process. It is built and captured after the adapter is attached.
- **Before every group:**
  - the static K/V cache and mask are zeroed in place (`GraphDecoder.reset`, addresses unchanged);
  - `decode` checks the parameter-storage fingerprint, and a moved storage would trigger a recapture.
- **Unchanged paths:** post-update qualification (and evaluation) use the Phase 7 eager batched decoder; the teacher is the historical singleton forward. Per-request generators and actual behavior-probability capture are as before.
- **Receipts:**
  - `graph.jsonl`: one `capture` event per process, plus a `recapture` event if any;
  - `groups.jsonl`: a per-group `graph` block with steps and widths, reset time, prompt-load, replay and compaction CUDA-event times, capture deltas and the fingerprint.
- **Refused:** `until_mixed` and any non-`fixed4` allocation, groups larger than 4, prompt + cap beyond 128, and every action other than train and evaluation.

**Resume.** A resumed process attaches fresh parameters, so it builds a new decoder, a new empty cache and a new capture.
- The smoke run (`smoke-e2e27a7`, extension seed 91578) trained to v1, then a new process resumed to v2.
- It recorded two capture events (one per process), no recapture, every lifecycle gate passing, and graph-tagged training rows that passed capture and teacher checks.

**Tests** (all pass, inside the staged archive too):
- [`phase8c/test_phase8c.py`](phase8c/test_phase8c.py), 12 tests: refusals, graph receipts against `batched.decode` on a tiny Qwen3, cache reset preserving addresses and results, the fingerprint hash, and the analysis gates on synthetic receipts.
- The Phase 8B (9), 7C (14) and 7A (13) suites.

## 2. Same-session comparison (Stage 2)

**Arms:**
1. `batched-84143`: a fresh eager batched reference.
2. `graph-84143`: the graph candidate.

Both used the same zero initial adapter, frozen schedule, per-request seeds, model, AdamW, workload and verifier, cap 32 and qualification cadence.

**Environment before each arm:**

| Arm | Power | GPU state | Load average |
| --- | --- | --- | --- |
| Batched | AC | P4 idle, 57 °C, no GPU processes | 0.47 |
| Graph | AC | P4 idle, 68 °C (warm from the first arm), no GPU processes | 0.84 |

**Reproduction of the archived Phase 7C `batched-84143`.** The fresh batched arm is **bitwise identical**:
- all 53 groups (seeds, tokens, behavior and phase-1 log probabilities, rewards, advantages, teacher log probabilities);
- all 24 updates (gradient and delta norms, optimizer SHA-256);
- all 25 policy identities;
- all 25 qualifications.

No reproduction difference.

## 3. Correctness gates (Stage 3)

| Gate | Batched | Graph |
| --- | --- | --- |
| Capture ≤ 1e-5 (312 training and qualification rows) | max 1.91e-6 | max 1.91e-6 |
| Singleton teacher ≤ 1e-4, max / mean | 5.63e-5 / 9.12e-6 | 5.67e-5 / 1.32e-5 |
| Backend tag (graph: training `graph`, qualification `batched`) | ✓ | ✓ |
| Published and read back, v0–v24 | ✓ | ✓ |
| Fresh qualification after every update | ✓ | ✓ |
| No stale-policy responses | ✓ | ✓ |
| Finite, nonzero updates | ✓ | ✓ |
| Frozen base weights unchanged | ✓ | ✓ |
| 24 updates within 96 groups (53 groups) | ✓ | ✓ |
| Complete groups | ✓ | ✓ |
| Memory ≤ 5.17 GiB cap (peak reserved) | 2.88 GiB | 3.04 GiB |

**Graph lifecycle:**

| Check | Result |
| --- | --- |
| Capture | One capture in one process (1.02 s); **0 recaptures** |
| Fingerprint | One fingerprint across all 53 groups |
| Graph use | Every group on the graph: 53 prompt loads, 862 replays = steps − 53, 88 compactions |
| Cache reset | Before every group |

**Recaptures.** None occurred, and none were expected: AdamW and `adapter8.reload` update parameters in place, as Phase 8B L5–L7 showed.

## 4. Divergence between the arms

**What never differed:**
- **Tokens:** identical in all 53 training groups and all 25 qualifications (first token divergence: none).
- **Rewards and group decisions:** identical everywhere (first difference: none). The update groups are the same.

**First differences:**
- **Probabilities:** from group 0. Behavior log probabilities differ by at most 2.79e-5, the Phase 8B attention-geometry effect.
- **Adapter identities:** from update 1 (v1). ‖ΔW_graph − ΔW_batched‖_F is 5.75e-6 at v1 (relative 1.0e-4) and 6.10e-6 at v24 (relative 1.5e-5): flat, not growing.
- **Qualification probabilities:** from v1, which follows from the adapter difference. Qualification tokens are identical at every version.

**Trajectories did not diverge**, so the realized training-workload speedup equals the matched-request speedup. Matched-prefix generation over all 53 groups: 27.29 s vs 14.17 s, **1.93×**, close to the controlled Phase 8B 1.77×.

## 5. Performance (Stage 4)

| Component | Archived 7C batched | Fresh batched | Graph | Fresh / graph |
| --- | --- | --- | --- | --- |
| Rollout generation | 43.17 s | 27.29 s | **14.17 s** | **1.93×** |
| Teacher scoring (training) | 13.68 s | 9.04 s | 8.63 s | 1.05× |
| Post-update qualification (eager batched in both) | 22.13 s | 13.32 s | 12.31 s | 1.08× |
| Update: autograd forward / backward / optimizer | 9.04 s | 6.28 s (4.18 / 2.02 / 0.08) | 5.94 s (3.95 / 1.94 / 0.05) | 1.06× |
| Publication and reload | 1.56 s | 0.98 s | 0.97 s | — |
| **Training loop** | 90.72 s | 57.44 s | **42.48 s** | **1.35×** |
| Loop + cold capture (1.02 s) | — | — | 43.50 s | **1.32×** |
| Process elapsed (in-process) | 100.24 s | 66.20 s | 51.47 s | 1.29× |
| Full process wall (campaign log, includes startup and capture) | 108 s | 71 s | 57 s | **1.25×** |
| Generation ms/token | 16.00 | 10.12 | 5.25 | 1.93× |

**Graph generation breakdown** (14.17 s; per-group CUDA events):

| Part | Time |
| --- | --- |
| Prompt prefill (eager), K/V copy and mask | 1.85 s GPU (1.47 s host) |
| Graph replays | 10.32 s GPU over 862 replays, 11.97 ms mean (0.51 s host) |
| Compaction | 0.14 s over 88 compactions |
| Cache reset | 0.03 s host |
| Selection, behavior capture and host bookkeeping | about 1.87 s (remainder) |

**Setup cost:**
- Cold capture of four widths: 1.02 s, once per process.
- No recapture after any of the 24 policy updates.
- Capture is about 7% of the 15 s the graph saved in this run. **The benefit survives every capture and lifecycle cost**, though shorter runs gain proportionally less.

**Memory:**

| | Batched | Graph |
| --- | --- | --- |
| Peak allocated | 2.41 GiB | 2.54 GiB |
| Peak reserved | 2.88 GiB | 3.04 GiB |
| Board peak used | 3,064 MiB | 3,264 MiB |

The graph adds 143 MB allocated at capture (static cache 112 MiB plus the pool).

**Board, graph arm:** median utilization 63.5% vs 48%; median power 61.7 W vs 51.3 W; maximum 86 °C vs 82 °C.

**On the archived reference.** The archived Phase 7C batched run is 1.58× slower than today's fresh batched run on identical work: the 7C session ran on a slower machine state, as noted in the 7C report. The like-for-like comparison is therefore against the fresh reference. Against the archive the graph arm would read 2.14× on the loop, which overstates the effect.

## 6. Decisions (Stage 5)

**Qualification: QUALIFIED.** The opt-in `--rollout-backend graph` is qualified for `fixed4` training rollouts in the tested configuration:
- seed 84143, cap 32, 24 updates within 96 groups;
- Qwen3-0.6B FP32 with TF32 off, rank-8 q/v LoRA on layers 20–27;
- RTX 5050 under WSL2;
- qualification and evaluation on the Phase 7 eager batched decoder.

`hf-serial` stays the default and exact-reproduction reference; the Phase 7 batched backend stays the qualified eager option.

**Performance: target met.**

| Measure | Result |
| --- | --- |
| Training loop | 1.35× (1.32× with capture), target 1.15× |
| Process wall | 1.25× |
| Rollout generation | 1.93× |

What remains of the loop is the teacher (20%), qualification (29%) and the update (14%), which the graph does not touch.

**Not claimed:**
- learning non-inferiority or equivalence (one seed; the adapters already differ at the 1e-5 level);
- behavior at other caps or lengths, on other models or GPUs, or with other allocations;
- token identity in general: it held here, but Phase 7A G5 allows random-stream flips.

## 7. Recommendation for subsequent work (not started)

1. **Multi-seed learning check, before relying on the graph backend for learning claims.**
   - A Phase 7C-style protocol: six seeds × {batched, graph}, alternating, with a fresh held-out bank, the serial evaluator and a frozen non-inferiority margin.
   - It needs new approval and a new bank. Estimated about 15–20 GPU minutes for training plus evaluation.
2. **Optionally, graph decoding for post-update qualification.** That is now 29% of the loop. It needs a separate-prefill graph path (four distinct prompts, a left-padded static mask) and its own Phase 8B-style qualification.
3. **Leave the teacher alone** under the current 1e-4 gate (Phase 8A).

## 8. Evidence

Everything is under [`phase8c/evidence/`](phase8c/evidence/).

**`phase8c-local-001/`:**
- run-level files: `campaign.txt`, `environment.txt` (pre-arm checks), `phase8c.json` (gates, reproduction, divergence, performance), `board.csv.gz`, console logs (tests, both arms, analysis);
- `batched-84143/` and `graph-84143/`:

| Contents | Files |
| --- | --- |
| Receipts | `groups`, `iterations` and `draws` JSONL (gzipped), `updates.jsonl`, `graph.jsonl` (graph arm) |
| Checkpoints and qualifications | `checkpoint-*.json`, `qualified-v*.json` |
| Run records | `result.json`, `state.json`, `identity.json` |
| Policies | All 25 published policies (`policies/v000`–`v024`, safetensors with receipts) |
| Optimizer | The resumable final `optimizer/v024.pt` and `optimizer/SHA256SUMS` of every state |

Intermediate optimizer states stay in the local run directory; their hashes are in `updates.jsonl` and `SHA256SUMS`.

**`smoke-e2e27a7/graph-91578/`:** the resume smoke (two processes, v1 → v2).

**Code:**
- `phase5c/run.py` (graph backend);
- `phase8b/graph_decode.py` (`reset`, `fingerprint_sha`, `GroupTimer`; decoding unchanged);
- `phase8c/`: `analyze.py`, `test_phase8c.py`, `run_local.sh`, `archive_evidence.sh`, `PROTOCOL.md`.
