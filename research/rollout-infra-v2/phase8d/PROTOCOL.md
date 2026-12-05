# Phase 8D protocol — final multi-seed CUDA-graph learning qualification (frozen before formal generation)

**Approval:** the user approved a six-seed learning comparison before the CUDA-graph optimization track closes.
**Template:** Phase 7C (`phase7c/PROTOCOL.md`). **Formal run:** `phase8d-local-001`, from the source archive of the commit that adds this file. Local RTX 5050, AC power, one GPU process at a time.

## Stage 1 — Phase 8C evidence preserved (done before this freeze)

Both Phase 8C run directories went to the private dataset `AILegend123/rlvr-phase5c-evidence`, complete with every intermediate optimizer state and the resume smoke:

| Local run directory | Dataset path | Files verified |
| --- | --- | --- |
| `phase8c-local-001/runs` | `runs/phase8c-local-001` | 324/324 (98 LFS) |
| `smoke-e2e27a7/runs` | `runs/phase8c-smoke-e2e27a7` | 36/36 |

Verification was by size and by LFS SHA-256 or git blob ID, with no extra or missing file. Locally, every optimizer state matches its `updates.jsonl` SHA-256 and the committed `SHA256SUMS` manifest (24 + 24 + 2), and every policy matches its `policy.json` hashes (25 + 25 + 3). Record: [`phase8c_upload_verification.json`](phase8c_upload_verification.json).

## Arms and seeds

| Arm | Backend |
| --- | --- |
| `batched` (reference) | `fixed4`, Phase 7 eager batched (`--rollout-backend batched`) |
| `graph` (candidate) | `fixed4`, Phase 8C graph (`--rollout-backend graph`): training groups on the graph; qualification on the eager batched decoder |

**Seeds and schedules.** All six Phase 7C training seeds with their unchanged schedules: 84121, 84143 and 84163 (historical), and 91578, 38882 and 10138 (the Phase 7C extension, byte-identical).

**Counterbalanced order.** Fixed by `phase8d/freeze.py:order`: seeds are sorted by SHA-256(`phase8d-order:<seed>`), and the first three run batched first.

| Seed | First arm |
| --- | --- |
| 84121 | batched |
| 84143 | graph |
| 84163 | graph |
| 91578 | batched |
| 38882 | graph |
| 10138 | batched |

Seeds run in the order listed, both arms of a seed back to back. The order is in `order.json` and is a gate.

**Unchanged:**
- Qwen3-0.6B FP32 with TF32 off; rank-8 q/v LoRA on layers 20–27; AdamW (lr 5e-5);
- workload C-V2, verifier V2, the answer-only suffix, cap 32;
- 24 qualified updates within 96 groups; fresh qualification after every update on the eager batched decoder;
- the historical singleton teacher; actual behavior-probability capture; immutable publication with readback; the frozen-base fingerprint;
- graph static-cache reset and the parameter-storage fingerprint before every group;
- all historical numerical and memory thresholds.

## Dataset and evaluation plan (frozen)

- **Held-out bank:** [`bank_c_v2_heldout4.json`](bank_c_v2_heldout4.json), SHA-256 (LF) `063d27b1…40d10f2`, with workload [`workload_c_v2_heldout4.json`](workload_c_v2_heldout4.json) (`faa437f8…a231fa`).
  - 96 questions from the same C generator under namespace `phase8d-heldout4`, 12 per family × level cell.
  - Fresh greedy and sampled evaluation seeds (160 values).
  - **Audit** ([`freeze_audit.json`](freeze_audit.json)): no exact or normalized overlap with the 1,737 questions in 67 tracked dataset files, which include the Phase 7C bank. No collision with 10,160 earlier seed values. Training, extension schedules, calibration, families and development set are unchanged.
- **Retired from confirmatory use:** the Phase 5D, 6B (heldout2) and 7C (heldout3) held-out banks.
- **Evaluation:**
  - The historical serial evaluator (`run.py evaluate-targets`, `hf-serial`) on the control (zero adapter) and all twelve v24 endpoints, greedy and sampled, with the bank's frozen plan.
  - Evaluation starts only after all twelve training processes have exited, and only if all reached v24.

## Gates (all must pass; none is relaxed)

**Per run** (both arms): the Phase 7B/7C gates.

| Gate | Requirement |
| --- | --- |
| Capture | ≤ 1e-5, max and mean |
| Singleton teacher | ≤ 1e-4, max and mean |
| Backend tag | Batched: every row `batched`. Graph: training `graph`, qualification `batched` |
| Publication | Published and read back, v0–v24 |
| Qualification | Fresh after every update, with that seed's frozen qualification seeds |
| Policy | No stale-policy responses |
| Updates | Finite and nonzero |
| Base weights | Frozen weights unchanged |
| Budget | 24 updates within 96 groups |
| Groups | Complete |
| Memory | Peak reserved ≤ 0.65 × 8,546,484,224 bytes |

**Graph runs also:** one capture per process, no recapture, a stable fingerprint, every group on the graph, and the cache reset before every group.

**Campaign:**
- the executed order equals the frozen counterbalanced order;
- evaluation integrity (as in Phase 7C):
  - exact targets in order;
  - the frozen plan order and seeds, with regrading;
  - sampled capture;
  - the serial evaluator only;
  - endpoint identity against the v24 checkpoints;
  - zero-adapter identity of all twelve initial policies;
  - the token ledger and held-out IDs.

## Reported, not gated

- **Reproduction:** each fresh batched run against its archived Phase 7C `batched-<seed>` receipts (rows, updates, optimizer hashes, policy identities, qualifications).
- **First divergences** between the arms: probability, token, reward, group decision, adapter identity and qualification.
- **Parameter drift:** ‖ΔW_graph − ΔW_batched‖ per version.
- **Numerical error distributions.**
- **Performance:**
  - generation, loop, loop with capture and recapture, process wall, qualification and teacher time, tokens;
  - GPU memory, power, temperature and utilization;
  - matched-prefix (controlled) vs realized acceleration;
  - a serial→graph **projection**: Phase 7C's measured serial→batched times this batched→graph. It is labeled a projection because the two were measured in different sessions.

## Learning decision (frozen)

- **Primary statistic:** greedy held-out accuracy, graph minus batched, pooled over six seeds × 96 prompts.
- **Interval:** two-sided 95%, joint prompt × seed bootstrap within strata (`phase6b/decide.bootstrap`), 10,000 replicates, **bootstrap seed 88231**.
- **Rule** (margin −3 pp):
  - **non-inferior** if the lower bound is ≥ −3 pp;
  - **inferior** if the upper bound is < −3 pp;
  - **inconclusive** otherwise.
- **Also reported:** sampled accuracy, per seed, per family, correctness and parsing transitions, and identical-output counts.
- **If every paired difference is zero:** the interval is degenerate, [0, 0]. It is then reported as such, with its limitations: it shows no observed difference on this bank and seeds, and it is not a rate estimate.

**Outcome:**
- If every gate passes and the result is non-inferior: the graph backend is **qualified for the tested multi-seed configuration**, `hf-serial` stays the default and exact-reproduction reference, eager batched stays the qualified fallback, and the CUDA-graph track closes.
- Otherwise: the result is kept and the exact limitation named.
- In either case there is no seed extension, no tuning against held-out results, and no claim of universal equivalence.

**Analysis:** [`analyze.py`](analyze.py), exit 0 (qualified), 47 (gate failed) or 48 (not non-inferior). **Tests:** [`test_phase8d.py`](test_phase8d.py), run before generation together with the 8C, 8B, 7C and 7A suites.
