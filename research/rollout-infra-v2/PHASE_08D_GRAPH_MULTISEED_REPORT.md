# Phase 8D — Final multi-seed CUDA-graph learning qualification

**Decision: QUALIFIED for the tested multi-seed configuration.** All 164 frozen gates passed, and the held-out learning comparison is **non-inferior** under the frozen −3 pp margin.

**The interval is degenerate.** Graph minus batched greedy held-out accuracy is **0.00 pp, joint 95% interval [0.00, 0.00]**, over 6 seeds × 96 fresh prompts. All 576 paired greedy outcomes, and every greedy and sampled output text, were identical between the arms.
- This is a degenerate bootstrap: no paired difference exists to resample.
- It shows **no observed difference on this bank and these seeds**. It is not an estimate of how often the arms could differ, and it is not a claim of universal equivalence.

**Performance.** The graph backend was faster in all six pairs. Pooled over 308 groups per arm:

| Measure | Speedup |
| --- | --- |
| Training loop | **1.27×** (per seed 1.16–1.35×) |
| Training loop, capture included | 1.24× |
| Process wall | 1.18× |
| Rollout generation | **2.00×** |

Post-update qualification, which runs on the same eager batched decoder in both arms, was 8% slower in the graph runs (§6).

**Run details:**
- Protocol frozen and pushed before generation: [`phase8d/PROTOCOL.md`](phase8d/PROTOCOL.md), commit `15c93ad`.
- Formal run `phase8d-local-001`, from source archive `15c93ad`, 15:42–16:15 UTC.
- Local RTX 5050 on AC power at the 70 W limit, one GPU process at a time.
- About 31 GPU minutes: 14.7 for training, 16.5 for the serial evaluation.

## 1. Stage 1 — Phase 8C evidence preserved

Both Phase 8C run directories are in the private dataset `AILegend123/rlvr-phase5c-evidence`. Each file was verified by size and by LFS SHA-256 or git blob ID, with nothing missing or extra.

| Dataset path | Files | Contents |
| --- | --- | --- |
| `runs/phase8c-local-001` | 324/324 | Every intermediate optimizer state |
| `runs/phase8c-smoke-e2e27a7` | 36/36 | The resume evidence |

Locally, every optimizer state matches its `updates.jsonl` hash and the committed `SHA256SUMS`, and every policy matches its `policy.json`. Record: [`phase8d/phase8c_upload_verification.json`](phase8d/phase8c_upload_verification.json).

## 2. Stage 2 — Frozen protocol

**Arms:**
- `batched` (reference): Phase 7 eager batched decoder.
- `graph` (candidate): the Phase 8C graph decoder for training groups, with qualification on the eager batched decoder.

Both are `fixed4` and run all six Phase 7C seeds with their unchanged schedules.

**Held-out bank: `bank_c_v2_heldout4`.**
- 96 new questions, 12 per family × level cell, with 160 fresh evaluation seeds.
- No exact or normalized overlap with 1,737 earlier questions (the Phase 7C bank included).
- No collision with 10,160 earlier seed values.
- The Phase 5D, 6B and 7C held-out banks are retired from confirmatory use.

**Counterbalanced order.** Seeds are ranked by SHA-256(`phase8d-order:<seed>`), and the first three run batched first. The executed order matched exactly (a gate).

| Seed | Order |
| --- | --- |
| 84121 | batched → graph |
| 84143 | graph → batched |
| 84163 | graph → batched |
| 91578 | batched → graph |
| 38882 | graph → batched |
| 10138 | batched → graph |

**Frozen before generation:** the analysis, bootstrap seed 88231 (10,000 joint prompt × seed replicates), the −3 pp margin and the exit codes.

**Tests, from the staged archive:**
- the Phase 8D suite (6 tests);
- the Phase 8C, 8B, 7C and 7A suites (12, 9, 14 and 13 tests).

All passed before the first training process.

## 3. Stage 3 — Training and correctness gates

**Environment.** Every run's pre-run check passed.
- Before the campaign: Windows on AC (`BatteryStatus` 2, `PowerLineStatus` Online); WSL `AC1 online=1`; enforced power limit 70 W, matching Phase 8C on AC; GPU in P4 at 46 °C; no GPU processes; load 0.09; 926 GB free.
- During the run, AC was monitored every 20 s and never dropped.

**All twelve runs reached v24** within the 96-group budget. In each seed both arms used the same number of groups:

| Seed | 84121 | 84143 | 84163 | 91578 | 38882 | 10138 |
| --- | --- | --- | --- | --- | --- | --- |
| Groups | 60 | 53 | 56 | 44 | 39 | 56 |

**Gates.** 11 per batched run × 6, 16 per graph run × 6 (the 11 plus five graph-lifecycle gates), and two campaign gates (counterbalanced order, evaluation integrity): 66 + 96 + 2 = **164 of 164 passed.**

| Gate | Batched (6 runs) | Graph (6 runs) |
| --- | --- | --- |
| Capture ≤ 1e-5 (1,832 rows per arm) | max 2.15e-6 | max 2.15e-6 |
| Singleton teacher ≤ 1e-4, max | 7.30e-5 | 6.63e-5 |
| Singleton teacher ≤ 1e-4, mean (worst row) | 1.41e-5 | 1.50e-5 |
| Backend tag | all `batched` | training `graph`, qualification `batched` |
| Published and read back, v0–v24; fresh qualification; no stale policy | ✓ | ✓ |
| Finite, nonzero updates; frozen base unchanged | ✓ | ✓ |
| 24 updates within 96 groups; complete groups | ✓ | ✓ |
| Peak reserved ≤ 5.17 GiB | 2.75–2.89 GiB | 2.91–3.06 GiB |

**Graph lifecycle (all six graph runs):**
- **Captures:** exactly one per process, cold capture of four widths in 0.88–1.37 s (7.02 s in total).
- **Recaptures:** none, across 144 in-place policy updates.
- **Fingerprint:** one per run.
- **Every group:** ran on the graph, with the cache reset before it.
- **Policy identities:** published, read back and hash-matched at every version.

**Reproduction of Phase 7C.** Each fresh batched run is **bitwise identical** to its archived Phase 7C `batched-<seed>` run, in 6 of 6 seeds:
- every group;
- all 24 updates, including the optimizer SHA-256;
- all 25 policy identities;
- all 25 qualifications.

**Cross-session graph reproduction (reported, not gated).** The Phase 8D `graph-84143` run is bitwise identical to the Phase 8C `graph-84143` run: all tokens, behavior log probabilities, 24 optimizer states and 25 adapters.

## 4. Divergence between the arms and numerical distributions

The same pattern held in every seed:

| Quantity | First difference |
| --- | --- |
| Training tokens | **none**: 308 of 308 groups identical |
| Qualification tokens | **none**: 150 of 150 qualifications identical |
| Rewards, group decisions, update groups | **none** |
| Behavior log probabilities | group 0; max 1.72e-5 to 3.62e-5 per seed (the Phase 8B attention-geometry effect) |
| Adapter identity | update 1 (v1) |
| Qualification probabilities | v1 (follows from the adapter difference) |

**Parameter drift** ‖ΔW_graph − ΔW_batched‖_F stays flat over 24 updates in every seed:

| Seed | v1 | v24 | Relative v1 | Relative v24 | ‖ΔW_batched‖ v24 |
| --- | --- | --- | --- | --- | --- |
| 84121 | 1.59e-5 | 1.60e-5 | 2.8e-4 | 4.5e-5 | 0.354 |
| 84143 | 5.75e-6 | 6.10e-6 | 1.0e-4 | 1.5e-5 | 0.401 |
| 84163 | 2.99e-6 | 3.94e-6 | 5.3e-5 | 1.2e-5 | 0.343 |
| 91578 | 5.00e-6 | 5.42e-6 | 8.8e-5 | 1.4e-5 | 0.401 |
| 38882 | 9.49e-6 | 9.71e-6 | 1.7e-4 | 2.6e-5 | 0.368 |
| 10138 | 9.03e-6 | 9.75e-6 | 1.6e-4 | 2.7e-5 | 0.367 |

**Pooled error distributions** (1,832 training and qualification rows per arm):

| Metric | Arm | p50 | p90 | p99 | max |
| --- | --- | --- | --- | --- | --- |
| Capture max | batched | 1.03e-6 | 1.70e-6 | 1.91e-6 | 2.15e-6 |
| Capture max | graph | 1.03e-6 | 1.67e-6 | 1.91e-6 | 2.15e-6 |
| Teacher max | batched | 7.63e-6 | 2.83e-5 | 4.65e-5 | 7.30e-5 |
| Teacher max | graph | 7.69e-6 | 2.86e-5 | 5.19e-5 | 6.63e-5 |
| Teacher mean | batched | 1.16e-6 | 4.84e-6 | 9.70e-6 | 1.41e-5 |
| Teacher mean | graph | 1.16e-6 | 5.02e-6 | 9.89e-6 | 1.50e-5 |

The two arms have practically the same error distributions. The graph decoder changes probabilities at the 1e-5 level, and in this campaign that changed no sampled token anywhere.

## 5. Stage 4 — Held-out learning comparison

**Evaluation.** The historical serial evaluator (`run.py evaluate-targets`, `hf-serial`) scored the control (zero adapter) and all twelve v24 endpoints, greedy and sampled, with the frozen plan. It ran only after every training process had exited.

**Evaluation integrity passed:**
- exact targets and order;
- the frozen plan and seeds, with regrading;
- sampled capture;
- serial evaluator only;
- endpoint identity against the v24 checkpoints;
- zero-adapter identity of all twelve initial policies;
- the token ledger and held-out IDs.

**Primary statistic (frozen):** greedy accuracy, graph − batched, pooled over 6 seeds × 96 prompts.

| | Batched | Graph | Graph − batched | Joint 95% | Verdict |
| --- | --- | --- | --- | --- | --- |
| Greedy (576 paired) | 67.71% | 67.71% | **0.00 pp** | **[0.00, 0.00]** (degenerate) | **non-inferior** |
| Sampled (192 paired, frozen draw) | 54.69% | 54.69% | 0.00 pp | [0.00, 0.00] (degenerate) | — |

- The prompt-only interval is also [0.00, 0.00].
- There were zero non-zero paired differences.
- **Control:** greedy 56/96 (58.33%), sampled 29/64. Both arms gained +9.38 pp greedy over the control, pooled.

**Per seed** (both arms identical in every cell):

| Seed | Greedy /96 | Gain vs control | Sampled /64 | Graph vs batched transitions | Identical texts (greedy, sampled) |
| --- | --- | --- | --- | --- | --- |
| 84121 | 58 | +2.08 pp | 32 | 0 | 96/96, 64/64 |
| 84143 | 68 | +12.50 pp | 37 | 0 | 96/96, 64/64 |
| 84163 | 64 | +8.33 pp | 34 | 0 | 96/96, 64/64 |
| 91578 | 67 | +11.46 pp | 34 | 0 | 96/96, 64/64 |
| 38882 | 70 | +14.58 pp | 38 | 0 | 96/96, 64/64 |
| 10138 | 63 | +7.29 pp | 35 | 0 | 96/96, 64/64 |

"Transitions" counts correct-to-wrong, wrong-to-correct, parse-gain and parse-loss changes, in both modes. All were zero.

**Per family** (pooled greedy correct of 144; control × 6 in brackets):

| Family | Batched | Graph | Δ |
| --- | --- | --- | --- |
| addsub | 125 (126) | 125 | 0.00 pp |
| fraction | 92 (84) | 92 | 0.00 pp |
| precedence | 101 (54) | 101 | 0.00 pp |
| word | 72 (72) | 72 | 0.00 pp |

**Why the interval is degenerate.** Training tokens never diverged, so both arms trained on identical data. The resulting adapters differ only at the 1e-5 relative level. At that size, every one of the 960 paired held-out generations (576 greedy, 384 sampled) was text-identical under the serial evaluator. The rule (lower bound ≥ −3 pp) is satisfied, but the evidence is "no observed difference", not a measured equivalence rate.
- A longer run, another cap or another schedule could produce a token flip (Phase 7A G5 allows random-stream flips), after which trajectories would diverge.
- This campaign does not bound how large the learning effect would then be.

## 6. Stage 5 — Performance

**Per seed** (all six pairs, none slower on the loop):

| Seed | First arm | Loop B / G (s) | Loop | Loop + capture | Generation | Qualification | Teacher | Process wall B / G (s) | Wall | Projected serial→graph |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 84121 | batched | 59.3 / 51.0 | 1.16× | 1.14× | 1.68× | 0.86× | 0.91× | 75 / 66 | 1.14× | 1.64× |
| 84143 | graph | 64.6 / 47.8 | 1.35× | 1.32× | 2.08× | 1.04× | 0.98× | 82 / 65 | 1.26× | 2.89× |
| 84163 | graph | 69.9 / 53.2 | 1.31× | 1.29× | 2.13× | 0.90× | 0.97× | 87 / 71 | 1.23× | 2.64× |
| 91578 | batched | 59.9 / 45.1 | 1.33× | 1.29× | 2.18× | 0.99× | 0.97× | 76 / 63 | 1.21× | 2.83× |
| 38882 | graph | 53.7 / 44.6 | 1.20× | 1.17× | 1.94× | 0.91× | 0.92× | 69 / 63 | 1.10× | 2.64× |
| 10138 | batched | 73.3 / 57.2 | 1.28× | 1.25× | 2.07× | 0.85× | 0.98× | 87 / 75 | 1.16× | 2.77× |

**Pooled components** (sum over six runs per arm):

| Component | Batched | Graph | Batched / graph |
| --- | --- | --- | --- |
| Rollout generation | 187.68 s | **93.62 s** | **2.00×** |
| Teacher scoring | 55.57 s | 57.98 s | 0.96× |
| Post-update qualification (eager batched in both) | 87.40 s | 94.71 s | 0.92× |
| Update: autograd forward / backward / optimizer | 40.26 s (27.10 / 12.69 / 0.46) | 42.16 s (28.52 / 13.23 / 0.41) | 0.95× |
| Publication and reload | 6.46 s | 6.95 s | — |
| **Training loop** | 380.76 s | **298.93 s** | **1.27×** |
| Loop + cold captures (7.02 s) | — | 305.95 s | **1.24×** |
| Process startup | 56.48 s | 61.86 s | — |
| Full process wall (campaign log) | 476 s | 403 s | **1.18×** |
| Training tokens | 16,219 | 16,219 | identical |
| Qualification tokens | 4,949 | 4,949 | identical |
| Generation ms/token | 11.57 | 5.77 | 2.00× |

**Matched vs realized.** Trajectories never diverged, so the matched-request speedup (identical requests and tokens, all 308 groups) equals the realized one: generation **2.00×**. This is above the controlled Phase 8B benchmark (1.77×) and close to Phase 8C (1.93×). The realized loop speedup is lower than generation, as the Amdahl bound predicts: generation is 49% of the batched loop.

**Components the graph does not touch were slower in the graph runs.** Qualification was 8% slower, the teacher 4% and the update 5%. The cause was not diagnosed; no extra experiment was run, per the constraints.
- The graph arm has 174 MB (166 MiB) more reserved memory in every seed and ran hotter (median 81–85 °C vs 71–84 °C).
- In Phase 8C, the same components were 5–8% *faster* in the graph arm, so the sign is not stable across sessions.
- The loop and wall speedups above already include this cost.

**Order effect.** The mean loop speedup was 1.29× with graph first and 1.26× with batched first. The lowest pair (84121, 1.16×) was the first run of the campaign: its batched arm started from a cold GPU (median 71 °C vs 81–85 °C for every later run).

**Board** (500 ms samples; batched / graph medians over the six runs of each arm):

| | Batched | Graph |
| --- | --- | --- |
| Median utilization | 41–51% | 46–58% |
| Median power | 49.6–52.3 W | 51.2–59.0 W |
| Max power | 66.9–79.6 W | 71.6–74.3 W |
| Median temperature | 71–84 °C | 81–85 °C |
| Max temperature | 83–89 °C | 86–88 °C |
| Board peak used | 2,934–3,080 MiB | 3,134–3,280 MiB |
| Peak allocated | 2.41–2.42 GiB | 2.54–2.56 GiB |

**Evaluation** (serial, 989 s): median utilization 39%, median 46 W, maximum 88 °C, peak 2,470 MiB.

**Serial→graph projection, not measured.** Phase 7C measured serial → batched loop speedups in another session (pooled 1.99×). Multiplying by today's batched → graph gives a **projected 2.54×** pooled (1.64–2.89× per seed). It is a projection only:
- the serial arm was not run in this session;
- today's batched runs are 1.44× faster than the archived Phase 7C batched runs on bitwise-identical work (548.7 s vs 380.8 s pooled loop), so machine state differed between the sessions.

## 7. Stage 6 — Decision

**QUALIFIED for the tested multi-seed configuration.** Every gate passed and the frozen learning rule returned non-inferior. The opt-in `--rollout-backend graph` is qualified for `fixed4` training rollouts in this configuration:
- seeds 84121, 84143, 84163, 91578, 38882 and 10138 with their frozen schedules;
- cap 32, 24 updates within 96 groups;
- Qwen3-0.6B FP32 with TF32 off, rank-8 q/v LoRA on layers 20–27, AdamW 5e-5;
- workload C-V2 with the singleton teacher;
- qualification and evaluation on the eager batched and serial decoders;
- RTX 5050 under WSL2 on AC.

**Backends:**

| Backend | Role |
| --- | --- |
| `hf-serial` | Default and exact-reproduction reference |
| Phase 7 eager `batched` | Qualified fallback |
| `graph` | Qualified opt-in for the tested configuration |

**The CUDA-graph optimization track is closed.** See [`PHASE_08_FINAL_CONCLUSIONS.md`](PHASE_08_FINAL_CONCLUSIONS.md).

**Not claimed:**
- universal equivalence, or a rate of disagreement (the interval is degenerate);
- behavior at other caps, lengths, allocations, models, GPUs or update counts;
- token identity in general: it held for every token here, but it is not guaranteed;
- a measured serial→graph speedup (projection only);
- any explanation of the slower untouched components in the graph arm.

As the protocol required, the seed count was not extended and nothing was tuned against the held-out results.

## 8. Evidence

**Repository:** [`phase8d/evidence/phase8d-local-001/`](phase8d/evidence/phase8d-local-001/), 54 MB.
- Run-level files: `campaign.txt`, `environment.txt` (checks before every run), `phase8d.json` (gates, decision, held-out, performance, reproduction, divergence, drift, numerics, board), `board.csv.gz`, `eval-targets.json`, every console log, `SOURCE_REVISION`.
- Per run (`batched-<seed>`, `graph-<seed>`):
  - receipts: groups, iterations and draws JSONL (gzipped), `updates.jsonl`, `graph.jsonl`;
  - checkpoint and qualification receipts, `result.json`, `state.json`, `identity.json`;
  - all 25 policy receipts, the v24 adapter, and the resumable final optimizer state `optimizer/v024.pt`.
- `evaluate/`: every held-out evaluation receipt.
- `checkpoints.sha256`: SHA-256 of all 589 adapters and AdamW states in the run.

**Private dataset:** `runs/phase8d-local-001` holds the complete run directory, every intermediate adapter and optimizer state included.
- Upload: 1,948 of 1,948 files (589 LFS), verified file by file by size and SHA-256 or git blob ID (§1 method), with 0 mismatches and 0 extra files.
- Receipts: in all 12 runs, every optimizer state (24 per run) matches its `updates.jsonl` hash and `checkpoints.sha256`, and every policy (25 per run) matches its `policy.json` and `checkpoints.sha256`.

Record: [`phase8d/phase8d_upload_verification.json`](phase8d/phase8d_upload_verification.json).

**Code:** [`phase8d/`](phase8d/): `freeze.py`, `analyze.py`, `test_phase8d.py`, `run_local.sh`, `archive_evidence.py`, `PROTOCOL.md`, the bank, the workload, the audit and the order.
