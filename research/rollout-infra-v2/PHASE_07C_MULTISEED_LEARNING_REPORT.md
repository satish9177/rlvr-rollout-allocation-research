# Phase 7C — Multi-seed batched versus serial `fixed4` learning qualification

**Decision.**
- **The batched backend is QUALIFIED for the tested multi-seed `fixed4` workload.**
- **Correctness gates:** all 125 frozen gates passed:
  - 120 per-run gates;
  - 3 bitwise reproductions of Phase 6B;
  - campaign order;
  - evaluation integrity.
- **Learning:** non-inferiority is established under the frozen rule.
  - Δ (batched − serial greedy held-out accuracy, six paired seeds) is **0.00 pp**, with joint 95% bootstrap interval **[0.00, 0.00] pp**.
  - The margin is −3 pp.
- **Scope of the qualification:**
  - Qwen3-0.6B FP32, rank-8 LoRA, AdamW;
  - cap 32, 24 qualified updates within 96 groups;
  - the C-V2 arithmetic distribution.
- **`hf-serial` remains the default**, the exact-reproduction reference and the fallback.
- There is no claim for other models, longer contexts or other training configurations.
- No further optimization campaign has been started.

**Read the interval carefully.**
- It has zero width because the two arms produced **identical text on every one of the 960 held-out outputs**: 6 seeds × (96 greedy + 64 sampled).
- That is a property of this sample. It is not a bound on how far the backends could differ elsewhere.
- The two arms' weights do differ, by about 1e-5. The result shows those differences did not change any decoded output here; it does not make the trajectories identical.
- Batched is not claimed to be equivalent to serial beyond what was observed.

**Execution.**
- Run `phase7c-local-001`, from frozen archive `883c85f`, on 2026-12-05 between 07:53 and 08:46 UTC.
- Local RTX 5050, one GPU process at a time.
- No HF Jobs, Qualia, vLLM or paid resources.

**Protocol:** [`phase7c/PROTOCOL.md`](phase7c/PROTOCOL.md), approved by the user and committed and pushed before any Phase 7C generation. It freezes the plan in [`phase7b/MULTISEED_LEARNING_PROTOCOL.md`](phase7b/MULTISEED_LEARNING_PROTOCOL.md).

**Evidence:**
- In the repository: [`phase7c/evidence/phase7c-local-001/`](phase7c/evidence/phase7c-local-001/).
- In the private dataset `AILegend123/rlvr-phase5c-evidence`: the full 1.1 GB run under `runs/phase7c-local-001`.

## Stage 1 — Phase 7B evidence preservation

- The complete Phase 7B run directory (191 MB, 355 files) is in the private dataset under `runs/phase7b-local-001`.
- **Verification, file by file against the local copy:**
  - 355/355 present, with no extra files;
  - sizes equal;
  - SHA-256 equal for the 100 LFS files;
  - Git blob ID equal for the rest.
- All 98 entries of the committed [`checkpoints.sha256`](phase7b/evidence/phase7b-local-001/checkpoints.sha256) match the dataset's LFS SHA-256.
- No credentials are in the repository; the token stays in the local Hugging Face cache.

## Stage 2 — Freeze (commit `883c85f`, pushed before generation)

| Item | Frozen value |
| --- | --- |
| Seeds | Historical 84121, 84143, 84163, plus new **91578, 38882, 10138**, derived from namespace `phase7c-training-seeds`, not chosen |
| New schedules | Historical generator ([`schedules.py`](phase7c/schedules.py)) under namespace `phase7c-schedules`: a new cell-balanced order of the same 192 training questions, with fresh draw seeds. A test shows the generator reproduces the three historical schedules exactly. |
| Held-out bank | 96 fresh questions, 12 per family × level, from the same C generator under namespace `phase7c-heldout3`. Fresh greedy seeds for 96 prompts; sampled seeds for 32 prompts × 2 draws. |
| Uniqueness | [`freeze_audit.json`](phase7c/freeze_audit.json) scanned every tracked JSON/JSONL(.gz) file in the repository: 51 files with questions, 1,641 prior questions and 7,297 prior seed values. **0** exact overlaps, **0** whitespace/case-normalized overlaps, **0** seed collisions. |
| Unchanged | Model, verifier V2, suffix, instruction, development set, calibration seeds, training questions, historical schedules (byte-identical), adapter, optimizer, cap 32, 24/96 budget, every numerical gate |
| Analysis | [`phase7c/analyze.py`](phase7c/analyze.py), Phase 6B `decide.bootstrap`, 10,000 replicates, **bootstrap seed 87019** |

**Seed handling and admission.** The [`run.py`](phase5c/run.py) change:
- `--seed` now accepts a historical seed or one of the workload's extension seeds. Any other seed is refused before the model loads.
- Historical schedules are read exactly as before. Extension schedules live in a separate `training_extension` key.
- `workload()` rebuilds each extension schedule from the bank's own training questions and rejects any mismatch.

Admission is still inherited from Phase 5D (cap 32) through `admission_equivalent`, which is not bypassed:
- it compares everything it compared before, including the historical schedules;
- it now also rejects an extension that fails regeneration.

The tests confirm:
- it accepts the Phase 7C workload;
- it rejects an edited extension, an edited historical schedule and an edited development set.

The serial runs of the three historical seeds then reproduced Phase 6B bit for bit (below).

**Tests.**
- 14 Phase 7C CPU tests ([`test_phase7c.py`](phase7c/test_phase7c.py)) pass from the staged archive.
- So do the 13 Phase 7B tests.

**Pre-freeze disclosure.** The only pre-freeze execution was a CPU dry run of the analysis over the Phase 7B receipts. It produced no generation and decoded no held-out prompt.

## Stage 3 — Training (twelve runs, alternating backends)

| Seed | Groups (informative) | Train / qual. tokens | Serial loop | Batched loop | Loop speedup | Generation speedup | Qualification speedup | Process wall (s → s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 84121 | 60 (24) | 3,200 / 815 | 138.2 s | 98.2 s | 1.41× | 1.79× | 1.33× | 156 → 117 (1.33×) |
| 84143 | 53 (24) | 2,698 / 809 | 193.9 s | 90.7 s | 2.14× | 2.93× | 1.93× | 212 → 108 (1.96×) |
| 84163 | 56 (24) | 2,947 / 816 | 213.1 s | 105.9 s | 2.01× | 2.60× | 1.85× | 233 → 125 (1.86×) |
| 91578 | 44 (24) | 2,147 / 811 | 171.3 s | 80.5 s | 2.13× | 2.72× | 2.18× | 190 → 98 (1.94×) |
| 38882 | 39 (24) | 2,120 / 865 | 168.9 s | 77.1 s | 2.19× | 2.92× | 2.13× | 187 → 94 (1.99×) |
| 10138 | 56 (24) | 3,107 / 833 | 208.5 s | 96.3 s | 2.16× | 2.81× | 1.98× | 228 → 113 (2.02×) |
| **Total** | 308 (144) | 16,219 / 4,949 | 1,093.9 s | 548.7 s | **1.99×** | | | 1,206 → 655 s (**1.84×**) |

**Workload equality.**
- Every pair did identical work: the same groups, the same informative/homogeneous split, the same tokens and 24 AdamW steps.
- So the realized speedups equal the matched-request speedups.
- In situ matched-prefix generation speedups were 1.78–2.93×. The controlled Phase 7A benchmark measured 2.97×/3.59×.

**Seed 84121 was slowed by the machine, not the backend.**
- In `batched-84121`, the code paths batching does not touch ran about 40% slower than in `serial-84121`:
  - teacher forward 14.4 s vs 10.0 s;
  - update 8.6 s vs 6.3 s;
  - publication 1.6 s vs 1.0 s.
- In every other pair, those paths took the same time in both arms.
- Its generation took 52.2 s, against 30.1 s for the same workload in Phase 7B.
- This points to a slowdown of the whole machine during that run, not to the batched code. Timing is not gated in Phase 7C.
- Without seed 84121, the loop speedup is 2.01–2.19×.
- Session-to-session variation is also visible in the serial runs: `serial-84121` took 138 s here, against 125 s in Phase 7B and 140 s in Phase 6B.

**Board.** Mean GPU utilization was 30–43%, and board memory peaked at 3,080 MiB. Peak allocated memory was about 2.47 GiB.

### Correctness gates (all pass)

**Per run (12 × 10):**
- capture ≤ 1e-5;
- singleton teacher ≤ 1e-4;
- backend tag;
- every published policy v0–v24 hashes to its receipt, checkpoint and update target;
- a fresh four-row qualification with that seed's frozen qualification seeds after every update;
- no stale-policy rows;
- finite, positive gradient norms and parameter steps;
- frozen-base fingerprint unchanged and the same base in every receipt;
- 24 updates within 96 groups;
- complete four-row groups.

**Reproduction (3):** `serial-84121`, `serial-84143` and `serial-84163` each equal the archived Phase 6B `fixed4` run bit for bit:
- all groups and every row field;
- all 24 updates, including optimizer SHA-256, gradient norm and step;
- all 24 checkpoints and 25 qualifications;
- the archived adapter tensors (v019/v024, v021/v024, v019/v024);
- the v24 AdamW state.

**Campaign (1):** the order was strictly serial, then batched, for each seed in turn.

### Numerical error (pooled; 1,832 training and qualification rows per arm)

| | Serial | Batched | Gate |
| --- | --- | --- | --- |
| Capture max: p50 / p99 / max | 1.05e-6 / 1.91e-6 / 2.15e-6 | 1.03e-6 / 1.91e-6 / 2.15e-6 | 1e-5 (max at 22%) |
| Teacher max: p50 / p99 / max | 8.11e-6 / 5.25e-5 / 7.06e-5 | 7.63e-6 / 4.65e-5 / 7.30e-5 | 1e-4 (max at 71% / 73%) |
| Teacher mean: max | 1.44e-5 | 1.41e-5 | 1e-4 |

The batched backend did not move any error distribution closer to its gate.

### Divergence between paired trajectories (identical in all six seeds)

| First divergence | Where |
| --- | --- |
| Captured behavior probability | Group 0. Maximum difference while tokens stayed identical: 1.5e-5 to 3.0e-5 |
| Qualification probability | v0 |
| Adapter (update target) | Update 1 |
| Token (training) | **None**: 308/308 groups identical |
| Token (qualification) | **None**: 150/150 identical |
| Reward / group decision | **None** |

**Policy drift.** ‖ΔW_batched − ΔW_serial‖_F stays flat over 24 updates in every seed:
- 1.0e-5 to 3.2e-5 absolute;
- relative to ‖ΔW_serial‖, it falls from 1.8e-4–5.6e-4 at v1 to 2.9e-5–7.9e-5 at v24.

This repeats the Phase 7B picture on six seeds. Reduction-order differences of about 1e-5 in captured probabilities and adapter weights never changed a sampled token, a reward or a group decision.

## Stage 4 — Held-out evaluation (control plus 12 v24 endpoints, serial evaluator)

**Run.**
- 13 targets × 160 requests: 2,080 requests in 1,285 s.
- It started after every training process had exited.

**Integrity: every check passed.**
- **Targets:** exactly the control plus the twelve v24 endpoints, in the frozen order.
- **Endpoint identity:** each receipt is version 24 and equals its run's `checkpoint-024` policy.
- **Plan and seeds:** request identities, order and seeds equal the frozen plan.
- **Grading:** every grading equals a fresh re-grade of the recorded text.
- **Capture:** every sampled row passes.
- **Serial evaluator:** every draw is tagged `hf-serial`.
- **Zero adapter:** all twelve v0 initializations reproduce the control bit for bit.
- **Ledger:** totals match.

### Primary analysis (frozen)

| | Serial v24 | Batched v24 | Δ (batched − serial) | Joint seed × prompt 95% | Prompt-only 95% | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Greedy accuracy (6 × 96) | 70.66% | 70.66% | **0.00 pp** | [0.00, 0.00] | [0.00, 0.00] | **non-inferior** (lower bound ≥ −3 pp) |
| Sampled accuracy (6 × 64, reported) | 58.33% | 58.33% | 0.00 pp | [0.00, 0.00] | [0.00, 0.00] | — |
| New seeds only, greedy (descriptive) | 72.22% | 72.22% | 0.00 pp | [0.00, 0.00] | — | — |
| New seeds only, sampled (descriptive) | 59.38% | 59.38% | 0.00 pp | [0.00, 0.00] | — | — |

**The degenerate interval.**
- The bootstrap resamples prompts within strata, and seeds jointly. With every paired difference exactly zero, every replicate is zero.
- So the interval says only that no difference was observed: 0 of 576 greedy and 0 of 384 sampled paired outputs differed.
- It does not estimate how often the backends would disagree on other prompts, seeds or configurations.

### Per-seed outcomes (identical in both arms)

The control (zero adapter) scores 58/96 greedy and 33/64 sampled.

| Seed | Greedy correct | Gain vs control | Sampled correct | Math wrong → correct | Math correct → wrong | Parse gains | Parse losses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 84121 | 59 | +1.04 pp | 35 | 1 | 1 | 1 | 0 |
| 84143 | 71 | +13.54 pp | 39 | 8 | 0 | 5 | 0 |
| 84163 | 69 | +11.46 pp | 36 | 9 | 1 | 3 | 0 |
| 91578 | 65 | +7.29 pp | 37 | 7 | 4 | 4 | 0 |
| 38882 | 76 | +18.75 pp | 39 | 15 | 0 | 3 | 0 |
| 10138 | 67 | +9.38 pp | 38 | 7 | 0 | 2 | 0 |

**Learning signal versus control.**
- Over six seeds, `fixed4` training improved greedy held-out accuracy by **+10.24 pp** over the control.
- The training seeds differ widely in how much they help: +1.0 to +18.8 pp per seed.
- **Mathematical corrections dominate:** 47 wrong-to-correct answers against 6 correct-to-wrong. There were also 18 parse-failure-to-correct gains, and no correct answer was lost to parsing.
- **Batched versus serial:** zero transitions of any kind, in every seed and in both modes.

### Per-family greedy accuracy (summed over six seeds, 144 per family; identical in both arms)

| Family | Control × 6 | Serial | Batched | Δ |
| --- | --- | --- | --- | --- |
| addsub | 144 | 143 | 143 | 0 |
| fraction | 84 | 96 | 96 | 0 |
| precedence | 48 | 96 | 96 | 0 |
| word | 72 | 72 | 72 | 0 |

## Stage 5 — Decision

**Correctness passed and learning non-inferiority is established. Under the frozen rules, the batched backend is qualified for the tested multi-seed `fixed4` workload.**

**What this covers:**
- Qwen3-0.6B FP32 with TF32 off; rank-8 LoRA on q/v of layers 20–27; AdamW at lr 5e-5;
- answer-only C-V2 arithmetic, cap 32;
- 24 qualified updates within 96 groups;
- fresh qualification after every update; the singleton B = 1 teacher; no joint padded prefill.

**What does not change:**
- `hf-serial` stays the default, the exact-reproduction reference (it reproduced Phase 6B bit for bit on all three historical seeds) and the fallback.
- The batched backend stays opt-in (`--rollout-backend batched`).

**What is not claimed:**
- equivalence of the two backends;
- qualification for other models, longer contexts or caps, other allocators, longer training or other optimizers.

On longer responses or longer training, reduction-order differences could flip a sampled token; Phase 7A G5 permits that, and it has not been observed so far.

No follow-up optimization campaign was started.

## Speedup summary

| | Serial | Batched | Speedup |
| --- | --- | --- | --- |
| Training loop, six seeds | 1,093.9 s | 548.7 s | **1.99×** (per seed 1.41–2.19×) |
| Full training process, six seeds | 1,206 s | 655 s | **1.84×** |
| Rollout generation, per seed | | | 1.79–2.93× |
| Post-update qualification, per seed | | | 1.33–2.18× |

The teacher, the update and publication are not batched and stay at serial speed. After batching they are about a quarter of the loop, which limits further gains from faster generation.

## Evidence

**In the repository** — [`phase7c/evidence/phase7c-local-001/`](phase7c/evidence/phase7c-local-001/), 24 MB:
- `campaign.txt`, `phase7c.json` (the full analysis), `eval-targets.json`, console logs, `board.csv.gz` and `SOURCE_REVISION`;
- **For each of the 12 runs:**
  - every JSON receipt (`result`, `identity`, `state`, `checkpoint-*` and `qualified-*`);
  - `updates.jsonl`;
  - gzipped groups, draws and iterations;
  - every `policy.json`;
  - the v24 adapter.
- **Evaluation:** every target's outcomes, gzipped draws, receipts and the zero-adapter check.
- **`checkpoints.sha256`:** SHA-256 of all 589 adapters and AdamW states in the run directory.

**In the private dataset** — `AILegend123/rlvr-phase5c-evidence`, under `runs/phase7c-local-001`:
- the full run directory, including all 300 training adapters, the evaluation control adapter and 288 AdamW states;
- verified file by file after upload: 1,938/1,938 files match by size and content hash, and all 589 `checkpoints.sha256` entries match the dataset's LFS SHA-256.

The archive script is [`phase7c/archive_evidence.py`](phase7c/archive_evidence.py).

## Reproduction

```bash
bash research/rollout-infra-v2/phase5c/stage_source.sh phase7c-src.tar.gz       # from commit 883c85f
# WSL, local RTX 5050:
bash research/rollout-infra-v2/phase7c/run_local.sh phase7c-src.tar.gz NEW_RUN_ID
```

## Limitations

- **One model and one workload family.** Generations are short: at most 32 tokens in training and 64 in evaluation. Token identity may not survive longer sequences.
- **The non-inferiority interval is degenerate** because no paired difference occurred. That is strong evidence for this configuration, not a rate estimate for others.
- **Timing comes from one session** on a laptop GPU with visible variation from run to run (the seed-84121 pair). Timing is reported, not gated.
- **Same base checkpoint and adapter initialization in both arms.** Divergence was measured under shared schedules and v0, by design.
