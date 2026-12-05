# Phase 7C protocol: multi-seed batched versus serial `fixed4` learning qualification

This document freezes the plan in [`phase7b/MULTISEED_LEARNING_PROTOCOL.md`](../phase7b/MULTISEED_LEARNING_PROTOCOL.md).
- The user approved the six-seed comparison on 2026-12-05.
- Everything below was committed and pushed before any Phase 7C generation:
  - this protocol;
  - the held-out bank;
  - the schedules;
  - the `run.py` change;
  - the analysis, the bootstrap seed and the tests.

**Pre-freeze disclosure.**
- No Phase 7C GPU run has happened.
- No held-out-3 prompt has been decoded or graded.
- [`analyze.py`](analyze.py) was dry-run on CPU against the archived Phase 7B seed-84121 receipts, relabelled `serial-84121` and `batched-84121`.
  - All 21 gates of that pair passed, including Phase 6B reproduction.
  - The other ten runs and the evaluation were reported missing, as expected.
- The dry run checked code paths only. It produced no new generation.

## Frozen inputs

**Workload.** [`workload_c_v2_heldout3.json`](workload_c_v2_heldout3.json) points to bank [`bank_c_v2_heldout3.json`](bank_c_v2_heldout3.json), sha256 `a7d97f7c…`. Both are built by [`freeze.py`](freeze.py), and the audit is in [`freeze_audit.json`](freeze_audit.json).

**Unchanged from Phase 6A/6B:**
- the model, verifier V2, answer-only suffix and instruction;
- the development set, calibration seeds and training questions;
- the three historical training schedules;
- the LoRA adapter, AdamW settings and cap 32;
- 24 updates within 96 groups;
- every numerical gate.

**New training schedules.**
- Three seeds: **91578, 38882, 10138**. They are derived from namespace `phase7c-training-seeds`, not chosen by hand.
- Each schedule comes from the historical generator ([`schedules.py`](schedules.py)) under namespace `phase7c-schedules`. Each one is:
  - a new cell-balanced order of the same 192 training questions;
  - with fresh draw seeds.
- A test shows the generator reproduces the three historical schedules exactly.
- The new schedules live in the bank's `training_extension` key. The historical `training` schedules stay byte-identical.

**Fresh held-out bank.**
- 96 questions, 12 per family × level, from the same C task generator under namespace `phase7c-heldout3`.
- There are fresh greedy seeds for all 96 prompts and fresh sampled seeds for 32 prompts × 2 draws.
- The audit scanned every tracked JSON/JSONL(.gz) file in the repository: 51 files with questions, 1,641 prior questions and 7,297 prior seed values.
  - Exact question overlap: 0.
  - Normalized (whitespace/case) overlap: 0.
  - Seed collisions: 0.
- The Phase 5D and Phase 6A held-out banks are listed as retired.

## Seed handling and admission inheritance (`phase5c/run.py`)

**Seeds.**
- `--seed` accepts a historical seed or one of the workload's extension seeds. Anything else is refused before the model loads.
- Historical schedules are read exactly as before.

**Extension validation.**
- `workload()` rebuilds every extension schedule from the bank's own training questions.
- It rejects the workload unless every extension schedule matches exactly and no extension seed reuses a historical seed.

**Admission.** Admission is still inherited from Phase 5D (`--admission-workload phase5d/workload_c_v2.json`, selected cap 32), through `admission_equivalent`. It remains unbypassed:
- it still compares the suffix, verifier, caps, admission rule, calibration, families, the historical training schedules and the development and training banks;
- it now additionally rejects an extension that fails the regeneration check.

The tests show it returns True for the Phase 7C workload, and False when:
- an extension schedule is edited;
- a historical schedule is edited;
- the development set is edited.

**Bitwise reproducibility of the historical seeds.** The serial runs of 84121, 84143 and 84163 must equal the archived Phase 6B `fixed4` runs bit for bit (the gate below).

## Runs (local RTX 5050, one GPU process at a time)

Driver: [`run_local.sh`](run_local.sh), run from a source archive staged against the committed blobs.

**Order:**
1. CPU tests.
2. `serial-84121`, `batched-84121`, `serial-84143`, `batched-84143`, … `serial-10138`, `batched-10138`.
3. Evaluation.
4. Analysis.

**Training command for every run:**
- `run.py train --allocation fixed4 --seed S --max-updates 24 --max-groups 96 --base-fingerprint`;
- the Phase 7C workload, with Phase 5D admission;
- batched runs add `--rollout-backend batched`.

**Backends:**
- The batched geometry is the Phase 7A/7B one:
  - shared-prefill B = 4 training groups;
  - separate-prefill B = 4 qualification;
  - the historical B = 1 teacher;
  - no joint padded prefill.
- Sampling is full-support with actual behavior-probability capture.
- Policies are published immutably.
- There is a fresh qualification after every update.
- Checkpoints and AdamW states are persisted.

**Stop rules.**
- Any non-zero training exit stops the campaign, and the evidence is preserved.
- If any run fails to reach v24, evaluation is skipped and the training-only analysis records the blocker.

## Gates (correctness; all required)

**Per run (12 runs × 10 gates)**, the Phase 7B per-arm gates, unchanged:
- capture ≤ 1e-5 (max and mean);
- singleton teacher ≤ 1e-4 (max and mean);
- backend tag;
- published and read back;
- fresh qualification with that run's frozen qualification seeds;
- no stale policy;
- finite updates;
- frozen base unchanged;
- 24 updates within 96 groups;
- complete groups.

**Reproduction (3 gates).** `serial-S` must equal the archived Phase 6B `fixed4-S` run bit for bit, for S = 84121, 84143 and 84163. This covers:
- groups and updates;
- optimizer hashes;
- checkpoints and qualifications;
- the archived adapter tensors and the v24 AdamW state.

**Campaign order.** The runs executed in the alternating order above.

**Evaluation integrity.** The checks are:
- **Targets:** exactly the control plus the twelve v24 endpoints, in the fixed order.
- **Endpoint identity:** each receipt is version 24 and equals its run's `checkpoint-024` policy.
- **Plan:** request identities and order equal the frozen plan, and seeds are as planned.
- **Grading:** every grading equals a fresh re-grade of the recorded text.
- **Capture:** every sampled row passes capture.
- **Serial evaluator:** every draw is tagged `hf-serial`.
- **Zero adapter:** all twelve v0 initializations reproduce the control bit for bit.
- **Ledger:** totals match.

**Timing.** Not gated. The backend was qualified on timing in Phase 7B. Speedups are reported.

## Primary learning analysis

- **Statistic:** Δ = mean paired greedy held-out exact-match accuracy, batched v24 minus serial v24, over 6 seeds × 96 prompts.
- **Interval:**
  - Phase 6B's `decide.bootstrap` with 10,000 replicates;
  - prompts resampled within the eight family × level strata, and the six seeds resampled jointly;
  - **bootstrap seed 87019**;
  - two-sided 95% percentile interval [2.5, 97.5].
- **Verdict (margin −3 pp, preserved from Phase 6B):**
  - **non-inferior** if the lower bound is ≥ −3 pp;
  - **inferior** if the upper bound is < −3 pp;
  - otherwise **inconclusive**.
- Non-inferiority is not equivalence. An insignificant difference is never reported as equivalence.

## Reported, not gated

- **Held-out comparisons:**
  - the prompt-only interval (seeds fixed);
  - per-seed Δ;
  - sampled accuracy and its Δ with the same bootstrap;
  - per-family outcomes;
  - each arm's gain over the frozen zero-adapter control;
  - mathematical corrections versus parsing changes (Phase 6B `transitions`), batched versus serial and each versus control;
  - identical-text counts.
- **Descriptive sensitivity analysis** restricted to the three new seeds, with the same statistics. It is not a decision input.
- **Speedups:** per-seed and total training-loop and full-process speedups, with component speedups.
- **Training workload and numerics:**
  - generated and qualification tokens;
  - groups and informative groups;
  - capture and teacher error distributions per run and pooled per arm.
- **Divergence per seed:** the first probability, token, reward, adapter (update target) and qualification (token and probability) divergence, and per-version policy drift ‖ΔW_b − ΔW_s‖_F.
- **Board:** utilization and memory.

## Decision rules

- **All correctness gates pass and the primary verdict is non-inferior:**
  - The batched backend is **qualified for the tested multi-seed `fixed4` workload**: Qwen3-0.6B FP32, cap 32, this LoRA/optimizer configuration, 24 updates.
  - `hf-serial` remains the default, the exact-reproduction reference and the fallback.
  - There is no claim for other models, longer contexts or other training configurations.
- **Gates pass but the verdict is inconclusive:** learning non-inferiority is **not established**. The Phase 7B bounded qualification stands unchanged. More seeds would need a new protocol.
- **Inferior, or any gate fails:** **not qualified** for multi-seed learning. The result is preserved and the blocker identified.
- **In every case:**
  - no automatic follow-up optimization campaign;
  - no allocator change;
  - no HF Jobs, Qualia, vLLM or paid resources.
