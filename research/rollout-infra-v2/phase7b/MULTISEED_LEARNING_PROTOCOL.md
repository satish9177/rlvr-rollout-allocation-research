# Phase 7C (prepared, not frozen, not launched): multi-seed learning comparison, batched vs serial `fixed4`

> **Update 2026-12-05:** approved by the user and frozen, with the bank, schedules, code change and analysis, as [`phase7c/PROTOCOL.md`](../phase7c/PROTOCOL.md). That document governs Phase 7C; this one is kept as written.

**Status.**
- Prepared under the Phase 7B decision rule. It has effect only if Phase 7B qualified the batched backend for bounded `fixed4` training; otherwise it is void.
- Launching needs the user's approval.
- Before any generation, the user must also approve a freeze commit containing:
  - the fresh held-out bank;
  - the new training schedules;
  - the code change listed below.
- Phase 7B made no learning claim. This protocol is where one could be made.

## Question

Does `fixed4` trained with `--rollout-backend batched` learn **non-inferiorly** to the same training with the reference `hf-serial` backend, on a fresh held-out bank?

The two backends' weights diverge from the first update, because captured probabilities differ at FP32 reduction-order level. In Phase 7B, seed 84121, the adapter difference was about 1.1e-5 in ‖ΔW‖_F. Token streams may then differ: Phase 7A G5 allows it. In seed 84121, all 60 groups and 25 qualifications still produced identical tokens.

Whether this holds on other seeds and on held-out prompts is unknown. Equality is therefore not assumed; non-inferiority within a fixed margin is the claim under test.

## Design

| Item | Value |
| --- | --- |
| Arms | `fixed4` `hf-serial` (reference) and `fixed4` `batched` (candidate); otherwise identical commands |
| Seeds | Six: the three frozen C-V2 schedules (84121, 84143, 84163) plus three new schedules from the same generator under a new namespace, frozen in the bank commit |
| Training budget | 24 qualified updates within 96 groups per seed and arm; cap 32; every historical gate, including the Phase 7B receipt gates |
| Held-out bank | **Fresh**, about 96 questions from the same C task generator under namespace `phase7c-heldout3`. It must be unique against every earlier bank, including the now-evaluated held-out-2 bank. Evaluation seeds are fresh. |
| Endpoints | v24 of every run, plus the frozen zero-adapter control. Endpoints are fixed in advance, so receipts cannot be used to choose them. |
| Evaluation | Cap 64; all greedy prompts, plus two sampled draws per sampled prompt. One evaluation process after all training stops, using the **`hf-serial` evaluator for every target**, so the measuring instrument is identical across arms. Zero-adapter initializations must reproduce the control bit for bit. |
| Order | Serial and batched alternate per seed (s1-serial, s1-batched, s2-serial, …); evaluation runs last. One GPU process at a time on the local RTX 5050. |

## Primary analysis (frozen at the bank commit)

- **Statistic:** Δ = mean paired greedy held-out accuracy, batched v24 minus serial v24, over the six seeds.
- **Interval:** bootstrap with 10,000 replicates, resampling prompts within family/level and seeds jointly. The generator seed is fixed in the freeze commit.
- **Non-inferior** if the lower 95% bound is ≥ −3 pp. This is the margin used in Phase 6B.
- **Reported, not gated:**
  - per-seed Δ;
  - sampled-accuracy Δ;
  - per-family transitions;
  - tokens, groups and loop time to v24;
  - realized speedups.

**Power.** Phase 5D per-seed greedy gains had an SD of about 5.4 pp. Paired backend differences from a shared schedule and v0 are expected to vary less, but this is unmeasured. If the interval is wider than the margin, the result is reported as **inconclusive**, not as equivalence. More seeds would need a new protocol, not an extension after looking.

## Required code change (in the freeze commit, with tests)

- `run.py` limits `--seed` to `SEEDS = (84121, 84143, 84163)` and reads only those schedules. The change:
  - admits the three new frozen schedules, validated from the new workload's bank;
  - leaves the existing seeds' behaviour bit for bit identical. This must be checked by re-running the Phase 7B serial reproduction gate.
- A freeze script, modelled on `phase6a/freeze_heldout.py`, builds the fresh bank and schedules and checks question uniqueness.

## Estimated cost (Phase 7B timings)

- About 2.5 min per serial run and about 1.2 min per batched run, plus model loads: roughly 25 minutes of training.
- Evaluation of 13 targets with the serial evaluator: about 20 minutes.
- Local GPU only; no paid resources.

## Out of scope

- Adaptive allocators.
- Workload or verifier changes.
- Making the batched backend the default.
- Any held-out evaluation before the freeze commit.
