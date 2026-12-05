# Phase 7B protocol supplement: bounded end-to-end batched `fixed4` comparison

This supplement amends [`phase7a/BOUNDED_E2E_PROTOCOL.md`](../phase7a/BOUNDED_E2E_PROTOCOL.md).
- The user approved execution on 2026-12-05.
- The supplement was frozen and committed before any Phase 7B generation.
- It adds a fresh same-session serial control, a second timing gate, explicit receipt-level gates, and a development-only evaluation-integration smoke.
- The backend, workload, verifier, objective, optimizer, qualification cadence and every historical tolerance are unchanged from Phase 7A.

**Pre-freeze disclosure.**
- No GPU run has used this code.
- `analyze.py` was dry-run on CPU against archived receipts only: the Phase 6B `fixed4-84121` archive against itself, and the Phase 7A two-update integration runs.
- The dry run checked field names and code paths. It produced no new generation.

## Runs (local RTX 5050, sequential, one GPU process at a time)

Driver: [`run_local.sh`](run_local.sh), run from a source archive staged against the committed blobs.

| Step | Command |
| --- | --- |
| `tests` | CPU unit tests ([`test_phase7b.py`](test_phase7b.py)) |
| `serial` | `run.py train --allocation fixed4 --seed 84121 --max-updates 24 --max-groups 96 --base-fingerprint` (default backend `hf-serial`) |
| `batched` | The same command with `--rollout-backend batched` |
| `eval-serial` | `run.py evaluate-targets` on the development-only smoke workload, default backend |
| `eval-batched` | The same with `--rollout-backend batched` |
| `analyze` | [`analyze.py`](analyze.py) writes `phase7b.json`; exit 47 means a gate failed |

**Identical inputs in both training arms:**
- workload `phase6a/workload_c_v2_heldout2.json` and the frozen seed-84121 schedule, including its per-draw sampling seeds;
- admission inherited from Phase 5D, cap 32;
- zero-adapter v0 and AdamW settings;
- qualification seeds `derived_seed('qualification', 84121, version, index)`.

**Batched geometry:**
- training groups run at B = 4 with a shared prefill;
- qualification runs at B = 4 with separate prefill;
- the teacher stays the historical B = 1 no-cache `score_response`;
- joint padded prefill is never used.

`--base-fingerprint` hashes the in-memory frozen base weights before training starts and after the loop's elapsed time is recorded. It reads weights only, consumes no RNG, and runs outside loop timing.

## Gates (all required; thresholds are the historical ones)

**Per arm (`serial.*`, `batched.*`), over every training and qualification row:**

| Gate | Requirement |
| --- | --- |
| capture | Actual sampler capture, \|behavior − phase-1\| max and mean ≤ 1e-5 |
| teacher | Historical singleton teacher agreement, max and mean ≤ 1e-4 |
| backend_tag | Every row carries its arm's backend |
| published_and_read_back | v0–v24 adapter files hash to their receipts, which equal the checkpoint and update-target identities. In-process readback is `torch.equal`-checked by `adapter8.reload`, which raises on failure. |
| fresh_qualification | v0–v24 each have a passed four-row qualification on exactly that policy, with the frozen seeds |
| no_stale_policy | Every training row and group receipt carries the policy current at that group |
| finite_updates | Every update has a finite, positive pre-clip gradient norm and parameter change |
| frozen_base_unchanged | The base fingerprint is equal before and after; every receipt names the same base |
| updates_within_budget | 24 qualified updates reached within 96 groups (`update_target_reached`) |
| groups_are_complete | Four rows per group with distinct seeds |

**Serial reproduction (`serial.reproduces_phase6b`).** The fresh serial control must equal the archived Phase 6B `fixed4-84121` run bit for bit:
- all 60 groups: task, decision and every row field;
- all 24 updates: source, target, optimizer SHA-256, gradient norm and parameter step;
- all 24 checkpoint identities and all 25 qualifications;
- the archived v019 and v024 adapter tensors, and the v024 AdamW state (step, `exp_avg`, `exp_avg_sq`).

**Timing.** Loop time is the sum of the receipts' `iteration_s`, as in Phase 6B.
- `timing.archived`: batched loop ≤ 0.75 × the archived serial loop of 140.344 s, i.e. ≤ 105.26 s. This is the original gate.
- `timing.same_session`: batched loop ≤ 0.75 × the fresh serial loop of this session.

**Evaluation smoke (`evaluation_smoke`).** Serial and batched runs over identical targets must satisfy:
- **Development only:** the smoke bank holds no held-out material.
- **Request order:** request identities and output order equal the frozen plan.
- **Seeds:** each draw's seed equals its planned seed.
- **Grading:** every recorded grading equals a fresh re-grade of the recorded text.
- **Capture:** every sampled row passes capture.
- **Receipts:** per-target receipts, draws, ledger totals and the zero-adapter check are all present and consistent.
- **Inputs:** prompts are identical between the two runs.

Token agreement between the two smoke runs is reported, not gated.

## Evaluation-integration smoke manifest

[`make_eval_smoke.py`](make_eval_smoke.py) builds [`bank_eval_smoke.json`](bank_eval_smoke.json) and [`workload_eval_smoke.json`](workload_eval_smoke.json) from the frozen held-out-2 bank.
- **Unchanged:** development, training, schedules and calibration.
- **`held_out` slot:** the 32 development items, with the same IDs and content.
- **Plan:** 30 greedy requests plus 15 prompts × 2 sampled draws, so both modes end in a partial batch-8 chunk.
- **Seeds:** fresh, in namespace `phase7b-eval-smoke`.
- **Removed:** the retired-bank pointer.

**Targets:** the zero-adapter control plus v24 of each training arm. No held-out prompt is decoded or graded.

## Measurements (reported, not gated)

**Per arm:**
- component times: rollout generation, teacher forward, autograd forward, backward and optimizer, publication, post-update qualification, reward;
- loop time and full process wall time (`campaign.txt`);
- generated and qualification tokens;
- actual AdamW steps (from the v24 state);
- informative and homogeneous groups;
- gradient norms and parameter steps;
- peak allocated and reserved memory;
- board utilization and memory (`nvidia-smi`, 200 ms);
- capture and teacher error distributions (p50, p90, p99, max, mean), and the closest gate margins.

**Two kinds of speedup are reported separately:**
- **Realized training-workload speedup:** serial ÷ batched for each component, for the loop and for process wall time. The two trajectories may sample different tokens, take different numbers of groups and do different work.
- **Controlled matched-request speedup:** the Phase 7A benchmark, plus, in situ, the generation time over the prefix of groups whose requests and tokens are identical in both arms.

**Divergence:**
- the first group with differing tokens (row and step);
- the first group with differing captured probabilities;
- the first differing group decision;
- the first differing update target;
- the first differing qualification;
- per-version policy drift: ‖ΔW_batched − ΔW_serial‖_F over all LoRA modules (ΔW = B·A), absolute and relative to ‖ΔW_serial‖.

Identical tokens are **not** taken to imply identical trajectories.

## Decision rules

**If every gate passes:**
- The batched backend is **qualified for bounded `fixed4` training**.
- `hf-serial` stays the default, the reproducibility reference and the fallback.
- A separate multi-seed learning-comparison protocol with a fresh held-out bank is **prepared, not launched**.

**If any gate fails:**
- The result is preserved and the exact failing gate is reported as the blocker.
- The backend is not qualified.

In both cases:
- Nothing here supports a learning-equivalence claim: it is one seed and an infrastructure comparison.
- No held-out evaluation, allocator change, HF Jobs, Qualia, vLLM or paid resource is used.
