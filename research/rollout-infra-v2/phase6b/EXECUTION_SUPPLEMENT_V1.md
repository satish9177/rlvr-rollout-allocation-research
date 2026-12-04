# Phase 6B execution supplement V1

**Frozen before any Phase 6B generation.** This supplement clarifies how [ALLOCATION_COMPARISON_PROTOCOL_V1](../phase6a/ALLOCATION_COMPARISON_PROTOCOL_V1.md) is executed. Every P1 and P2 threshold is unchanged, and none of the clarifications below depends on any Phase 6B outcome.

## Implementation

- **Runner.** [`phase5c/run.py`](../phase5c/run.py) `train --allocation {fixed4,until_mixed,cellskip3}`; rule logic and the variable-size step are in [`allocation.py`](allocation.py).
  - `fixed4` and the visited rows of `cellskip3` run the unchanged Phase 5D code path, including `reference.step`.
  - `until_mixed` calls `allocation.step_group`, which is `reference.step` generalized to 2–4 responses. At n = 4 it is bit-identical to `reference.step` (CPU test).
- **Draw independence.** Draw i of a row always uses that row's frozen seed i. Draws are sequential single-sequence samples with full-support temperature-1 sampling and actual multinomial capture. Every draw passes `validate_row` under the active policy, and `Admission` rejects stale or duplicate requests.
- **Information available to each decision.**
  - `until_mixed` decides whether to draw again from the rewards already graded for that row, and nothing else.
  - `cellskip3` decides before drawing, from earlier visits of the same family/level cell within the same seed. That cell history is saved in every checkpoint state, so resumed runs reproduce it.
- **Objective.**
  - **Actual training objective:** the token-normalized clipped surrogate `−Σ_i Σ_t clip_obj(ratio_it, A_i) / T`. `T` is the token total of the admitted group, and `A_i` is the group-relative advantage over the admitted responses only (population standard deviation plus `1e-8`).
  - **Phase 6A identity, separate:** the reward-only result `E[g] = W(p)·∇p` holds under 1/n normalization and is a different objective.
  - **Explicit surrogates:** each rule's token-normalized objective is enumerated separately (`allocation_math.toy_surrogate(..., 'tokens')`). Neither is claimed equivalent to fixed-group GRPO.
- **Admission.** The Phase 6A workload differs from Phase 5D's only in its held-out bank and evaluation seeds. The runner accepts the Phase 5D calibration (cap 32) only when `admission_equivalent(phase5d/workload_c_v2.json, phase6a/workload_c_v2_heldout2.json)` holds. That requires the same suffix, verifier and verifier hash, caps, admission rule, development and training banks, schedules and calibration seeds (CPU test).
- **Evaluation.** `run.py evaluate-targets` evaluates the frozen control plus the endpoint list written by [`endpoints.py`](endpoints.py), which reads training receipts only. The held-out ceiling is (targets) × 160 × 64 tokens. Development curves are not part of Phase 6B.

## Accounting

- **Every generated token is charged:** the initial v0 qualification, every training draw (abandoned, homogeneous or admitted) and every post-update qualification. A skipped `cellskip3` row generates nothing and charges 0. Evaluation tokens are reported separately.
- **Cumulative tokens at version k** are the v0 qualification, plus training draws through the group that produced v_k, plus post-update qualifications through v_k. This is the checkpoint's `train_tokens + qualification_tokens`, and v0 charges only its qualification. The protocol's matched-token rule is unchanged; the explicit v0 term is identical across arms because v0 and its qualification seeds are identical.
- **`E_tok`** is the last fully qualified version (post-update qualification passed) whose cumulative tokens are ≤ 3,000.
- **`E_upd`** is v24.
- **Loop time to version k** is the sum of `iteration_s` for every visited group through the one that produced v_k. It covers generation, grading, the teacher-forward gate, the update, publication, readback and post-update qualification. Process startup, model loading and the v0 qualification are identical across arms and reported separately. Skipped rows cost no measured iteration.
- **Endpoint costs** (tokens and loop time up to `E_tok`/`E_upd`) are reported separately from full-run costs. Each run stops at v24, so full-run and `E_upd` costs coincide unless a ceiling stops the run first.

## Decisions ([`decide.py`](decide.py), frozen)

- **Bootstrap.** 10,000 replicates per comparison. Each comparison uses its own generator seeded 86011. Prompts are resampled within held-out family/level strata, jointly with the three seeds. The input is the paired per-seed, per-prompt difference (candidate − fixed4), with sampled draws averaged per prompt. The primary metric is held-out greedy exact match.
- **P1 with Holm.** Each candidate's one-sided bootstrap p-value at `E_tok` is `(1 + #{replicates ≤ 0}) / (1 + 10,000)`. Order the two candidates by that p-value.
  - The candidate ranked first is Holm-rejected if the **1.25th** percentile is > 0 (two-sided α/m = 0.05/2). The candidate ranked second is tested only if the first was rejected, at the **2.5th** percentile.
  - **P1 passes** if the candidate is Holm-rejected, its unadjusted estimate is ≥ +3 pp, and at least 2 of 3 seeds are positive.
- **P2 (no multiplicity adjustment, as in the protocol).** P2 requires **every compared run (candidate and fixed4, all three seeds) to reach 24 qualified updates**. Earlier endpoints are descriptive only and cannot establish equal-update efficiency. Given that:
  - cumulative tokens to v24 are ≤ 0.9× fixed4 in every seed;
  - loop time to v24 is ≤ 0.9× fixed4 in every seed;
  - the 2.5th percentile of the paired greedy difference at v24 is ≥ −3 pp.
- **Outcome**, reported per candidate:
  1. Higher learning at matched token budget (P1).
  2. Lower compute at statistically non-inferior learning (P2).
  3. Compute savings without established non-inferiority: the P2 cost criteria pass, but non-inferiority fails.
  4. No demonstrated efficiency improvement.

  A non-significant difference is never reported as equivalence.

## Execution gates and order

1. `fixed4` for seeds 84121, 84143, 84163, each a single process to v24.
2. **Determinism gate** ([`reproduce_check.py`](reproduce_check.py)) against the archived Phase 5D run. It requires all of the following:
   - identical groups, generated token IDs and update decisions;
   - identical published policy identities for all 24 versions;
   - bit-identical adapter tensors at v0, v8, v16 and v24, and AdamW states at v8 and v24.

   Failure stops the experiment with evidence preserved.
3. `until_mixed` for the three seeds, then `cellskip3`.
4. `endpoints.py`, using receipts only.
5. One held-out evaluation process.
6. [`analyze.py`](analyze.py).

All of this runs as one GPU process at a time on the local RTX 5050, with all historical numerical gates. The protocol's ceilings apply: 192 rows, 96 visited groups and 90 minutes per run.
