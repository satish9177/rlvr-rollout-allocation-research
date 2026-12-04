# Phase 6B matched-budget rollout-allocation comparison V1

**Frozen protocol. Not executed.** It tests whether adaptive rollout allocation improves held-out learning per generated token and per GPU minute, relative to the qualified fixed-four reference from Phase 5D. [Review and rationale](../PHASE_06A_ROLLOUT_ALLOCATION_REVIEW.md)

## Frozen inputs

| Item | Value |
| --- | --- |
| Workload | [`workload_c_v2_heldout2.json`](workload_c_v2_heldout2.json) over [`bank_c_v2_heldout2.json`](bank_c_v2_heldout2.json). The C-V2 development and training questions, training schedules and draw seeds are unchanged. Verifier V2 and the Phase 4D answer-only suffix are unchanged. The held-out bank is **fresh** (96 questions, namespace `phase6a-heldout2`) and unique against every earlier bank. The Phase 5D held-out bank is retired from confirmatory use. |
| Admission | Reused from Phase 5D: the development set, training distribution, verifier and suffix are unchanged. Training cap 32. |
| Model and trainer | Qwen3-0.6B `c1899de2…` in FP32 with TF32 disabled, using the Phase 5C/5D runner, sampler, multinomial capture, teacher-forward gate and objective. |
| Adapter | Rank 8, alpha 8, `q_proj`/`v_proj` on layers 20–27, 327,680 trainable scalars, zero-B initialization from the shared fixture (identical v0 for every arm and seed). |
| Optimizer | AdamW, lr `5e-5`, betas `(0.9, 0.999)`, eps `1e-8`, weight decay 0, gradient-norm clip 1.0. One optimizer step per admitted group, under one policy version. |
| Seeds | Training seeds 84121, 84143, 84163, each with its frozen C-V2 schedule. Every arm processes the same schedule rows with the same per-draw seeds. |
| Hardware | Local RTX 5050 under Ubuntu WSL2, with the historical pins. No paid GPU. Arms run sequentially, one process at a time. |

## Arms

Every arm charges every generated token, including discarded, abandoned and homogeneous responses. Every arm keeps actual behavior-probability capture (`1e-5`), the per-group teacher-forward gate (`1e-4`), immutable published versions, readback, saved optimizer state and fresh four-draw post-update qualification.

1. **`fixed4` (primary control).** This is Phase 5D exactly: four draws per scheduled row, and one update per mixed group with the group-token denominator. Homogeneous groups are charged and take no step.
2. **`until_mixed` (primary candidate).** Draw with the row's seeds in order and stop at the first reward-mixed prefix (n ≥ 2). Update on the n drawn responses: group-relative advantages over those n, population standard deviation plus `1e-8`, and the denominator is their token total. A group still homogeneous after four draws takes no step. Draw i uses the same seed as `fixed4` draw i.
3. **`cellskip3` (secondary, exploratory).** Before drawing a scheduled row, skip it if the last three non-skipped visits to its family/level cell within this seed were all homogeneous. After three consecutive skips of a cell, its next row must be drawn. Visited groups run exactly as in `fixed4`. Skipped rows generate nothing and do not count as visited groups.

**Induced objectives.** For reward-only rules the expected update is `W(p) ∇p` per prompt; see `allocation_math.py`.
- `fixed4` is the reference.
- `until_mixed` applies `W` at 1.04–1.09× of `fixed4`'s, a nearly uniform prompt reweighting, so it is **not equivalent** to fixed-group GRPO. It uses variable group sizes, which raises per-update variance.
- `cellskip3` does not stop within groups. It changes the prompt distribution through reward history from earlier, independent draws, which makes it an explicit curriculum.

## Implementation requirements (before execution)

Generalize `reference.step` to groups of n = 2–4 responses that share one prompt and policy version, with all draws independent and every validity check unchanged. Rule logic must take only the draws already generated as input. The `fixed4` path must stay byte-identical in behavior. CPU tests must cover:
- the stopping points from `test_allocation.py`;
- a variable-size step that reproduces the toy surrogate gradient;
- a cell-skip decision that never reads the current row's outcomes.

Commit the code and freeze its revision before any Phase 6B generation.

## Budgets, endpoints and execution

- **Per seed and arm:** at most 192 schedule rows and 96 visited groups. Stop at **24 qualified updates**. The wall ceiling is 90 minutes per seed and arm.
- **Matched-update endpoint `E_upd`:** v24, or the last qualified version if a ceiling stops the run first.
- **Matched-token endpoint `E_tok`:** the last qualified version whose cumulative generated tokens are at most **B = 3,000**. Cumulative tokens are all training draws plus all post-update qualification draws, through that version's qualification. If `E_tok = E_upd`, it is evaluated once.
- **Order:** `fixed4` seeds 84121, 84143, 84163; then `until_mixed` in the same order; then `cellskip3`; then one evaluation process. Training never consults held-out data. Evaluation runs only after all nine training runs stop.
- **Determinism gate.** The `fixed4` arm must reproduce the archived Phase 5D training stream token for token: every group's generated IDs and every update decision. A mismatch means environment or code drift, and stops the experiment before any other arm runs.
- **Numerical gates:** as in Phase 5D. A failed gate stops dependent stages and keeps its receipts.

## Evaluation

The frozen zero-adapter control and every `E_upd` and `E_tok` are evaluated at cap 64 on the fresh bank: all 96 greedy prompts, plus two sampled draws for each of its 32 sampled prompts, using the frozen evaluation seeds. All zero-adapter initializations must reproduce the control logits bit for bit. Bootstrap: 10,000 replicates, seed **86011**, resampling prompts within family/level and the three training seeds jointly. Prompt-only intervals and per-seed estimates are also published.

## Acceptance criteria (frozen)

The criteria are evaluated separately for `until_mixed` (primary) and `cellskip3` (secondary, Holm-adjusted over the two candidates for P1).

- **P1, learning at matched tokens.** `Δ_tok` is the mean paired greedy held-out accuracy of the candidate's `E_tok` minus `fixed4`'s `E_tok`. **Improves learning per token** if `Δ_tok ≥ +3 pp`, the joint lower 95% bound is above 0, and at least 2 of 3 seeds are positive.
- **P2, cost at matched updates.** **More efficient at equal learning** if:
  - total generated tokens to `E_upd` are lower by ≥ 10% in every seed;
  - the measured training-loop wall time is lower by ≥ 10% in every seed;
  - the candidate's `E_upd` is non-inferior to `fixed4`'s `E_upd`, meaning the joint lower 95% bound of the paired greedy difference is ≥ −3 pp.
- **Neither:** "no evidence that adaptive allocation improves learning efficiency". This is a valid negative result.
- **Not sufficient alone:** informative-group frequency, update counts and replay predictions never establish improvement on their own.

**Power.** Phase 5D per-seed greedy gains were +5.2, +14.6 and +14.6 pp (SD ≈ 5.4 pp). With three seeds, P1 can resolve only large differences, roughly ≥ 8–10 pp. P2's cost criteria are expected to be the most informative. A null P1 is inconclusive, not evidence of equality.

## Metrics reported for every arm and seed

- Held-out greedy and sampled accuracy change versus control, per 1,000 generated tokens and per GPU minute.
- Informative groups per 1,000 tokens.
- Total generated tokens: training, qualification, discarded, homogeneous and skipped (skipped rows contribute 0).
- Actual optimizer updates.
- Process and loop wall time, split into generation, teacher-forward, backward, optimizer, publication and qualification.
- Qualification token and time overhead.
- Parseability, exact correctness, semantically false statements and syntactically unparseable answers, each reported separately.
- Seed-to-seed spread and per-family transitions.

## Resource estimate

From measured Phase 5D timings and the causal replay ([estimate](runtime_estimate.json)):

| Arm | Process time per seed | Total tokens to v24 per seed | Updates within B |
| --- | ---: | ---: | ---: |
| `fixed4` | ~233 s | ~3,762 | ~19 |
| `until_mixed` | ~210 s | ~3,337 | ~22 |
| `cellskip3` | ~224 s | ~3,591 | ~20 |

That totals about 33 minutes of training, plus about 39 minutes for 19 evaluation endpoints at about 124 s each: **about 73 minutes on the local RTX 5050, $0**. These are planning estimates. Replay holds the archived policy trajectory fixed.
