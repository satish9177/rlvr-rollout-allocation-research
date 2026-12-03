# Fresh MATH token-cap calibration

This is an exploratory cap calibration, not model evaluation, training evidence, or a scheduling result. It uses only the MIT-licensed `EleutherAI/hendrycks_math` training split pinned at `21a5633873b6a120296cce3e2df9d5550074f4a3`; the official test split is neither downloaded nor inspected. Eligibility is limited to unique Level 3–5 problems whose reference solution contains exactly one unambiguous boxed integer. The deterministic sample is outcome-blind and excludes every prompt ID found in the prior MATH manifests, smoke metadata, Phase 2A request ledgers, Phase 2B scheduler/replication plans, and listed evaluation metadata.

The initial v1 plan froze 12 fresh calibration prompts, four each from Levels 3, 4, and 5, plus a separate smoke prompt. Each prompt gets four independent, item-derived seeds; one serial 2,048-token generation per seed supplies exact saved-token prefixes at 256, 512, 1,024, and 2,048 tokens. This paired prefix design avoids four generation passes but does not directly test separate engine `max_new_tokens` calls or batch invariance. Earlier matched-seed results showed exact 512-token prefixes of 2,048-token outputs on a different eight-prompt sample, but do not guarantee identity here. [[claim:C-d845713fc7d4]]

**Active protocol is the budget amendment in `manifest-budget-v2.json`, not the original v1 manifest.** The first four-response prompt took 113.48 seconds; at that first-prompt pace, 12 prompts project to 1,361.76 seconds, above the 900-second active limit, so the run was stopped before accuracy was inspected [[claim:C-3cbd6b54c037]] [[claim:C-131a7aeb07e3]]. The partial bank has five responses, one complete group, and one partial group; those two prompts are excluded from v2 [[claim:C-a48f81004753]] [[claim:C-6888baaad0ac]]. Version 2 selects six different prompts, two per level, retains four samples per prompt and the same four caps, and uses a new deterministic seed namespace; it remains descriptive and exploratory.

For each cap, report response count, generated length, truncation, strict final-answer parse rate, exact correctness, and per-prompt four-sample group status (all-wrong, mixed, all-correct). A capped response without an explicit parsed answer remains unparsed; truncation is reported separately and is not classified as an arithmetic error. The small per-level prompt count and one seed set make this a descriptive calibration only. The result must not be used as evidence of a policy or training improvement, and it is not a held-out test; the source is MATH training data. Prior 512-token clipping confounded reward quality on a different eight-prompt smoke, motivating the larger-cap check. [[claim:C-7cc935d8afd7]]

The amended v2 GPU run uses one existing A100, one bounded smoke, 24 fresh responses, and a 780-second active hard stop. The $2 campaign ceiling includes the already recorded partial attempt, up to 10 minutes startup, up to 15 minutes idle, and the $2.87/hour rate; stop if projected provisioned use exceeds the remaining cap. Process-time estimates are not provider invoices. Preserve partial JSONL/metadata and publish no comparison table unless all 24 responses and 96 cap-by-response rows pass integrity checks.

## Files and execution

- `prepare_plan.py` freezes the original 12-prompt v1 plan and records its selection summary in `phase3-cap-calibration-plan-2026`.
- `record_partial_attempt.py` recovers count/timing/hash diagnostics from the stopped v1 bank without displaying answer text; it writes no cap-comparison rows.
- `prepare_budget_amendment.py` excludes every partially sampled prompt, freezes six new balanced prompts and four fresh seeds each, and records the amendment in `phase3-cap-calibration-amendment-2026`.
- `run_calibration.py` reads the selected manifest, runs a smoke, collects one 2,048-token sequence per prompt/seed, derives exact token prefixes, and writes one table batch only when every response/cap row passes integrity checks.
- `manifest.json` preserves the original plan; `manifest-budget-v2.json` is the active plan and must be reviewed before the amended GPU run.

From the workspace root, use the verified GPU Python environment and local model snapshot:

```bash
python phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration/prepare_plan.py
python phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration/prepare_budget_amendment.py
python phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration/run_calibration.py \
  --manifest phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration/manifest-budget-v2.json \
  --model-dir qualia-phase2a/inputs/primary \
  --output qualia-phase2a/results/phase3-cap-calibration-budget-v2 \
  --wall-cap-seconds 780
```

The model snapshot must match the checksums captured in `manifest-budget-v2.json`. The run stops if the budget guard, smoke, response accounting, or frozen hashes fail. No optimizer, reward-policy update, cache/scheduler arm, or test-set query is part of this protocol.
