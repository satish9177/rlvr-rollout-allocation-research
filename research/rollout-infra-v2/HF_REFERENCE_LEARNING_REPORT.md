# Phase 4D HF FP32 learning evaluation

Phase 4D tests held-out arithmetic on the pinned Qwen3-0.6B and existing RTX 5050 Ubuntu WSL2 environment. It uses the qualified rank-four HF FP32 path with the base frozen. The two numerical alignment panels are independent. [Learning protocol](HF_REFERENCE_LEARNING_PROTOCOL.md) · [Alignment report](FP16_ALIGNMENT_CONFIRMATION_REPORT.md)

**Nine updates completed across three seeds. The preregistered held-out learning criterion did not pass.** Both final accuracy estimates rose by 2.78 percentage points, with lower 95% interval bounds of zero. The parsed-answer audit separates two greedy corrections from the sampled gains associated with parsing.

## Exact reward and development gate

The versioned verifier uses exact rational arithmetic and validates each equality chain. Decimal, fractional, boxed, Markdown-wrapped and punctuated forms may earn the same reward. Duplicate final claims must agree. Ambiguous alternatives, contradictory final claims, invalid equalities, unsupported prose tails and incidental numerals do not earn reward. Strict single-line formatting compliance is a separate diagnostic. The qualified parser is intentionally conservative on free text. [Verifier and tests](phase4d/)

The 16 development, 32 training and 24 held-out items are disjoint and balanced across four arithmetic families and two difficulty levels. Seed maps were fixed before either learning run. Calibrations used development responses only. Results below are per cap, with 16 groups and 64 responses per cell.

| Development instruction | Cap | Parsed | Exact correct | Strict format | Truncated | Informative groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, explanation allowed | 16 | 0 | 0 | 0 | 62 | 0 |
| Original, explanation allowed | 32 | 2 | 2 | 0 | 58 | 2 |
| Answer-only refinement | 16 | 37 | 22 | 0 | 18 | 8 |
| Answer-only refinement | 32 | 41 | 29 | 0 | 2 | 9 |

The original cap-32 cell missed the frozen three-group admission limit. All three seed workers reported zero training draws and zero optimizer steps. Its separately recorded frozen control scored 0/24 greedy and 3/48 sampled. It emitted 2,164 tokens for control evaluation and took 97.68 s in the control checkpoint. The original calibration spent 3,006 pilot tokens, with a further separate qualification. All five workers completed, including evaluation. The original shell's final receipt says exit 2 because the repository launcher was edited while the shell was executing it. The completed worker receipts are the source of truth for those results. [Original run and stage receipts](phase4d/evidence/phase4d-learning-v1/) · [Original held-out summary](phase4d/evidence/learning-v1-summary.json)

The separately frozen refinement shortened the instruction for all arms. It kept the same items, rewards, thresholds, seed mappings and budgets. This was based on development truncation before inspecting held-out outputs. Cap 32 won with 9/16 informative groups and only 2/64 cap stops. Correct answers in both experiments could still violate the literal format. Prompt effects are separated from trained-versus-frozen effects because each set has its own matched v0 control. [Answer-only manifest](phase4d/learning_manifest_answer_v2.json)

## Three independently trained seeds

All seeds reached the preregistered three-update ceiling. The optimizer skipped the two homogeneous groups. Each update used a complete four-draw group under one active policy, with actual selected-token behavior scores. The trainer checkpointed the adapter before requalifying fresh draws under the new policy. All nine updated versions passed. Across actual training groups, the maximum FP32 error was `6.56e-5`. Across post-update qualification draws, it was `3.43e-5`. Both are below the historical `1e-4` maximum and mean gate. Independent safetensors readback reproduced all nine adapter deltas and checked each artifact hash.

| Seed | Groups / informative / steps | Group tokens / all stage tokens | Worker wall | Informative per 1,000 total tokens | Informative per worker minute | Adapter L2 changes by step |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 71011 | 3 / 3 / 3 | 201 / 297 | 27.27 s | 10.10 | 6.60 | 0.02715, 0.02657, 0.02552 |
| 71023 | 4 / 3 / 3 | 280 / 394 | 32.90 s | 7.61 | 5.47 | 0.02715, 0.02385, 0.01921 |
| 71047 | 4 / 3 / 3 | 182 / 278 | 27.27 s | 10.79 | 6.60 | 0.02715, 0.02353, 0.02119 |

Group-only rates per 1,000 tokens were 14.93, 10.71 and 16.48, respectively. Total stage tokens include on-policy qualification. Wall includes worker startup and model loading. Preclip gradient norms across all steps ranged from 0.1051 to 0.7640. The receipts retain full generation, reward, teacher-forward, update, requalification and iteration timings. [Seed 71011](phase4d/evidence/phase4d-learning-answer-v2/train-71011/) · [Seed 71023](phase4d/evidence/phase4d-learning-answer-v2/train-71023/) · [Seed 71047](phase4d/evidence/phase4d-learning-answer-v2/train-71047/)

## Matched held-out learning curves

All 720 answer-only evaluation responses completed. The same 24 prompt IDs were scored once greedily and twice with full-support sampling at every qualified checkpoint, after training ended. Each cell below reports correct greedy answers out of 24 and correct sampled answers out of 48. The frozen v0 control is shared across seeds. Step 3 is the endpoint for each seed by protocol.

| Seed | Frozen v0 | Step 1 | Step 2 | Step 3 |
| --- | --- | --- | --- | --- |
| 71011 | 12 / 22 | 12 / 22 | 13 / 22 | 13 / 22 |
| 71023 | 12 / 22 | 12 / 23 | 12 / 23 | 12 / 24 |
| 71047 | 12 / 22 | 12 / 22 | 13 / 24 | 13 / 24 |

| Endpoint | Greedy parsed / strict format / truncated, out of 24 | Sampled parsed / strict format / truncated, out of 48 |
| --- | ---: | ---: |
| Frozen v0 | 15 / 0 / 2 | 33 / 1 / 2 |
| 71011 v3 | 15 / 0 / 1 | 32 / 2 / 2 |
| 71023 v3 | 16 / 0 / 1 | 34 / 1 / 2 |
| 71047 v3 | 16 / 0 / 1 | 34 / 1 / 2 |

Mean greedy accuracy was 50.00% for v0 and 52.78% across trained endpoints. The paired difference was **+2.78 pp**, 95% interval **[0.00, +11.11] pp**. Mean sampled accuracy was 45.83% versus 48.61%, a difference of **+2.78 pp**, 95% interval **[0.00, +8.33] pp**. Each interval jointly resamples the observed held-out prompts and training seeds. This small, paired study gives a descriptive reference baseline.

The two greedy gains were changes from wrong to correct with both versions parseable. All four sampled gains were changes from an unparsable response to a correct parseable response. No sampled endpoint improved an already parseable wrong answer. These results support reporting exact arithmetic outcomes and parse effects separately. They provide no evidence of improved general reasoning. The original instruction's independent frozen control was 0/24 greedy and 3/48 sampled, with 20 and 38 cap stops respectively. That comparison involved a prompt change and is outside the learning estimate. [Matched per-prompt data](phase4d/evidence/phase4d-learning-answer-v2/evaluation/) · [Verified curves, transitions and bootstrap](phase4d/evidence/learning-answer-v2-summary.json)

## Cost and reproduction

The answer-only run emitted 13,246 tokens. Calibration used 1,688 tokens and 88.79 s of launcher wall. The three training workers used 969 tokens and 87.44 s, including qualification and setup. Evaluation used 10,589 tokens and 508.15 s of launcher wall. Per-checkpoint evaluation took 47.20–53.27 s, including durable draws. Total pipeline wall was 685.87 s. Sampled board use peaked at 2,920 MiB, with minimum sampled free memory of 4,991 MiB. The training and evaluation budgets were honored. [Full run receipts](phase4d/evidence/phase4d-learning-answer-v2/)

Run from the repository root in the verified Ubuntu WSL2 environment, with fresh run IDs.

```bash
p="$PWD/research/rollout-infra-v2/phase4d"
r="$HOME/phase3-local-vllm-0110-cu128"
bash "$p/run_local.sh" learning phase4d-original-reproduction-001
LEARNING_PROFILE=answer-only bash "$p/run_local.sh" learning phase4d-answer-reproduction-001
"$r/venv/bin/python" -B "$p/summarize.py" "$r/phase4d-runs/phase4d-answer-reproduction-001"
(cd "$p" && bash -n run_local.sh && "$r/venv/bin/python" -B -m unittest -q test_phase4d)
```

All 56 CPU tests passed in the existing WSL2 runtime, including seven Phase 4D verifier and manifest tests and the applicable Phase 3, 4A, 4B and 4C suites. The independent readback regraded all matched evaluation records, verified prompt IDs and seeds, and reproduced each stored parameter delta from the published tensors.

**Decision.** This is a qualified short HF FP32 reference and a negative result against the preregistered learning criterion. Broader adapter placement or longer training would need a separately frozen qualification. The vLLM numerical lane supports planning a one-update integration smoke. vLLM-backed training remains NO-GO until it passes that separate protocol. [vLLM integration protocol](phase4d/VLLM_REWARD_INTEGRATION_PROTOCOL_V1.md)
