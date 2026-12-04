# Phase 4D FP16 alignment confirmation

**Both fresh numerical panels passed.** This supports a separately gated vLLM reward-update smoke. **NO-GO for a vLLM-backed training experiment until that smoke passes.** The historical Phase 4B failure remains part of the evidence. [Phase 4B report](LOCAL_TRAINER_ROLLOUT_REPORT.md) · [Execution supplement and frozen inputs](phase4d/ALIGNMENT_EXECUTION_V1.md)

On the pinned Qwen3-0.6B and WSL2 RTX 5050, each of the zero and nonzero LoRA policies generated 64 fresh trajectories, 512 tokens. Four weights-and-geometry cells of 16 draws per policy crossed vLLM admission width one/four and prompt length 17–21/64–73. Each trajectory was independently scored at HF widths one and four on exact emitted IDs. All generated responses reached the eight-token cap. Actual sampled-token log probabilities agreed with the vLLM export and raw probabilities to at most `9.54e-7` for both policies, against `1e-5`. The fresh-engine barrier reproduced tokens, scores and policy digests exactly. For the nonzero adapter, persistent exchange rejected stale admission and moved a fixed first-token probe by 0.45824 log units before the fresh comparison. [Startup and per-token receipts](phase4d/evidence/phase4d-alignment-v1/)

## Numerical accuracy

Every cell below passed 64/64 comparisons at the unchanged per-response 0.05 maximum and 0.02 mean gates. The numbers are the largest individual-token error and the largest response-mean error for that arm, each against archived vLLM raw scores from the fresh panel.

| Adapter | HF width | Default FP16 max / mean | Reduction-disabled FP16 max / mean | FP32 diagnostic max / mean |
| --- | ---: | ---: | ---: | ---: |
| Zero | 1 | 0.034651 / 0.009125 | 0.026523 / 0.009079 | 0.035049 / 0.008870 |
| Zero | 4 | 0.026523 / 0.010844 | 0.026523 / 0.009079 | 0.035029 / 0.008869 |
| Nonzero | 1 | 0.027426 / 0.011392 | 0.028148 / 0.010217 | 0.025921 / 0.008541 |
| Nonzero | 4 | 0.036520 / 0.012783 | 0.027642 / 0.010217 | 0.025900 / 0.008548 |

On identical teacher-scored inputs, disabling reduced-precision reductions reduced the largest width-one versus width-four drift from **0.02444 to 0.00000** for zero and **0.03476 to 0.01600** for nonzero LoRA. All 512 zero-adapter candidate token scores matched exactly across HF widths. There were 68 differing token scores with the active adapter, so the intervention does not establish general batch invariance. The default control also passed all fresh rows. This panel establishes lower observed batch drift and acceptable fresh cross-engine alignment for the candidate, but it does not establish that the flag alone explains every prior failure or is required on every workload. FP32 is diagnostic, and its agreement with a particular FP16 inference run need not improve on every token. [Zero summary](phase4d/evidence/phase4d-alignment-v1/score-0/decision.json) · [Nonzero summary](phase4d/evidence/phase4d-alignment-v1/score-1/decision.json)

## Scoring versus runtime

Each table row measures a complete scoring pass of 64 trajectories, with one warmup per arm and three paired timed passes. Runs alternated arm order. The ratio column uses the median of the three candidate/default ratios, so it may differ from the ratio of the two wall-time medians. Timing covers the synchronized HF forward and selected scores, including host transfer. It excludes engine startup, model loading and publication.

| Adapter | HF width | Default FP16 median | Candidate FP16 median | Median paired time change |
| --- | ---: | ---: | ---: | ---: |
| Zero | 1 | 2.295 s | 2.038 s | −9.7% |
| Zero | 4 | 0.715 s | 0.600 s | −1.9% |
| Nonzero | 1 | 2.319 s | 2.272 s | +1.4% |
| Nonzero | 4 | 0.621 s | 0.602 s | +0.4% |

Individual paired changes ranged from −23.8% to +15.7%. The measurements show no consistent slowdown at these shapes. They do not establish a speedup or measure backward or optimizer performance. The complete alignment pipeline took 200.72 s of launcher wall. Peak sampled board use was 3,620 MiB, and minimum sampled free memory was 4,291 MiB.

## Reproduce and advance

```bash
p="$PWD/research/rollout-infra-v2/phase4d"
bash "$p/run_local.sh" alignment phase4d-align-reproduce-001
```

The scope is frozen-policy numerical confirmation on one model and two adapter fixtures. A reward-driven update still needs per-group verification, finite gradients, parameter changes, actual trainer-to-engine synchronization and a fresh post-update numerical gate. The prospective smoke freezes those requirements and has no execution receipt in Phase 4D. [Bounded vLLM integration protocol](phase4d/VLLM_REWARD_INTEGRATION_PROTOCOL_V1.md)
