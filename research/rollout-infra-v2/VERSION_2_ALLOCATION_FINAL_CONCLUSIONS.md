# Version 2 adaptive rollout allocation: final conclusions

**Status: closed as a negative result.** Neither adaptive allocator tested in Version 2 (`until_mixed`, `cellskip3`) demonstrated a learning-efficiency improvement over the qualified fixed-four reference under the frozen Phase 6A protocol: outcome 4 for both.
- No allocator was tuned after the held-out results were seen, and none will be on the basis of these results.
- Any revisit needs a newly frozen protocol, a new held-out bank and more seeds.

This document consolidates Version 1 and Version 2. It adds no new measurements. Every number below comes from the cited reports and receipts, which remain unmodified.

## Version 1 (live GRPO on MATH Levels 3–5, Qwen3-1.7B, BF16)

Sources: [SARA n=2→3 live study](../sara-grpo-training/sara-grpo-report.md) and the Version 1 review in [Phase 6A, Stage 2](PHASE_06A_ROLLOUT_ALLOCATION_REVIEW.md#stage-2--version-1-methods-and-why-their-informative-group-gains-did-not-establish-learning).

1. **The replay ranking inverted in live training.**
   - Sequential n = 2→3 probing led frozen-policy replay.
   - Live, it delivered 5.25 effective update groups per 100k tokens, against 8.66 for fixed GRPO, and needed 50% more wall time: 73.4 against 49.0 minutes.
   - The causes were systems effects that replay omits: straggler latency in static left-padded batched decoding, mixed groups truncated by the step buffer, and an unfinishable final wave.
2. **Held-out learning was unresolved.** In a single seed on 100 prompts, sampled avg@2 rose +4.5 pp for the adaptive arm against +1.0 pp for fixed GRPO, while greedy pass@1 fell slightly in every arm. These differences are within evaluation uncertainty.
3. **Cost-normalized pilot ranking failed its predeclared gate:** −3.8% against cost-blind ranking, passing in 3 of 10 seeds. Response length correlated with correctness, so dividing by predicted length favored short, saturated prompts.
4. **The arms differed in more than allocation.**
   - Fixed GRPO's token mean over all 32 responses diluted gradients by about 2.5×, which is a different effective learning rate.
   - Adaptive arms shifted updates toward balanced groups and easier prompts (Level 5 share 65.6% → 45%).

## Version 2 (HF FP32 reference, Qwen3-0.6B, G = 4, ~13-token arithmetic answers)

| Phase | Allocation-relevant finding | Evidence |
| --- | --- | --- |
| 4C–5D | A qualified FP32 reference: actual multinomial probabilities captured (gate 1e-5), independent teacher agreement (1e-4), immutable published policies, and post-update qualification. `fixed4` learned +11.5 pp greedy on the Phase 5D held-out bank. | [Phase 5D report](PHASE_05D_REPORT.md) |
| 5C | The answer-only and verifier-V2 workloads failed admission (NO-GO recorded); only the easier C-V2 workload was admitted. | [Recovery](PHASE_05C_RECOVERY_REPORT.md), [parallel](PHASE_05C_PARALLEL_REPORT.md) |
| 6A | **Theory and replay.** See the four points below the table. | [Phase 6A review](PHASE_06A_ROLLOUT_ALLOCATION_REVIEW.md) |
| 6B | **Live matched-budget comparison, 3 seeds × 24 updates per arm.** See the four points below the table. | [Phase 6B report](PHASE_06B_ALLOCATION_COMPARISON_REPORT.md) |

**Phase 6A, theory and replay:**
- Every reward-only stopping rule has expected update `W_rule(p)·∇p`, so it is an ascent rule, but it reweights prompts and none is equivalent to fixed-group GRPO.
- `seq23` and `screen2` deliver less signal per draw than `fixed4` at every success probability.
- Token normalization is not reward-only.
- In replay, oracle knowledge of homogeneity would give 2.4× more updates per token, while causal rules reach at most +17% (`until_mixed`).

**Phase 6B, live comparison:**
- `fixed4` reproduced Phase 5D bit for bit and learned +8.0 pp greedy on a fresh held-out bank.
- `until_mixed` saved 12% of tokens, but learning non-inferiority at 24 updates was not shown: −1.4 pp, lower bound −5.2 pp against a −3 pp margin.
- `cellskip3` saved 6% of tokens and was non-inferior, but missed P1: +2.4 pp, Holm 1.25th percentile 0.0.
- Replay predicted the cost side within 2%.

## Consolidated conclusions

1. **Allocation headroom at G = 4 with short answers is small.** Causal rules save 6–17% of tokens, and those savings did not become demonstrated learning efficiency in either version. Recognizing a homogeneous group costs most of its draws, so the oracle ceiling (2.4×) cannot be approached causally.
2. **Replay predicts cost, not learning.** In Version 2, replay predicted live cost within 2%, because sampling was serial and had no straggler effect. In Version 1, systems effects that replay ignored reversed the ranking. Neither version's replay predicts learning per update; `until_mixed`'s cheaper 2–3-response updates learned less.
3. **Every adaptive rule changes the objective.** It does so through prompt reweighting (`W_rule/W_fixed4`), variable group sizes, or an explicit curriculum (`cellskip`). Claims of "the same objective at lower cost" do not hold for any rule tested.
4. **The dominant costs lie outside allocation.** In Phase 6B:
   - held-out evaluation took 1,707 s of the 2,965 s campaign;
   - in the training loop, B = 1 generation took 65%, at 29.6 ms per token plus 13 ms per request, and post-update qualification 22%;
   - the board's mean utilization was 44% during training and 34% during evaluation ([archived timing](phase7a/evidence/archive_timing.json)).

   These are execution costs. They can be reduced without changing the objective or the number of sampled responses, which is the scope of Phase 7A.

## Preserved, unchanged

- **Reference configuration: `fixed4`.**
  - Qwen3-0.6B `c1899de2`, FP32 with TF32 off; torch 2.8.0+cu128, transformers 4.57.1.
  - Rank-8 LoRA on Q/V of layers 20–27 (327,680 parameters, zero-B initialization); AdamW lr 5e-5, betas (0.9, 0.999), eps 1e-8, no weight decay, clip 1.0.
  - Four responses per group with full-support temperature-1 sampling at cap 32. A homogeneous group is charged but skipped, and each mixed group gets one token-normalized clipped-surrogate step.
  - Each update is published immutably, read back, and qualified with four fresh draws.
  - Frozen workload C-V2 (`phase5d/workload_c_v2.json`) and verifier V2.
- **Gates.** Capture 1e-5, teacher 1e-4, admission ≥ 8/32 informative, ≥ 96/128 parseable and ≤ 32/128 cap stops, plus the P1/P2 decision rules. None is relaxed.
- **Evidence.**
  - Every Phase 4–6B receipt stays in the repository.
  - All 216 Phase 6B checkpoints and optimizer states are in the private dataset `AILegend123/rlvr-phase5c-evidence` (`runs/phase6b-local-001`).
  - The negative results (Phase 5C NO-GOs, Phase 6B outcome 4) are kept as recorded.
