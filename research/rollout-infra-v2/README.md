# Rollout infrastructure V2 — correctness starter

Based on V1 commit `52258699a689dc41974938fd136c23292c9a4bcb`. This is a **development starter**, not a completed V2 experiment. Original research and checkpoints remain intact.

## Phase 1A: sampling contract

- Training: unfiltered, temperature-1 sampling, matching the existing raw-softmax GRPO scoring objective. This changes the training distribution relative to V1.
- Evaluation: preserve V1 filtered sampling settings but use common evaluation RNG tags across checkpoints and arms, and retain per-question raw responses and scores. Common RNG tags do not guarantee identical random draws across differing sequence lengths.
- Preflight: compare actual Hugging Face `generate(output_scores=True)` chosen-token log probabilities with unfiltered teacher-forced logits, using varied prompts, EOS trimming and two seeds. Fixed max/mean tolerances 0.10/0.02 for BF16 are initial engineering gates, not a guarantee of on-policy correctness across all rollouts. No paid GPU run has been performed.
- The original training data/evaluation manifest is reused for development only. Freeze a fresh confirmatory protocol and split before formal runs.

## Apply from repository root

1. Create a separate branch: `git switch -c research/v2-rollout-infra`.
2. Extract this archive into the repository root.
3. `python research/rollout-infra-v2/test_sampling_contract.py`
4. `python research/rollout-infra-v2/prepare_v2.py` (generates a new trainer; refuses overwrite or unexpected source changes).
5. Inspect the generated trainer and run `python -m py_compile research/rollout-infra-v2/train_arm.py`.
6. On a GPU environment with PyTorch, transformers and peft installed, run `python research/rollout-infra-v2/verify_sampling.py`. Model revision is pinned; use `--local-files-only` with a populated cache if desired. Stop if the gate fails.

Do not run formal training yet. The generated trainer blocks training unless explicitly enabled for development smoke tests. The preparation script has not been exercised against the full V1 checkout in this environment, because direct Git clone was unavailable; inspect and test after applying.

## Next milestones

1. Preserve completed mixed groups in same-policy updates; do not carry stale groups without behavior probabilities and explicit policy versions. Add mocked collector tests for overflow.
2. Implement budget-aware admissions/reservations, charge abandoned and overshooting tokens, log incomplete groups, and avoid a terminal wave that cannot finish. Test near-budget cases for every arm. Record actual token budgets and optimizer updates.
3. Compare raw reward distributions and audit true parameter-vector deltas; record policy/log-probability consistency across sampled trajectories, including LoRA and cached generation. Freeze a fresh protocol before spending compute.
4. Frozen-policy HF vs vLLM vs SGLang benchmark on identical prompts, model revision, max context, decoding, and hardware. Record engine/version, warmup, concurrency, actual token count, throughput, peak VRAM, time, prefill/decode and useful groups/GPU-hour. No training claims from frozen inference.
5. Implement continuous-batched probe/commit/abandon/refill. Separate rollout and policy versions; benchmark closed-loop scheduling vs synchronous wave baseline.
6. Only then compare fixed, dynamic-sampling and sequential training at matched budgets across >=3 training seeds with held-out per-prompt evaluations and uncertainty. Preserve all V1 results.
