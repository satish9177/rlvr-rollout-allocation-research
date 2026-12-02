---
qualia: writeup
---

# Protocol: Does sequential n=2→3 probing improve GRPO learning efficiency?

## Study separation and preserved prior results

This is a **new, separate research study** under `research/sara-grpo-training/`. The prior cost-normalized pilot-ranking hypothesis failed its predeclared training gate on both GSM8K (`research/validation/`) and calibrated 2,048-token MATH Levels 3–5 (`research/hard-math-followup/`) and is closed. [[claim:C-801f78ea4f02]] [[claim:C-71512ad6e0f1]] All historical artifacts, datasets, verifier code (`research/experiments/verifier.py`), and negative findings remain unmodified.

## Audit: simplified sequential n=2→3 probing vs original SARA (`arXiv:2607.26253`)

Our earlier frozen-policy replay identified `sara_tau35` as the highest-efficiency baseline across all six pool-by-budget views. [[claim:C-cf40e8238b4b]] Before testing it in live RL training, we explicitly separate what is reproduced from [SARA (`arXiv:2607.26253`, Algorithm 1)](https://arxiv.org/html/2607.26253v1) and what is modified for controlled comparison: [[claim:C-bd3cec5c1560]] [[claim:C-613d9178409f]]

- **Reproduced from SARA:** Uniform `Beta(1,1)` prior on binary prompt correctness, closed-form completed-group effectiveness predictor $$p_{\text{eff}}(n,s) = (k-n)/(k+1)$$ for unmixed prefixes and $$1$$ for mixed prefixes, round-synchronous batched probing starting from $$n_0=2$$ rollouts per prompt, two-threshold `COMMIT / ABANDON / CONTINUE` stopping (`abandon` when $$p_{\text{eff}} < \tau_{\text{low}}$$), budget reallocation to fresh prompts, and updating only on mixed-outcome effective groups. [[claim:C-613d9178409f]]
- **Modified / simplified in `sara_n23_grpo`:**
  1. **Group size and threshold:** Original SARA defaults to $$k=8, n_0=2, \tau_{\text{low}}=0.45$$. Here we fix $$G=4$$ across all three arms and set $$\tau_{\text{low}}=0.35$$. Under `Beta(1,1)` and $$G=4$$, $$p_{\text{eff}}(2,0)=p_{\text{eff}}(2,2)=0.40 \ge 0.35$$ (continue to $$n=3$$) and $$p_{\text{eff}}(3,0)=p_{\text{eff}}(3,3)=0.20 < 0.35$$ (abandon at $$n=3$$).
  2. **Fixed commit size ($$G=4$$) rather than variable-size early commit:** Original SARA allows committing a mixed group once a commit-size floor is met (potentially $$n < k$$). To hold the group-relative advantage estimator strictly identical across all three arms, `sara_n23_grpo` completes every mixed group to exact size $$G=4$$ (drawing 2 more rollouts if mixed at $$n=2$$, or 1 more rollout if mixed at $$n=3$$).
  3. **No predictive difficulty selector (DPS):** Pure in-sample sequential probing only.
  4. **Explicit selection bias:** For a prompt with true solve probability $$p$$, `dapo_ds_grpo` admits a group with probability $$1 - p^4 - (1-p)^4$$, whereas `sara_n23_grpo` admits with probability $$1 - p^3 - (1-p)^3$$ (omitting `{0,0,0,1}` and `{1,1,1,0}` trajectories whose first three draws were homogeneous). We measure this selection difference directly via update group reward counts (`1/4, 2/4, 3/4`) and MATH difficulty levels (`Level 3, 4, 5`).

## Untouched fresh dataset split

From MIT-licensed `EleutherAI/hendrycks_math` `train` (revision `21a5633873b6a120296cce3e2df9d5550074f4a3`, exact single-box integer Level 3–5 filter yielding 3,317 unique problems, official test untouched): [[claim:C-ab1a0eab436d]] [[claim:C-70251a5c61e8]]

- **Excluded:** All 108 previously touched prompts (`eligible[:108]`: 8 smoke + 100 prior validation prompts).
- **Fresh training pool (`train_pool`):** Next 500 eligible prompts (`eligible[108:608]`) in SHA-256 order, shuffled per training seed.
- **Fresh untouched held-out evaluation split (`eval_set`):** Next 100 eligible prompts (`eligible[608:708]`), never seen during training or selection.

## Controlled three-arm GRPO setup

All three arms run concurrently on identical 1× NVIDIA A100 80 GB GPUs (`a100x1-12c170g`, $2.87/hr) with identical model, LoRA, optimizer, decoding, verifier, and matched total generation-token budget:

- **Base model & LoRA:** `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), BF16, SDPA attention, LoRA `r=16, alpha=32, dropout=0.0` on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- **Sampling & verifier:** `enable_thinking=False`, `do_sample=True`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_new_tokens=2048`, left-padded batched generation (`batch_size=32`, EOS-trimmed), unmodified [[file:research/experiments/verifier.py]].
- **GRPO objective & optimizer:** Group-relative centered and std-normalized binary rewards $$A_i = (r_i - \bar{r}) / (\text{std}(r) + 10^{-8})$$ (exact `0` for homogeneous groups); strict response-token masking (prompt and padding tokens excluded, EOS included); clipped surrogate objective (`clip_eps=0.2`, `kl_coef=0.0`, 2 inner PPO epochs over the collected step batch); AdamW (`lr=2e-5`, `weight_decay=0.0`, `grad_clip=1.0`, gradient checkpointing enabled).
- **Matched generation-token budget:** `B_train_tokens = 360,000` charged generated tokens per training seed (including all discarded, abandoned, and homogeneous rollouts).
- **Arms:**
  1. `fixed_grpo`: Draws `8` prompts/step × `G=4` (`32` rollouts/step in one batch) and updates on all 32 responses (token-mean loss over all response tokens in the batch; homogeneous groups have `A_i = 0`).
  2. `dapo_ds_grpo`: Draws candidate batches of `8` prompts × `G=4` (`32` rollouts/call), discards homogeneous groups (charging all their tokens), and performs 1 GRPO update once `4` mixed `G=4` groups (`16` active responses) are accumulated.
  3. `sara_n23_grpo`: Round-synchronous sequential probing (`n0=2` across `16` fresh prompts per round = `32` rollouts in Round 1; mixed prompts commit `2` more rollouts and unmixed prompts probe `1` more rollout in Round 2; newly mixed prompts at `n=3` commit `1` more rollout in Round 3 while still-unmixed prompts are abandoned and their tokens charged). Performs 1 GRPO update once `4` mixed `G=4` groups (`16` active responses) are accumulated.

## Pre-training mechanical verification (mandatory before full runs)

Run `verify_grpo_mechanics.py` on A100 before training and record to table `rlvr-sara-grpo-checks-2026`:
1. Sampling vs training-forward log-prob consistency (`max |logp_old - logp_recomputed| < 1e-2` in BF16).
2. Advantage invariants (mixed groups sum to 0 with unit std; homogeneous groups are identically 0).
3. Prompt and padding token mask verification (zero loss weight outside generated response tokens).
4. Gradient flow (non-zero L2 grad norm on LoRA parameters, zero on frozen base parameters).
5. Non-zero LoRA weight delta after 1 optimizer step and exact adapter save/reload logit match.

## Evaluation, overhead accounting, and reporting contract

- **Held-out evaluation (`eval_set`, 100 untouched prompts):** Shared `step=0` baseline plus midpoint (at ~180k tokens) and final checkpoint (at 360k tokens) evaluated with **greedy decoding (`pass@1` greedy)** and **2-sample decoding (`avg@2`, `pass@2`)** at `max_new_tokens=2048`.
- **Shared runtime tables:**
  - `rlvr-sara-grpo-checks-2026`: pre-training verification receipts.
  - `rlvr-sara-grpo-steps-2026`: per-step live metrics (`arm`, `seed`, `step`, `cum_tokens`, `cum_rollouts`, `cum_wall_s`, `gen_s`, `sched_verify_s`, `train_s`, `useful_groups`, `zero_adv_groups`, `abandoned_prompts`, `level5_groups`, `mean_entropy`, `grad_norm`, `lora_delta_norm`, `eval_greedy_acc`, `eval_avg2_acc`, `eval_pass2_acc`).
  - `rlvr-sara-grpo-runs-2026`: final per-run summary (`arm`, `seed`, `total_tokens`, `total_rollouts`, `optimizer_steps`, `useful_groups`, `zero_adv_groups`, `abandoned_prompts`, `level5_group_share`, `gen_wall_s`, `sched_verify_wall_s`, `train_wall_s`, `total_train_wall_s`, `gpu_hours_est`, `baseline_greedy`, `final_greedy`, `delta_greedy`, `baseline_avg2`, `final_avg2`, `delta_avg2`, `baseline_pass2`, `final_pass2`, `delta_pass2`, `delta_avg2_per_100k_tok`, `delta_avg2_per_gpu_hr`).
- **Multi-seed policy:** Seed 0 runs across all 3 parallel A100s first; if completed cleanly with verified time and budget remaining before `2026-12-03 00:00 UTC`, Seed 1 runs across the same 3 warm A100s. Single-seed outcomes are reported strictly as exploratory; never treat replay seeds as training seeds.
