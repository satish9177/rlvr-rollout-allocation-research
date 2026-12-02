---
qualia: writeup
---

# Bounded follow-up protocol: length-cap audit, intermediate calibration, and stronger-baseline replay

## Purpose and preservation rules

This protocol governs the follow-up investigation into whether the 62.5% truncation rate in the earlier MATH Levels 3–5 smoke (`research/hard-math/smoke/`) confounded generation-length clipping with task difficulty. [[claim:C-7cc935d8afd7]]

All previous historical artifacts (`research/validation/`, `research/hard-math/smoke/`, `research/experiments/verifier.py`, and earlier Knowledge claims) remain unmodified. Success criteria for the training gate are preserved from [[file:research/experiment-protocol.md]] and are not relaxed after inspecting new outputs. [[claim:C-8669ee77e92f]]

## Fixed inference and verification settings

- **Model:** `Qwen/Qwen3-1.7B`, pinned revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16. [[claim:C-3e4b1e69044b]]
- **Prompt and template:** Identical prompt prefix and chat template (`enable_thinking=False`) as the prior GSM8K and hard-math studies. [[claim:C-457b4a5abf60]]
- **Sampling:** `do_sample=True`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, deterministic per-item seed `first 4 bytes big-endian SHA256(f"{prompt_id}:{sample_index}:{salt}")`.
- **Verifier:** Exact unmodified [[file:research/experiments/verifier.py]] for all primary scoring. Any markdown-formatting edge cases (e.g., bolded `**Answer:**`) may be logged only as a separate diagnostic, never substituted into the primary score.

## Stage A: Matched-seed 512 / 1024 / 2048 smoke comparison

1. **Population:** Exact 8 smoke prompts from [[file:research/hard-math/manifest.json]] (`splits['smoke']`), 4 samples per prompt (32 total trajectories), using the exact same seed salt `2026` as the saved 512-token smoke.
2. **Prefix equivalence verification:** Generate full serial `batch=1` trajectories at `max_new_tokens=2048` (parallelized across independent worker processes only after a 2-sample verification proves 100% bit-for-bit token-ID equality with the saved 512-token smoke bank). Additionally run a direct `max_new_tokens=1024` spot-check on 4 previously truncated samples to confirm bit-for-bit equality with the 1,024-token prefix of the 2,048-token trajectories.
3. **Budget comparison:** Evaluate exact matched trajectories at caps `512`, `1024`, and `2048` for: parsed rate, truncation rate, correctness rate, response length quantiles, group outcome counts (0/4, mixed, 4/4), and correct answers per 1,000 generated tokens.
4. **Cap selection & stop gate:**
   - Select the **smallest** cap $$L^* \in \{1024, 2048\}$$ whose smoke truncation rate is at most 0.25 and parsed rate is at least 0.75.
   - If neither 1024 nor 2048 meets that truncation and parsing threshold (or if mixed-outcome groups remain zero across both caps), record the failure and stop without launching Stage B or RL training.

## Stage B: Fresh intermediate-difficulty calibration (zero leakage)

Only executed if Stage A passes.

1. **Disjoint candidate pool:** Take the next 80 eligible integer-answer Level 3–5 prompts from `EleutherAI/hendrycks_math` `train` (disjoint from the 8 smoke prompts; official MATH test split untouched), ordered lexicographically by stripped-question SHA-256.
2. **Independent calibration screen (zero replay leakage):** Generate **2 calibration responses per prompt** at cap $$L^*$$ using calibration seed salt `cal2026`. Compute calibration difficulty cleanly from those 2 calibration draws (never reused in the replay bank):
   - Primary calibrated set (**target 32–40 prompts**): include all candidates whose 2 calibration draws were **mixed (1/2 correct)** first, then fill to 40 prompts using candidates from levels/subjects with intermediate calibration solve rate (preferring non-truncated 0/2 before 2/2, strictly in hash order, capped at 40 prompts; minimum 24 prompts required).
   - Also keep a separate **unfiltered outcome-blind fresh set** (the first 40 prompts in hash order) and evaluate Stage C on BOTH the calibrated set (fresh draws) and the unfiltered outcome-blind set so calibration effects are transparent.
3. **Fresh independent replay bank:** On the selected prompt union (at most 64–80 prompts total, taking only fresh independent draws with seed salt `eval2026`), generate **4 independent responses per prompt** at cap $$L^*$$ using consistent batched decoding (after verifying on a small check that batched decoding has comparable length/parse/accuracy statistics and zero padding corruption). Save every response, token ID list, truncation flag, parse flag, and correctness flag incrementally with `fsync`.
4. **Bank quality check before replay:** Require truncation $$< 25\%$$, parsed $$\ge 75\%$$, and at least 25% of prompts in the calibrated replay bank producing mixed outcomes ($$\ge 8$$ mixed prompts out of 32–40). If insufficient mixed groups exist, stop before RL training and report the bank statistics.

## Stage C: Stronger-baseline allocation comparison (matched token & rollout budgets)

All methods replay the exact same frozen fresh bank over 10 paired allocation seeds (`0..9`), strictly causally (no future outcome or length peeking), charging all pilot, abandoned, and crossing-cap tokens.

- **Group size:** $$G = 4$$; pilot count $$n_0 = 2$$; screened pilot pool $$P = \lfloor 0.5 \cdot N_{\text{prompts}} \rfloor$$ (e.g., 20 screened prompts for a 40-prompt bank, or 16 for a 32-prompt bank); matched rollout budget $$B_{\text{rollout}} = 3 P$$ (e.g., 60 rollouts for 40 prompts, so 40 pilot + 20 commit = 10 complete groups; or scaled proportionally so pilots consume 2/3 of budget as in the 50/150 GSM8K setup).
- **Matched token budget (primary view):** Set $$B_{\text{token}} = \lfloor B_{\text{rollout}} \cdot \bar{\ell}_{\text{cal}} \rfloor$$ using the **independent calibration split's** mean response length $$\bar{\ell}_{\text{cal}}$$ (zero peeking into the replay bank's lengths!). Also report a secondary tighter token budget at $$0.75 \cdot B_{\text{token}}$$ and the matched rollout budget $$B_{\text{rollout}}$$.
- **Methods compared:**
  1. `fixed`: uniform full groups of 4 in seeded order.
  2. `dapo_filter`: uniform full groups of 4, discarding homogeneous groups after paying for them.
  3. `random_commit`: 2 pilots on screened pool, commit remaining budget in seeded order.
  4. `pilot_commit_proxy`: 2 pilots on screened pool, rank mixed pilots above homogeneous (original proxy).
  5. `pilot_commit_faithful`: faithful Pilot-Commit eligibility filter (commit only mixed pilots; skip homogeneous pilots and draw fresh candidates if budget remains).
  6. `posterior_commit`: Beta(1,1) posterior predictive mixed probability $$u$$ without cost normalization (primary cost-blind comparator).
  7. `cost_commit_frozen`: $$u / \widehat{c}$$ using the frozen smoothed length predictor `(pilot_len_1 + pilot_len_2 + 64) / 3` clamped to `[8, L*]`.
  8. `cost_commit_online`: diagnostic variant replacing the fixed `64` pseudo-observation with the strictly causal running mean of already-observed pilot tokens.
  9. `sara_seq`: faithful SARA sequential Beta-Binomial `p_eff` commit/abandon/continue (`n0=2`, `tau_low=0.45`, abandoning homogeneous pilots and reallocating budget to fresh prompts).
  10. `sara_cost_seq`: diagnostic cost-normalized SARA (`p_eff / expected_remaining_tokens`).
  11. `hora_hit`: HORA Beta(1,1) marginal hit-utility allocation across screened prompts.

## Stage D: Preserved training gate (Step 7)

Proceed to a bounded controlled GRPO LoRA training run (Qwen3-1.7B, comparing cost-aware vs cost-blind allocation on the calibrated prompt set and evaluating on an untouched held-out split, hard-capped inside the remaining $39 workspace budget) **if and only if ALL conditions pass on the calibrated fresh bank**:

1. `cost_commit_frozen` achieves **$$\ge 10\%$$ relative improvement** in informative completed groups per 1,000 charged generated tokens over `posterior_commit` (cost-blind comparator) under the **primary matched token budget**.
2. `cost_commit_frozen` outperforms `posterior_commit` in **$$\ge 8$$ of 10** paired allocation seeds under the primary matched token budget.
3. The direction of improvement agrees under the **matched rollout budget** as well.
4. `cost_commit_frozen` is **non-inferior** ($$\ge 0\%$$ relative difference) to the strongest matched-budget baseline (`sara_seq` and `pilot_commit_faithful`).
5. **Harder-prompt coverage** (complete groups among prompts with $$\le 1/4$$ or $$\le 2/4$$ bank correctness) for `cost_commit_frozen` is at least 85% of `posterior_commit`.

If any gate condition fails, stop before RL training and report the complete evidence and verdict.
