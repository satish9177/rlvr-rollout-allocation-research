---
qualia: writeup
---

# Sequential n=2→3 probing in live GRPO training on MATH Levels 3–5 (Seed 0)

## Executive summary

We tested whether round-synchronous sequential probing (`sara_n23_grpo`), which led all 12 baselines in earlier frozen-policy replay [[claim:C-cf40e8238b4b]], improves actual reinforcement learning efficiency over standard fixed-group GRPO (`fixed_grpo`) and dynamic-sampling filtering (`dapo_ds_grpo`) under a matched 360,000-token generation budget on `Qwen/Qwen3-1.7B` with LoRA fine-tuning. All three Seed 0 arms ran on identical 1× NVIDIA A100 80 GB GPUs on a fresh, untouched split of 500 training prompts and 100 held-out evaluation prompts from competition math (Levels 3–5), after passing all pre-training mechanical checks [[claim:C-867269eca57b]] [[claim:C-351d044a751a]].

**Result (exploratory single seed, n=1): unresolved for held-out accuracy and negative for real A100 wall-clock throughput under static batched decoding.** On the 100 untouched evaluation prompts, sampled two-draw accuracy (`avg@2`) rose across all three arms relative to the 61.5% Step-0 base model [[claim:C-32625fe37b6f]]: +4.5 percentage points (pp) for `sara_n23_grpo` (to 66.0%), +2.5 pp for `dapo_ds_grpo` (to 64.0%), and +1.0 pp for `fixed_grpo` (to 62.5%) [[claim:C-fecd1005a010]] [[claim:C-45671b084993]]. Sampled `pass@2` improved by +3.0 pp for both adaptive arms (to 71.0%) and +1.0 pp for `fixed_grpo` (to 69.0%) [[claim:C-fecd1005a010]]. However, greedy `pass@1` declined slightly across all three arms from the 63.0% baseline (-1.0 pp for `fixed_grpo` and `dapo_ds_grpo`, -2.0 pp for `sara_n23_grpo`), and single-seed differences of 1–4.5 pp lie within 100-prompt evaluation uncertainty [[claim:C-45671b084993]]. On real A100 hardware using HuggingFace static left-padded batched decoding, `sara_n23_grpo` required 50% more training wall time than the single-round arms (73.4 min across 22 generation calls at 87.8 tok/s versus 49.0 min / 14 calls / 131.4 tok/s for `fixed_grpo` and 48.7 min / 14 calls / 127.2 tok/s for `dapo_ds_grpo`) and delivered fewer effective update groups per 100,000 tokens (5.25 vs 8.66 and 6.06) due to multi-round partial-wave straggler latency, step-buffer truncation, and an unfinishable tail wave [[claim:C-0a0cf162baee]].

This study is strictly separate from the earlier cost-normalized pilot-ranking investigation, which failed its predeclared training gate on both GSM8K and calibrated 2,048-token MATH Levels 3–5 and remains closed with all historical artifacts unmodified [[claim:C-801f78ea4f02]] [[claim:C-71512ad6e0f1]].

## Study design and separation from original SARA

This experiment isolates how rollout allocation affects live Group Relative Policy Optimization (GRPO) when the base model, LoRA adapter architecture, optimizer, decoding parameters, verifier, and charged generation-token budget are held strictly fixed. The frozen protocol is documented in [[file:research/sara-grpo-training/protocol.md]].

### Relationship to published SARA

The `sara_n23_grpo` collector reproduces the core sequential mechanism of SARA (`arXiv:2607.26253`, Algorithm 1): a uniform `Beta(1,1)` prior over prompt correctness, the closed-form completed-group effectiveness predictor $$p_{\text{eff}}(n, s) = (G - n)/(G + 1)$$ for unmixed prefixes and $$1$$ for mixed prefixes, round-synchronous batched probing starting from $$n_0 = 2$$ rollouts per prompt, abandoning prompts when $$p_{\text{eff}} < \tau_{\text{low}}$$, and reallocating freed budget to fresh prompts [[claim:C-bd3cec5c1560]] [[claim:C-613d9178409f]]. Three controlled simplifications distinguish `sara_n23_grpo` from full published SARA:

1. **Group size and stopping threshold:** All arms use fixed group size $$G = 4$$ with $$\tau_{\text{low}} = 0.35$$ (original SARA defaults to $$k = 8, \tau_{\text{low}} = 0.45$$). Under `Beta(1,1)` and $$G = 4$$, unmixed 2-rollout prefixes have $$p_{\text{eff}}(2, 0) = p_{\text{eff}}(2, 2) = 0.40 \ge 0.35$$ and receive one additional probe ($$n = 3$$); still-unmixed 3-rollout prefixes have $$p_{\text{eff}}(3, 0) = p_{\text{eff}}(3, 3) = 0.20 < 0.35$$ and are abandoned.
2. **Fixed commit size ($$G = 4$$):** Rather than committing variable-sized mixed groups early, every mixed prompt is completed to exact size $$G = 4$$ (2 additional rollouts if mixed at $$n = 2$$, or 1 additional rollout if mixed at $$n = 3$$) so that the group-relative advantage estimator is identical across all three arms.
3. **No predictive difficulty selector (DPS):** Allocation uses purely in-sample sequential probing without cross-step prompt difficulty modeling.

Analytically, for a prompt with true solve probability $$p$$, `dapo_ds_grpo` admits a group whenever all four draws are not identical, with probability $$1 - p^4 - (1 - p)^4$$, whereas `sara_n23_grpo` admits a group only if the first three draws are not identical, with probability $$1 - p^3 - (1 - p)^3$$. Sequential probing therefore omits `{0,0,0,1}` and `{1,1,1,0}` trajectories whose first three draws were uniform, shifting accepted updates toward balanced `2/4` prompts.

### Dataset split, model, and training controls

Problems come from MIT-licensed `EleutherAI/hendrycks_math` `train` (revision `21a5633873b6a120296cce3e2df9d5550074f4a3`), filtered to unique Level 3–5 problems with single exact-integer `\boxed{...}` reference answers (3,317 eligible problems; official test set untouched) [[claim:C-ab1a0eab436d]] [[claim:C-6a5a146ae07a]]. All 108 prompts touched in prior smoke or validation studies are excluded (`overlap_with_prior = 0`) [[claim:C-6a5a146ae07a]]. The next 500 problems in SHA-256 order form the training pool (145 Level 3, 140 Level 4, 215 Level 5), and the following 100 problems form the untouched held-out evaluation split (35 Level 3, 28 Level 4, 37 Level 5) [[claim:C-6a5a146ae07a]].

All three arms fine-tune `Qwen/Qwen3-1.7B` (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, SDPA attention) with identical LoRA initialization (`r=16, alpha=32, dropout=0.0` on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), identical AdamW optimization (`lr=2e-5`, `weight_decay=0.0`, `grad_clip=1.0`, `clip_eps=0.2`, `kl_coef=0.0`, 2 inner PPO epochs), identical sampling (`enable_thinking=False`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_new_tokens=2048`, left-padded batch size 32), the unmodified exact verifier [[file:research/experiments/verifier.py]], and a matched target budget of `360,000` charged generated tokens (counting every discarded, abandoned, and zero-advantage rollout).

- **Fixed GRPO (`fixed_grpo`):** Generates 8 prompts × 4 rollouts (32 responses) per step in one batched call and performs a token-mean GRPO update over all 32 responses, where homogeneous groups have exact zero advantage (`A_i = 0`) while their response tokens remain in the batch token-mean denominator.
- **Dynamic Sampling (`dapo_ds_grpo`):** Generates candidate batches of 8 prompts × 4 rollouts, discards homogeneous groups while charging all their tokens, and updates once 4 mixed groups (16 active responses) are collected.
- **Sequential Probing (`sara_n23_grpo`):** Probes waves of 16 prompts with $$n_0 = 2$$ rollouts (Round 1, 32 sequences), then combines 2-rollout completions for mixed prompts with 1-rollout probes for unmixed prompts (Round 2), then completes newly mixed $$n = 3$$ prompts (Round 3) while abandoning still-unmixed prompts, updating once 4 mixed groups are collected.

## Pre-training verification and shared Step-0 baseline

Before training began, `verify_grpo_mechanics.py` ran on an A100 80 GB GPU and passed every mechanical invariant (`all_passed = True`) [[claim:C-867269eca57b]] [[claim:C-351d044a751a]]:

- **Eval-vs-train log-probability consistency:** `max_eval_train_logdiff = 0.0` across 4 real sampled responses (BF16, `dropout=0.0`).
- **Advantage and response-masking invariants:** Mixed-group advantage sum `0.0`, homogeneous-group max absolute advantage `0.0`, prompt-token mask weight `0.0`, and exact response-token mask count `128.0` for 4 × 32 tokens.
- **Gradient flow and adapter serialization:** Active LoRA gradient norm `1.0363`, `0` gradients on frozen base parameters, non-zero 1-step LoRA parameter norm delta (`5.13e-5`), and exact adapter save/reload logit equivalence (`adapter_reload_max_logit_diff = 0.0`).

The shared Step-0 held-out baseline evaluation on the 100 untouched MATH Level 3–5 prompts completed in 1,049.0 s (17.5 min) with **63.0% greedy accuracy**, **61.5% sampled `avg@2` accuracy**, **68.0% sampled `pass@2` accuracy**, **35.1% Level 5 greedy accuracy**, and **36.5% Level 5 `avg@2` accuracy** [[claim:C-32625fe37b6f]]. Across the 200 sampled baseline draws, 89.0% parsed a valid numerical answer, 9.0% truncated at 2,048 tokens, and mean response length was 798.1 tokens [[claim:C-32625fe37b6f]].

## Main Seed 0 results

### Held-out accuracy: divergent sampled vs greedy signals

All three Seed 0 runs completed cleanly without numerical instability (`max_step0_logdiff = 0.0` on every step across all arms; mean active-step policy entropy remained stable between 0.194 and 0.202 nats; mean approximate KL stayed below `1.6e-4`) [[claim:C-70293839c2c9]] [[claim:C-3fd61790c953]].

| Arm | Charged Tokens (Overshoot) | Opt. Steps (Active) | Useful Groups | Train Wall Time | Est. Train GPU Cost | Mid `avg@2` | Final Greedy (Δ) | Final `avg@2` (Δ) | Final `pass@2` (Δ) | Final L5 `avg@2` (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step-0 Base | 0 | 0 | 0 | 0.0 min | $0.00 | N/A | 63.0% | 61.5% | 68.0% | 36.5% |
| `fixed_grpo` | 369,546 (+2.7%) | 14 (13) | 32 | 49.0 min | $2.34 | 64.0% | 62.0% (-1.0 pp) | 62.5% (+1.0 pp) | 69.0% (+1.0 pp) | 40.5% (+4.1 pp) |
| `dapo_ds_grpo` | 363,088 (+0.9%) | 6 (6) | 22 | 48.7 min | $2.33 | 64.5% | 62.0% (-1.0 pp) | 64.0% (+2.5 pp) | 71.0% (+3.0 pp) | 41.9% (+5.4 pp) |
| `sara_n23_grpo` | 381,017 (+5.8%) | 6 (5) | 20 | 73.4 min | $3.51 | 65.0% | 61.0% (-2.0 pp) | 66.0% (+4.5 pp) | 71.0% (+3.0 pp) | 40.5% (+4.1 pp) |

Table: Seed 0 comparison across the three controlled GRPO arms on 100 untouched MATH Level 3–5 evaluation prompts (37 Level 5 prompts). Estimated training GPU cost multiplies training wall hours by the $2.87/hr reserved A100 offer rate and excludes midpoint/final evaluation passes and machine overhead (full process wall times including both evaluations were 93.0 min / $4.45 for `fixed_grpo`, 91.8 min / $4.39 for `dapo_ds_grpo`, and 118.6 min / $5.67 for `sara_n23_grpo`). [[claim:C-fecd1005a010]] [[claim:C-32625fe37b6f]] [[claim:C-70293839c2c9]]

[[figure:C-ebaa97ba3d6e]]

Figure: Final held-out accuracy (left) and percentage-point changes relative to the shared Step-0 Qwen3-1.7B baseline (right) on the 100 untouched MATH Level 3–5 evaluation prompts after ~360,000 charged generated tokens (Seed 0, n=1). Sampled `avg@2` improved across all three arms with `sara_n23_grpo` highest (+4.5 pp), whereas greedy `pass@1` declined by 1.0–2.0 pp across all arms and Level 5 `avg@2` improved most under `dapo_ds_grpo` (+5.4 pp).

Two features of the Seed 0 accuracy results prevent claiming a decisive learning winner from one seed [[claim:C-45671b084993]]:

1. **Metric divergence:** Sampled `avg@2` increased monotonically from Step 0 to midpoint to final for `sara_n23_grpo` (61.5% → 65.0% → 66.0%), while `fixed_grpo` peaked at midpoint (64.0% greedy and 64.0% `avg@2` at 196,566 tokens) before receding slightly by 369,546 tokens (62.0% greedy, 62.5% `avg@2`) [[claim:C-70293839c2c9]] [[claim:C-3fd61790c953]]. At the same time, greedy accuracy finished below baseline for all three arms, with `sara_n23_grpo` lowest at 61.0% (-2.0 pp) and the lowest greedy parse rate (83.0% vs 89.0% for `fixed_grpo` and 87.0% for `dapo_ds_grpo`) [[claim:C-fecd1005a010]].
2. **Evaluation noise scale:** On 100 prompts (200 sampled draws), the binomial 1-SE around 61.5%–63.0% is roughly 3.4–4.9 pp. Observed arm-to-arm final `avg@2` gaps (+2.0 pp for `sara_n23_grpo` over `dapo_ds_grpo` and +3.5 pp over `fixed_grpo`) are comparable to single-seed evaluation noise and require multi-seed replication to distinguish signal from variance [[claim:C-45671b084993]].

### Real A100 wall-clock overhead and effective-group yield

Measured on dedicated A100 80 GB GPUs, generation dominated training wall time across every arm (95.6% for `fixed_grpo`, 97.7% for `dapo_ds_grpo`, and 98.5% for `sara_n23_grpo`), while CPU scheduling and exact verification took less than 0.12 seconds total (<0.01% of wall time) [[claim:C-70293839c2c9]]. Despite negligible CPU overhead, `sara_n23_grpo` was 50% slower in real GPU wall time than both single-round arms and produced fewer effective update groups per 100,000 tokens and per GPU-hour [[claim:C-0a0cf162baee]]:

| Arm | Gen Calls | Mean Sec / Call | Gen Throughput | Useful Groups / 100k Tok | Useful Groups / GPU-Hr | Dropped Excess Mixed Groups | Zero-Update Tail Tokens | `Δ avg@2` / 100k Tok | `Δ avg@2` / GPU-Hr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_grpo` | 14 | 200.8 s | 131.4 tok/s | 8.66 | 39.2 | 0 | 0 | +0.27 pp | +1.22 pp/hr |
| `dapo_ds_grpo` | 14 | 204.0 s | 127.2 tok/s | 6.06 | 27.1 | 6 | 0 | +0.69 pp | +3.08 pp/hr |
| `sara_n23_grpo` | 22 | 197.2 s | 87.8 tok/s | 5.25 | 16.4 | 2 | 24,953 | +1.18 pp | +3.68 pp/hr |

Table: Real A100 generation overhead, throughput, rollout accounting, and efficiency ratios for Seed 0. [[claim:C-fecd1005a010]] [[claim:C-70293839c2c9]]

[[figure:C-e8740ae4c183]]

Figure: A100 training wall-clock breakdown and generation call counts (left), cumulative generated tokens versus training wall time showing effective decode throughput (center), and effective mixed-group yield normalized per 100,000 charged tokens and per GPU-hour (right) for Seed 0.

Why did live `sara_n23_grpo` yield *fewer* effective groups per 100,000 tokens (5.25) than `fixed_grpo` (8.66) and `dapo_ds_grpo` (6.06), inverting the frozen-policy replay ordering [[claim:C-cf40e8238b4b]]? Auditing `train_arm.py` and per-step traces (`steps.jsonl`) identifies three concrete causes [[claim:C-0a0cf162baee]]:

1. **Static batched straggler latency across 22 partial-wave calls:** Under HuggingFace `model.generate`, a batched call finishes only when its longest sequence hits EOS or 2,048 tokens. Every generation call therefore cost ~197–204 s whether it held 32 sequences (Round 1) or only the smaller Round 2 and Round 3 continuation subsets. Splitting 484 rollouts across 22 calls instead of 14 calls cut effective generation throughput from 131.4 tok/s (`fixed_grpo`) and 127.2 tok/s (`dapo_ds_grpo`) down to 87.8 tok/s (`sara_n23_grpo`), raising training wall time from ~49 min to 73.4 min [[claim:C-70293839c2c9]].
2. **Step-buffer truncation (`effective[:4]`) discarded paid mixed groups:** Both adaptive collectors truncated each step's collected mixed groups to `target_effective = 4` without carrying overflow mixed groups into the next step. In `dapo_ds_grpo`, 112 prompts yielded 28 mixed groups and 84 discarded homogeneous groups, so **6 already-paid mixed groups** were silently dropped (only 22 entered the optimizer). In `sara_n23_grpo`, steps 1–5 spent 452 rollouts across 20 used mixed groups (80 rollouts) and 121 abandoned prompts (363 rollouts), leaving 9 residual rollouts (~2 excess mixed groups truncated).
3. **Unfinishable final budget wave in `sara_n23_grpo`:** At step 5, `sara_n23_grpo` stood at 356,064 tokens (3,936 below the 360,000 target). Step 6 therefore launched a fresh 16-prompt Round 1 wave (32 rollouts, 24,953 tokens, 230.4 s), crossed 360,000 tokens immediately after Round 1, and exited with 0 completed groups and 0 gradient updates, producing a +5.8% budget overshoot (381,017 tokens) with zero learning value [[claim:C-70293839c2c9]] [[claim:C-3fd61790c953]].

Even before removing those implementation losses, `sara_n23_grpo` still showed the highest exploratory `delta_avg2` per 100k tokens (+1.18 pp vs +0.69 pp DAPO and +0.27 pp Fixed) and per GPU-hour (+3.68 pp/hr vs +3.08 pp/hr DAPO and +1.22 pp/hr Fixed) because its per-step updates produced larger sampled `avg@2` movement. However, that efficiency ratio rests entirely on the noisy single-seed `avg@2` numerator and reverses under greedy `pass@1` [[claim:C-fecd1005a010]] [[claim:C-45671b084993]].

### Selection bias and zero-advantage gradient dilution

Direct measurement of the groups entering the optimizer confirms both mechanisms predicted in the protocol [[claim:C-0200ed28a9d3]]:

| Arm | Effective Update Groups | Zero-Adv Groups in Batch | 1/4 Correct Share | 2/4 Correct Share | 3/4 Correct Share | Level 3 / 4 / 5 Groups | Level 5 Share | Mean Active Grad Norm | Cumulative LoRA Δ Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_grpo` | 32 | 80 (71.4%) | 56.2% (18) | 18.8% (6) | 25.0% (8) | 6 / 5 / 21 | 65.6% | 0.0409 | 0.0171 |
| `dapo_ds_grpo` | 22 | 0 (0.0%) | 22.7% (5) | 45.5% (10) | 31.8% (7) | 6 / 4 / 12 | 54.5% | 0.0984 | 0.0130 |
| `sara_n23_grpo` | 20 | 0 (0.0%) | 20.0% (4) | 55.0% (11) | 25.0% (5) | 6 / 5 / 9 | 45.0% | 0.1037 | 0.0108 |

Table: Selection-bias diagnostics and optimizer signal strength across Seed 0 arms. [[claim:C-fecd1005a010]] [[claim:C-70293839c2c9]]

[[figure:C-306ef97419b8]]

Figure: Reward-count distribution (`1/4`, `2/4`, `3/4` correct) of effective update groups (left), MATH difficulty breakdown showing Level 5 share (center), and per-step LoRA L2 gradient norm trajectories versus cumulative generated tokens (right) for Seed 0.

- **Zero-advantage gradient dilution in `fixed_grpo`:** Across 14 steps (112 total groups), 80 groups (71.4%) were homogeneous and had exact zero advantage; step 8 had 0 of 8 mixed groups (`grad_norm = 0.0`) [[claim:C-3fd61790c953]]. Because `fixed_grpo` averages token loss over all 32 responses in each step batch, zero-advantage tokens diluted mean active-step LoRA gradient norms to `0.0409`, roughly 2.5× smaller than `dapo_ds_grpo` (`0.0984`) and `sara_n23_grpo` (`0.1037`) [[claim:C-70293839c2c9]] [[claim:C-0200ed28a9d3]].
- **Predicted selection shift toward balanced `2/4` and slightly easier prompts:** Sequential probing concentrated 55.0% of its update groups in balanced `2/4`-correct groups (vs 45.5% for `dapo_ds_grpo` and 18.8% for `fixed_grpo`) and dropped Level 5 share from 65.6% (`fixed_grpo`) to 54.5% (`dapo_ds_grpo`) and 45.0% (`sara_n23_grpo`) [[claim:C-0200ed28a9d3]]. On the 37 held-out Level 5 evaluation prompts, all three arms nonetheless gained +4.1 to +5.4 pp in `avg@2`, with `dapo_ds_grpo` highest (41.9% vs 40.5% for both `fixed_grpo` and `sara_n23_grpo`) [[claim:C-70293839c2c9]].

## Compute accounting, Seed 1 decision, and next steps

The workspace compute budget is capped at $45 with no paid overage and $18 remaining (`auto-approve: off`; new GPUs require owner approval). Yesterday's three parallel A100 runs have finished and their GPUs have released. Running Seed 1 across three A100s at ~1.5–2.0 hr process wall time each (~$14–$17 estimated active-machine spend) would consume nearly the entire remaining $18 ceiling and risks hitting the hard cap mid-evaluation before saving final checkpoints, while leaving two known collector bugs (`effective[:4]` overflow discarding and the unfinishable final wave in `sara_n23_grpo`) in the trainer.

Accordingly, we finalize Seed 0 cleanly on CPU without requesting additional GPUs automatically and recommend the following concrete repairs before running Seed 1+ (if desired within a refreshed budget):

1. **Preserve overflow mixed groups in a persistent queue** across steps in both `dapo_ds_grpo` and `sara_n23_grpo` instead of discarding `effective[target_effective:]`.
2. **Prevent zero-update tail waves** in `sara_n23_grpo` by checking whether remaining token budget can plausibly finish a wave or by committing already-mixed Round 1 prompts before stopping.
3. **Use continuous batching (e.g., vLLM or SGLang) for any wall-clock claim:** Under static left-padded `transformers.generate`, multi-round probing pays a ~50% wall-clock straggler penalty that obscures token-level savings [[claim:C-0a0cf162baee]].
4. **Replicate across ≥3 training seeds and enlarge sampled evaluation draws (`avg@4` or `avg@8`)** so that 2–4 pp differences in `avg@2` and greedy `pass@1` can be separated from evaluation variance [[claim:C-45671b084993]].

## Saved artifacts and reproducibility

All frozen scripts, manifests, unit tests, logs, evaluation JSONs, and figures reside under `research/sara-grpo-training/`:

- Protocol & split: [[file:research/sara-grpo-training/protocol.md]], [[file:research/sara-grpo-training/manifest.json]], [[file:research/sara-grpo-training/data-summary.json]]
- Trainer & verification: [[file:research/sara-grpo-training/grpo_core.py]], [[file:research/sara-grpo-training/train_arm.py]], [[file:research/sara-grpo-training/verify_grpo_mechanics.py]], [[file:research/sara-grpo-training/test_sara_grpo.py]] (all 5 SARA GRPO unit tests and all prior verifier/replay unit tests pass)
- Seed 0 results & diagnostics: [[file:research/sara-grpo-training/preflight-checks.json]], [[file:research/sara-grpo-training/baseline_eval.json]], [[file:research/sara-grpo-training/seed0-diagnostics.json]], `runs/{fixed_grpo,dapo_ds_grpo,sara_n23_grpo}_seed0/{steps.jsonl,eval_mid.json,eval_final.json,run_summary.json,ckpt_mid/,ckpt_final/}`
- Knowledge tables & live curves: pre-training checks [[claim:C-867269eca57b]], Step-0 baseline [[claim:C-32625fe37b6f]], live steps [[claim:C-3fd61790c953]], run comparison [[claim:C-fecd1005a010]], derived diagnostics [[claim:C-70293839c2c9]].
