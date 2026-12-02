---
qualia: writeup
---

# Bounded follow-up: length-cap audit, intermediate-difficulty calibration, and stronger-baseline replay

## Verdict and executive summary

**Verdict: the 512-token truncation confound was real and resolved at 2,048 tokens, but cost-normalized pilot ranking still failed the predeclared training gate on calibrated intermediate-difficulty MATH Level 3–5 problems, so the study stopped before RL training.** [[claim:C-d845713fc7d4]] [[claim:C-71512ad6e0f1]]

Raising `max_new_tokens` from 512 to 2,048 on the exact eight-prompt hard-math smoke cut truncation from 62.5% to 18.8%, raised accuracy from 37.5% to 65.6%, and recovered mixed-reward groups from 0 of 8 to 2 of 8, confirming that 512-token clipping confounded generation length with task difficulty. [[claim:C-d845713fc7d4]] On a fresh, zero-leakage calibrated 40-prompt MATH Level 3–5 replay bank at 2,048 tokens (1.25% truncated, 98.1% parsed, 63.1% accuracy, 30.0% mixed-outcome prompts), cost-normalized pilot ranking (`cost_commit_frozen`) trailed cost-blind posterior ranking (`posterior_commit`) across all three budget views: −3.8% under the primary matched token budget (winning 3 of 10 seeds), −12.0% under a tighter token budget, and −14.5% under a matched rollout budget, while losing harder-prompt coverage (ratio 0.833 on primary token budget and 0.682 on matched rollouts). [[claim:C-1c3968daa145]] [[claim:C-53beea7699a6]] [[claim:C-71512ad6e0f1]]

Mechanistic diagnostics explain why naive length normalization failed even after resolving both truncation and GSM8K task saturation: easy all-correct prompts averaged 510 tokens (372 tokens unfiltered) versus 920 tokens (975 unfiltered) for mixed-reward prompts, so dividing a uniform Beta mixed-group probability by predicted length systematically diverted commits toward short, saturated prompts. [[claim:C-6d85bb9e6852]] [[claim:C-cf40e8238b4b]] Conversely, multi-step sequential probing (`sara_tau35`, taking a third probe before abandoning unmixed prompts) achieved the highest token efficiency across all 12 tested methods in every pool and budget view (0.138 informative groups per 1,000 tokens on the calibrated primary token budget, +13.8% above cost-blind posterior ranking). [[claim:C-cd8e5c3c7f83]] [[claim:C-cf40e8238b4b]] Because the predeclared training gate tested `cost_commit_frozen` and failed four of six criteria, no post-hoc target swap or RL training was run. [[claim:C-71512ad6e0f1]]

## Step 1–2: Compute safeguards and setup audit

The workspace compute cap remained $45 with overages disabled (`allow_overage=false`); $37 of the workspace budget remained upon finishing Stage B/C ($46 shown in account credits), ahead of the owner-stated December 3, 2026 promotional-credit expiration date (exact cutoff hour and time zone unverified). All new GPU runs used one reserved NVIDIA A100 80 GB (`a100x1-12c170g`, 12 vCPUs, 170 GB RAM, listed at $2.87/hr; H100 and RTX PRO 6000 are unavailable on the current plan). Process-elapsed cost estimates were $0.42 for Stage A (521.9 s) and $1.37 for Stage B/C (1,722.5 s), excluding setup and idle time; actual provider billing is separate. The A100 kernel was shut down immediately after Stage C plotting completed.

Before launching any GPU run, a CPU audit inspected the pinned `Qwen/Qwen3-1.7B` checkpoint (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), tokenizer template, EOS configuration, and verifier against all 32 earlier hard-math smoke responses and 400 GSM8K validation responses. [[claim:C-835db9541d39]] With `enable_thinking=False`, the chat template pre-closes the think block (`<|im_start|>assistant\n<think>\n\n</think>\n\n`), and zero `<think>` or `</think>` tokens appeared in the 32 hard-math smoke outputs. [[claim:C-835db9541d39]] All 12 parsed responses ended cleanly on `<|im_end|>` (ID 151645), whereas all 20 truncated responses stopped mid-derivation at 512 tokens with zero EOS tokens and zero `####`, `\boxed`, or `Final Answer` markers. [[claim:C-835db9541d39]] The earlier 62.5% truncation rate was therefore genuine length clipping rather than a template, thinking-mode, EOS, or verifier defect. [[claim:C-e577a2bdd30f]] On the historical GSM8K bank, 6 of 7 non-truncated unparsed outputs used bolded or nested markers (`**Answer:**` or `#### Final Answer:`); [[file:research/experiments/verifier.py]] was kept strictly unmodified so all new comparisons preserve exact historical scoring criteria. [[claim:C-835db9541d39]]

## Step 3–4: Matched-seed 512 / 1,024 / 2,048 smoke comparison

To test length clipping without confounding seeds or decoding, we generated full 2,048-token serial (`batch=1`) trajectories for the exact 8 hard-math smoke prompts × 4 samples (32 trajectories, pinned `Qwen/Qwen3-1.7B`, BF16, temperature 0.7, top-p 0.8, top-k 20, identical per-item seeds) across four parallel independent workers and evaluated matched prefixes at 512, 1,024, and 2,048 tokens. Prefix equivalence was verified bit-for-bit on token IDs: 32 of 32 trajectories matched the saved 512-token bank (`research/hard-math/smoke/bank.jsonl`), and 4 of 4 previously truncated samples matched direct `max_new_tokens=1024` generation.

| `max_new_tokens` | Truncated | Parsed | Correct | Groups (0/4 / Mixed / 4/4) | Mean tokens | Median tokens | Correct / 1k tokens | Mixed groups / 1k tokens |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 512 | 20/32 (62.5%) | 12/32 (37.5%) | 12/32 (37.5%) | 5 / 0 / 3 | 419.2 | 512.0 | 0.895 | 0.000 |
| 1,024 | 10/32 (31.3%) | 24/32 (75.0%) | 20/32 (62.5%) | 2 / 2 / 4 | 652.1 | 672.0 | 0.958 | 0.096 |
| 2,048 | 6/32 (18.8%) | 27/32 (84.4%) | 21/32 (65.6%) | 2 / 2 / 4 | 869.8 | 672.0 | 0.755 | 0.072 |

Table: Matched-seed outcomes on the 8 hard-math smoke prompts (32 trajectories) across generation caps. [[claim:C-26f0d404faf5]]

[[figure:C-cf78b9d62cce]]

Figure: Matched-seed hard-math smoke response rates and group outcomes at 512, 1,024, and 2,048 tokens. Raising the cap eliminated clipping on three previously all-truncated prompts, recovering two mixed-reward groups and one all-correct group. [[claim:C-26f0d404faf5]]

Per-prompt outcomes confirmed the confound directly: three prompts that scored 0/4 truncated at 512 tokens finished cleanly with zero truncation by 2,048 tokens—one Level 5 Algebra prompt moved to 4/4 correct (mean 753 tokens), one Level 5 Number Theory prompt moved to 2/4 mixed (mean 669 tokens), and one Level 4 Intermediate Algebra prompt moved to 3/4 mixed (mean 1,045 tokens)—while two Level 5 prompts remained genuinely hard (0/4 correct even at 2,048 tokens). [[claim:C-d6695284b820]] Under the predeclared Stage A selection rule in [[file:research/hard-math-followup/protocol.md]] (smallest cap with truncation ≤ 25% and parsed ≥ 75%), `L* = 2048` passed and was selected for Stage B. [[claim:C-d845713fc7d4]]

## Step 5: Zero-leakage intermediate-difficulty calibration

To avoid any outcome leakage between prompt selection and allocation replay, Stage B separated calibration from evaluation using independent sampling seeds on `EleutherAI/hendrycks_math` `train` (MIT license, official test split untouched, 8 smoke prompts excluded): [[claim:C-ab1a0eab436d]] [[claim:C-70251a5c61e8]]

1. **Independent calibration screen (`cal2026`):** Generated 2 batched responses (`batch_size=32`, left-padded, EOS-trimmed) at `max_new_tokens=2048` across 80 fresh disjoint Level 3–5 prompts (160 samples; 11.25% truncated, 88.1% parsed, 64.4% correct, mean 792.9 tokens). Using only those 2 calibration draws, selected `calibrated_40` by taking all 11 calibration-mixed (1/2) prompts, 13 non-truncated 0/2 prompts, and 16 non-truncated 2/2 prompts in hash order. Retained the first 40 hash-ordered prompts (`unfiltered_40`) as an outcome-blind comparator pool.
2. **Fresh independent replay bank (`eval2026`):** Collected 4 completely new independent samples per prompt at `max_new_tokens=2048` on the 52-prompt union (`calibrated_40 ∪ unfiltered_40`), reusing zero calibration samples.

| Fresh replay pool | Prompts | Samples | Truncated | Parsed | Correct | Groups (0/4 / Mixed / 4/4) | Mixed prompt rate | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `calibrated_40` | 40 | 160 | 2 (1.25%) | 157 (98.1%) | 101 (63.1%) | 10 / 12 / 18 | 30.0% | 713.7 |
| `unfiltered_40` | 40 | 160 | 16 (10.0%) | 144 (90.0%) | 110 (68.8%) | 7 / 11 / 22 | 27.5% | 727.5 |

Table: Quality and empirical difficulty of the fresh 4-sample replay banks at 2,048 tokens. Both pools met all predeclared bank-quality criteria (truncation < 25%, parsed ≥ 75%, mixed prompts ≥ 25%). [[claim:C-1c3968daa145]]

## Step 6–7: Stronger-baseline comparison, mechanism, and training gate

We evaluated 12 strictly causal allocation rules over 10 paired allocation seeds (`0..9`, group size `G=4`, `pilot_prompts=20`) under three budgets: a primary matched token budget of 47,573 tokens (`60 × 792.88`, derived strictly from the independent calibration mean with zero peeking into the replay bank), a tighter 35,680-token budget (75%), and a matched 60-rollout budget. All pilots, abandoned prefixes, and budget-crossing rollouts were charged.

| Method | Family | Primary token (47.6k) | Tight token (35.7k) | Rollout matched (60) | Informative groups (47.6k) | Zero-adv complete (47.6k) | Harder ≤2/4 complete (47.6k) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sara_tau35` | Sequential | **0.138** | **0.137** | **0.137** | 6.6 | 0.0 | 3.4 |
| `fixed` | Uniform | 0.121 | 0.124 | 0.122 | 5.8 | 10.8 | 7.0 |
| `dapo_filter` | Uniform filter | 0.121 | 0.124 | 0.122 | 5.8 | 10.8 | 7.0 |
| `posterior_commit` | Cost-blind pilot | 0.121 | 0.094 | 0.118 | 5.8 | 7.0 | 5.4 |
| `pilot_commit_proxy` | Cost-blind pilot | 0.121 | 0.094 | 0.118 | 5.8 | 7.0 | 5.4 |
| `cost_commit_online` | Cost-norm pilot | 0.119 | 0.096 | 0.105 | 5.7 | 10.3 | 4.6 |
| `cost_commit_frozen` | Cost-norm pilot | **0.117** | **0.083** | **0.101** | 5.6 | 10.4 | 4.5 |
| `random_commit` | Random pilot | 0.098 | 0.058 | 0.098 | 4.7 | 8.6 | 5.9 |
| `sara_tau45` | Sequential | 0.096 | 0.103 | 0.104 | 4.6 | 0.0 | 1.7 |
| `pilot_commit_faithful` | Faithful filter | 0.096 | 0.103 | 0.104 | 4.6 | 0.0 | 1.7 |
| `sara_cost_seq` | Sequential + cost | 0.096 | 0.096 | 0.104 | 4.6 | 0.0 | 1.7 |
| `hora_hit` | Hit utility | 0.079 | 0.000 | 0.000 | 3.8 | 3.2 | 1.8 |

Table: Mean informative completed groups per 1,000 charged tokens across 10 paired allocation seeds on `calibrated_40` (at 2,048 cap). All values come from the canonical replay summary table. [[claim:C-cd8e5c3c7f83]]

[[figure:C-c129d7b7d11c]]

Figure: Informative completed groups per 1,000 charged tokens across all 12 methods on `calibrated_40` under the primary 47,573-token budget (bars: 10-seed means; dots: individual paired allocation seeds drawn from the same frozen bank). [[claim:C-cd8e5c3c7f83]]

The same negative pattern held on the outcome-blind `unfiltered_40` pool: `cost_commit_frozen` trailed `posterior_commit` by −4.3% on the primary token budget (0.095 vs 0.100, 4/10 seed wins), −6.4% on the tight token budget (0.070 vs 0.075), and −16.3% on matched rollouts (0.080 vs 0.095, harder-prompt coverage ratio 0.533), while `sara_tau35` again ranked first across all three views (0.108, 0.101, and 0.111). [[claim:C-53beea7699a6]] [[claim:C-cd8e5c3c7f83]] Note that `hora_hit` recorded zero complete groups under the tight token and 60-rollout budgets because spreading single additional rollouts across 20 prompts by marginal hit utility leaves prompts at size 3 rather than completing groups of 4. [[claim:C-cd8e5c3c7f83]]

[[figure:C-162e639c5f56]]

Figure: Left: mean generated tokens per response by empirical prompt difficulty (`4/4` easy, `1–3/4` mixed, `0/4` hard) on both 40-prompt banks. Right: efficiency consistency across all three budget views on `calibrated_40`. [[claim:C-6d85bb9e6852]] [[claim:C-cd8e5c3c7f83]]

**Why cost normalization failed:** Pilot lengths strongly rank-ordered subsequent completion lengths (Spearman $\rho = 0.910$ on `calibrated_40`, $\rho = 0.953$ on `unfiltered_40`), so failure was not due to noisy length estimation. [[claim:C-6d85bb9e6852]] Instead, completion length correlated negatively with prompt correctness ($\rho = -0.391$ calibrated, $\rho = -0.719$ unfiltered): easy `4/4` prompts averaged 510 tokens (372 unfiltered), whereas mixed `1–3/4` prompts averaged 920 tokens (975 unfiltered) and hard `0/4` prompts averaged 833 tokens (1,454 unfiltered). [[claim:C-6d85bb9e6852]] Under a uniform Beta(1,1) prior, all homogeneous 2-sample pilots (`0/2` and `2/2`) receive the same mixed-group probability $u = 0.40$. Dividing $u$ by predicted remaining tokens therefore systematically promoted short, easy `2/2` prompts—increasing zero-advantage complete groups from 7.0 to 10.4 per seed—and starved longer mixed and harder prompts of commits. [[claim:C-cd8e5c3c7f83]] [[claim:C-cf40e8238b4b]]

**Training gate verdict (Step 7):** On `calibrated_40`, `cost_commit_frozen` failed four of six predeclared criteria from [[file:research/hard-math-followup/protocol.md]]:
1. Bank quality (`<25%` truncated, `≥75%` parsed, `≥25%` mixed): **PASS** (`1.25%`, `98.1%`, `30.0%`). [[claim:C-1c3968daa145]]
2. Primary token-budget relative gain `≥ +10%` vs `posterior_commit`: **FAIL** (`−3.8%`). [[claim:C-53beea7699a6]]
3. Seed consistency `≥ 8/10` paired seeds: **FAIL** (`3/10`). [[claim:C-53beea7699a6]]
4. Rollout-budget direction agrees (`> 0%`): **FAIL** (`−14.5%`). [[claim:C-53beea7699a6]]
5. Non-inferiority vs `sara_tau45` / `pilot_commit_faithful`: **PASS** (`0.117` vs `0.096`), though **trailing** `sara_tau35` (`0.138`). [[claim:C-cd8e5c3c7f83]] [[claim:C-53beea7699a6]]
6. Harder-prompt (`≤2/4`) coverage ratio `≥ 0.85`: **FAIL** (`0.833` primary token; `0.682` matched rollout). [[claim:C-53beea7699a6]]

Accordingly, RL training was **not** launched. [[claim:C-71512ad6e0f1]]

## Limitations and next research direction

1. **Frozen-policy scope:** All comparisons in Stage C replay saved frozen-policy generations (10 allocation seeds on 40-prompt banks) rather than online RL training runs; bank-generation time is not equivalent to live allocator wall time, and batched generation (`batch_size=32`) was used for Stage B/C rather than serial `batch=1` decoding.
2. **Exploratory status of `sara_tau35`:** Although multi-step sequential probing (`sara_tau35`, drawing a third probe on unmixed two-sample pilots before abandoning at `n=3`) outperformed all other baselines across every pool and budget view, it was evaluated as a comparator rather than the predeclared hypothesis under the Stage D gate. [[claim:C-cf40e8238b4b]] Any future study testing sequential `n0=2 → 3` probing (or a length-deconfounded cost rule that separates `2/2` easy pilots from `0/2` hard pilots using asymmetric priors or conditional mixed probability) should predeclare a fresh gate on an untouched prompt set before running online GRPO training.

## Artifacts and reproducibility

All historical artifacts (`research/validation/`, `research/hard-math/smoke/`, `research/experiments/verifier.py`) remain untouched. All follow-up scripts, configurations, raw JSONL banks, metadata, hashes, and outputs are saved under `research/hard-math-followup/`:
- Protocol: [[file:research/hard-math-followup/protocol.md]]
- Setup audit: [[file:research/hard-math-followup/audit_setup.py]], [[file:research/hard-math-followup/setup-audit.json]] (`C-835db9541d39`)
- Stage A matched-seed smoke: [[file:research/hard-math-followup/run_length_smoke.py]], [[file:research/hard-math-followup/length-smoke/metadata.json]], [[file:research/hard-math-followup/length-smoke/budget_comparison.json]] (`C-26f0d404faf5`, `C-d6695284b820`)
- Stage B/C calibration, fresh bank, and extended replay: [[file:research/hard-math-followup/run_calibration_and_bank.py]], [[file:research/hard-math-followup/replay_extended.py]], [[file:research/hard-math-followup/test_followup.py]], [[file:research/hard-math-followup/calibrated-study/study_metadata.json]] (`C-1c3968daa145`, `C-cd8e5c3c7f83`, `C-53beea7699a6`, `C-6d85bb9e6852`)
- Figures and notebook: [[file:research/hard-math-followup/followup-experiments.ipynb]] and vector SVGs under `research/figures/` (`C-cf78b9d62cce`, `C-c129d7b7d11c`, `C-162e639c5f56`).
