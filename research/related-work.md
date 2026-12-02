---
qualia: writeup
---

# Adaptive rollout allocation for RLVR: related work and experimental options

## Scope and recommendation

In reinforcement learning with verifiable rewards (RLVR), a model generates answers and a verifier scores them. In group-relative policy optimization (GRPO), a prompt's responses are compared with one another to produce the advantages used for a policy update. With binary outcomes, an all-correct or all-incorrect group has no within-group reward contrast. This note examines ways to allocate generation to prompts and responses when that contrast is useful. The cited papers are primary sources, not independent reproductions.

The general idea of using partial rollouts to decide how many more to generate is already well explored. SARA uses the outcomes within a group for sequential stopping, Pilot-Commit uses a pilot to screen candidate prompts before committing more responses, and CERO schedules prompt selection and budget across training rounds. A new proposal should identify which of these decisions it changes and compare against the corresponding method, rather than claim adaptive sampling itself as novel. [[claim:C-3819e9298b55]]

**Recommended first investigation:** run a frozen-policy allocation and estimator audit before training. Save complete candidate groups and simulate stopping policies against the same outcomes. Test whether their generation savings survive token and wall-time accounting, whether they change the distribution of groups, and whether any proposed correction estimates the stated target. Use these observations to pick a small online comparison; they cannot by themselves establish downstream training gains.

## What the closest methods actually do

### DAPO: full-group dynamic sampling

[DAPO](https://arxiv.org/html/2503.14476) over-samples candidate prompts, generates a full group for each, discards all-correct and all-incorrect groups, and collects mixed-outcome groups until the training batch is full. This is a strong effective-group comparator, but the discarded groups still cost generation. DAPO also includes asymmetric clipping, token-level loss aggregation and overlength handling: an experiment that swaps the entire DAPO recipe changes more than allocation. To isolate allocation, hold the optimizer and loss constant and substitute only the dynamic-sampling collector. A separate full-DAPO recipe is useful as a practical reference.

### AERO: rescue and post-generation selection

[AERO](https://arxiv.org/html/2602.14338v1) begins with an exploratory group, continues all-failure prompts in small batches to find a success, selects incorrect responses to balance correct ones on partially successful prompts, and uses a Beta-smoothed success estimate to supply a signal for otherwise zero-advantage groups. In the paper's setup the total possible rollouts are capped, but the selective rejection also changes which already-generated tokens participate in training. Its balancing analysis assumes uniform response lengths and makes other simplifying assumptions. Thus AERO should not be treated as a pure sequential-generation intervention, and a reduction in backward-pass FLOPs is not automatically a reduction in generation tokens. The paper reports its own matching and checkpoint-selection choices; inspect them before comparing its reported compute to a new setup.

### SARA: within-group sequential decisions

[SARA](https://arxiv.org/html/2607.26253v1) updates a Beta posterior on binary success after observing each prompt's own rollouts, estimates whether a full group would eventually be mixed, commits when a group is mixed and its minimum commit size is reached, abandons a still-unmixed group below a probability threshold, and otherwise continues it. Released budget goes to new prompts; group collection ends at a target number of effective groups or a safety budget. [[claim:C-bd3cec5c1560]] This directly precedes proposals to stop at a first success or first mixed pair and refill with fresh prompts. Its model assumes exchangeable conditionally independent outcomes; the prior and thresholds affect difficult prompts and group-size distribution. Contrast against the actual stopping rule, not merely fixed-size GRPO.

### Pilot-Commit: screen more prompts, commit to a subset

[Pilot-Commit](https://arxiv.org/html/2605.26606v1) samples pilot responses for a wider prompt pool, estimates success rate, retains candidates in a specified informativeness interval, and generates additional commit responses only for selected prompts. It trains on the union of their pilot and commit responses; unused pilot responses remain a real cost. The paper also uses a candidate buffer and bounds pilot-to-commit policy delay. [[claim:C-ec2cdee16a39]] Its released implementation is [databricks/pilot-commit](https://github.com/databricks/pilot-commit). A pilot-then-commit method is therefore not novel as a generic design; new claims need to name the scheduling, objective, correction or deployment difference. Pilot-Commit's stated cumulative-rollout-to-target gains should not be read as equal wall-clock speedups: it typically generates more responses per training step than plain GRPO.

### CERO: prompt admission and pacing across training

The original [Cross-Epoch Adaptive Rollout Optimization paper](https://arxiv.org/html/2606.05606v1) uses a Beta posterior for each prompt's correctness probability and the posterior expected reward variance as a proxy for informativeness. A concave utility of cumulative exposure, prompt-specific dual variables and a shared budget price guide allocation across a finite training horizon. Its fixed-utility theoretical guarantees do not directly establish that a nonstationary learned policy improves.

The later [CERO: Where and When to Allocate Rollouts](https://arxiv.org/html/2610.09679v1) explicitly studies both prompt selection and spending pace. In the reported experiments, an admitted prompt receives a fixed-size group; the scheduler changes admissions, revisits and number of groups per round, not the individual group's size. [[claim:C-84ca25b51547]] Its theory concerns a surrogate allocation objective and includes terms for proxy discrepancy, not a guarantee on downstream model accuracy. It includes random-matched allocation and fixed/preset-pacing ablations. The two CERO papers are distinct records; do not collapse their theorems or experimental settings.

### Other close controls

- [AR3PO](https://arxiv.org/html/2509.25808v1) generates in stages and stops further sampling for a prompt after a correct answer. For all-failure prompts it can reuse a previously correct answer, with variants that either include its recomputed policy loss or use it only in advantage calculation. Separate staged rollout and reuse in ablations: together they change both collection and estimator.
- [VIP](https://arxiv.org/html/2602.01601v3) uses a Gaussian-process predictor from prompt features to estimate success probabilities and allocates rollouts by minimizing a per-prompt gradient-variance surrogate under a fixed batch budget. Its analysis assumes independent outcomes and relationships between reward and score-gradient statistics; check whether those assumptions fit the proposed estimator.
- [HORA](https://arxiv.org/html/2605.07114v1) uses an initial pilot, a Beta posterior and greedy marginal posterior probability of finding a correct answer to allocate the remaining batch budget. The priority is hit utility and multi-sample coverage rather than mixed-group yield. Its prior, pilot size and extra-sample allocation make it a direct comparison for hard-prompt discovery.
- [DUET](https://arxiv.org/html/2605.08441v1) jointly allocates prompt-level responses and token-level stopping, using gradient-variance and response-length estimates. Some marker-less responses are continued randomly and inversely weighted to reduce truncation bias. A cost-aware allocator alone is therefore not enough for a broad novelty claim.
- [PAIR](https://arxiv.org/html/2608.11368v2) treats completed rollouts as vertices and group-relative pairwise contrasts as edges. It assigns positive continuation probabilities based on prefixes and inversely weights observed pairs by their joint inclusion probability. Its design-unbiased guarantee is explicitly for an unclipped, unstandardized leave-one-out score-gradient target with independent on-policy sampling and correctly logged probabilities, not automatically for clipped or group-standardized GRPO. [[claim:C-0566e8bd51e6]] The paper is especially important for any claim that an adaptively selected group estimates the full-group gradient without bias.

## Proposed fixed-group comparison: mixed probability per token

The requested comparison keeps the same candidates and pilot responses and commits selected prompts to the same full group size. For each prompt, let the pilot contain $$n\geq1$$ responses with $$s$$ correct, the target group size be $$G>n$$ and the remaining count be $$r=G-n$$. With a Beta prior $$\mathrm{Beta}(\alpha_0,\beta_0)$$, the posterior parameters are $$a=\alpha_0+s$$ and $$b=\beta_0+n-s$$. Assuming conditional independence and a common success probability within the group, the posterior-predictive probability $$u$$ that the final group is mixed is:

$$
u = \begin{cases}
1, & 0 < s < n,\\
1 - B(a,b+r)/B(a,b), & s=0,\\
1 - B(a+r,b)/B(a,b), & s=n.
\end{cases}
$$

Here $$B$$ is the beta function. This is the same completed-group event SARA predicts, although SARA uses the estimate in an ongoing sequential commit/abandon/continue collector rather than the fixed-group score proposed here. [[claim:C-bd3cec5c1560]] The proposed score is $$u/\widehat c$$, with $$\widehat c$$ a predeclared, strictly positive pilot-based estimate of **remaining** generated tokens to finish the group. For a fixed pool, pilot costs are sunk for ranking but must be charged to every method's budget; use the same numerical floor and tie-breaking for cost-normalized arms. Estimate costs from pilot lengths only, with shrinkage toward a global estimate if desired, and audit prediction error without using unseen completion lengths to choose prompts.

**Important consequence:** a pilot that already contains both outcomes has $$u=1$$ regardless of how balanced it is. Under a rule that must complete every selected group, the score therefore orders already-mixed prompts solely by predicted remaining cost. If the collector may stop a mixed group immediately, its *incremental probability of becoming mixed* is zero, and the experiment is a different sequential stopping problem. Moreover, with the same pilot count, uniform Beta prior and group size, all-correct and all-wrong pilots receive the same $$u$$; posterior screening does not distinguish them without asymmetric priors or further evidence. These are algebraic properties of the stated rule, not training results.

**Prior-work match.** Pilot-Commit thresholds the observed pilot success fraction and samples eligible prompts from a buffer; a strict empirical $$\hat p(1-\hat p)$$ ranking is a useful *Pilot-Commit-like* proxy, not a faithful reproduction. [[claim:C-ec2cdee16a39]] SARA already predicts the mixed-group probability, whereas AERO uses empirical strata, rescue and selective rejection. DUET uses length-aware budget allocation and PAIR imposes predicted suffix-token costs on pairwise continuation, so neither cost-awareness nor the general aim of reward contrast is new. [[claim:C-bcedb3a0a3bf]] [[claim:C-f44b3c466e3a]] TRACE also allocates to likely mixed-outcome roots and intermediate agentic prefixes. [[claim:C-163f9b18c974]] These sources do not establish a novelty claim for the exact ratio; a broader search would be needed before asserting one. [[claim:C-a7a6c5d96177]]

**Minimal ablation.** Compare $$\hat p(1-\hat p)$$, $$u$$, $$\hat p(1-\hat p)/\widehat c$$, and $$u/\widehat c$$ on the same pilot pool. This separates the utility change from the denominator change; also add random selection and faithful Pilot-Commit or SARA where the implementation permits. Complete selected groups with a common target size and loss. The selection rules share pilots and candidate order, not necessarily selected prompts; under a token cap the number selected may differ. For a clean fixed-count score test, hold the number of committed prompts fixed and report actual token use; for the practical budget test, fix the token envelope and report admitted groups and budget overshoot. A ratio-greedy ranking is a heuristic for a finite budget, not a proof of optimal knapsack allocation.

**Frozen-policy gate.** Cache fully sampled groups once and replay each selector using only pilot outcomes and pilot lengths at decision time. Record realized mixed-group yield, total pilot-plus-commit tokens, calibration of $$u$$, length prediction error and rare-success coverage, including the uncommitted candidates. Repeat over independent pilot draws or prompt sets. The replay evaluates allocation against the saved outcome population, not policy improvement or actual batched inference throughput. Select a rule for online training only if its benefit survives both utility and cost ablations; then compare held-out quality at matched token and GPU-hour budgets with independent seeds.

## Discriminating hypotheses

These are proposed experiments, not observed results. Feasibility is relative to the intended small-scale study, and expected value is a research judgment, not a forecast of numerical improvement.

### 1. Cost-aware sequential stopping can improve time-to-quality, not merely effective groups per rollout

**Mechanism.** Extend an in-group stopping baseline to choose whether to continue based on predicted probability of obtaining a useful contrasting outcome divided by the expected additional generated-token or wall-time cost. Estimate length and success using only information available before each decision. Avoid treating generation lengths as constant.

**Decisive controls.** SARA with the same minimum group size and prompt pool; a token-budget-matched SARA threshold sweep; a cost-blind decision rule with the same amount of continuation; and fixed-group DAPO. Log discarded pilots, candidate generation, verifier cost, scheduling overhead, training tokens and wall time. Inspect results by prompt difficulty and predicted length, including hard prompts with rare successes.

**Decision gate.** First demonstrate on saved full groups that the method improves effective-group yield per generated token without causing an unacceptable shift in hard-prompt coverage. Then test training under matched total generated-token and GPU-hour budgets; compare held-out accuracy against cost and the uncertainty across seeds. A faster rollout counter alone is not a success.

**Novelty and feasibility.** SARA already adapts stopping and DUET already considers token budgets, so the only plausible contribution is a well-specified cost-aware *sequential group decision*, with a demonstration beyond their combination. Medium engineering difficulty: robust scheduling and token-cost estimates may offset savings. Expected value: high if response-length variation is substantial; otherwise likely modest.

### 2. Randomized group inclusion can trade selection bias for variance

**Mechanism.** Randomize continuation with a nonzero floor; record the conditional and joint probabilities that the required response pairs are observed. For a fixed-policy, unstandardized leave-one-out objective, compare an inverse-joint-inclusion estimator to the complete-group pair-gradient target. Do not claim unbiasedness for normalized, clipped or reused-rollout losses without a separate argument. If the candidate uses SARA's outcome-dependent stopping, derive the actual joint inclusion probabilities under that sequential design rather than substituting independent per-rollout probabilities.

**Decisive controls.** On the same cached complete groups, compare full-group gradient, unweighted stopping, uniform randomized continuation and a faithful PAIR-style pair correction at matched expected token cost. Examine gradient direction, bias, mean squared error and effective sample size over repeated selection draws. In training, compare with and without correction at the same stopping policy, reporting any propensity clipping or weight normalization.

**Decision gate.** Verify probabilities on a small exactly enumerable stopping process first; reject any claimed unbiasedness if positivity fails or the empirical expectation disagrees with the target. Only proceed to training if the correction's bias reduction is not overwhelmed by variance or overhead. A changed training objective can still be useful, but it is a different hypothesis from unbiased estimation.

**Novelty and feasibility.** PAIR already supplies pairwise correction for prefix-dependent selection; a new result must establish a distinct adaptive *sequential outcome-dependent* design or demonstrate a useful practical tradeoff under GRPO's actual normalization. Medium to high complexity because trajectory gradients and inclusion probabilities must be audited. Expected value: high as a validity test, uncertain as an efficiency gain.

### 3. Separate between-round pacing from within-round stopping

**Mechanism.** Compose a CERO-style, cross-round budget price and prompt-admission policy with SARA-style within-group stopping. Use the sequential collector's measured costs and yields to update pacing while keeping the underlying optimizer fixed.

**Decisive controls.** A factorial comparison of fixed allocation, sequential stopping only, cross-round pacing only, and the composition. Add random-matched prompt assignment and a preset front-loaded spending schedule. For each arm, account for identical total resource envelopes and report both per-update and cumulative budget, with a separate fixed-update comparison for diagnosing mechanisms.

**Decision gate.** Require the combination to beat the better individual component in held-out quality at a matched token or GPU-hour budget across seeds; otherwise attribute any observed gain only to the component that earns it. Review learning curves and performance on easy and rare-success prompt strata, since spending early can change the policy and future costs.

**Novelty and feasibility.** CERO already adapts both admissions and pacing, and SARA already reallocates within a step; simple concatenation is a composition, not a new primitive. A useful contribution would establish when coupled pacing and sequential collection interact and include a carefully matched factorial analysis. Medium implementation complexity; expected value is medium, with substantial risk of scheduler overhead and policy-drift effects.

### 4. Protect hard-prompt exploration rather than optimize mixed-group rate alone

**Mechanism.** Reserve a small, predeclared portion of budget for prompts with persistently low estimated success and compare a success-hit or coverage-oriented policy against a pure mixed-group-yield policy. Use fresh on-policy samples to measure discovery; track how the reserve changes the frequency of successes and downstream Pass@1 and Pass@k.

**Decisive controls.** AR3PO adaptive rollout without replay, HORA hit-utility allocation, and SARA with the same budget and a matched amount of prompt exposure. Ablate the reserve separately from response replay, and distinguish hard prompts that cannot yet be solved from prompts already solved. Keep held-out benchmark items outside training and selection.

**Decision gate.** Retain the reserve only if improvements in rare-success discovery or held-out multi-sample coverage are not purchased with an unacceptable loss in held-out Pass@1 or compute. Failure to find a success is not proof that a prompt is unsolvable.

**Novelty and feasibility.** AR3PO already seeks a success on difficult prompts and HORA already optimizes hit utility, so a generic hard-prompt budget is prior art. A useful result would show a reliable tradeoff or a better-calibrated decision under a precise budget, not assert novelty of hard-first exploration. Low-to-medium complexity; expected value depends on whether coverage matters to the target task.

## Fair comparison and failure checks

1. **Freeze the recipe before comparing collectors.** Same initial checkpoint, data split, verifier, prompt ordering or a paired sampling design, temperature, response cap, optimizer, loss normalization and evaluation protocol. Use independent training seeds and predeclare checkpoint selection. Non-identical full recipes are configuration comparisons, not causal ablations of allocation.
2. **Report costs at several levels.** Count all candidate, rejected, pilot, replay and commit generations; generated tokens including truncated output; input tokens; training forward/backward tokens; verifier and scheduler work; elapsed time and GPU-hours. Generation count, FLOPs and elapsed time are different denominators. Fix a budget and compare quality at that budget; also report the resource to reach a predeclared held-out target, treating a method that never reaches it as censored rather than excluding it.
3. **Keep group normalization explicit.** Variable-sized groups, selecting on their outcomes, equal-prompt versus equal-token averaging, overlength filtering, and replay can each alter the training objective. Record the exact reduction and advantage formula. Track group-size and success-rate distributions, effective prompt fraction, discarded successes, prompt coverage, importance-weight effective sample size, and policy age of retained trajectories.
4. **Audit the simulator's boundary.** Offline replay of complete groups is suitable for a fixed checkpoint and collector accounting if every decision uses only previously observed outcomes; it does not simulate how the policy changes during training, nor does it reveal actual GPU throughput without timing the implementation. Use the simulator to reject flawed designs, followed by real on-policy training for the decision.
5. **Use independent evaluation and calibrated claims.** Report Pass@1 and a fixed Pass@k with the sampling and verifier settings, not an interchange of avg@k and pass@k. Compare held-out checkpoints selected by a separate validation set. Report seed spread and small-benchmark uncertainty; verify that altered output formats and truncation do not change the verifier's failure rate.

## Source limitations

The source search focused on primary papers most directly relevant to adaptive group collection, prompt pacing and estimator correction, and is not an exhaustive literature review. Paper results are author-reported; no method has been reproduced in this task. The timing, model family, data, metric and compute accounting vary among papers, so their numerical results should not be combined into a cross-paper leaderboard. The source PDFs saved alongside this note are snapshots; consult the linked versions for subsequent revisions.
