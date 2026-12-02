---
qualia: writeup
---

# Cost-aware rollout allocation for group-relative reinforcement learning

## Research question

Can a frozen language model's rollout budget be allocated using both the probability of obtaining mixed rewards and the predicted generation length, so that it produces more informative groups per generated token than a cost-blind pilot-based selection rule? A mixed group contains at least one correct and one incorrect answer. With binary rewards, a group whose rewards are all equal has zero group-relative reward advantages. We measure group informativeness as a collector diagnostic, not as evidence of improved model learning.

## Related work and hypotheses

[Dynamic sampling in DAPO](https://arxiv.org/html/2503.14476v1) generates complete groups and filters those with uniform rewards, so rejected groups have already consumed generation. [Pilot-Commit](https://arxiv.org/html/2605.26606v1) screens candidate prompts with pilot rollouts and commits more rollouts to eligible prompts. [SARA](https://arxiv.org/html/2607.26253v1) estimates full-group effectiveness from a Beta posterior and makes sequential commit, abandon, or continue decisions. [[claim:C-ec2cdee16a39]] [[claim:C-bd3cec5c1560]]

Length-aware allocation and token-aware continuation have also appeared in DUET and PAIR, while TRACE allocates toward mixed terminal rewards. The proposed ratio combines known elements; the reviewed literature does not justify a broad novelty claim. [[claim:C-a7a6c5d96177]] The full primary-source comparison, including AERO and both CERO papers, is in [[file:research/related-work.md]].

We considered three other hypotheses: sequential stopping based on expected information per token, randomized inclusion to trade selection bias against gradient variance, and combining within-group stopping with across-round budget pacing. Their decisive controls and costs appear in the related-work note. We chose fixed-group cost-normalized pilot ranking for the first test because its cost-blind comparator can use the same saved pilots and group size, isolating the effect of the denominator under replay. This is a feasibility decision, not a claim that the other ideas cannot work.

## Experimental design

The frozen checkpoint is Qwen/Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. We use the GSM8K numeric-answer task with a deterministic exact-number verifier. Data are partitioned by question hash; the official test set is held aside. Smoke-test questions that informed a verifier repair are excluded from the main validation bank. Exact data source hashes and the split are saved in [[file:research/data/gsm8k/manifests.json]]. The evaluation unit is a prompt with four independently sampled completions from the frozen model, not a trained model or an independent training run.

For the principal comparison, each simulated method may consume 150 saved responses. The fixed-group comparator takes groups of four from candidate prompts in a seeded order. The pilot-based methods inspect two responses from each of 50 prompts, then commit two further responses to selected prompts. The outcome-blind random comparator selects among these candidates without looking at their rewards. The Pilot-Commit-like proxy ranks mixed pilot outcomes above homogeneous ones; it is not a faithful reproduction of the published method's thresholds and buffering. An additional posterior score without cost normalization isolates the denominator change, while a DAPO-like filter and an early-stop collector are diagnostics rather than full paper implementations.

The proposed score divides a Beta(1,1) posterior predictive probability of a mixed completed group by the expected remaining generated tokens, estimated from observed pilot lengths with a fixed pseudo-observation and clamp. Only already-consumed rewards and lengths are visible to each replay decision. Discarded pilots are charged; incomplete groups are reported separately and are not called zero-advantage complete groups. Under a token cap the simulator consumes and reports the final crossing response, so exact token totals may differ across methods. The protocol, including the predeclared training gate, is in [[file:research/experiment-protocol.md]].

The full response bank is generated once on a GPU. Replaying a policy over it estimates counterfactual sampled-token consumption, not the actual wall time, throughput, or dollar cost of a separate online collector. Seed repeats reuse the bank and do not provide independent trained models. The full bank's actual generation effort must be reported separately from replayed method budgets.

## Feasibility and implementation checks

An L4 smoke test verified model loading and generated real responses, but several responses were truncated or not parsed and its small sample cannot establish benchmark accuracy. An audit of the saved outputs found that an unparseable last answer marker could mask an earlier parseable answer; the corrected extractor recovered three additional parseable responses without changing the number judged correct in that smoke bank. [[claim:C-6be7d5fd46d3]] The raw outputs and the original smoke measurement remain saved separately from the audit.

On an A100 smoke test, an experimental four-way batch decoder generated tokens faster than the serial reference but mostly failed to reproduce its per-item seeded outputs. Both observations are limited to the small benchmark, and seeded output mismatch alone does not prove the batch sampler is distributionally incorrect. We therefore retained the serial reference for the main bank instead of assuming the custom path was equivalent. [[claim:C-3b336a517509]]

## Main validation results

**Verdict: unsupported for the prespecified frozen-policy screening gate.** At the matched 150-rollout budget, cost-normalized ranking averaged 0.241 informative completed groups per 1,000 charged generated tokens, compared with 0.233 for the cost-blind pilot proxy. The relative increase of 3.4% fell below the prespecified 10% threshold, and the cost-normalized rule was higher in four of ten paired allocation seeds rather than the required eight. [[claim:C-801f78ea4f02]] This is insufficient evidence about the effect on trained-model accuracy: no RL training was performed.

| Replay policy                  | Informative groups per 1,000 tokens | Informative groups | Generated tokens | Homogeneous complete groups | Incomplete groups |
| ------------------------------ | ----------------------------------: | -----------------: | ---------------: | --------------------------: | ----------------: |
| Cost-normalized pilot ranking  | 0.241                               | 5.7                | 23,647           | 19.3                        | 25.0              |
| Cost-blind pilot ranking       | 0.233                               | 6.1                | 26,146           | 18.9                        | 25.0              |
| Posterior ranking without cost | 0.233                               | 6.1                | 26,146           | 18.9                        | 25.0              |
| Random pilot commitments       | 0.163                               | 4.2                | 25,868           | 20.8                        | 25.0              |
| Fixed groups                   | 0.221                               | 5.7                | 25,830           | 31.3                        | 1.0               |
| DAPO-like filter               | 0.221                               | 5.7                | 25,830           | 31.3                        | 1.0               |
| Sequential early stop          | 0.226                               | 5.9                | 26,059           | 0.0                         | 63.2              |

Table: Means over ten paired allocation seeds on one 100-prompt validation bank; efficiency is the mean of per-seed ratios, and the budget is 150 charged rollouts per seed. [[claim:C-18aabd058b1d]]

[[figure: C-74815fb08fd0]]

Figure: Informative completed groups per 1,000 charged generated tokens for each replay method. Bars show seed means; dots show allocations drawn from the same bank, not independent model-training runs. [[claim:C-2c5bae8c0e58]]

The proposed rule saved tokens on average but completed fewer informative groups than the pilot proxy; its complete groups were 77.2% homogeneous, compared with 75.6% for the proxy. [[claim:C-18aabd058b1d]] At a 24,000-token target, the cost-normalized and cost-blind methods averaged 0.228 and 0.236 informative groups per 1,000 tokens, respectively, reversing the ordering; the crossing rollout was charged in full. [[claim:C-18aabd058b1d]] A prompt-cluster bootstrap interval for the difference in informative-group counts was −2.15 to 0.50 groups; it is not an interval for token efficiency. [[claim:C-1444a7695510]]

In a post-hoc difficulty diagnostic, prompts with at most one correct answer among their four bank samples were labeled harder. The cost-normalized and cost-blind methods completed an average of 2.9 and 3.3 harder prompts, respectively; both screened the same 50 prompts per seed. [[claim:C-1444a7695510]] This diagnostic uses outcomes unavailable to the allocator, and the protocol did not specify a numerical materiality threshold for the coverage comparison.

## Bank quality and difficulty

The bank contains 400 responses from 100 validation questions, including 388 parsed answers, 340 verifier-correct answers, and five responses truncated at the 512-token cap. [[claim:C-2e4498ebad61]] The 85% response-level correctness rate is a frozen-bank measurement, not an official held-out test score. [[claim:C-2e4498ebad61]] The bank was easier than desired: 77 prompts had four correct completions and nine had none, leaving relatively few prompts with observed mixed outcomes. [[claim:C-4a04e25e52df]]

[[figure: C-4a04e25e52df]]

Figure: Number of correct completions out of four for each validation question. These four draws estimate observed prompt difficulty and do not establish a prompt's true success probability.

The main collection recorded 68,040 generated tokens, 3,114 seconds of process time, 3.31 GiB peak allocated VRAM and 23.8% mean sampled GPU utilization. At the reserved A100 offer rate of $2.87 per hour, its process-time cost estimate was $2.48, excluding machine time outside the process; actual provider billing and credit consumption were unavailable. [[claim:C-2e4498ebad61]] The smoke runs, machine setup and idle time add costs outside that estimate. No tokens were optimized and no held-out before/after accuracy or per-question gains and regressions were measured because the training gate failed. The complete per-method records and token-budget overshoots are in [[file:research/validation/validation-report.md]].

## Interpretation and limits

The observed benefit was small and did not persist under the token-budget sensitivity check, so it does not justify a controlled GRPO comparison under the stated gate. [[claim:C-801f78ea4f02]] The bank's concentration in easy prompts also limits transfer to more difficult reasoning tasks. [[claim:C-ee89a0743d17]] A frozen-policy result describes collector behavior, not learning: selection changes prompt exposure and can change the training objective, and informative groups per token are not a substitute for held-out model accuracy or time-to-quality.

A post-hoc length diagnostic compares the pilot-based length estimate with the average length of each prompt's two later saved responses. Across 100 validation prompts, the Spearman correlation was 0.945, but mean predicted length was 134 tokens per response versus 171 observed, with a mean absolute error of 40 tokens. [[claim:C-8ecbe67668e4]] Thus the pilot contained substantial length-ordering information even though the allocation gate failed. [[claim:C-0da045e94751]] These are descriptive checks on the same bank, not a causal explanation of the result.

## Post-hoc harder-math sensitivity smoke

To test whether the negative GSM8K result was driven by task saturation, we ran an eight-prompt (32-sample) post-hoc smoke check on MIT-licensed `EleutherAI/hendrycks_math` training problems (Levels 3–5 with single exact-integer `\boxed{...}` reference answers, official test excluded), holding the frozen checkpoint, serial decoding settings, and 512-token cap fixed. [[claim:C-ab1a0eab436d]] [[claim:C-70251a5c61e8]] [[claim:C-3e4b1e69044b]] [[claim:C-457b4a5abf60]]

The smoke check hit its predeclared stop gate (`quality_fail`): 20 of 32 responses (62.5%) truncated at 512 tokens without a parseable answer, exceeding the 50% threshold, while the remaining 12 responses (37.5%) all parsed and were verifier-correct. [[claim:C-c9359649f74b]] [[claim:C-eb970d476fcc]] Five prompts (all four Level 5 prompts and one Level 4 prompt) truncated on all four draws, three prompts solved all four draws well below 512 tokens, and zero prompts produced mixed outcomes. [[claim:C-eb970d476fcc]] [[claim:C-8ddb37ed0832]] Main 100-prompt hard-math collection was therefore stopped rather than tuning the task or token cap post-hoc; the 32-sample smoke ran for 587.7 seconds of process time ($0.47 process-elapsed estimate at $2.87/hr, excluding setup and idle time). [[claim:C-7cc935d8afd7]] [[claim:C-eb970d476fcc]] Full per-prompt outcomes and dataset hashes are in [[file:research/hard-math/hard-math-report.md]].

A targeted next experiment on competition math was subsequently executed under a separate predeclared protocol ([[file:research/hard-math-followup/protocol.md]]), without modifying any historical artifacts or relaxing the training gate. First, a CPU setup audit confirmed that `enable_thinking=False` pre-closed the Qwen3 think block with zero think-token leakage, all 12 parsed 512-token smoke outputs ended on EOS, and all 20 truncated outputs stopped mid-derivation without any answer marker. [[claim:C-835db9541d39]] [[claim:C-e577a2bdd30f]] Second, repeating the exact eight-prompt matched-seed smoke across 512, 1,024, and 2,048 tokens (32/32 bit-for-bit token-ID matches against the saved 512-token bank and 4/4 direct 1,024-token spot-check matches) confirmed the truncation confound: at 2,048 tokens, truncation fell from 62.5% to 18.8%, accuracy rose from 37.5% to 65.6%, and mixed-reward groups rose from 0 of 8 to 2 of 8, selecting `max_new_tokens=2048`. [[claim:C-26f0d404faf5]] [[claim:C-d845713fc7d4]]

Using independent calibration draws on 80 fresh MATH Level 3–5 prompts (`cal2026`) and a completely fresh 4-sample replay bank (`eval2026`) at 2,048 tokens, the calibrated 40-prompt bank resolved both truncation and task saturation (1.25% truncated, 98.1% parsed, 63.1% accuracy, 30.0% mixed-outcome prompts), and an outcome-blind 40-prompt bank showed comparable difficulty (10.0% truncated, 90.0% parsed, 68.8% accuracy, 27.5% mixed). [[claim:C-1c3968daa145]] Across 12 causal baselines over 10 paired allocation seeds, cost-normalized pilot ranking (`cost_commit_frozen`) still failed the predeclared training gate against cost-blind posterior ranking (`posterior_commit`), trailing by −3.8% on the primary matched token budget (47,573 tokens; 3 of 10 seed wins; harder-prompt coverage ratio 0.833), −12.0% on a tighter token budget, and −14.5% on matched rollouts, with the same negative pattern on the unfiltered 40-prompt pool. [[claim:C-cd8e5c3c7f83]] [[claim:C-53beea7699a6]] [[claim:C-71512ad6e0f1]] Diagnostic length analysis showed why: easy 4/4 prompts averaged 510 tokens (372 unfiltered) versus 920 tokens (975 unfiltered) for mixed prompts, so dividing a uniform Beta mixed probability by predicted length systematically diverted commits toward short saturated prompts, whereas multi-step sequential probing (`sara_tau35`) led all 12 methods across every budget view (0.138 informative groups per 1,000 tokens on the calibrated primary token budget). [[claim:C-6d85bb9e6852]] [[claim:C-cf40e8238b4b]] Because the predeclared training gate failed, no RL training was launched; the full follow-up analysis and figures are in [[file:research/hard-math-followup/followup-report.md]].

## Reproducibility and resources

The code, execution instructions, data hashes, tests and saved runs are in [[file:research/README.md]]. The two budget replays and the paired bootstrap were independently rerun from the saved bank and matched the recorded outputs apart from elapsed-time fields. [[claim:C-7e09f1b77337]] An eight-token resume test exposed one main-bank question without changing model, decoding, verifier or method selection; the eight L4 smoke questions that informed the verifier repair were excluded. [[claim:C-a1fb06744c24]] The workspace compute cap was set to $45 with overages disabled. Public offer prices and the distinction between estimated elapsed cost and actual billed usage are documented in [[file:research/compute-policy.md]]. The account-specific time and time zone of the stated December 3, 2026 promotional-credit expiry and the order in which credit pools are spent were not independently available.
