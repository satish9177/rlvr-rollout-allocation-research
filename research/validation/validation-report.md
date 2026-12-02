---
qualia: writeup
---

# Frozen validation of rollout allocation

## Decision

The cost-normalized allocation rule did not pass the prespecified screening gate for training. At a budget of 150 charged rollouts, it averaged 0.241 informative complete groups per 1,000 generated tokens, compared with 0.233 for cost-blind pilot ranking, a 3.4% relative gain; the cost-normalized rule had higher efficiency in four of ten paired allocation seeds. [[claim:C-1444a7695510]] The gate required at least a 10% relative gain and consistency in at least eight seeds, along with no material loss of harder-prompt coverage. [[claim:C-8669ee77e92f]] At a 24,000-token target the mean efficiency ordering reversed, so this frozen-bank pilot does not justify starting the proposed training experiment. [[claim:C-801f78ea4f02]]

## Population and measurement

The bank contains four sampled responses for each of 100 validation questions selected in ascending question-hash order after excluding the eight questions used in the earlier GPU smoke. [[claim:C-c5778e480536]] The frozen Qwen3-1.7B checkpoint used BF16 precision. [[claim:C-3e4b1e69044b]] Serial sampling used temperature 0.7, top-p 0.8, top-k 20 and a 512-token cap. [[claim:C-457b4a5abf60]] The bank retains response text and generated token IDs. The official test split was not used. [[claim:C-c5778e480536]]

An informative group is a **completed group of four responses** containing at least one verified success and one verified non-success. The primary measure divides the number of informative completed groups by all generated tokens charged to the replay, including pilots that are never completed. The comparison is an offline replay of one fully collected bank, not an online generation or training experiment.

The two pilot-ranking methods screen 50 prompts with two responses each, then use the remaining rollout budget to complete selected groups. The cost-blind comparator ranks mixed pilots first; the cost-normalized rule divides estimated mixed-group probability by predicted remaining completion tokens. The random, fixed-group, DAPO-like filter and early-stop rows are additional proxies, not faithful implementations of the named training algorithms.

## Fixed-rollout comparison

| Replay policy | Informative groups per 1,000 tokens | Informative groups | Charged tokens | Complete groups | Homogeneous complete groups | Incomplete groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cost-normalized pilot ranking | 0.241 | 5.7 | 23,647 | 25.0 | 19.3 | 25.0 |
| Cost-blind pilot ranking | 0.233 | 6.1 | 26,146 | 25.0 | 18.9 | 25.0 |
| Posterior ranking without cost | 0.233 | 6.1 | 26,146 | 25.0 | 18.9 | 25.0 |
| Random pilot commitments | 0.163 | 4.2 | 25,868 | 25.0 | 20.8 | 25.0 |
| Fixed groups | 0.221 | 5.7 | 25,830 | 37.0 | 31.3 | 1.0 |
| DAPO-like post-generation filter | 0.221 | 5.7 | 25,830 | 37.0 | 31.3 | 1.0 |
| Sequential early stop | 0.226 | 5.9 | 26,059 | 5.9 | 0.0 | 63.2 |

Table: Means across ten paired allocation seeds on the same 100-prompt bank, with 150 charged rollouts per seed; efficiencies are means of per-seed ratios. [[claim:C-18aabd058b1d]]

The cost-normalized rule used fewer tokens on average but also produced fewer informative completed groups than the cost-blind comparator: 5.7 versus 6.1 per seed. [[claim:C-18aabd058b1d]] A prompt-cluster bootstrap gave a 95% percentile interval of −2.15 to 0.50 for the **difference in informative-group count**, not for the efficiency difference. [[claim:C-1444a7695510]] Allocation-seed variation and this bootstrap are conditional on a single frozen model and bank; the seeds are not independent model-generation or training replications.

Both pilot methods screened the same 50 prompts per seed, so equal prompt coverage does not establish equal coverage among completed groups. In a post-hoc difficulty diagnostic, a prompt was labeled harder when at most one of its four bank responses was verified correct; the cost-normalized and cost-blind methods completed a mean of 2.9 and 3.3 such prompts, respectively. [[claim:C-1444a7695510]] The protocol did not specify a numerical threshold for a material coverage loss, and this diagnostic uses complete-bank outcomes unavailable to the allocator.

## Token-budget sensitivity

Under a 24,000-token target, the crossing rollout is charged in full, so the actual token total can exceed the target. Cost-normalized ranking averaged 0.228 informative groups per 1,000 tokens versus 0.236 for cost-blind ranking; mean overshoots were 94 and 163 tokens, respectively. [[claim:C-18aabd058b1d]] This view does not preserve an equal rollout count and is a sensitivity analysis rather than a second independent experiment.

## Data quality and collection cost

Of the 400 responses, 388 had parseable explicit answers, 340 matched the reference under the corrected verifier, and five ended at the token cap without an EOS token. [[claim:C-2e4498ebad61]] Unsupported or absent answer formats count as non-success in replay; this can conflate formatting failures with incorrect reasoning. The verifier selects the last parseable explicit answer, which can fall back to an earlier marker when a later marker is malformed.

Collection took 3,114 seconds of recorded process time on one A100. At the reserved offer rate of $2.87 per hour, the process-time estimate is $2.48; it is not the actual bill and excludes machine time outside the recorded process, including idle time. [[claim:C-2e4498ebad61]] Counterfactual replay token charges are not additional bank-collection expenditures or online allocator timings.

The eight-token checkpoint-resume test used the first main-bank question before collection; it tested file continuation only and did not select a method or alter the verifier, model, or decoding. [[claim:C-a1fb06744c24]]

## Reproducibility

The raw bank and collection settings are in [[file:research/validation/main/bank.jsonl]] and [[file:research/validation/main/metadata.json]]. The serial collector is [[file:research/validation/collect_serial.py]], and [[file:research/validation/analyze_bank.py]] runs bank checks, both replay views and paired uncertainty; [[file:research/validation/summarize_diagnostics.py]] summarizes the captured comparison and difficulty diagnostic. The full per-seed charged events are retained under `research/validation/main/rollout-replay/` and `research/validation/main/token-replay/`.
