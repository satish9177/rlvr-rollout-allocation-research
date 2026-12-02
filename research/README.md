# Frozen-model allocation experiment

This is a feasibility and replay framework, not an RL training experiment. Its question is whether a specific combination of a posterior-predictive mixed-reward score and pilot-based length normalization yields more informative *complete* groups per charged budget than a Pilot-Commit-like proxy. It does not establish improved model training. Related mechanisms already appear in SARA, PAIR, DUET and TRACE; see `related-work.md` for primary sources and novelty caveats. The closest baseline here is a simplified proxy, not an implementation of any paper.

## Data and reproducibility

The downloaded source is [GSM8K](https://github.com/openai/grade-school-math), MIT licensed. Original `train.jsonl` and `test.jsonl` live in `data/gsm8k/`. `experiments/prepare_data.py` hashes both exact source files and uses SHA-256 of each stripped question as its ID. Original train questions are assigned by the first 32 hash bits modulo 10: bucket 0 validation, 1 calibration, others train. Original test is held out. Exact duplicate question IDs within or across source files cause a hard failure. Manifest includes the complete source hash; no validation or test answers are included in prompts. Freeze choices on calibration only, and do not tune against the official test split. Hash partitioning prevents exact question overlap but does not prevent semantic near-duplicates or pretraining contamination.

The final GSM8K reference is the number following `####`. The conservative exact verifier selects the last **parseable** explicit `####`, `Answer:`, `Final answer:`, or simple `\boxed{...}` candidate and compares rational values exactly; redundant `####` prefixes before the number are ignored. It never guesses from arbitrary numbers in reasoning. If a later final-answer marker is unparsable, an earlier parseable candidate is used, which can misrepresent a later unparseable correction; conflicting parseable markers resolve to the last one. Unsupported formats, missing markers and truncated responses without a valid final answer count as non-success; separately inspect truncation and extraction failure before treating non-success as mathematical failure. No symbolic equivalence beyond simple numeric fractions is claimed. The extraction policy was corrected after auditing the L4 validation smoke, before any main validation-bank analysis; the original smoke metrics remain recorded under the earlier verifier.

## Methods and accounting

All methods use the same bank, prompt permutation per allocation seed, group size and stopping threshold. A rollout is revealed and charged only when selected. Fixed and DAPO-like use the same full groups; the latter discards all-homogeneous groups after paying for them. It is a budget-matched filtering proxy, not the full DAPO training/refill algorithm. Early-stop drops a homogeneous two-sample pilot, with both samples charged; it is a selection-biased baseline, not a new idea.

Random-commit, pilot-commit, posterior-commit, and cost-commit use an identical, predeclared number of candidate prompts, two pilots per prompt, then commit in ranked order to complete each selected group. Random uses the original seeded permutation; pilot-commit ranks mixed pilots above homogeneous ones, with stable seeded ties. Posterior-commit uses the Beta(1,1) posterior probability a group will be mixed on completion. With two binary pilots, posterior-commit and pilot-commit have exactly the same ranking, including ties. Cost-commit divides that same probability by estimated remaining tokens: `(group_size - 2) * clamp((pilot_tokens_1 + pilot_tokens_2 + 64) / 3, 8, 512)`. This is a fixed 64-token pseudo-observation, not a trained length model. Predicted length and success probability are based only on the two observed pilots. No method consults unselected rewards, outputs or token lengths. If the bank is too small, `exhausted_before_budget` is explicit and publication is refused.

Incomplete groups, including mixed pilots not committed, are reported separately. They are never counted as zero-advantage complete groups. `informative_groups` counts complete groups containing both success and non-success. `zero_advantage_groups` counts complete homogeneous groups. `prompts_covered` counts every prompt with at least one charged sample. `truncated_rollouts`, incomplete group sizes and accepted filtered groups are diagnostic fields. Raw event traces list every charged sample. All reported token totals are hypothetical tokens consumed when replaying an already collected bank, not the true cost of collecting the full bank. In the shared table `elapsed_seconds` is the total wall time to collect the complete bank, repeated for context for all rows, **not** method-specific online latency; `replay_elapsed_seconds` is a local bookkeeping diagnostic and has no generation-performance interpretation. The full bank is paid for once regardless of hypothetical replay savings.

A strict token ceiling cannot be implemented in a replay of complete samples without peeking at each next sample's unobserved length. The token-cap view instead consumes the crossing rollout, stops immediately, and reports the overshoot. Different methods can overshoot by different amounts; compare actual charged tokens as well as the common target. Dynamic batching, GPU scheduling and online adaptation are not simulated. Seed repeats reuse the same bank and are not independent model generations.

## Frozen design

`configs/frozen-allocation.json` specifies a smoke design (8 prompts, 4 samples each, 4 pilot prompts, 12 charged rollouts) and an exploratory validation target (100 prompts × 4 samples, 50 pilot prompts, 150 charged rollouts), both with allocation seeds 0–9. The token target is 1,024 for smoke and 24,000 for the validation target; actual token overshoot is recorded. Candidate pool, budget, prior, length smoothing and clamp were fixed before looking at the validation bank. If the 512-token cap leads to significant truncation, report that limitation rather than changing the verifier retrospectively. The official test split remains untouched until a method and protocol are selected on calibration/validation.

## Run

From the workspace root:

```sh
python research/experiments/audit_verifier.py  # Re-score saved L4 smoke, without republishing its table row
python -m unittest discover -s research/tests -v
python research/experiments/prepare_data.py
python -m pip install 'torch>=2.6' 'transformers>=4.45,<5' tqdm
HF_HUB_DISABLE_XET=1 python research/experiments/collect.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --device cpu --prompts 1 --samples 1 --max-new-tokens 8 \
  --output research/experiments/new_cpu_smoke
python research/experiments/replay.py \
  --bank research/experiments/new_cpu_smoke/bank.jsonl \
  --rollout-budget 1 --pilot-prompts 1 --seeds 0 \
  --output research/experiments/new_cpu_smoke/replay
```

The CPU example is an infrastructure smoke only: its single short generation is not an allocation benchmark. Collection stores raw text and token IDs, per-sample deterministic seeds, exact model revision, manifest hash, versions and collection time. A partially collected bank can be continued with identical arguments plus `--resume`; records are appended and validated without overwriting completed work. Its saved collection time is checkpointed after successful samples and omits setup and any interrupted in-flight sample, so add externally measured failed-attempt and setup time when assessing actual spend. For a GPU bank made with another generator, each JSONL line must have `prompt_id`, `sample_index` (contiguous, starting at 0), `text`, `generated_tokens` (positive, include EOS, exclude padding), `truncated` (boolean), and a generation `seed`; provenance must record checkpoint revision, prompt template, all sampling settings, bank hash, manifest hash, total collection wall time and software versions. Record whether the chat template has thinking enabled.

For a completed 100-prompt validation bank, run both views (substitute the actual path and observed full-bank collection time):

```sh
python research/experiments/replay.py --bank PATH/bank.jsonl --rollout-budget 150 \
  --pilot-prompts 50 --seeds 0 1 2 3 4 5 6 7 8 9 --collection-seconds ACTUAL_BANK_SECONDS \
  --output research/experiments/validation-rollouts
python research/experiments/replay.py --bank PATH/bank.jsonl --token-budget 24000 \
  --pilot-prompts 50 --seeds 0 1 2 3 4 5 6 7 8 9 \
  --output research/experiments/validation-tokens
python research/experiments/uncertainty.py --bank PATH/bank.jsonl --rollout-budget 150 \
  --pilot-prompts 50 --seeds 0 1 2 3 4 5 6 7 8 9 --replicates 500 \
  --output research/experiments/validation-rollouts/paired-uncertainty.json
```

`--publish` writes only the matched rollout-budget rows to the shared `rlvr-allocation-2026` table. The saved experiment has already been published; omit `--publish` when rerunning the examples, because row IDs are method-seed-budget and must not be reused for a different bank or experiment. Token-budget rows have a different meaning and remain separate. The uncertainty script gives paired differences by allocation seed and an exploratory prompt-cluster bootstrap, resampling whole prompt streams with the same resample for both methods. It is conditional on the fixed bank and tiny banks cannot support strong uncertainty claims. Compare complete-group yield, actual tokens, prompt coverage, truncation, incomplete pilots and paired differences, not just average yield; inspect whether the selected prompt distribution changes. Deciding whether to run RL training requires enough independent prompt and generation evidence to warrant it; replay alone is not proof of training benefit.

## Reproduce the completed analysis

The delivered full bank is `research/validation/main/bank.jsonl`; the exact generation configuration, checkpoint, software versions, data-manifest hash, bank SHA-256 and process timings are in `research/validation/main/metadata.json`. The main collector is `research/validation/collect_serial.py`, which requires the saved L4 smoke bank to identify excluded prompts. It uses the pinned Qwen3-1.7B checkpoint and CUDA; it will not overwrite an existing bank, and `--resume` requires matching metadata. The original A100 runtime used Python 3.12.15, torch 2.11.0+cu128, transformers 4.57.6 and CUDA 12.8. Hardware, utilization, and peak-memory evidence are in the metadata and `gpu_utilization.jsonl`; provider billing data and the exact driver version were not captured.

The original rollout events and summaries are already saved under `research/validation/main/rollout-replay/`, `token-replay/`, `comparison-table.json`, and `paired-uncertainty.json`. To recompute both replay views from the saved bank without another GPU or changing Knowledge, run from the workspace root:

```sh
python -m unittest discover -s research/tests -v
python research/experiments/replay.py --bank research/validation/main/bank.jsonl --rollout-budget 150 --pilot-prompts 50 --seeds 0 1 2 3 4 5 6 7 8 9 --output research/reproduction/rollout
python research/experiments/replay.py --bank research/validation/main/bank.jsonl --token-budget 24000 --pilot-prompts 50 --seeds 0 1 2 3 4 5 6 7 8 9 --output research/reproduction/token
python research/experiments/uncertainty.py --bank research/validation/main/bank.jsonl --rollout-budget 150 --pilot-prompts 50 --seeds 0 1 2 3 4 5 6 7 8 9 --replicates 500 --output research/reproduction/paired-uncertainty.json
python research/tests/verify_reproduction.py
```

`rollout-allocation-analysis.ipynb` reads the shared Knowledge table and saved bank; the exported vector figures are under `figures/`. `rlvr-research-report.md` explains the verdict; `validation/validation-report.md` has the full numerical comparison. Model caches under `models/` are optional and can be downloaded again at the pinned revision; they are not required for replay.

The initial resume-interface pilot used the first main-bank question for an eight-token output, only to check checkpointing, and did not affect model, verifier, decoding, or selection; the eight L4 smoke questions that did inform the verifier correction were excluded from the main bank.
