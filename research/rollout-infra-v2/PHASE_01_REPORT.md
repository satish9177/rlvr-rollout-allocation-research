# RLVR Version 2 Phase 1 implementation report

Phase 1 implements a shared rollout policy, policy-consistent GRPO updates, and a hard training-token budget for the three allocation arms. The CPU suite passed for all three arms. CUDA and the pinned 1.7B checkpoint are pending the bounded smoke test below.

## Version 1 evidence

The Version 1 trainer used temperature, top-k, and top-p in generation and scored the raw full-vocabulary distribution during training. Its preflight requested generation scores and then compared two teacher-forced forwards. Its reported zero log-probability difference therefore measured agreement between those forwards. The parameter diagnostic subtracted scalar norms and could return zero for an update that preserved the norm. [Version 1 trainer](https://github.com/satish9177/rlvr-rollout-allocation-research/blob/52258699a689dc41974938fd136c23292c9a4bcb/research/sara-grpo-training/train_arm.py), [GRPO core](https://github.com/satish9177/rlvr-rollout-allocation-research/blob/52258699a689dc41974938fd136c23292c9a4bcb/research/sara-grpo-training/grpo_core.py), [mechanical verification](https://github.com/satish9177/rlvr-rollout-allocation-research/blob/52258699a689dc41974938fd136c23292c9a4bcb/research/sara-grpo-training/verify_grpo_mechanics.py).

Seed 0's adaptive collectors truncated overflow. DAPO generated 112 complete groups, discarded 84 homogeneous groups, and used 22 mixed groups, leaving six paid mixed groups unused. SARA entered its last wave with 3,936 tokens left, spent 24,953 tokens on initial probes, and produced zero complete groups in that wave. The runs used arm- and checkpoint-dependent sampled evaluation seeds. [Live GRPO report](https://github.com/satish9177/rlvr-rollout-allocation-research/blob/52258699a689dc41974938fd136c23292c9a4bcb/research/sara-grpo-training/sara-grpo-report.md), [protocol](https://github.com/satish9177/rlvr-rollout-allocation-research/blob/52258699a689dc41974938fd136c23292c9a4bcb/research/sara-grpo-training/protocol.md), [Seed 0 diagnostics](https://github.com/satish9177/rlvr-rollout-allocation-research/blob/52258699a689dc41974938fd136c23292c9a4bcb/research/sara-grpo-training/seed0-diagnostics.json).

## Starter audit

The supplied commit contained all five expected files. The six starter CPU tests passed. Running `prepare_v2.build` against the pinned Version 1 source in memory produced a trainer that compiled. Its output still contained both `effective[:target_effective]` slices, the permissive remaining-budget checks, teacher-forced old probabilities, and `abs(after_norm - before_norm)`. It removed the Qualia table writes but retained unconditional CUDA synchronization and the `/home/user/hf_cache` path. The batch-offset evaluation seeds depended on how questions were grouped. [Starter commit](https://github.com/satish9177/rlvr-rollout-allocation-research/tree/cc3d3ebc7c6d867c03abb7343e6b80b928068afa/research/rollout-infra-v2).

Phase 1 uses the starter's unfiltered temperature-1 training contract, historical evaluation sampling parameters, selected-token scoring helper, and temperature and support mismatch tests. The starter's `verify_sampling.py` already checked actual generation scores. Its CUDA path tested the base model with inference-mode teacher forcing. The integrated preflight exercises the train-forward path before and after a LoRA update, changes the seed for the second check, and also checks adapter save/reload. The trainer independently checks the sampled probabilities when it uses a batch.

## Implementation

- **Rollout policy and scoring.** All three arms sample from `softmax(logits)` at temperature 1 over the full vocabulary (`top_k=0`, `top_p=1`). This gives the PPO ratio a common support across updates and changes Version 1's training sampling distribution. Generation uses an explicit configuration and caches each sampled token's behavior log probability. Capture retains one generation step of vocabulary logits plus one scalar per generated position. The scorer uses the exact prompt and response IDs, includes the first EOS, and excludes prompt targets and post-EOS padding.
- **Policy consistency.** The preflight compares `generate(..., output_scores=True)` at the selected tokens with both the production capture and the differentiable training-forward path. Before the first optimizer mutation, the updater checks every used response's policy version and the maximum and mean generation-versus-forward log-probability error. The same frozen denominators are used across the two inner PPO epochs. [Transformers 4.57.1 generation source](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py).
- **Overflow.** The adaptive collectors use four mixed groups as a collection target. Every completed mixed group in the final wave joins the same token-weighted update. SARA completes every funded mixed prefix, including prefixes that first become mixed on the third response after the target is reached. The policy version advances after an update and fresh collection starts from that version.
- **Budget.** At a wave boundary the collector admits at most `remaining_tokens // (4 * max_new_tokens)` fresh prompts. It then charges actual generated response tokens, including EOS and rollouts that are abandoned, homogeneous, or discarded. Early EOS and abandoned prefixes release unused capacity for later waves. Each admitted SARA prompt can reach four responses at the full cap. At the default 2,048-token cap, the historical 3,936-token tail launches zero waves. Homogeneous rewards can still make a funded wave yield zero useful groups.
- **Evaluation.** Baseline, midpoint when reached with a further collection possible, and final outputs use the same seed namespace and a stable seed per question ID and draw. Greedy and both sampled results are stored per question with seeds, response token IDs, decoded text, parsed answers, correctness, truncation, and length. Single-question sampling keeps the random stream independent of question order and other questions' EOS times. Sampled evaluation uses the Version 1 temperature 0.7, top-k 20, and top-p 0.8. Evaluation tokens are logged separately from training tokens.
- **Diagnostics and portability.** The update reports `||θ_after − θ_before||₂` over trainable parameters along with actual optimizer steps, useful groups, generated tokens, and the initial importance ratio. The trainer and preflight use public PyTorch, Transformers, and PEFT dependencies and write local artifacts. They read the existing MATH manifest and exact verifier from the repository. A local Qwen3 model directory or the pinned public model can be used with a caller-selected cache and device.

## CPU verification

Tests ran on Windows with Python 3.13.17, PyTorch 2.8.0+cpu, Transformers 4.57.1, and PEFT 0.17.1.

| Suite | Result | Coverage |
| --- | ---: | --- |
| Version 2 Phase 1 | 19 passed | Advantage normalization, both clipping signs and gradients, response-token weighting, EOS and padding, actual generation scores, stale and malformed score rejection before a step, mean-error gate, same-policy overflow, SARA continuation, exact and partial budget boundaries, paired evaluation, LoRA updates and adapter reload, and all three local trainer entry points. |
| Version 2 starter contract | 6 passed | Full-support configuration, temperature and top-k mismatch detection, and invalid log-probability inputs. |
| Version 1 live GRPO | 5 passed | Existing core math, masks, SARA stopping rules, and manifest disjointness. |
| Version 1 replay and follow-up | 12 passed | Existing verifier, replay causality, and accounting regressions. |

In a separate FP32 tiny-Qwen3 trace with two prompt lengths, the maximum absolute difference was **4.77 × 10⁻⁷** for captured versus `generate` log probabilities and **2.38 × 10⁻⁷** for training-forward versus `generate` log probabilities across 72 sampled tokens before the update and 56 after it. The initial mean importance ratio was **1.00000004**. One synthetic mixed-reward update gave a trainable-parameter L2 change of **9.05 × 10⁻⁴**. The CPU suite also checked early EOS and distinct EOS IDs. These checks use locally initialized weights and exercise mechanics.

Run from the repository root in a Python environment with the Phase 1 requirements installed.

```bash
(cd research/rollout-infra-v2 && python -m unittest discover -s tests -v)
python research/rollout-infra-v2/test_sampling_contract.py -v
python -m unittest discover -s research/sara-grpo-training -p test_sara_grpo.py -v
python -m unittest discover -s research/tests -p test_replay.py -v
python -m unittest discover -s research/hard-math-followup -p 'test*.py' -v
```

## Open items

- CUDA BF16 log-probability consistency, peak memory at the 2,048-token cap and default batch sizes, and GPU throughput still require measurement. The initial BF16 gates below are 0.05 maximum and 0.02 mean absolute error per response in natural-log probability units. The preflight records the observed errors for review before any full run.
- Longer training and wall-clock comparisons remain open. Worst-case reservation can leave up to 8,191 training tokens unused at the default cap. Single-question evaluation and static batched training have separate throughput tradeoffs. The inherited MATH split is the development split. A confirmatory protocol needs a fresh split and a Version 2 baseline because the sampling and evaluation seed schedule changed.

## Exact GPU smoke-test commands

Use Bash from the root of a clone of `research/v2-rollout-infra` on a CUDA 12.8-compatible host with one BF16-capable GPU. The first run can download the pinned Qwen3-1.7B model. [PyTorch 2.8 wheels](https://pytorch.org/get-started/previous-versions/#v280), [pinned Qwen generation configuration](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/generation_config.json).

```bash
set -e
git switch research/v2-rollout-infra
python -m venv .venv-v2
source .venv-v2/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r research/rollout-infra-v2/requirements.txt

export CUDA_VISIBLE_DEVICES=0
v2=research/rollout-infra-v2
out="$v2/runs/smoke-$(date -u +%Y%m%dT%H%M%SZ)"

python "$v2/verify_sampling.py" \
  --device cuda --dtype bfloat16 --logprob-atol 0.05 \
  --max-new-tokens 8 --out "$out/preflight.json"

for arm in fixed_grpo dapo_ds_grpo sara_n23_grpo
do
  python "$v2/train_arm.py" \
    --device cuda --dtype bfloat16 --logprob-atol 0.05 \
    --arm "$arm" --seed 0 --eval-seed 20261203 \
    --token-budget 96 --max-new-tokens 8 --gen-batch-size 8 --wave-size 2 \
    --eval-limit 2 --eval-max-new-tokens 8 --out-dir "$out/$arm"
done
```

Expect `preflight.json` to record `all_passed: true`, passing generation-score checks for seeds `1234` and `5678`, one optimizer step, and positive trainable-parameter change. For each arm, inspect `run_summary.json` for at most 96 charged training tokens and fewer than 32 unused tokens. Compare the two evaluation question IDs and both draw seeds across arms and checkpoints. Eight-token smoke completions can be homogeneous on MATH. The preflight's synthetic mixed rewards exercise the optimizer even in that case.
