# Production RL systems review (Phase 3, CPU-only)

Scope: how verl, slime, OpenRLHF, AReaL, vLLM and SGLang capture rollout behavior probabilities, correct for train/rollout mismatch, handle staleness and caching, and what a single A100 can run. Source commits are in `production_rl_source_lock.json` (shallow clones of default-branch HEAD on 2026-12-03). No GPU or live RL was run. Claims below are marked **[verified]** (code read at the pinned SHA, file and symbol named), **[docs]** (docstring or comment in code only) or **[open]** (not inspected). Nothing here overwrites a historical report.

| Repo | Commit SHA |
| --- | --- |
| verl | 67507893beb4d9d27b43a2fab81f350c0ca17f35 |
| slime | e3b669fd1919b12e9c30749cbb11becfd6a271ce |
| OpenRLHF | 83b31eca3a5cf17afb46263cb33d518f519cffb9 |
| AReaL | e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962 |
| vLLM | 25a9c567e1ba65cc3375db184b7c527556bfd4d2 |
| SGLang | f4e7ab7dcbc9c7163e3eaa894c29414a127829c7 |

## 1. Behavior-probability capture to trainer consumption

- **verl [verified]:** the agent loop stores sampled-token logprobs as `rollout_log_probs` (`verl/experimental/agent_loop/agent_loop.py`, lines 127 and 1194, float32 tensors concatenated per batch). They reach the policy loss through the `rollout_log_probs` argument of the loss functions in `verl/trainer/ppo/core_algos.py` and the correction helper `verl/trainer/ppo/rollout_corr_helper.py`. `padding_utils.py` line 134 substitutes zeros when absent.
- **slime [verified]:** `slime/backends/megatron_utils/loss.py` reads `rollout_data.get("rollout_log_probs")` (line 750) and, if `args.use_rollout_logprobs`, uses it in place of recomputed `log_probs` (line 752).
- **OpenRLHF [partial]:** `openrlhf/models/loss.py`, `PolicyLoss` accepts correction level/mode/gating/threshold and applies token- or sequence-level correction to logged rollout probabilities. The pinned source confirms the loss-side computation; the experience-maker/sample-generator files were only located, so the precise logprob production/transport path remains unverified.
- **AReaL [verified]:** `areal/trainer/ppo/actor.py` stores behavior logprobs as `mopd_behavior_logprobs` (lines 397-399, shifted by one with `torch.roll`) and uses them in a decoupled loss (line 975 onward). Logging at lines 175-203 states `log_p_behave` comes from inference.
- **vLLM [verified]:** `vllm/config/model.py` line 313 sets `logprobs_mode` default `raw_logprobs`; the allowed values are `raw_logits`, `raw_logprobs`, `processed_logits`, `processed_logprobs`. Which mode matches a sampler with temperature, top-p and top-k is a trainer-side choice and is a known pitfall: our frozen sampler uses temperature 0.7, top-p 0.8, top-k 20, so only processed values describe the actual sampling distribution. Whether each production repo requests the processed mode was **[open]**.
- **SGLang [open]:** `return_logprob` and `enable_deterministic_inference` were searched but their semantics were not read.

## 2. Correction equations and assumptions

- **verl [verified]:** `compute_rollout_correction_weights` (`rollout_corr_helper.py`, line 531). Weight is `w = exp(log pi_train - log pi_rollout)`, clamped to `[-SAFETY_BOUND, SAFETY_BOUND]` in log space. `rollout_is="token"` uses per-token weights (comment: biased, low variance); `"sequence"` uses `exp(sum of token log ratios)` (comment: unbiased, high variance). A single float threshold gives truncated IS (`clamp(max=upper)`); a `"lower_upper"` string gives IcePop, which zeroes weights outside the band. Weights are detached. Optional batch normalisation to mean 1. The helper's own text cites `docs/algo/rollout_corr_math.md` (section 3.2.2).
- **slime [verified]:** `vanilla_tis_function` (`loss.py`, line 904): `tis = exp(old_log_probs - rollout_log_probs)`, clipped by `importance_weights(mode="tis", low=args.tis_clip_low, high=args.tis_clip)`, multiplied into `pg_loss`. Metrics `tis`, `tis_clipfrac`, `tis_abs`. An `icepop_function` follows at line 931.
- **OpenRLHF [verified]:** levels `off/token/seq`, modes `mask` or `clip`, gating `ratio`, `binary_kl` or `tv` with default band `(0.5, 5.0)`. Per the in-code comment this covers TIS, IcePop, sequence-mask-TIS and a KL trust-region gate.
- **AReaL [verified]:** decoupled PPO with a proximal policy: `prox_logp_method` options include recompute and `reuse_train_logp` (the latter requires `ppo_n_minibatches=1`, `cli_args.py` line 2361). The IS cap option is documented at `cli_args.py` line 2213 (TIS clamp without lower bound, or IcePop masking).
- **Shared assumption:** these corrections require the logged denominator to represent the actual behavior distribution. Token-level TIS applies local ratios with clipping/truncation, while sequence-level IS uses the product of token ratios and has higher variance; these are different estimator choices. Neither can repair a denominator that omits the sampler's temperature/top-p/top-k processing or otherwise differs from the distribution that generated the tokens.

## 3. Batch invariance and numerical agreement

- **vLLM [verified, partial]:** `VLLM_BATCH_INVARIANT` is an environment switch read in `vllm/config/vllm.py` (line 232) and referenced by kernel selection in `config/attention.py`, `config/kernel.py` and several distributed communicators. What the flag guarantees (bitwise equality across batch sizes) was **[open]**: only call sites were read, not the kernels.
- **SGLang [open]:** a deterministic-inference option exists in `srt/server_args.py` by name; behavior not read.
- **Our Phase 2A data:** the repo-independent facts are ours. BF16 disagreement between generation-time and training-forward scores stopped every BF16 case [[claim:C-124ddfd792cd]]; vLLM FP16 exceeded the 0.05 max-error gate on 3 of 32 trajectories on a second host while response means stayed under 0.02 [[claim:C-5fde7ffdd874]]; the failure was not confined to one prompt bank or host [[claim:C-50e432b922f1]]; both engines exceeded the max gate on 4 and 5 of 64 responses [[claim:C-3385f0d2b08a]]. These Phase 2A failures establish score disagreement for the tested engine/precision/workloads; they do not show that importance-sampling corrections fix numerical or kernel disagreement. The correction methods below address probability mismatch only when the logged rollout denominator represents the distribution that actually generated the tokens. A mismatch-correction implementation is therefore not evidence that this workspace's training-forward gate passes. The two-engine speed result is [[claim:C-d9982645e99a]] and the BF16 rejection is [[claim:C-d663743c031b]].

## 4. Asynchronous staleness and synchronization

- **AReaL [verified, bounded interpretation]:** `areal/infra/staleness_manager.py`, `StalenessManager.get_capacity` limits aggregate accepted-plus-running samples using `(max_staleness + current_version + 1) * consumer_batch_size`, intersected with a concurrency limit. The code does not check each rollout's version against the consumer version, so this is a sample-capacity control, not proof of a hard per-trajectory policy-age bound. The paper describes an explicit admission rule in §5.1, but its policy-age argument is distinct from this code-level counter. Related `max_head_offpolicyness` references remain file hits only. [Source snapshot: AReaL commit `e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962`; paper: arXiv:2505.24298v5.] [Source: https://arxiv.org/html/2505.24298v5]
- **verl [docs]:** an asynchronous trainer is described in `docs/advance/v1_async_trainer.md` (not read).
- **slime, OpenRLHF [open]:** synchronisation modes not inspected.
- **Relevance:** the staleness queue limit and the importance-sampling correction are separate controls. A single-A100 alternating run can enforce zero policy lag only if each optimizer update is followed by a generation barrier using the updated weights and every request is tied to that version; the code's aggregate capacity formula does not guarantee this automatically.

## 5. Continuous batching and queue admission

- **AReaL [verified]:** capacity-gated admission above is the only admission policy read. It limits by policy version, not by token budget or group completion.
- **vLLM, SGLang [open]:** scheduler internals not read.
- **Compared with Phase 2A:** event-driven scheduling used 11.1% less wall time than round-synchronous scheduling on the first frozen 256-token pair, but only 147 of 157 shared requests matched tokens exactly (93.6% vs a 95% gate), so no systems win was qualified [[claim:C-755579d083ac]]. Our seed 0 training result also showed round-synchronous probing running 22 partial generation calls against 14 and costing 50% more wall time [[claim:C-0a0cf162baee]].

## 6. Prefix cache semantics and memory

- **vLLM [verified, partial]:** `enable_prefix_caching` defaults to true in `vllm/config/cache.py`. In `vllm/v1/core/kv_cache_utils.py`, full-block hashes chain the parent-prefix hash, current token IDs, and relevant extra keys; optional cache-group identity may further scope reuse. This supports exact token-prefix reuse at hash-block boundaries, not text-only matching. The code does not establish whether enabling the cache changes sampled-token logprobs or batch-level numerical behavior; those remain **[open]** and require a controlled paired test.
- **SGLang [verified, partial]:** `srt/mem_cache/` contains `base_prefix_cache.py` and radix-cache code (file listing only); exact-match semantics and memory accounting not read.
- **Consequence for GRPO:** with G rollouts per prompt, the shared prompt prefix is the natural cache target. Whether a cache hit changes logged logprobs (different kernels for prefill versus decode) is the question a minimal protocol should test, not assume.

## 7. Single-A100 practical configurations

Nothing was run. No production-repo or live-GRPO configuration is qualified for a single A100. Before proposing one, a fixed engine/sampler pair must log the actual sampling distribution, reproduce selected-token scores in the training forward under the unchanged per-response gate, and demonstrate that weight-update barriers prevent stale requests. A TIS/IcePop clamp is a distinct estimator choice and cannot substitute for that numerical gate; it may only be studied as a diagnostic after correct behavior probabilities are available. Existing 1.7B A100 memory observations do not establish a framework configuration or live-training feasibility.

## 8. Likely relevant mechanisms and minimal protocols (not run)

1. **Two-part sampler/numerics gate:** do not compare processed sampling logprobs to the unprocessed training-forward values as if they represented one distribution. First run a neutral-sampler parity lane (temperature 1, no top-p/top-k truncation) and compare vLLM raw selected-token logprobs with HF training-forward scores in FP16/FP32 against the unchanged per-response gate. Separately, under the original temperature/top-p/top-k sampler, test whether `processed_logprobs` describes the actual behavior distribution and whether the intended trainer objective uses that denominator. A correction cannot waive the raw-score fidelity gate or silently change the frozen objective.
2. **Correction-weight diagnostic on stored logs:** only after verifying that each denominator is the actual behavior distribution, recompute token/sequence ratios and report clip fraction, effective sample size, and sensitivity to thresholds 1.5, 2, and 5. This can characterize estimator behavior; it cannot turn a failed logprob-equivalence gate into a pass or justify live GRPO.
3. **Prefix-cache exactness:** same prompt, G=4 requests with cache on and off, compare token IDs and logprobs. Decision: whether cache reuse breaks the 95% token-match gate that stopped Phase 2A.
4. **Admission policy:** replay Phase 2A request traces through an AReaL-style capacity rule to estimate partial-wave losses before any GPU work.

## 9. Primary-paper evidence and scope

The implementation review above is anchored to the exact code snapshots in `production_rl_source_lock.json`. Papers provide design context, not verification of the later pinned code revisions:

- **verl / HybridFlow:** *HybridFlow: A Flexible and Efficient RLHF Framework*, arXiv:2409.19256v2, §§3–7, 8.1. It describes a hybrid single-controller/multi-controller dataflow and 3D-HybridEngine; its reported evaluation uses 16 machines / 128 A100 GPUs and large models/batches. The paper does not establish the practicality of that architecture on one A100. [Paper](https://arxiv.org/html/2409.19256v2).
- **OpenRLHF:** *OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework*, arXiv:2405.11143v4, §§3–4. It describes Ray orchestration, vLLM rollout generation, DeepSpeed training and weight synchronization; evaluations use multi-GPU A800 setups. It does not specify the later pinned repository's complete behavior-logprob path or validate a single-A100 setup. [Paper](https://arxiv.org/html/2405.11143v4).
- **AReaL:** *AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*, arXiv:2505.24298v5, §§4–7. It describes async rollout/training, stale-policy admission, and decoupled PPO correction, with H800 multi-node experiments; those results cannot be extrapolated to one A100. The paper's policy-age rule and the pinned source's aggregate sample-capacity counter should be treated as separate evidence. [Paper](https://arxiv.org/html/2505.24298v5).
- **vLLM:** *Efficient Memory Management for Large Language Model Serving with PagedAttention*, arXiv:2309.06180v1, §§2.3, 4.1–4.6, 6.1. The paper describes page/block-managed KV storage, iteration-level batching and shared prompt blocks for parallel samples; it provides no guarantee that cache toggles preserve token IDs or logits under every current kernel/scheduler path. [Paper](https://arxiv.org/html/2309.06180v1).
- **SGLang:** *SGLang: Efficient Execution of Structured Language Model Programs*, arXiv:2312.07104v2, §§3–6. It describes RadixAttention, prefix-aware scheduling and runtime optimizations for structured multi-call programs. Its reported workloads are serving/program-execution tasks, not this RL rollout's numerical gate; the current pinned runtime's deterministic-inference and logprob semantics remain open. [Paper](https://arxiv.org/html/2312.07104v2).
- **slime:** this review found the pinned project repository and its own framework description but no standalone archival paper to cite; the public repository citation is [THUDM/slime](https://github.com/THUDM/slime). Its code-level rollout-logprob and loss functions are the implementation evidence here.

## Limitations

This was a bounded source-and-paper review, not a framework bake-off. Current code claims are tied to the commit SHAs listed in the source lock; releases/tags were not compared, repository test suites were not run, and exact code paths remain open where marked. Several repository facts were verified against raw files at the locked SHA, but this review did not execute any engine or training configuration. No framework in this review is shown to pass the workspace's selected-token numerical gate or to run correctly on one A100.
