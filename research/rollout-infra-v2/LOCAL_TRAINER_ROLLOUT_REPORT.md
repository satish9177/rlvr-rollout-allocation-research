# Phase 4B local trainer–rollout integration

December 4, 2026. Baseline `eb0e7171515ffe94e8cf4385bb76ff2d82900c72`. This work reused the native-ext4 WSL2 environment on the RTX 5050 Laptop GPU, 8,151 MiB reported, driver 592.82, compute capability 12.0. The runtime uses Python 3.12.16, PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 4.57.1, vLLM 0.11.0 and safetensors 0.8.0. Phase 3 cloud comparisons stayed paused. [Frozen protocol](LOCAL_TRAINER_ROLLOUT_PROTOCOL.md)

**NO-GO for a small-scale vLLM-backed GRPO experiment on this configuration.** Actual sampled-probability fidelity and synthetic weight synchronization passed. One of 32 raw comparison rows exceeded the historical 0.05 per-response maximum. The launcher stopped at the smoke gate before the 64-trajectory expansion and optimizer stages. The earlier BF16 NO-GO and FP16 cross-backend failures supply historical context for this independent FP16 result. [Phase 1B CUDA report](PHASE_01B_CUDA_REPORT.md) · [Phase 2A report](PHASE_02A_REPORT.md)

## Architecture and memory budget

The pinned vLLM `LLM.sleep` calls prefix reset before delegating to the engine. V1 `Worker.sleep` uses the CUDA virtual-memory allocator. Level 1 copies allocations tagged `weights` to host memory and discards KV. Level 2 also discards weights and preserves CPU copies of model buffers. `wake_up(tags=...)` permits staged weight and KV restoration. The pinned public call leaves draining to its caller. This path requires a run-specific allocator validation, including which allocation tag covers adapter buffers. The lab uses OS process exit as its release boundary and tests a persistent engine for synthetic adapter exchange within one rollout phase. A fresh process reloads the verified base and the versioned adapter while reusing native compiler caches. [Pinned vLLM worker](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/worker/gpu_worker.py) · [Pinned vLLM LLM entry point](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/llm.py)

Relevant production patterns support the same separation. verl brings weights back before synchronization, can send a LoRA adapter separately from base weights, and restores rollout KV after trainer offload. slime's rollout controller tracks weight versions across engines and holds admission while publishing recovery weights. OpenRLHF exposes Ray worker methods for weight synchronization and vLLM sleep and wake. The single-card harness borrows an explicit drain and version barrier. It uses local safetensors files in place of distributed transfer. [verl engine worker](https://github.com/verl-project/verl/blob/main/verl/workers/engine_workers.py) · [slime rollout controller](https://github.com/THUDM/slime/blob/main/slime/ray/rollout.py) · [OpenRLHF vLLM worker](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/trainer/ray/vllm_engine.py) · [Phase 3 production review](phase3/PRODUCTION_RL_SYSTEMS_REVIEW.md)

| Component | Planning estimate and lifetime |
| --- | --- |
| Base model | Roughly 1.12 GiB for 0.6B parameters in FP16, per live model. The sequential plan keeps one live base on the GPU. |
| vLLM KV | 112 KiB per FP16 token across 28 layers. Four full 256-token contexts need at most 112 MiB of logical KV. vLLM reserves its pool separately within a 0.42 board fraction, about 3.34 GiB for intended engine allocation. |
| HF forward logits | Up to about 297 MiB for batch four at the declared context ceiling and a 151,936-token vocabulary, before workspaces. Microbatch one reduces this to about 74 MiB. |
| HF backward activations | The first-layer Q adapter places most of the model downstream of trainable tensors. Allow hundreds of MiB or more for retained activations, logits and SDPA workspaces even with frozen base weights. The update uses microbatch one. |
| Adapter and optimizer | 12,288 FP32 parameters, 48 KiB of weights, 48 KiB of gradients and about 96 KiB of FP32 Adam moments. The non-merged adapter crosses the process boundary as a hashed safetensors artifact. |
| Offload and headroom | Keep at least 5.75 GiB before starting each CUDA worker, 1.25 GiB at measured boundaries, and 5 GiB available in the guest before process launch. Host-backed model offload would need another roughly 1.12 GiB per retained FP16 base plus any allocator overhead. |

The runtime never holds the trainer and rollout models on the GPU simultaneously. CUDA allocator peaks and sampled board memory cover different parts of the budget. WSL guest memory telemetry cannot measure Windows host RAM use, and sub-sample VRAM spikes can be missed.

## Probability and policy implementation

The V1 GPU runner exposes the exact request row order. The tap joins the actual sample from the native random-sampling call with the emitted delta using request ID and token identity. It records selected probabilities from the FP32 distribution passed to that original draw and selected raw-model scores from pre-sampler logits. Each draw uses its own seed. vLLM's reported `processed_logprobs` are checked against the tap. An independent dropout-free HF forward computes selected raw scores from the exact prompt and generated IDs, including any sampled EOS. The two numerics comparisons use singleton and padded-batch scoring. [Pinned V1 sampler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/sample/sampler.py) · [Pinned native top-k/top-p sampler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/sample/ops/topk_topp_sampler.py)

Rollout receipts carry the base manifest digest, adapter digest, version, seed and prompt IDs. The trainer validates them against its independent request plan before verifying the explicit arithmetic answer and calculating group-normalized advantages. Admission requires the current policy and a unique request ID. The drained engine resets prefix state, removes the old adapter and admits the new immutable adapter under a fresh integer ID. Prefix caching is disabled. The synthetic fixture changes weights without reward feedback.

Importance ratios reported below are diagnostics. The Phase 3 CPU protocol proves terminal trajectory weighting and support conditions under exact enumeration. It also shows why a per-token local ratio generally fails to repair state occupancy, and why a group-relative objective can require a joint measure. Hard filtering and raw-softmax scoring can violate support coverage even when selected filtered behavior scores are captured exactly. [CPU estimator protocol](phase3/BEHAVIOR_IS_CPU_PROTOCOL_V1.md)

## Numerical results

Eight independent draws used seeds 32000–32007 on prompts of 19 and 79 tokens. Repeating the same seeds under the other admission geometry yielded 16 rollout rows and 128 sampled tokens. Each response was scored in both HF geometries, for 32 comparisons and 256 token comparisons. Every response in this run reached the eight-token cap. Each batch of four used a single prompt and equal-length responses, so this measured width sensitivity with a padding-capable scorer. The actual CUDA run did not exercise unequal-length padding or sampled EOS. CPU tests exercised EOS validation.

| vLLM admission | HF scoring width | Responses passing | Worst max error | Worst mean error |
| --- | ---: | ---: | ---: | ---: |
| 4 | 1 | 8/8 | 0.023740 | 0.007198 |
| 4 | 4 | 8/8 | 0.043625 | 0.008008 |
| 1 | 1 | 8/8 | 0.026215 | 0.007681 |
| 1 | 4 | 7/8 | **0.061373** | 0.009926 |

The outlier was token 7138 at response position 3 for seed 32003. The engine raw score was −9.225080, captured behavior score −9.225081, and HF width-four forward score −9.286453. This isolates the failure from the sampler export check. All eight paired responses emitted identical IDs across rollout widths, while the worst common-token vLLM raw-score difference was 0.023373. Across all raw comparisons, absolute token error had observed p50 0.00341, p95 0.01510, and p99 0.02621. With the actual sampled behavior denominator, token ratios ranged from 0.94047 to 1.02402 and trajectory ratios from 0.93490 to 1.04987. These are same-weight diagnostics. The failing row remains part of the required geometry set. [Per-token and outlier summary](phase4b/evidence/summary.json) · [Full numerical receipt](phase4b/evidence/phase4b-local-v1-rank8/score-smoke/numerics.json)

The maximum difference between sampled and exported log probabilities was `9.54e-7` in the neutral lane. Its maximum sampled-versus-inference-raw difference was also `9.54e-7`. In the separate filtered lane, four draws and 32 tokens gave maximum capture error `1.19e-7`. The behavior had between one and eight eligible tokens per draw. The raw model assigned **0.014%–61.26%** mass to excluded tokens. Raw and filtered selected scores differed by as much as 0.962 log units. This is direct support failure for using those filtered draws to estimate the unrestricted raw-model target with exact trajectory IS. [Filtered raw rows](phase4b/evidence/phase4b-local-v1-rank8/generate-smoke/filtered.json)

## Adapter synchronization and timing

On the same running vLLM engine, the synthetic v0→v1 exchange changed the fixed first-token probe by up to **0.625023 log units**. The probe happened to emit the same eight IDs before and after the swap. The selected probabilities provide the discriminating evidence. The old version was rejected. A fresh process loaded the hashed v1 artifact and reproduced the eight IDs and scores with maximum observed difference **0.0**. This qualifies the synthetic weight synchronization and admission path for the tested adapter and request geometry. [Persistent swap receipt](phase4b/evidence/phase4b-local-v1-rank8/generate-smoke/synchronize.json) · [Fresh reference receipt](phase4b/evidence/phase4b-local-v1-rank8/fresh-smoke/reference.json)

| Measured stage | Wall time |
| --- | ---: |
| First vLLM constructor, including 2.164 s for weights | 15.989 s |
| Rollout at width four / width one, 64 tokens each | 4.456 s / 11.961 s |
| Filtered rollout, 32 tokens | 0.612 s |
| Publish synthetic adapter / invalidate cache / synchronize adapter | 12.64 ms / 0.56 ms / 13.00 ms |
| Same-engine eight-token probe, before / after swap | 0.613 s / 0.530 s |
| Fresh vLLM constructor, including 2.182 s for weights | 7.896 s |
| Fresh v1 eight-token probe | 1.192 s |
| HF model load and device transfer | 2.305 s |
| Reward decode and verification, first / second lane | 5.67 ms / 3.81 ms |
| HF training-forward scores, both widths and both lanes | 1.329 s |
| Full qualification through numerical rejection | 93.272 s |

The constructor scopes contain the weight scopes. The generation times include the probability tap and possible first-use LoRA kernel compilation. They cannot rank restart and persistent execution. The process launcher observed free board memory returning to 7,910 MiB after each GPU process exited. Its post-exit query completed after 0.058–0.270 s, an upper observation boundary from the worker exit timestamp with query overhead. The next constructor records restoration by reload. In-place sleep/wake, backward, optimizer, trained-adapter synchronization and a completed training iteration remain unmeasured.

Peak sampled board use was **3,640 MiB** and the lowest sampled free memory was **4,271 MiB**. vLLM reserved 20,128 KV token slots, approximately 2.150 GiB. HF's score worker peaked at 1,255 MiB allocated and 1,346 MiB reserved. Peak guest process RSS was 3.69 GiB and lowest guest available RAM was 14.86 GiB of 17.56 GiB. The four raw groups all returned zero rewards, giving zero informative groups. This is an inference, scoring and reward-verification smoke. [Board, host, process and startup receipts](phase4b/evidence/phase4b-local-v1-rank8/)

## Reproduce and inspect

From the repository root inside the existing Ubuntu WSL2 environment, use a new run ID. The wrapper uses the previous ext4 environment, model and compiler caches, takes the local GPU lock, reserves separate child processes, and stops on the first failed stage. Exit 42 denotes the numerical rejection. An otherwise qualified optimizer attempt with homogeneous groups exits 43.

```bash
p="$PWD/research/rollout-infra-v2/phase4b"
root="$HOME/phase3-local-vllm-0110-cu128"
bash "$p/run_local.sh" phase4b-reproduce-001
"$root/venv/bin/python" -B "$p/analyze.py" "$root/phase4b-runs/phase4b-reproduce-001"
(cd "$p" && "$root/venv/bin/python" -B -m unittest -q test_phase4b)
(cd "$p/../phase3" && "$root/venv/bin/python" -B -m unittest -q test_behavior_is_v1 test_phase3_v1 test_startup_diagnostic)
(cd "$p/../phase4" && "$root/venv/bin/python" -B -m unittest -q test_lab)
```

The first attempt had a launcher argument formatting error and made no CUDA request. The next stopped in vLLM configuration validation because the pinned engine accepts eight as the minimum rank ceiling. The measured retry kept actual adapter rank four and set the supported ceiling to eight. The archived fresh-worker entry identity identified the bootstrap v0 argument, while its actual measurement receipt and engine synchronization journal identify v1. The final implementation checks the prior v1 receipt and publishes the actual adapter identity before loading the fresh engine. It also rejects earlier optimizer-cycle policies at CLI admission. These post-run guard changes were CPU-verified after the numerical stop. [First launch receipt](phase4b/evidence/phase4b-local-v1/) · [Rank validation failure](phase4b/evidence/phase4b-local-v1-retry/) · [Measured retry](phase4b/evidence/phase4b-local-v1-rank8/)

All 43 CPU tests passed in the pinned WSL2 environment, including nine Phase 4B tests, 25 Phase 3 tests and nine Phase 4A tests. Bash syntax validation passed. An independent readback verified the two adapter file digests, the fresh v1 output, the failed numerical row, and the absence of any expansion or optimizer launch receipt.

Subsequent vLLM GRPO remains gated on raw numerical agreement for every preregistered geometry, 64 fresh qualified trajectories, and a verified LoRA update followed by a qualified rollout under the updated policy. The Phase 4B CPU work and synthetic exchange give separate evidence for the relevant plumbing. They do not waive the failed numerical gate.
