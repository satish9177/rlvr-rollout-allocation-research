# Phase 2A frozen inference and numerical protocol

Phase 2A compares offline generation on Hugging Face Transformers, vLLM, and SGLang and measures whether observed token probabilities agree with the Hugging Face training forward. It uses development data and bounded synthetic LoRA checks. The Phase 1B BF16 NO-GO remains the starting record. [Phase 1B CUDA report](PHASE_01B_CUDA_REPORT.md).

The machine-readable [protocol](phase2a/protocol.json) fixes the matrix, checkpoint revisions and SHA-256 hashes, prompt selection, seed, time limits, and performance decision rules. Freeze the source commit for all lanes before running. A change to the checkpoint, prompt packet, engine or kernel settings, hardware match, or numerical criteria requires a separate protocol version and an explicitly labeled run.

## Inputs and execution controls

- Use the pinned Qwen3-1.7B checkpoint for all full throughput lanes and Qwen3-0.6B for local smoke checks and the precision controls. `prepare_inputs.py` verifies the checkpoint and tokenizer bytes, reads the canonical Version 1 MATH training manifest, sorts questions by a stable hash of the protocol version and question ID, and selects the first 36 eligible prompts at or below 768 tokens. The first four warm the engines and the remaining 32 form the benchmark pool. The held-out split stays unused.
- Render the exact Phase 1 prompt with thinking disabled once. Every engine receives the resulting token IDs. Use one BF16 replica, context limit 1,024, no quantization, no speculative decoding, and cross-request prefix caching disabled. Each engine materializes token IDs in the timed call. vLLM and SGLang use their pinned offline APIs and backend-native kernels. Their scheduling stays inside an externally submitted wave. [vLLM v0.11.0 offline API](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/llm.py), [SGLang v0.5.3.post3 offline API](https://github.com/sgl-project/sglang/blob/v0.5.3.post3/python/sglang/srt/entrypoints/engine.py).
- Match the A100 80 GB variant, driver, power limit, max SM clock, CPU model and affinity, Linux kernel, CUDA runtime, tokenizer library, and source commit across the three throughput jobs. Use a dedicated GPU per job. Transformers allocates tensors on demand. The vLLM and SGLang engine memory settings are both 0.75, with each backend's native allocation semantics. The board-level memory sampler supplies the common memory measurement.
- The fixed profile uses greedy generation, allows EOS tokens to occur, and continues to the cap. The sampled profiles use temperature 1 with neutral penalties and full-vocabulary support, stop at the first frozen EOS, and count that EOS as a generated token. Generated IDs are checked against length and termination rules. The timed output uses request order and recorded seed inputs. Hugging Face seeds each wave, vLLM receives per-request seeds, and SGLang uses its native RNG with the engine seed and per-request seed hints. Sampled completions can differ across backends. [vLLM v0.11.0 sampling parameters](https://docs.vllm.ai/en/v0.11.0/api/vllm/sampling_params.html), [SGLang v0.5.3.post3 sampling implementation](https://github.com/sgl-project/sglang/blob/v0.5.3.post3/python/sglang/srt/sampling/sampling_params.py).

## Frozen benchmark matrix

| Mode | Response cap | Requests per wave | Measured requests per trial |
| --- | ---: | --- | ---: |
| Fixed greedy | 128 | 1, 8, 32 | 32 |
| Fixed greedy | 256 | 8, 32 | 32 |
| Sampled EOS | 256 | 8, 32 | 64 from 16 questions and four draws each |

Each profile uses a discarded full-width warm-up wave on separate prompts and three measured trials. Trials deterministically shuffle the questions and keep each four-draw sampled group contiguous. The request-order hash must match across engines. The smoke suite uses cap 8, one trial, two fixed requests and one four-draw sampled group. Each production lane runs the smoke suite in a fresh process before starting the full suite.

The timer starts immediately before each blocking token-in/token-out call and stops after its outputs reach the host. Report actual completion tokens per second, prompt and completion token counts, elapsed wall seconds, and p50 and nearest-rank p95 wave latency with the number of waves. Wave latency includes prefill, decode, and adapter overhead. Engine load and warm-up are recorded separately. Wave p95 for a single wave is that wave's latency. It does not estimate a tail distribution. The board telemetry samples memory, utilization, temperature, and power every 200 ms. Its maximum is a sampled board peak.

Decode and verify the sampled outputs outside the timed call, using the same pinned tokenizer JSON and Version 1 exact verifier. Report parse rate, group reward-count histogram, and mixed groups per timed hour. Repeated draws are grouped by question. These metrics describe frozen-policy allocation yield and throughput. Learning requires a separate training experiment.

## Probability and optimizer checks

The Hugging Face numerical lane measures actual sampled-token log probabilities from processed `generate` scores and from the production capture. It compares them against the dropout-free training forward on the exact token IDs. Use two development prompts, four responses per prompt, cap 8, and the existing seeds `1234` and `5678`. A case that clears the pre-update gate runs one synthetic LoRA step with rewards `(1, 0, 1, 0)`, repeats the score comparison on the updated adapter, and tests adapter reload. Record per-token scores, max and mean errors, initial importance ratio, pre-clip gradient norm, trainable-parameter L2 change, and PyTorch peak allocated and reserved memory.

Run BF16, FP16, and FP32 on both checkpoints. The 0.6B control tests four settings for each precision, for 12 cases. `default` uses the padded batch and KV cache. `singleton` changes only generation batch size. `no-cache` changes only generation KV caching. `math` forces math SDPA for both paths. Different settings may generate different trajectories. The pinned 1.7B adds three default cases. A pre-update failure ends that case before the optimizer step. Other precision cases continue after a gate failure. Each case is limited to three minutes and the entire numerical lane to 60 minutes including its setup checks.

| Check | Maximum absolute error | Mean absolute error |
| --- | ---: | ---: |
| Production capture versus `generate` | 0.00001 | 0.00001 |
| BF16 forward agreement | 0.05 | 0.02 |
| FP16 forward agreement | 0.05 | 0.02 |
| FP32 forward agreement | 0.0001 | 0.0001 |

Both limits apply per response and all compared values must be finite. FP16 uses the predeclared reduced-precision gate. The BF16 and FP32 gates retain their Phase 1 values. A passing optimizer check also requires one real step, a positive gradient norm and parameter change, and zero gradients on frozen parameters. Local FP16 success applies to the tested 0.6B cases.

Each throughput lane separately captures the selected-token log probabilities for two benchmark questions, four draws per question, and cap 8. Score those exact trajectories with the same-dtype Hugging Face training forward in a fresh process after collecting the three lane artifacts. This untimed check applies the same forward-agreement gates. Numerical disagreement is retained even when the timed benchmark is valid.

## Acceptance and decision rules

Accept a performance lane only with successful smoke and full receipts, all frozen profiles and trials, matching source and workload, valid hardware and telemetry, complete requests, and valid token counts. Errors, timeouts, and partial trials remain in the artifacts. A failed or mismatched lane makes the three-way comparison incomplete.

For performance triage, an optimized engine qualifies as a candidate if its paired median completion-rate speedup is at least **1.20×** at both `fixed-128-b8` and `fixed-128-b32`, it wins at least two of three trials at each setting, and its sampled board memory peak stays at or below **90%** of capacity. Report all other configurations and the sampled reward yield alongside that decision. Qualification is scoped to inference. Any later live rollout training requires passing generation-to-forward agreement on the proposed engine, precision, and checkpoint, including the post-update check on the training path.
