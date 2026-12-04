# Phase 4C numerical mismatch diagnosis

**Phase 4B stays NO-GO for vLLM-backed GRPO.** Exact-token replay reproduced the 0.061373 failure. On the same prompt, response, weights and machine, changing only the HF FP16 scoring geometry moved the failing token by 0.061625 log units. This establishes an HF batch-geometry effect in this case. It leaves the rate of fresh cross-engine failures unresolved. [Phase 4B report](LOCAL_TRAINER_ROLLOUT_REPORT.md)

## Controlled replay

The eight archived serial vLLM responses use seeds 32000–32007, exact prompts of 19 and 79 tokens, and eight emitted tokens each. The fixture includes the original 32003 outlier, token 7138 at position 3. Every replay configuration compared the same 64 emitted IDs. The source policy and adapter SHA-256 receipts were checked against the staged model and files. Batch width four uses the original equal-length prompt-local rows, so padding does not explain the effect. All model forwards ran on the local RTX 5050 WSL2 GPU with PyTorch 2.8.0+cu128 and Transformers 4.57.1. TF32 was disabled.

| HF exact replay | Token 7138 log probability | Maximum absolute error vs archived vLLM over 64 tokens |
| --- | ---: | ---: |
| FP16 default, singleton | −9.224828 | 0.026215 |
| FP16 default, width four | **−9.286453** | **0.061373** |
| FP16 math SDPA, singleton | −9.236088 | 0.019418 |
| FP16 math SDPA, width four | −9.255188 | 0.030107 |
| FP16 incremental KV, singleton | −9.234427 | 0.024586 |
| FP16 incremental KV, width four | −9.264913 | 0.039832 |
| FP32 default/math, singleton | −9.219571 | 0.018931 |
| FP32 default/math, width four | −9.219538 | 0.018945 |
| FP32 incremental KV, singleton | −9.219560 | 0.018931 |
| FP32 incremental KV, width four | −9.219563 | 0.018945 |

The archived vLLM raw score at token 7138 was −9.225080. FP32 is a higher-precision numerical control. Its own maximum singleton-to-batch movement was `3.86e-5`, and full-to-incremental scoring moved at most `3.29e-5`. In FP16, forced math attention reduced the maximum singleton-to-batch movement from 0.061625 to 0.019100. FP16 full-to-incremental scoring still moved scores by up to 0.035802. The CPU operator profile confirmed Flash Attention for default FP16 and math SDPA for default FP32 and the forced math arms. [Replay results and per-case profiles](phase4c/evidence/phase4c-numerics-v1/raw/)

## What the diagnostics isolate

- At the failing causal position in HF FP16, layer 0 input normalization, Q projection output and attention output matched exactly across scoring widths. The first observed divergence was layer 0 MLP output at RMS `7.07e-5`. This grew to RMS `0.0693` at the layer 27 residual and `0.0165` after final normalization. FP32 layer 27 batch drift at that position was RMS `4.43e-5`. These are activation comparisons at one sequence position, so they do not prove identity of every intermediate at every token.
- The selected FP16 logit changed from 10.0000000 at width one to 9.9609375 at width four. Computing the normalizer of the **same** width-four logits in FP64 instead of FP32 moved it by only `6.75e-7`. The output log-softmax reduction cannot explain the observed score error.
- Removing the zero fixture reproduced all FP16 width-four selected scores bit-for-bit. Under the separately archived active synthetic adapter, split LoRA versus one-time merged weights differed by up to 0.022409 in FP16 and `3.10e-5` in FP32. The original zero-adapter failure therefore does not require split LoRA arithmetic. Merging a nonzero adapter is itself a numerical change and requires a separate qualification.

The targeted GEMM probe replayed the first MLP with its exact captured input, then replicated that input to width four. Gate and up projections were identical at the failing causal position. With `allow_fp16_reduced_precision_reduction=True`, **462 of 1,024** down-projection outputs differed, and the RMS and maximum matched the first divergence in the full model. With the setting disabled, the isolated outputs matched exactly and the failing-token full-model batch gap fell from **0.061625 to 0.000000**. Both widths then scored −9.243907, still different from the archived vLLM score. This intervention identifies a contribution from PyTorch's FP16 GEMM reduction mode on this GPU. It does not identify the exact internal cuBLAS kernel or establish that the flag fixes other prompts, models, kernels or adapters. Math attention also shifted the score, so attention choice remains a separate contributor. [Targeted GEMM receipt](phase4c/evidence/phase4c-gemm-v1/raw/result.json)

The confirmation protocol preregisters the reduction-disabled scorer as one candidate because the targeted intervention removed the first observed MLP discrepancy on identical inputs. It requires fresh data and keeps both historical limits. No vLLM alignment configuration was promoted. [Independent confirmation protocol](phase4c/ALIGNMENT_CONFIRMATION_PROTOCOL_V1.md)

## Reproduction

From the repository root inside the existing Ubuntu WSL2 environment, choose new run IDs. Each lane uses the same offline checkpoint and local GPU lock. The exact replay completed in 31.40 s of launcher wall, with 2,792 MiB peak sampled board use. The parent time caps are 300 s for replay and 120 s for the targeted GEMM probe.

```bash
p="$PWD/research/rollout-infra-v2/phase4c"
bash "$p/run_local.sh" numerics phase4c-replay-001
bash "$p/run_local.sh" gemm_probe phase4c-gemm-001
```

The raw receipts contain per-token scores, archive checksums, layer probes, attention operator names, GPU telemetry, commands and exit status. The reference RL track is separately gated. [HF reference report](HF_REFERENCE_RL_REPORT.md)
