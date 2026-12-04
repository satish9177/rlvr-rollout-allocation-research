# Phase 4C Hugging Face FP32 reference RL

**The local reference completed three reward-driven LoRA updates.** The order-of-operations workload reached the target in four complete groups. Each published adapter was hashed, reloaded and qualified with fresh sampled continuations. The original workload exhausted its 20-group budget with zero informative groups. Phase 4B's vLLM NO-GO remains in force. [Reference protocol](HF_REFERENCE_RL_PROTOCOL.md) · [Independent numerical diagnostics](PHASE_04C_NUMERICAL_DIAGNOSTICS.md)

All runs used the pinned Qwen3-0.6B checkpoint and existing Ubuntu WSL2 environment on the RTX 5050 Laptop GPU (8,151 MiB reported, driver 592.82). The scored path used Transformers 4.57.1 and PyTorch 2.8.0+cu128 with FP32 weights and TF32 disabled. The rank-four adapter changes only layer 0's Q projection. The base remained frozen. [Runtime and model identity](phase4c/evidence/phase4c-reference-order-v2/raw/identity.json)

## Qualification and workload calibration

The Phase 1 sampler ran unfiltered at temperature 1. The harness captured selected probabilities from the tensor handed to `torch.multinomial`, verified the sampled token IDs against `generate`, then scored those exact IDs with a cache-free teacher forward. The first two attempts passed the selected probability checks but stopped at the synthetic probe. The first checked a nearly certain formatting token. The second found a 7.71 maximum log-probability change across the first-token distribution and only `1.28e-6` total variation. The semantic probe subsequently checked both fixed prompts after the same literal `Answer: ` prefix. It passed and showed probability movement at the numeric position. On the order workload, total variation there was 0.265 and 0.146, respectively. These probes use synthetic weights only. [Scalar probe failure](phase4c/evidence/phase4c-reference-v1/) · [Formatting distribution failure](phase4c/evidence/phase4c-reference-v11/) · [Successful semantic probe](phase4c/evidence/phase4c-reference-order-v2/raw/synthetic-check.json)

| Qualification state, order workload | Fresh sampled draws | Compared tokens | Maximum absolute error | Largest response mean error |
| --- | ---: | ---: | ---: | ---: |
| Initial v0 | 4 | 41 | `2.38e-5` | `6.05e-6` |
| Synthetic adapter, same seeds as v0 | 4 paired | 40 | `6.01e-5` | `8.48e-6` |
| Published v1 | 4 | 44 | `1.53e-6` | `3.61e-7` |
| Published v2 | 4 | 39 | `1.22e-5` | `3.60e-6` |
| Published v3 | 4 | 49 | `1.45e-5` | `2.03e-6` |

All qualification comparisons passed the historical FP32 maximum and mean limit of 0.0001 per response. All 100 generation records in the order run passed the sampler capture check. Its maximum error was `1.91e-6` against 0.00001. Sampled EOS was included and the pilot separately recorded cap stops. Training-group selected-score comparisons also passed, with maximum error `2.77e-5`. [Per-draw and per-version scores](phase4c/evidence/phase4c-reference-order-v2/raw/)

| Pilot workload | Cap | Truncated / 32 | Parsed / 32 | Correct / 32 | Mixed groups / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original standalone answer | 16 | 1 | 28 | 20 | 0 |
| Original standalone answer | 32 | 0 | 28 | 20 | 0 |
| Order-of-operations equation answer | 16 | 4 | 5 | 3 | 2 |
| Order-of-operations equation answer | 32 | 0 | 7 | 5 | 4 |

The original run used the selected cap 32 and drew 20 fresh groups. Five tasks were consistently rewarded, while the more difficult tasks were consistently unrewarded. The old parser rejected equation-form answers, including correct results on the precedence task. The separately frozen order workload used eight new precedence expressions and an explicit equation-answer grammar. Cap 32 won its paired pilot. Training used fresh sequential seeds and the predeclared task order. The format remained strict: a correct terminal value written with Markdown bold or trailing punctuation was rejected in some samples. Mixed rewards therefore reflect both arithmetic and compliance with the declared answer format. Neither pilot used held-out prompts. [Original workload receipts](phase4c/evidence/phase4c-reference-v12/raw/) · [Order workload pilot](phase4c/evidence/phase4c-reference-order-v2/raw/pilot-summary.json)

## Complete cycles and systems measurements

| Group | Policy | Verified rewards | Generated tokens | Gradient L2 before clipping | Adapter parameter L2 delta | Whole iteration |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| o0 | v0 → v1 | 0, 1, 0, 1 | 57 | 1.027684 | 0.027152 | 5.671 s |
| o1 | v1 → v2 | 0, 0, 1, 0 | 43 | 1.069405 | 0.026800 | 5.596 s |
| o2 | v2 | 0, 0, 0, 0 | 54 | — | — | 3.014 s |
| o3 | v2 → v3 | 0, 0, 1, 0 | 77 | 0.329165 | 0.024801 | 7.177 s |

The trainer scored all 16 responses, including the homogeneous group, and skipped its optimizer step. For each mixed group the optimizer used the actual recorded behavior scores and the historical token-mean clipped surrogate with one response per autograd microbatch. Frozen weights received no gradients. An independent readback of the published safetensors files reproduced all three parameter L2 deltas and verified the version hashes. Post-update sampling ran under v1, v2 and v3 and passed requalification. [Group, update and policy artifacts](phase4c/evidence/phase4c-reference-order-v2/raw/)

| Timed operation | o0 | o1 | o2 | o3 |
| --- | ---: | ---: | ---: | ---: |
| Rollout and draw receipts | 2.418 s | 2.400 s | 2.721 s | 3.736 s |
| Reward verification | 0.208 ms | 0.328 ms | 0.088 ms | 0.133 ms |
| No-grad preflight forward | 0.256 s | 0.281 s | 0.283 s | 0.242 s |
| Autograd forward | 0.419 s | 0.224 s | — | 0.246 s |
| Backward | 0.366 s | 0.383 s | — | 0.277 s |
| AdamW step | 95.47 ms | 0.84 ms | — | 0.43 ms |
| Publish, hash and reload | 27.09 ms | 25.73 ms | — | 18.71 ms |
| Fresh post-update qualification | 1.955 s | 2.259 s | — | 2.640 s |

The four training iterations took 21.46 s in total. The full run took 89.70 s of launcher wall and emitted 1,377 tokens, split into 213 qualification, 933 pilot and 231 training tokens. Sampled board use peaked at 2,844 MiB, and the lowest sampled free memory was 5,067 MiB. The largest reported PyTorch allocated and reserved peaks were approximately 2,538 MiB and 2,724 MiB. Those measurements describe this short sequential workload. They do not establish a larger context or batch memory envelope. [Launcher and board trace](phase4c/evidence/phase4c-reference-order-v2/)

## Reproduce and decide

From the repository root inside Ubuntu WSL2, use the existing runtime and a new run ID. The two workload attempts are independent.

```bash
p="$PWD/research/rollout-infra-v2/phase4c"
root="$HOME/phase3-local-vllm-0110-cu128"
bash "$p/run_local.sh" reference phase4c-reference-original-001
REFERENCE_WORKLOAD=order-v2 bash "$p/run_local.sh" reference phase4c-reference-order-001
(cd "$p" && bash -n run_local.sh && "$root/venv/bin/python" -B -m unittest -q test_phase4c)
```

The Bash syntax check and all 49 CPU tests passed in the existing WSL2 environment. This includes six new Phase 4C tests, nine Phase 4B tests, 25 Phase 3 tests and nine Phase 4A tests. The archived order-workload readback independently counted all 1,377 generated tokens, checked the policy sequence and verified each recorded update norm against the actual adapter tensors.

**GO for further bounded HF FP32 reference work.** Measure robustness on an independent development prompt bank before any held-out evaluation. The narrow reward grammar and single successful seed schedule limit generalization, and the run makes no model-quality claim. Pursue cross-engine numerical alignment as a separate fresh confirmation of the isolated GEMM-setting intervention before considering vLLM training. Defer live mismatch correction until the estimand, behavior support, joint group weighting and variance constraints are justified independently. [Alignment confirmation protocol](phase4c/ALIGNMENT_CONFIRMATION_PROTOCOL_V1.md) · [Exact CPU importance-sampling protocol](phase3/BEHAVIOR_IS_CPU_PROTOCOL_V1.md)
