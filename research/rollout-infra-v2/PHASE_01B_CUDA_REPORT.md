# RLVR Phase 1B CUDA verification

**NO-GO for BF16 GRPO on this configuration. GO for bounded Qwen3-0.6B FP32 verification.** Both pretrained checkpoints loaded and generated on CUDA in BF16. Their generation and training-forward probabilities exceeded the unchanged gate, so the preflights stopped before any BF16 optimizer step. The 0.6B FP32 preflight and three-collector smoke suite passed.

The starting revision was [`f348f5d`](https://github.com/satish9177/rlvr-rollout-allocation-research/commit/f348f5d281e8a350ca0dcd3db13bf36883a3b300) on `research/v2-rollout-infra`. All accelerator work ran on the local Windows laptop. The largest run was a bounded 4,096-token collection budget. Phase 2 and full GRPO training remain pending.

## Hardware and environments

The local system ran Windows 11 build 26200 with 24,841,998,336 bytes of physical RAM and 10,996,617,216 bytes available at the initial check. The NVIDIA GeForce RTX 5050 Laptop GPU was in WDDM mode with driver 592.82, compute capability 12.0, and 8,151 MiB of device memory. The initial NVIDIA-SMI free-memory reading was 7,910 MiB. The installed CUDA driver API independently initialized successfully, reported version 13.1, and exposed one CUDA device. [NVIDIA laptop GPU specifications](https://www.nvidia.com/en-us/geforce/laptops/compare/).

The existing workspace Python environment had PyTorch 2.8.0+cpu. Phase 1B installed the official PyTorch 2.8.0+cu128 wheel in an isolated CPython 3.13.17 environment with Transformers 4.57.1, PEFT 0.17.1, and cuDNN 9.10.2. A stalled dependency download was recovered by copying the working Python 3.13 dependency distributions from the CPU environment and installing only the verified CUDA wheel offline. `pip check` passed. The wheel SHA-256 was `9e20646802b7fc295c1f8b45fefcfc9fb2e4ec9cbe8593443cd2b9cc307c8405`. [PyTorch 2.8 installation matrix](https://pytorch.org/get-started/previous-versions/#v280).

The installed PyTorch build reported `sm_120`, and native BF16 support was true. A BF16 matrix multiplication and BF16 causal SDPA backward pass executed on the GPU with finite results and nonzero gradients. PyTorch reported 7,062 MiB free immediately after creating the CUDA context.

Initial large-file transfers stalled, and the Windows Hugging Face cache attempt hit `WinError 1314` while creating a symbolic link. Resumable downloads into ordinary workspace directories avoided the symlink requirement. The setup evidence includes the failures, retry logs, and verified hashes. Qwen3-0.6B used revision `c1899de289a04d12100db370d81485cdf75e47ca` with 311 BF16 tensors in the downloaded safetensors file. The comparison checkpoint was the pinned Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. [Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), [Qwen3-1.7B checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e).

## Protocol and diagnostics

The first CUDA preflight uses the reviewed trainer sources at `f348f5d` and the pretrained 0.6B checkpoint. The diagnostic run repeats the same test and records all selected-token scores from `generate`, the production behavior-score capture, and the train-forward distribution. The gate compares absolute errors per response. The existing BF16 gates are maximum 0.05 and mean 0.02, with a 0.00001 generation-capture tolerance. The FP32 control uses the existing 0.0001 score tolerance. The synthetic rewards `(1, 0, 1, 0)` exercise one actual optimizer step. The post-update test uses a fresh generation seed and the updated LoRA weights.

The CUDA probe records PyTorch peak allocated and reserved bytes across each fresh process, including model load, generation, and scoring or training. It uses a 78% per-process allocator ceiling and requires at least 3,584 MiB free for the 0.6B checkpoint or 6,144 MiB for the 1.7B checkpoint. Reserved memory includes the allocator cache. These counters measure PyTorch allocations and reservations. [PyTorch CUDA memory management](https://docs.pytorch.org/docs/2.8/notes/cuda.html#memory-management).

The diagnostic preflight writes its JSON receipt at the stage reached, including when a score gate fails. The trainer writes charged-token and group counts when an update aborts. The underlying sampling policy, budget rules, and numerical gates are the reviewed Phase 1 rules. All accelerator checks use local hardware and bounded workloads.

## CPU control on pretrained weights

The 0.6B FP32 control used two prompt lengths, two seeds, a four-token response cap, and 32 compared tokens per stage. The maximum and mean absolute log-probability differences were `4.9114e-05` and `4.9902e-06` before the synthetic update, then `4.8280e-06` and `9.3214e-07` after it. The initial mean importance ratio was `1.00000540`, the pre-clip gradient norm was `8.48947`, and the true trainable-parameter L2 change was `0.0468775`. The adapter reload's maximum logit difference was zero. This run validates the real checkpoint and FP32 control path on CPU.

## Pretrained CUDA sampling and optimizer checks

The original `f348f5d` 0.6B BF16 check stopped at the first failing response. Its maximum error was `0.0532338`, already over the `0.05` gate. The repeated diagnostic measured all 64 tokens across eight responses, with prompt lengths of 122 and 205 tokens. Six responses failed at least one gate. The selected-token capture agreed with `generate` scores to a maximum error of `1.3113e-06`. The largest train-forward error was `0.240865`. All BF16 cases in this table stopped at the pre-update gate.

| 0.6B CUDA check at cap 8 | Max absolute error | Token-mean absolute error | Mean importance ratio | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| BF16 default, before update | 0.240865 | 0.0209377 | 1.00168588 | 1,485.3 / 1,588 |
| BF16 precise reductions, before update | 0.240865 | 0.0209377 | 1.00168588 | 1,485.3 / 1,588 |
| BF16 math SDPA, before update | 0.0956469 | 0.00957149 | 0.99853624 | 1,496.4 / 1,702 |
| BF16 math SDPA and precise reductions, before update | 0.0956469 | 0.00957149 | 0.99853624 | 1,496.4 / 1,702 |
| FP32 default, before update | 3.8385e-05 | 4.9219e-06 | 1.00000018 | 2,991.5 / 3,494 |
| FP32 default, after update | 3.7670e-05 | 6.3841e-06 | 1.00000078 | Same process |

The FP32 CUDA preflight took one synthetic LoRA optimizer step. Its mean initial ratio against the production capture was `1.00000003`, its pre-clip gradient norm was `6.95665`, and its trainable-parameter L2 change was `0.0468874`. Frozen parameters had zero gradients and the adapter reload's maximum logit difference was zero. Math SDPA reduced the BF16 discrepancy, while disabling reduced-precision BF16 matrix multiplication reductions showed no change in either tested backend. The dominant source of the remaining BF16 error is open.

A cross-precision control ran one verified FP32 CUDA update with the same synthetic rewards and loaded that adapter on the BF16 base. With generation seed `5678`, the BF16 post-update comparison returned maximum error `0.272236`, mean error `0.0233399`, and mean importance ratio `1.00790735`. The capture error remained at `1.4980e-06`. This process peaked at 2,868.5 MiB allocated and 3,342 MiB reserved. The optimizer update in this control ran entirely in FP32. The BF16 post-update check remained above the existing gate.

## Three-collector CUDA smoke

The 0.6B FP32 run for each arm used seed 0, an eight-token generation cap, a batch-size limit of four, and a 32-token training budget. Each verified reward group was homogeneous. The fixed arm scored its homogeneous group and measured a maximum error of `3.8147e-05`. Each arm took zero optimizer steps.

| Arm | Charged / unused tokens | Rollouts | Outcome | Peak allocated / reserved MiB |
| --- | ---: | ---: | --- | ---: |
| Fixed GRPO | 32 / 0 | 4 | One homogeneous group kept | 2,442.6 / 2,574 |
| DAPO dynamic sampling | 32 / 0 | 4 | One homogeneous group discarded | 2,442.6 / 2,506 |
| SARA n=2→3 | 24 / 8 | 3 | One homogeneous prefix abandoned and reservation too small for another group | 2,381.9 / 2,418 |

These runs exercise the live sampler, verifier, accounting, and evaluation files. All six baseline and final files contain the same held-out question and the same greedy and sampled seeds across arms. The synthetic mixed-reward checks exercise gradient and parameter updates. Both sets of results are mechanical verification. Assessing RL learning requires a separate training experiment and held-out comparison.

## Length and batch sweep

Each 0.6B FP32 fixed-arm case had a single-wave budget equal to the generation cap multiplied by batch size. Every case completed and stayed within the existing FP32 log-probability gate. Each generated only homogeneous reward groups and performed zero optimizer steps.

| Response cap | Batch size | Charged / unused tokens | Max absolute error | Peak allocated / reserved MiB |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 4 | 64 / 0 | 3.8147e-05 | 2,446.3 / 2,578 |
| 16 | 8 | 128 / 0 | 4.1962e-05 | 2,562.1 / 2,738 |
| 32 | 8 | 256 / 0 | 4.1485e-05 | 2,588.4 / 2,786 |
| 64 | 16 | 1,024 / 0 | 7.5102e-05 | 2,982.1 / 3,556 |
| 128 | 16 | 2,013 / 35 | 5.4359e-05 | 3,220.4 / 4,170 |
| 128 | 32 | 4,087 / 9 | 5.7220e-05 | 4,392.2 / 6,276 |

The last case reserved 77% of device memory, above the 70% advancement threshold. This ended the sweep before the planned 256-token point. Peak memory for long mixed-reward updates remains an open measurement.

## Pinned 1.7B BF16 checkpoint

The pinned checkpoint fit in VRAM at cap 8 and batch 8. Both cases stopped at the pre-update numerical gate. The largest per-token difference between the captured behavior scores and the scores returned by `generate` was `1.9483e-06` across the two cases.

| 1.7B BF16 case | Max absolute error | Token-mean absolute error | Initial mean importance ratio | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| Default SDPA | 0.148138 | 0.0184926 | 0.99215295 | 3,692 / 3,792 |
| Math SDPA | 0.148092 | 0.0104138 | 0.99744638 | 3,691.2 / 3,818 |

The short 1.7B run reached the numerical gate with substantial free memory. Longer 1.7B workloads and BF16 optimizer updates remain unverified.

## Evidence and reproduction

The [Phase 1B evidence directory](https://github.com/satish9177/rlvr-rollout-allocation-research/tree/research/v2-rollout-infra/research/rollout-infra-v2/evidence/phase_01b_cuda) contains the driver and PyTorch probes, dependency versions, setup failures and hash checks, per-case argument arrays and exit codes, stdout and stderr, CUDA memory JSON, per-token comparison rows, and collector step, run, and per-question evaluation files. Local profile paths and URL query values were normalized when retaining logs. The cross-precision script is under `evidence/phase_01b_cuda/setup/` with the result under `06b-bf16-after-fp32-update/`.

To repeat the BF16 gate from the repository root using the verified CUDA environment, set `$model` to the local 0.6B directory and `$out` to a new output path. The corresponding math SDPA run additionally sets `--math-sdpa` before `preflight`. Each recorded case has its exact entry-point arguments in `command.json`.

```powershell
python research/rollout-infra-v2/cuda_probe.py `
  --evidence "$out/cuda.json" --min-free-mib 3584 --memory-fraction 0.78 `
  preflight --model $model --revision c1899de289a04d12100db370d81485cdf75e47ca `
  --local-files-only --dtype bfloat16 --max-new-tokens 8 --out "$out/preflight.json"
```

CPU regression checks passed 19 Phase 1 integration and unit tests, six sampling-contract tests, and 17 historical GRPO and replay tests. The branch diff is confined to Version 2 files. Version 1 reports, results, and checkpoint references match the starting revision.
