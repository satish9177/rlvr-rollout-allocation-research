---
qualia: writeup
---

# Phase 2A report: offline inference throughput and score agreement on A100

## Summary

We ran the frozen Phase 2A protocol on NVIDIA A100 80 GB hosts, commit `9c2781c`, with Qwen3-1.7B for throughput and Qwen3-0.6B for precision controls. Three results matter for rollout infrastructure.

1. **vLLM is much faster than Hugging Face for offline waves of fixed-length generation.** In BF16 the paired median speedup is 9.36x at 8 requests per wave and 7.69x at 32 requests per wave with `fixed-128`; in FP16 it is 9.34x and 7.35x. All trial pairs favor vLLM. Sampled board memory peaked at 60,575 MiB (74% of capacity). [[claim:C-9df20f0545e6]] [[claim:C-42e1fd83e523]]
2. **BF16 scoring remains no-go.** All five BF16 cases in the 15-case numerical matrix stopped before the optimizer step because generation-time and training-forward log probabilities disagreed; all five FP16 and all five FP32 cases passed, including after a synthetic LoRA update. [[claim:C-124ddfd792cd]] [[claim:C-030d64bc59dc]]
3. **No engine is yet a validated rollout candidate.** In BF16 neither engine's emitted-token scores meet the 0.05 maximum and 0.02 mean gates against the Hugging Face training forward (Hugging Face itself fails). In an amended FP16 run, Hugging Face passed all 8 audited rows and vLLM passed 7 of 8, with one row at maximum error 0.0546 against the 0.05 gate. [[claim:C-41e9bb7660a4]] [[claim:C-d663743c031b]] [[claim:C-d9982645e99a]]

SGLang is missing. The pinned dependency set cannot be installed from PyPI, so the official three-engine comparison and audit are incomplete. [[claim:C-166e70df19bc]]

Previous findings are unchanged: cost-normalized pilot ranking failed its training gate, and live sequential probing was about 50 percent slower under static Hugging Face batching with generation at 96 to 99 percent of runtime. [[claim:C-0a0cf162baee]] This report does not turn any earlier negative result into a positive one.

## What was run

| Item | Detail |
| --- | --- |
| Source | Branch `research/v2-rollout-infra`, frozen commit `9c2781c`. The frozen code, protocol, workload and gates were not changed. |
| Hardware | One A100-SXM4-80GB per job. Both CPU model fields in the saved hardware records read "unknown", so host identity across lanes is not confirmed beyond the matching GPU keys. |
| Workload | 32 benchmark questions plus warm-up from the Version 1 MATH training manifest, 7 profiles (fixed greedy at 128 and 256 tokens, sampled with EOS at 256), 3 trials each, wave sizes 1, 8, 32. [[claim:C-caae75c176a6]] |
| Engines | Transformers 4.57.1, vLLM 0.11.0 (prefix caching off, memory fraction 0.75). SGLang 0.5.3.post3 could not be installed. |
| Environments | Each host built its own environment with `uv` and CPython 3.11 because the GPU hosts have no system `python3.11`. The pinned requirement files are unchanged. `pip` was added to each environment because the frozen job wrapper calls it. |
| Reruns | Failed attempts are kept (missing `pip`, a 15 second `git diff` timeout on the large shared checkout, unreachable SGLang resolution). Final runs used a clean local clone of the frozen commit. |

The benchmark is a set of offline waves. Wave latency in the tables includes prefill, decode and adapter overhead for a whole wave. It is not time to first token for an individual request and does not describe continuous arrivals.

## Throughput

Completion tokens per second, median of three trials. Speedup is the median of the three per-trial vLLM/HF ratios. [[claim:C-9df20f0545e6]]

| Profile | BF16 HF | BF16 vLLM | BF16 speedup | FP16 HF | FP16 vLLM | FP16 speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed-128, 1 per wave | 26.8 | 195.8 | 7.28x | 26.4 | 189.0 | 7.15x |
| fixed-128, 8 per wave | 147.7 | 1387.3 | 9.36x | 144.7 | 1352.1 | 9.34x |
| fixed-128, 32 per wave | 580.0 | 4459.0 | 7.69x | 571.6 | 4247.3 | 7.35x |
| fixed-256, 8 per wave | 145.5 | 1416.3 | 9.73x | 145.3 | 1381.6 | 9.59x |
| fixed-256, 32 per wave | 589.3 | 4574.8 | 7.76x | 569.7 | 4418.1 | 7.76x |
| sampled-256, 8 per wave | 143.5 | 1371.3 | 9.56x | 143.2 | 1338.9 | 9.36x |
| sampled-256, 32 per wave | 573.2 | 4324.9 | 7.54x | 571.9 | 4182.4 | 7.30x |

Table: Offline throughput on one A100, Qwen3-1.7B. HF is Hugging Face Transformers. vLLM wins all three trials in every profile and precision. [live] [[claim:C-9df20f0545e6]]

The frozen performance triage rule asks for at least 1.20x at `fixed-128` with 8 and 32 requests per wave, at least two of three trial wins each, and sampled board memory at or below 90 percent of capacity. vLLM meets it in BF16 and FP16. The paired speedup is largest at 8 requests per wave (9.3x to 9.7x) and smaller at 1 request (7.2x to 7.3x) and 32 requests (7.3x to 7.8x). We did not measure why. In BF16 `fixed-128` at 32 requests per wave, the single wave took about 0.93 s at p95 on vLLM and about 7.06 s on Hugging Face. The speed advantage is not specific to sampled generation: sampled profiles show the same ratios as fixed profiles. These ratios compare one tuned engine with the Transformers `generate` path and say nothing about a re-engineered Transformers loop.

## Numerical agreement

### Precision matrix (Hugging Face generation, 15 cases)

| Precision | Cases | Passed | No-go | Largest pre-update max error | Largest post-update max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 5 (four 0.6B profiles, one 1.7B) | 0 | 5 | 0.1895 (0.6B), 0.1499 (1.7B) | not reached |
| FP16 | 5 | 5 | 0 | 0.0281 | 0.0289 |
| FP32 | 5 | 5 | 0 | 5.4e-5 | 6.2e-5 |

Table: Maximum absolute difference between processed generation log probabilities and the dropout-free training forward for the emitted tokens, from the numerics lane. The gate is 0.05 maximum and 0.02 mean for BF16 and FP16, 0.0001 for FP32. [[claim:C-030d64bc59dc]]

BF16 mean errors of 0.022 to 0.032 on the 0.6B cases and a maximum of 0.15 on the 1.7B default case exceed the gate in every profile, including singleton batches, no KV cache and math attention. These variants therefore do not remove the disagreement. FP16 and FP32 pass in all variants, and adapter reload logit error is 0.0 in every passed case. [[claim:C-124ddfd792cd]]

### Cross-backend selected-token audit

Two benchmark questions with four draws each (8 trajectories of 8 tokens per engine) were rescored with the same-precision Hugging Face training forward. Because only two engines exist, this is a labeled two-engine subset. [[claim:C-41e9bb7660a4]] [[claim:C-cc3861c1f657]]

| Precision | Engine | Rows passing | Worst per-row max error | Worst per-row mean error | Gate result |
| --- | --- | ---: | ---: | ---: | --- |
| BF16 | Hugging Face | 3 of 8 | 0.2215 | 0.0519 | fail |
| BF16 | vLLM | 4 of 8 | 0.2435 | 0.0466 | fail |
| FP16 | Hugging Face | 8 of 8 | 0.0274 | 0.0038 | pass |
| FP16 | vLLM | 7 of 8 | 0.0546 | 0.0069 | fail (one row) |

Table: Per-row gates are 0.05 maximum and 0.02 mean absolute error. BF16 failure of Hugging Face against its own training forward shows the mismatch is not specific to vLLM kernels. The FP16 vLLM miss is narrow (9 percent over the gate in one row) and rests on 8 rows of 8 tokens, so it neither clears nor condemns FP16 vLLM. [[claim:C-d663743c031b]]

An independent CPU recomputation reproduced all 16 BF16 trajectory scores. [[claim:C-cc3861c1f657]]

## Decisions

- **Performance candidate:** vLLM passes the speed and memory triage in BF16 and FP16.
- **Numerically validated candidate:** none. vLLM BF16 fails; vLLM FP16 misses by 0.0046 in one of eight rows. A larger FP16 audit with more rows and sampled prompts is the cheapest next test of whether FP16 vLLM can be used. It needs a new protocol version and cannot reuse this sample as passing evidence.
- **Phase 2B and 2C:** the instruction was to proceed only with a validated inference candidate. None exists, so Phase 2B (continuous scheduler experiment) and Phase 2C (live RL pilot) were not run. A frozen proposal for Phase 2B is in [[file:research/rollout-infra-v2/PHASE_02B_PROTOCOL.md]]; it is unexecuted.

## Deviations and limits

- SGLang is absent (dependency set unresolvable). The amended resolution (`PHASE_02A_AMENDMENT_01_SGLANG.md`) also failed in an isolated build environment. A third attempt (for example prebuilt flashinfer wheels) needs its own amendment.
- FP16 benchmark runs used `benchmark_fp16_amendment02.py`, a three-line copy of the frozen script, because the frozen script rejects FP16 (`PHASE_02A_AMENDMENT_02_FP16_CANDIDATE.md`). The frozen script is untouched.
- Host CPU identity is "unknown" in the hardware records for all lanes; GPU, driver, and kernel keys matched where recorded.
- The score audit is small (8 trajectories, 8 tokens). It supports the BF16 conclusion more strongly than the FP16 one.
- All results are single frozen-model, single-hardware measurements of offline waves. They do not show a learning benefit and say nothing about weight-update synchronization.
- Credit balances, expiry and consumption order could not be verified. See [[file:research/rollout-infra-v2/PHASE_02A_COST_LEDGER.md]]. Estimated Phase 2A spend is about $3.6 of active job time and roughly $9.5 of provisioned GPU time (an approximation from recorded windows, not a verified bound), below the $25 cap.

## Artifacts

Saved under `research/rollout-infra-v2/phase2a/qualia_results/`: every job directory (config, status, batches, requests, summary, selected log probabilities, hardware, telemetry, pip freeze and check), numerics case outputs, both audits, failed attempts, setup logs, and `phase2a_analysis.json` from `analyze_phase2a.py`. Commands: `scripts/setup_env_uv.sh`, `scripts/run_benchmark.sh`, `scripts/run_numerics.sh`, and `score_backend_audits.py` as in `QUALIA_HANDOFF.md`, with the changes listed above.

## Next hypotheses

1. **FP16 vLLM audit at scale:** score at least 64 sampled trajectories of up to 128 tokens on both engines; predeclare the pass rule as the existing per-row gates.
2. **Why BF16 disagrees (untested):** compare per-token error against logit magnitude and attention backend, and test whether computing the output head or log-softmax in float32 reduces the gap. No measurement here shows which component causes it.
3. **Continuous scheduling on a validated engine (planned, untested):** run Phase 2B on Hugging Face FP16 with a scheduler simulation first, because Hugging Face is the only engine whose FP16 scores passed the audit.
