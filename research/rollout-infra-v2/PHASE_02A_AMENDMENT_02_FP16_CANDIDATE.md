# Phase 2A amendment 02: FP16 candidate check for HF and vLLM (frozen before running)

## Why

The frozen Phase 2A results (BF16) show that vLLM passes the performance triage rule (paired median speedup 9.36x at `fixed-128-b8` and 7.69x at `fixed-128-b32`, sampled board memory about 74% of capacity) but that BF16 generation-to-training score agreement fails the gate for both Hugging Face (worst max error 0.2215) and vLLM (0.2435). The 15-case numerics matrix shows all FP16 and FP32 cases passing with Hugging Face generation. Whether vLLM scores agree with the Hugging Face training forward in FP16 is untested. Without that, vLLM is not a numerically validated candidate for live rollout training.

## Check (one attempt per engine, labeled)

The frozen `benchmark.py` rejects `--dtype float16` (argparse choices and a full-suite BF16 check). The amendment therefore uses `phase2a/benchmark_fp16_amendment02.py`, a copy of `benchmark.py` whose only differences are three lines: `float16` added to the `--dtype` choices, the full-suite dtype check also accepting `float16`, and its error message. Copy it next to the frozen files in a clean clone and run it with `--dtype float16`. Same workload packet, same suites, same hardware class, same pinned engines. No gate, engine-version, backend or workload change; the frozen `benchmark.py` is untouched (`diff benchmark.py benchmark_fp16_amendment02.py` shows the three lines). Only these runs:

1. `results/hf-fp16` : HF, `--suite full`.
2. `results/vllm-fp16` : vLLM 0.11.0, `--suite full`.
3. Two-engine subset audit `results/backend-audit-fp16-2engine`: `score_backend_audits.py` over the two `full/selected_logprobs.json` files (same dtype). FP16 gates: max 0.05, mean 0.02 (protocol).

Everything is labeled "FP16 amendment". It does not replace the BF16 comparison and does not make the engines protocol-matched with a missing SGLang lane.

## Decision rule

- vLLM FP16 becomes a numerically *supported* inference candidate only if the audit passes both FP16 gates for vLLM rows (every row max <= 0.05 and mean <= 0.02) and its FP16 `fixed-128-b8` and `fixed-128-b32` paired median speedups over HF FP16 are each >= 1.20x with at least 2 of 3 trial wins.
- A pass is scoped to inference. Live training additionally requires post-update weight synchronization and policy-version checks, which are not tested here.
- A fail is reported as is. No retry with other settings.

## Budget

Estimated 35 GPU-minutes total (HF full about 23 min, vLLM full about 9 min plus setup, audit about 1 min), well under the remaining Phase 2A cap.
