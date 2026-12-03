# Phase 2A amendment 01: SGLang dependency resolution (frozen before running)

## Why

The frozen SGLang manifest (`phase2a/requirements/sglang.txt`) cannot be installed from PyPI on 2026-12-03:

1. `sglang==0.5.3.post3` pins `torch-memory-saver==0.0.9rc2`, a pre-release, so resolution needs `--prerelease=allow`.
2. `flashinfer-python==0.4.0` requires `apache-tvm-ffi==0.1.0b15`. PyPI no longer lists any `0.1.0bN` release of that package (only 0.1.0 and later).

The lane agent reproduced both failures (log `qualia-phase2a/results/setup-sglang.log`, attempt 1 log `setup-sglang-attempt1-failed.log`). No GPU benchmark ran. This is a package-availability failure, not a hardware problem.

## Amendment (one attempt, labeled)

Keep every engine, torch, transformers, sglang, sgl-kernel and flashinfer pin unchanged. Make exactly two resolution changes:

- install with `--prerelease=allow`;
- add the override `apache-tvm-ffi==0.1.0` (earliest available release compatible in numbering with the missing `0.1.0b15`).

The benchmark protocol, workload, profiles, gates, hardware match and comparison rules are unchanged. All outputs use a fresh directory `results/sglang-amended-1` and every report labels this lane **"SGLang, amended dependency set"**. Its comparison with the other engines is conditioned on that label.

## Stop rules

- If the amended install, the smoke suite, or the runtime import of `flashinfer` fails, stop. Report the failure and do not try other versions, backends or kernels. A different attention backend needs its own amendment.
- Limit: 20 minutes for install plus smoke, then the protocol's 60-minute lane limit for the full suite. Release the GPU when done.
- Phase 2A is reported as a two-engine (HF versus vLLM) result with SGLang missing if this attempt fails.
