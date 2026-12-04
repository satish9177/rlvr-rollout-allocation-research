# Local Linux inference on the RTX 5050

December 4, 2026. Baseline `e478e95ef7ebb4e66ddcf3b85f5a11d53fd51502`. This is a bounded infrastructure check with the pinned Qwen3-0.6B snapshot. It carries no throughput or training qualification. Both Phase 3 cloud comparisons remain paused.

**Local validation passed.** WSL2 executed PyTorch and Triton CUDA kernels on the RTX 5050. Hugging Face FP32 and pinned vLLM 0.11.0 FP16 published eight-token results. Both compiled vLLM processes completed, with all 29 artifact lookups hitting on the second process. No alternate inference stack was installed.

## Environment

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8,151 MiB reported, compute capability 12.0 (`sm_120`) |
| Driver | Windows NVIDIA 592.82, exposed inside WSL2 through `/usr/lib/wsl/lib/libcuda.so.1`. WSL's `nvidia-smi` reported driver API support through CUDA 13.1. The environment uses CUDA 12.8 wheels. |
| Linux | Ubuntu 26.04.1 LTS, kernel `6.18.58.1-microsoft-standard-WSL2`, approximately 17 GiB of RAM visible to the guest before testing |
| Isolation | An independent Python 3.12.16 venv below `$HOME/phase3-local-vllm-0110-cu128`. The venv, staged weights, mirrored diagnostic source, compiler files, temp files and caches use native ext4. |
| Model | Qwen/Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca`. All seven staged files are checked against the pinned SHA-256 manifest. |

The WSL bridge exposes the Windows driver. The NVIDIA CUDA API version displayed by `nvidia-smi` is a driver capability. PyTorch reports its own compiled CUDA runtime separately. The pinned vLLM wheel is documented for Linux and built using CUDA 12.8. The pinned package declares PyTorch 2.8.0, and the CUDA 12.8 PyTorch wheel here is selected explicitly. [NVIDIA WSL CUDA guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) · [vLLM 0.11.0 installation docs](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html) · [vLLM 0.11.0 CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.11.0/requirements/cuda.txt)

## Installation and staging

Run below from the repository root inside Ubuntu WSL2. The existing Windows CUDA venv is outside this setup. The first multi-index resolution selected an NVIDIA-hosted NVRTC wheel that stalled on `pypi.nvidia.com`. The official PyPI endpoint exposed the same NVRTC package and version. The command below selects the official PyTorch CUDA wheels by direct URL and resolves other packages on PyPI, reusing one venv and cache. For a repeat of the same resolved package set, add `-c` with the saved requirements receipt after reviewing any local paths.

```bash
set -euo pipefail
P="$PWD/research/rollout-infra-v2/phase3"
export LOCAL_WSL_ROOT="$HOME/phase3-local-vllm-0110-cu128"
ROOT="$LOCAL_WSL_ROOT"
UV="$HOME/.local/bin/uv"
export UV_CACHE_DIR="$ROOT/cache/uv" UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=90 UV_CONCURRENT_DOWNLOADS=6
mkdir -p "$ROOT/logs" "$UV_CACHE_DIR"
[[ -x "$ROOT/venv/bin/python" ]] || "$UV" venv --offline --python 3.12.16 "$ROOT/venv"
BASE=https://download.pytorch.org/whl/cu128
SUFFIX=cp312-cp312-manylinux_2_28_x86_64.whl
timeout --signal=TERM --kill-after=10s 900s "$UV" pip install --python "$ROOT/venv/bin/python" \
  --default-index https://pypi.org/simple -r "$P/requirements-vllm-v1.txt" \
  "torch @ $BASE/torch-2.8.0%2Bcu128-$SUFFIX" \
  "torchvision @ $BASE/torchvision-0.23.0%2Bcu128-$SUFFIX" \
  "torchaudio @ $BASE/torchaudio-2.8.0%2Bcu128-$SUFFIX"
"$UV" pip check --python "$ROOT/venv/bin/python"
"$UV" pip freeze --python "$ROOT/venv/bin/python" > "$ROOT/logs/resolved-requirements.txt"

# Set SOURCE to the existing local snapshot, for example the Windows Phase 1B copy under /mnt/c.
python3 -u -B "$P/startup_diagnostic.py" stage --model "$SOURCE" \
  --destination "$ROOT/qwen3-0.6b" --out "$ROOT/logs/stage"

# On a WSL guest without C/C++ development tools.
bash "$P/stage_local_wsl_compiler.sh"
```

The minimal Ubuntu guest had no GCC, G++, Clang, or libc development headers. Triton 3.4.0 builds a host launcher through `CC` and links against the bridged CUDA library. The local staging script verifies development packages from signed APT metadata, then extracts them into the isolated Linux root. It can source the same verified bytes from the official Launchpad primary archive when an installed distribution's APT metadata refers to superseded files. The launcher selects that local compiler when it is present. [Triton 3.4.0 build code](https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/runtime/build.py) · [Triton 3.4.0 CUDA driver](https://github.com/triton-lang/triton/blob/v3.4.0/third_party/nvidia/backend/driver.py)

The direct-wheel install also reached its 900-second transport limit. Nine large PyPI wheels were then completed as resumable ranges and checked against authoritative PyPI SHA-256 values. The same venv first passed a 43-package Torch and Transformers check and later a 158-package vLLM check. The verified files and downloaded packages remain cached under the native root. The extracted GCC/G++ 15.2.0 compiled and linked both C and C++ probes without a system package installation. [Transport and package receipts](phase3/local_wsl_evidence/setup/) · [Verified wheel URLs and hashes](phase3/local_wsl_evidence/setup/wheelhouse-plan.json) · [Final dependency receipt](phase3/local_wsl_evidence/setup/resolved-requirements.txt)

For a slow connection, the wheelhouse manifest lists the exact URLs, byte counts and SHA-256 values. After staging those files beneath `$ROOT/cache/verified-wheels`, reuse the saved resolver input from the repository and supply explicit local wheel paths. This keeps any remaining dependencies pinned and uses the same venv.

```bash
E="$P/local_wsl_evidence/setup"
wheels=("$ROOT/cache/verified-wheels/"*.whl)
"$UV" pip install --python "$ROOT/venv/bin/python" --default-index https://pypi.org/simple \
  -r "$E/planned-requirements.txt" "${wheels[@]}"
"$UV" pip check --python "$ROOT/venv/bin/python"
```

## CUDA and Hugging Face validation

- **Device execution passed.** PyTorch 2.8.0+cu128 lists `sm_120`. Its WSL CUDA kernel returned all 128 expected values. Triton 3.4.0 selected NVIDIA target `cuda:120`, warp size 32, and its compiled vector-add kernel returned all 128 expected values. CUDA enumeration and initialization in the kernel probe took 3.104 s. The first Triton launch and readback took 0.687 s. The probe published at 7.337 s within Python. [Kernel receipt](phase3/local_wsl_evidence/kernel-first/smoke/result.json) · [Kernel journal and compiler output](phase3/local_wsl_evidence/kernel-first/)
- **Hugging Face FP32 passed.** First generation took 0.718 s after 5.305 s of weight loading and 0.696 s of GPU transfer. The durable eight-token result published at 18.618 s. The initial board sampler had a malformed argument, so a separate eight-token run collected valid memory samples. Both runs had PyTorch peaks of 2,398,286,336 bytes allocated and 2,411,724,800 bytes reserved. The corrected repeat reached 2,410 MiB on the board's sampled used-memory counter. [Original HF result and telemetry error](phase3/local_wsl_evidence/hf-fp32/) · [HF run with board samples](phase3/local_wsl_evidence/hf-fp32-board/)

## vLLM eager validation

**Pinned vLLM FP16 eager passed.** vLLM selected its default Flash Attention backend and published eight tokens with `CUDAGraphMode.NONE`. Import took 6.607 s, worker-hook imports 3.425 s, engine construction 20.623 s including 2.617 s inside weight loading, and the first request 67.832 s. Publication completed 102.526 s after Python entry. PyTorch peaked at 4,683,021,312 bytes allocated and 4,747,952,128 bytes reserved. Sampled board used-memory peaked at 4,650 MiB. The slow first request occurred after the engine constructor returned. The journal cannot attribute that interval to a specific kernel or driver operation. [Eager journal, console, memory and result](phase3/local_wsl_evidence/vllm-eager/)

vLLM detected WSL and disabled pinned host memory. It warned that optional FlashInfer was absent. The bounded greedy request completed through the default attention path in this environment. Host CUDA API visibility, a Triton pass and successful vLLM inference establish compatibility for the tested combination. This does not cover quantized models, different attention backends or other GPU sizes.

## Compiled execution and cache reuse

| Timing or measurement | First compiled process | Repeated compiled process |
| --- | ---: | ---: |
| Checkpoint hash time, sum of seven files | 1.600 s | 0.887 s |
| Torch and vLLM imports plus worker-hook imports | 11.454 s | 7.016 s |
| Engine construction | 94.481 s | 17.227 s |
| Weight load inside construction | 1.930 s | 1.737 s |
| Inductor compile calls, summed | 16.382 s across 29 calls | No calls |
| Compile-or-cache calls, summed | 16.606 s | 1.320 s |
| vLLM compiler cache hits | 0 of 29 | 29 of 29 |
| CUDA graph capture | 44.049 s | 1.048 s |
| First eight-token request | 24.042 s | 0.083 s |
| Two eight-token warm-engine requests | 0.059 s, 0.067 s | 0.064 s, 0.064 s |
| Time from Python entry to durable publication | 133.038 s | 26.478 s |
| Peak PyTorch allocated / reserved | 4,443 / 4,574 MiB | 4,482 / 4,574 MiB |
| Sampled board used-memory peak | 4,706 MiB | 4,704 MiB |

The first process started with empty diagnostic compilation caches and created 327 listed cache files. The repeated process resumed from an identical file inventory, loaded all 29 graph artifacts and left the inventory unchanged. The engine reported `FULL_AND_PIECEWISE` in both processes and captured process-specific CUDA graphs in each. The shorter second capture cannot be assigned entirely to the vLLM compiler cache because Triton, CUDA driver and OS caches were also warm. Nested startup spans overlap. The broader vLLM Torch compile monitor reported 25.23 s on the first process and 4.40 s on the repeat, which includes work outside the individually timed Inductor compile calls. Board peaks are one-second samples of the WSL driver counter and may miss shorter peaks. [First compiled run](phase3/local_wsl_evidence/vllm-compiled-first/) · [Repeated compiled run](phase3/local_wsl_evidence/vllm-compiled-repeat/) · [Machine-readable measurements](phase3/local_wsl_evidence/measured-runs.jsonl)

All three vLLM processes and both HF processes exited successfully. The kernel probe and original HF run preserved the board sampler's argument error, while the HF repeat and all vLLM runs recorded valid sample streams. All 25 CPU contract tests passed on Windows and WSL2. The Windows CUDA environment and historical acceptance gates were preserved.

## Bounded local commands

The wrapper locks the local GPU lane, rejects mounted Windows paths for the runtime and checkpoint, samples board memory once per second, and gives every run a fresh output directory. It saves the Python startup journals, environment and generation results, console, board samples, and compiler-cache inventories separately. The vLLM settings are FP16, context 128, one sequence, chunked prefill, prefix caching off, and a 0.55 GPU memory fraction. Hugging Face uses FP32 for the independent smoke.

```bash
bash "$P/run_local_wsl_smoke.sh" kernel kernel-first
bash "$P/run_local_wsl_smoke.sh" hf hf-fp32
bash "$P/run_local_wsl_smoke.sh" eager vllm-eager

# Only after the pinned eager result passes. Both compiled processes share one native cache.
export LOCAL_EAGER_RUN=vllm-eager
bash "$P/run_local_wsl_smoke.sh" compiled vllm-compiled-first
bash "$P/run_local_wsl_smoke.sh" compiled vllm-compiled-repeat
```

Compiled mode requests two further eight-token generations from the same engine. Each process reports the first request and both warm requests separately. Cache inventories and compiler lookup hit fields distinguish persisted compilation artifacts from process-specific CUDA graph capture.

## Recommended local configurations

- Use the existing ext4 environment with Qwen3-0.6B in HF FP32 for a quick CUDA and checkpoint sanity check. It left substantial headroom on the 8 GB card and exercised real generation independent of vLLM.
- Use pinned vLLM FP16 eager with one sequence, context 128, 0.55 memory fraction, and default Flash Attention to debug vLLM while leaving Torch compilation and CUDA graphs out of the test. Allow for a long cold first request even after the constructor has returned.
- Use the same vLLM settings with compiled mode and a persistent native cache for repeated local integration checks. Keep an engine alive when issuing several checks. A fresh process still performs engine setup and graph capture, even when every compiler lookup hits. These settings were validated for the 0.6B eight-token smoke. Longer requests, larger batches, other models and training remain outside this validation.
