# Phase 3 failure root cause investigation

December 4, 2026. Baseline `e6c23cbc50a74222c57abcd540a1108b301bb473`.

**Keep both cloud comparisons paused.** The cap timeout is bounded to the pre-identity path. The cache timeout reached the first engine initialization path, after an unusually long worker preflight. Neither receipt records a decode from the failed attempt. The laptop completed a separate Hugging Face CUDA smoke from Python entry through durable result publication. The pinned vLLM startup path remains unverified on current hardware.

## Where the failed runs stopped

| Attempt | Last durable evidence | What the evidence establishes |
| --- | --- | --- |
| Earlier cap prelaunch check | Qualia recorded a guard comparing the packet's raw bytes to a canonical-JSON digest. | That invocation stopped before the runner. The digest schemes differ even for semantically identical JSON. This is a separate failure from the 540-second timeout. |
| Batched cap, 540 s, exit 124 | Launcher start and finish only. The attempt JSON says `started` and is timestamped roughly 13 s after launcher start. There is no retained cap environment identity, smoke result or committed wave. | The last recorded checkpoint precedes full model verification, tokenizer staging replay and runtime identification. The receipts do not distinguish which step blocked or whether identity publication itself stalled. Nothing establishes that vLLM was imported or began generation. |
| Cache smoke, 520 s, exit 124 | The controller published environment identity after 44.616 s of preflight. The cache-off worker published its pre-engine receipt after 146.963 s of worker preflight. Board use was 808,976,384 bytes. No engine receipt or summary was saved. | Worker CUDA and environment checks returned. The next source step was `NativeBackend`, which includes importing vLLM and constructing the engine. The missing receipt leaves that interval, including its publication, unresolved. There is no valid smoke cell. The full cache run never started. |

Both launcher windows total 1,060 s, or $0.8451 at the recorded $2.87/h. The estimate excludes prior allocated work, provisioned idle and shutdown. [Execution report](phase3/PHASE_03_EXECUTION_REPORT.md) · [Raw launcher ledger](phase3/results/partial-run-ledger.json) · [Cap attempt receipt](phase3/results/cap-vllm-v1-a100/attempt-20261204T065239042821Z.json) · [Cache controller receipt](phase3/results/cache-trace-ops-v1-smoke/configuration.json) · [Cache worker receipt](phase3/results/cache-trace-ops-v1-smoke/startup-20261203-cache0.json)

An older Phase 2B A100 cache retry emitted detailed engine logs. Safetensors loading took **3.52 s**, Torch compilation **65.95 s**, and CUDA graph capture **4 s**. The engine reported **86.66 s** for profiling, KV setup and warmup. These figures overlap and belong to that older attempt. They make compilation a credible startup cost to trace in the new worker. They cannot explain the cap's pre-identity interval or assign the newer cache timeout to compilation. [Older engine log](phase2b/results/cache-trace-nvml-retry/cache-trace-nvml-retry.log)

## What ran before identity at the baseline

| Process | Operations in source order |
| --- | --- |
| Shell launcher | Resolve script directory, validate wall limit/backend/Python/GPU UUID, create output parent and console receipt, print launcher start, then enter GNU timeout and spawn Python. Python loads the interpreter and application modules before argument handling. |
| Cap | Parse arguments and read/hash the frozen manifest. Set offline/CUDA/vLLM environment, create output directory, check namespace, acquire the writer lock, atomically write the first attempt. List the model snapshot and SHA-256-read all nine files. Check tokenizer package versions, import Transformers and resolve `AutoTokenizer`, load it, render and tokenize seven prompts, read config and EOS, reconstruct the packet and compare it with CPU staging. Check runtime package pins, import and initialize NVML, query board identity, enumerate distributions and read metadata, snapshot runtime overrides, import PyTorch, check CUDA build and device count, initialize/query CUDA capability, build environment digest, hash the runner/helper/verifier sources, then read or atomically publish the cap identity. Each atomic publication includes file sync and, on Linux, directory sync. |
| Cache controller | Import the trace/benchmark/scheduling Python modules, parse arguments, load and hash the frozen trace, read the model spec, create the run directory, hash sources and write configuration without environment identity. Check the launch budget, list and hash the nine model files, check package pins, initialize/query NVML, enumerate packages and construct the environment fingerprint without PyTorch CUDA startup. Write the package inventory, resolve the startup reserve, then replace configuration with its environment identity. |
| Cache worker | Interpreter and module imports, parse worker args, reread the trace/model spec/controller configuration, recheck package pins and full distribution metadata, reinitialize/query NVML, import PyTorch, enumerate CUDA and query capability. Rebuild and compare environment fingerprints, choose trace groups, sample board memory, and publish worker startup. Next import and resolve vLLM and enter its constructor. A separate engine receipt is written only after the constructor returns. The worker does not rehash the checkpoint. |

The cap and cache controller each reread about 4.08 GB to verify the same pinned checkpoint already checked on CPU. Model loading then has to touch weight pages separately. The cap also repeated tokenizer import, initialization and rendering after CPU staging. Each fresh cache worker repeated package discovery and CUDA initialization. These are confirmed repetitions in the source. Their per-operation duration on the failed host is unknown.

## Instrumented path and safe staging

- The launcher prints the interpreter start and the journal location. Each Python process writes its own JSONL journal with UTC time, monotonic process time, stage, start/end/error, and measured seconds. Each event is printed and flushed before its journal write, with file sync and Linux directory sync for creation. This distinguishes progress from a stall in the receipt filesystem. A kill leaves the last begun stage in the journal even when no summary can be finalized.
- The runners now time model directory access and each file hash, required-version lookup, distribution discovery and metadata, NVML import/init/queries, PyTorch import and CUDA checks, and identity publication. The cache controller and worker have separate journals. The pinned in-process vLLM hooks bracket device/distributed setup, weight loading, memory profiling, KV allocation, compile cache lookup, Inductor compilation, warmup and CUDA graph capture. Hooks are restored before generation. Nested durations overlap. No steady-state cache trial executes startup hooks. [Pinned vLLM worker](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/worker/gpu_worker.py) · [Pinned compiler manager](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/compilation/backends.py)
- The cap runner now reads the CPU-rendered packet and checks the frozen **canonical** digest directly. That digest locks the exact prompt IDs, token IDs, per-request seeds, policy and snapshot hashes. Full runtime checkpoint verification still checks every file. Stage and CPU analysis still use the pinned tokenizer. Distribution inventory now reads each package's metadata once per process. Cache workers still independently verify the environment against the controller.
- `startup_diagnostic.py stage` copies only listed checkpoint files, hashing while reading the shared source once, syncing the destination and promoting a verified directory. On an actual job, use fast node-local storage for the snapshot, Linux environment and compiler cache where provisioning supports it. Default launch still rehashes the staged bytes. A receipt, path, size, mtime, file name or read-only permission by itself cannot replace the hash. An authenticated immutable image or authenticated, externally pinned fs-verity digests could remove a bulk preflight read on supported stores, after a separate validation of that trust chain. Plain SHA-256 and fs-verity digests are different formats. [Linux fs-verity documentation](https://www.kernel.org/doc/html/latest/filesystems/fsverity.html)

The existing cap and cache settings, acceptance checks, numerical gates, incomplete banks and retry artifacts are unchanged.

## Local measurements

**Windows CUDA, real model.** NVIDIA driver 592.82 reported the RTX 5050 Laptop GPU, 8,151 MiB and compute capability 12.0. The existing isolated Python 3.13.17 environment has PyTorch 2.8.0+cu128 with `sm_120` and Transformers 4.57.1. The diagnostic checked the seven pinned Qwen3-0.6B hashes, ran a CUDA kernel, loaded the FP32 model, generated eight tokens and read the published result back. Peak PyTorch allocation was 2,398,286,336 bytes (2.23 GiB). Publication was at **44.98 s** after entering Python. Package enumeration and metadata took 0.82 s, Torch import 9.06 s, CUDA enumeration/init/properties/first kernel about 0.80 s, Transformers import plus lazy class resolution 29.55 s, CPU weight loading and GPU transfer 1.95 s, and first generation 0.855 s. A separate, later `-X importtime` run took 5.78 s total, with 3.16 s cumulative in Torch and 2.08 s in Transformers. These are individual timings with uncontrolled OS caches. [CUDA journal](phase3/startup_evidence/windows-cuda-smoke.jsonl) · [Environment](phase3/startup_evidence/windows-cuda-environment.json) · [Result](phase3/startup_evidence/windows-cuda-result.json) · [Import profiler summary](phase3/startup_evidence/windows-importtime-summary.json)

| Read path | Snapshot | Verified passes | Read without hashing after verification |
| --- | --- | ---: | ---: |
| Windows NTFS staged copy | 1.7B, nine files | 2.90 s / 2.82 s | 1.35 s summed across files |
| WSL2 Windows 9p mount | 0.6B, seven files | 11.22 s / 10.63 s | 8.78 s summed across files |
| WSL2 native ext4 | Same 0.6B bytes | 1.06 s / 1.04 s | 0.25 s summed across files |

No page caches were dropped. The Windows 1.7B verified copy promoted in 5.21 s. The WSL2 0.6B verified copy from the mount to ext4 promoted in 11.49 s. These probes distinguish storage and digest work on the laptop. They do not measure Qualia's storage. [Windows stage](phase3/startup_evidence/windows-17b-stage.jsonl) · [Windows rehash](phase3/startup_evidence/windows-17b-verify.jsonl) · [WSL 9p](phase3/startup_evidence/wsl-mount-verify.jsonl) · [WSL stage](phase3/startup_evidence/wsl-native-stage.jsonl) · [WSL ext4](phase3/startup_evidence/wsl-native-verify.jsonl)

**WSL2 compatibility.** Ubuntu 26.04.1 on WSL2 kernel 6.18.58.1 saw the same GPU, driver and compute capability with the bridged `nvidia-smi`. System Python is 3.14.4 without pip, Torch or vLLM. The existing `uv` installation also has Python 3.12.16, which falls within vLLM 0.11.0's documented Linux range. WSL2 GPU visibility was verified. CUDA generation under Linux and the pinned vLLM compile/graph hooks were not exercised. Native Windows Hugging Face generation is the demonstrated local path. [vLLM 0.11.0 Linux/CUDA requirements](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html) · [NVIDIA WSL CUDA guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) · [Microsoft WSL file placement](https://learn.microsoft.com/en-us/windows/wsl/filesystems)

All 24 CPU tests passed on Windows and under WSL2. They include a real child-process kill with a retained unfinished-stage event, post-staging checkpoint tampering, and rejection of packet changes while accepting equivalent JSON formatting. The Bash wrapper passed a syntax check.

## Minimal future validation

Reproduce the laptop smoke from the repository root using the pre-existing Windows environment. Use a fresh output directory.

```powershell
$p = 'research/rollout-infra-v2/phase3/startup_diagnostic.py'
& ../cuda-phase1b/venv/Scripts/python.exe -u -B $p smoke `
  --model ../cuda-phase1b/qwen3-0.6b --out ../phase3-startup-local/windows-cuda-repeat `
  --device cuda --dtype float32 --tokens 8
```

On WSL2 or another Linux host with an isolated pinned environment, set `PY` to its Python executable, `MODEL` to the verified Qwen3-0.6B snapshot on native storage and `OUT` to a fresh durable path. Prefer the laptop for the first vLLM attempt. If an already-authorized GPU later becomes necessary, run this single request in a time-bounded slot. Capture the file-system type, environment placement, whether the compiler cache exists, external provisioned duration and the exit status. Run neither comparison.

```bash
set -euo pipefail
P="$PWD/research/rollout-infra-v2/phase3"
mkdir -p "$(dirname "$OUT")"
findmnt -T "$MODEL"
findmnt -T "$(dirname "$OUT")"
timeout --signal=TERM --kill-after=5s 120s "$PY" -u -B "$P/startup_diagnostic.py" smoke \
  --backend vllm --device cuda --dtype float16 --checkpoint 0.6b \
  --engine-mode eager --tokens 8 --model "$MODEL" --out "$OUT" 2>&1 | tee "${OUT}.log"
```

Accept only a successful exit, checkpoint and environment receipts, a durable `result.json` containing one to eight generated IDs, and matching start/end events through publication. If it stops, keep the journals and console and diagnose the last unfinished operation. Use `-X importtime` on a separate bounded process if imports dominate. Only if eager completes and compilation remains the open question, run one fresh eight-token diagnostic with `--engine-mode compiled` and the same time bound, recording cache state. This is a startup diagnostic with a separate version identifier. Even a complete 0.6B startup does not qualify the 1.7B comparison, throughput, or training.
