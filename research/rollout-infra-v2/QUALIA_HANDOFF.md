# Qualia handoff for Phase 2A

Run the frozen offline inference and numerical verification framework on Linux. The [Phase 2A protocol](PHASE_02A_PROTOCOL.md) defines the workloads and decisions. The [Phase 1B report](PHASE_01B_CUDA_REPORT.md) and its raw BF16 NO-GO evidence remain the reference.

## Host and cost requirements

- Assign one dedicated NVIDIA A100 80 GB per lane. Match the GPU variant, driver, power and clocks, Linux kernel, CPU model, and CPU affinity across the three performance hosts. Use Linux x86_64 with Python 3.11, CUDA 12.8-compatible NVIDIA driver and development toolkit, `nvcc`, a C++ compiler, Ninja, GNU `timeout`, and `nvidia-smi`. Plan for at least 12 vCPUs, 64 GiB host RAM, and 45 GiB writable disk per engine environment. The Linux CUDA 12.8 GA driver reference is 570.26 or later. [NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html).
- Stage the pinned environments, checkpoints, and workload with CPU resources or warm storage where available. Confirm each live GPU rate, billable setup time, remaining balance, and expiry before checkout. The planning balance provided for December 3, 2026 was $50. Treat the $20 allocation expected December 4 as pending until Qualia shows it. [Qualia pricing](https://quadrillion.ai/pricing).
- Reserve at most 75 active minutes per independent lane, including startup and shutdown, and 15 minutes for the dependent audit. The Python runs have 60-minute lane limits and a 10-minute audit limit. Four lanes plus audit give a planning envelope of 5.25 GPU-hours, about $15.07 at the historical $2.87/hour A100 rate. Confirm the current quote and target a $25 Phase 2A cap with overage disabled. If the current quote exceeds the cap, resolve the budget before starting. Time out and release each machine when its artifacts are saved. [Historical A100 offer and billing notes](../compute-policy.md).

## Freeze source and stage inputs

Run the first checkout on a staging host. Record the printed commit and use that exact commit on every GPU host. The sparse paths include the frozen manifest and verifier plus the Version 2 code.

```bash
set -euo pipefail
export BASE="$(pwd)/qualia-phase2a"
mkdir -p "$BASE"
git clone --filter=blob:none --no-checkout --branch research/v2-rollout-infra \
  https://github.com/satish9177/rlvr-rollout-allocation-research.git "$BASE/repo"
cd "$BASE/repo"
git sparse-checkout set --no-cone '/research/rollout-infra-v2/' \
  '/research/sara-grpo-training/grpo_core.py' '/research/sara-grpo-training/manifest.json' \
  '/research/experiments/verifier.py'
export PHASE2A_COMMIT="$(git rev-parse origin/research/v2-rollout-infra)"
git switch --detach "$PHASE2A_COMMIT"
git rev-parse HEAD

export P="$BASE/repo/research/rollout-infra-v2/phase2a"
mkdir -p "$BASE/venvs" "$BASE/inputs" "$BASE/results" "$BASE/logs"
bash "$P/scripts/setup_env.sh" hf "$BASE/venvs/hf" 2>&1 | tee "$BASE/logs/setup-hf.log"
"$BASE/venvs/hf/bin/python" "$P/prepare_inputs.py" --model-key primary \
  --model-dir "$BASE/inputs/primary" --download --out "$BASE/inputs/primary-workload.json"
"$BASE/venvs/hf/bin/python" "$P/prepare_inputs.py" --model-key control \
  --model-dir "$BASE/inputs/control" --download --out "$BASE/inputs/control-workload.json"
```

Share or copy the verified `inputs/` directory. Stage the other two environments independently as needed. Keep a separate virtual environment for each engine. A virtual environment staged on shared storage must be mounted at the absolute path used to create it. Save the setup logs and `phase2a.freeze.txt`.

```bash
bash "$P/scripts/setup_env.sh" vllm "$BASE/venvs/vllm" 2>&1 | tee "$BASE/logs/setup-vllm.log"
bash "$P/scripts/setup_env.sh" sglang "$BASE/venvs/sglang" 2>&1 | tee "$BASE/logs/setup-sglang.log"
```

The direct manifests use PyTorch 2.8.0, Transformers 4.57.1, the same tokenizer library, vLLM 0.11.0, and SGLang 0.5.3.post3. FlashInfer 0.4.0 is published as a source distribution. The first Linux smoke on each provisioned host validates kernel startup and runtime package compatibility. [vLLM installation](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html), [SGLang installation for the pinned release](https://github.com/sgl-project/sglang/blob/v0.5.3.post3/docs/get_started/install.md).

For a repeat, install from the matching saved `phase2a.freeze.txt` in a fresh Python 3.11 virtual environment and run `python -m pip check` before the smoke. The freeze file records the transitive packages selected at staging.

## Run four independent GPU lanes

On each host, set `BASE` and `P` to its staged paths, check out the recorded `PHASE2A_COMMIT`, and set `GPU` to the assigned device's NVIDIA-SMI index or UUID. For a host exposing one GPU, `GPU=0` is the usual choice. Execute **one lane command per host**. Each lane uses a new output directory and checks the assigned hardware and clean source checkout. The throughput lanes run the smoke profile before their full profiles.

```bash
cd "$BASE/repo"
git switch --detach "$PHASE2A_COMMIT"
export P="$BASE/repo/research/rollout-infra-v2/phase2a"
export GPU=0  # Replace with the assigned UUID on a multi-GPU host.
```

```bash
# Host 1
bash "$P/scripts/run_benchmark.sh" hf "$BASE/venvs/hf/bin/python" \
  "$BASE/inputs/primary" "$BASE/inputs/primary-workload.json" "$BASE/results/hf" "$GPU"

# Host 2
bash "$P/scripts/run_benchmark.sh" vllm "$BASE/venvs/vllm/bin/python" \
  "$BASE/inputs/primary" "$BASE/inputs/primary-workload.json" "$BASE/results/vllm" "$GPU"

# Host 3
bash "$P/scripts/run_benchmark.sh" sglang "$BASE/venvs/sglang/bin/python" \
  "$BASE/inputs/primary" "$BASE/inputs/primary-workload.json" "$BASE/results/sglang" "$GPU"

# Host 4
bash "$P/scripts/run_numerics.sh" "$BASE/venvs/hf/bin/python" \
  "$BASE/inputs" "$BASE/results/numerics" "$GPU"
```

## Collect, compare, and score

Copy the three completed throughput job directories to one place. Keep their recorded relative directory structures. On CPU, validate comparability and calculate paired speedups.

```bash
"$BASE/venvs/hf/bin/python" "$P/compare.py" \
  --hf "$BASE/results/hf" --vllm "$BASE/results/vllm" --sglang "$BASE/results/sglang" \
  --out "$BASE/results/comparison.json"
```

Run the dependent Hugging Face score audit after collecting the three small `full/selected_logprobs.json` files. Allow up to ten minutes for the audit on a briefly assigned HF GPU. It reports selected-token agreement for each backend and retains failed numerical gates.

```bash
bash "$P/scripts/run_backend_audit.sh" "$BASE/venvs/hf/bin/python" \
  "$BASE/inputs/primary" "$BASE/inputs/primary-workload.json" "$BASE/results/backend-audit" "$GPU" \
  "$BASE/results/hf" "$BASE/results/vllm" "$BASE/results/sglang"
```

## Artifacts and failure handling

| Lane | Return these artifacts |
| --- | --- |
| All GPU jobs | `hardware.json`, `hardware-check.log`, `pip-check.txt`, `pip-freeze.txt`, `job_exit.json`, console logs, and telemetry CSVs and stderr |
| Throughput | Both `smoke/` and `full/`, including `config.json`, `status.json`, `batches.jsonl`, `requests.jsonl`, `summary.json`, and `selected_logprobs.json` |
| Numerical matrix | `cases/summary.json` and each case's `command.json`, `console.log`, `outcome.json`, `preflight.json`, and `cuda.json` when present |
| Post-processing | `comparison.json` and `backend-audit/backend_scores.json`, with its job metadata and logs |

Keep setup logs, the shared workload packet, and the frozen commit ID. Job-local `cache/` directories and model weights are staging assets. They can stay on the staging storage while returning the result files.

- If setup, a kernel, or the smoke suite fails, stop that lane. Keep its setup log, console, `status.json`, telemetry, and `job_exit.json` where present. An install or runtime failure leaves a missing lane for the comparison. Any backend, kernel, or package change gets a new labeled protocol and fresh job directory.
- `no_go` is a completed numerical case with a failed gate. Continue the remaining precision cases. The numerical runner stops on infrastructure failures or a timeout. A pre-update failure stops that case before an optimizer step. Retain the score rows and thresholds exactly as recorded.
- On a lane timeout, GNU `timeout` sends termination and escalates after 20 seconds. Check for remaining processes on the assigned GPU, archive partial rows and logs, and release the machine. A repeat requires a fresh job directory and a budget check.
- Treat a performance candidate as eligible for further evaluation under the protocol. Use the numerical evidence to decide future rollout use. Full GRPO and Phase 2B require a separate decision.

## Local verification handed off

On Windows, Hugging Face completed the pinned 0.6B smoke on CPU FP32 and CUDA BF16. Each run retained the measured rows, selected-token score capture, and status. The CUDA BF16 smoke produced valid completions and reproduced score disagreement in the separate training-forward audit, with maximum absolute error 0.116370. CUDA numerical results on the local RTX 5050 are below. [Local receipts and tests](phase2a/local_evidence/).

| 0.6B local CUDA case | Pre-update max / mean error | Post-update max error | Gate |
| --- | ---: | ---: | --- |
| BF16 default | 0.240865 / 0.020938 | Unreached | NO-GO |
| FP16 default | 0.021937 / 0.003213 | 0.025865 | Pass |
| FP16 singleton | 0.022097 / 0.002755 | 0.015269 | Pass |
| FP16 no cache | 0.021937 / 0.003282 | 0.029967 | Pass |
| FP32 default | 3.8385e-05 / 4.9219e-06 | 3.7670e-05 | Pass |

The 11 Phase 2A tests cover frozen inputs, adapter API contracts, EOS, reward grouping, request timing, audit alignment, hardware matching, pairing, and matrix decisions. The Phase 1 regression tests and Bash syntax checks also passed. A Bash fixture exercised smoke followed by full execution and confirmed that a failed smoke stops its lane. Published package metadata and the tagged engine signatures were checked. The vLLM and SGLang adapter interfaces were tested with pinned API-shaped substitutes. Their native Linux GPU smoke suites are the first cloud acceptance checks. Cross-engine throughput and the full numerical matrix are pending Qualia execution.
