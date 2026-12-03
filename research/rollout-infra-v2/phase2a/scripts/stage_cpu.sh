#!/usr/bin/env bash
# CPU-only staging of the three engine environments and the pinned checkpoints/workloads (Qualia run).
set -euo pipefail
export BASE="${BASE:?set BASE}"
REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"
export P="$REPO/research/rollout-infra-v2/phase2a"
mkdir -p "$BASE/tmp"; export TMPDIR="$BASE/tmp" PIP_NO_CACHE_DIR=1
mkdir -p "$BASE/venvs" "$BASE/inputs" "$BASE/results" "$BASE/logs"
git -C "$REPO" rev-parse HEAD | tee "$BASE/logs/phase2a-commit.txt"
(bash "$P/scripts/setup_env.sh" hf "$BASE/venvs/hf" > "$BASE/logs/setup-hf.log" 2>&1 && echo HF_OK)
(bash "$P/scripts/setup_env.sh" vllm "$BASE/venvs/vllm" > "$BASE/logs/setup-vllm.log" 2>&1 && echo VLLM_OK)
(bash "$P/scripts/setup_env.sh" sglang "$BASE/venvs/sglang" > "$BASE/logs/setup-sglang.log" 2>&1 && echo SGLANG_OK)
"$BASE/venvs/hf/bin/python" "$P/prepare_inputs.py" --model-key primary --model-dir "$BASE/inputs/primary" --download --out "$BASE/inputs/primary-workload.json"
"$BASE/venvs/hf/bin/python" "$P/prepare_inputs.py" --model-key control --model-dir "$BASE/inputs/control" --download --out "$BASE/inputs/control-workload.json"
echo STAGING_DONE
