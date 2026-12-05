#!/usr/bin/env bash
# Phase 7A integration smoke of run.py --rollout-backend on training data only: two fixed4 updates of seed 84121
# with the default backend (must equal Phase 6B bit for bit) and with the batched backend (must pass every gate).
# Usage (WSL): bash integration_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID
set -uo pipefail
archive=$1 run=$2
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase7a-runs/$run
mkdir -p "$root/phase7a-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
workload=(--workload "$src/phase6a/workload_c_v2_heldout2.json")
admission=(--admission-workload "$src/phase5d/workload_c_v2.json"
           --calibration "$src/phase5d/evidence/phase5d-local-001/d-confirm/calibration")
step() {
    local name=$1
    shift
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s 1800 "$@" > "$runs/$name.console.log" 2>&1
    local status=$?
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    if [[ $status != 0 ]]; then
        printf 'STOPPED at %s (exit %s)\n' "$name" "$status" >> "$runs/campaign.txt"
        exit "$status"
    fi
}
train() {
    local name=$1
    shift
    step "$name" "$py" -u -B "$src/phase5c/run.py" train --allocation fixed4 --seed 84121 --max-updates 2 \
        --max-groups 96 "${workload[@]}" "${admission[@]}" --model "$model" --out "$runs/$name" "$@"
}
train serial
train batched --rollout-backend batched
step check "$py" -B "$src/phase7a/integration_check.py" --serial "$runs/serial" --batched "$runs/batched" \
    --archive "$src/phase6b/evidence/phase6b-local-001/fixed4/train-84121" --out "$runs/integration.json"
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
