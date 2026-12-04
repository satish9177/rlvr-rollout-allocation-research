#!/usr/bin/env bash
# Phase 5D gated local campaign on the RTX 5050 (Ubuntu WSL2) from a Git-verified LF source archive.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID
# Order: confirm -> qualify -> pilot (+gate) -> seeds 84121 (resume), 84143, 84163 sequentially -> evaluate.
set -uo pipefail
archive=$1 run=$2
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase5d-runs/$run
mkdir -p "$root/phase5d-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
here=$out/src/research/rollout-infra-v2/phase5c
runs=$out/runs
mkdir -p "$runs"
export PYTHON=$py PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
smi=/usr/lib/wsl/lib/nvidia-smi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$runs/board-start.csv"
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=2000 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
step() {
    printf '%s start %s\n' "$*" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    bash "$here/jobs.sh" "$1" "$runs" "$model" "${@:2}" > /dev/null 2>&1
    local status=$?
    printf '%s exit=%s %s\n' "$*" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    if [[ $status != 0 ]]; then
        printf 'STOPPED at %s (exit %s)\n' "$*" "$status" >> "$runs/campaign.txt"
        exit "$status"
    fi
}
step confirm d
step qualify d
step pilot d
for seed in 84121 84143 84163; do
    step seed d "$seed"
done
step evaluate d
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
