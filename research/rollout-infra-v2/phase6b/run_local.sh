#!/usr/bin/env bash
# Phase 6B gated three-arm experiment on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID PHASE5D_EVIDENCE_DIR
set -uo pipefail
archive=$1 run=$2 phase5d=$3
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase6b-runs/$run
mkdir -p "$root/phase6b-runs"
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
smi=/usr/lib/wsl/lib/nvidia-smi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$runs/board-start.csv"
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=2000 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
step() {
    local name=$1
    shift
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s 5400 "$@" > "$runs/$name.console.log" 2>&1
    local status=$?
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    if [[ $status != 0 ]]; then
        printf 'STOPPED at %s (exit %s)\n' "$name" "$status" >> "$runs/campaign.txt"
        exit "$status"
    fi
}
train() {
    local arm=$1 seed=$2
    mkdir -p "$runs/$arm"
    step "$arm-$seed" "$py" -u -B "$src/phase5c/run.py" train --allocation "$arm" --seed "$seed" --max-updates 24 \
        --max-groups 96 "${workload[@]}" "${admission[@]}" --model "$model" --out "$runs/$arm/train-$seed"
}
for seed in 84121 84143 84163; do train fixed4 "$seed"; done
step reproduction "$py" -B "$src/phase6b/reproduce_check.py" "$runs" "$phase5d" --out "$runs/reproduction.json"
for arm in until_mixed cellskip3; do
    for seed in 84121 84143 84163; do train "$arm" "$seed"; done
done
step endpoints "$py" -B "$src/phase6b/endpoints.py" "$runs" --out "$runs/targets.json"
step evaluate "$py" -u -B "$src/phase5c/run.py" evaluate-targets "${workload[@]}" --targets "$runs/targets.json" \
    --model "$model" --out "$runs/evaluate"
step analyze "$py" -B "$src/phase6b/analyze.py" "$runs" --evaluation "$runs/evaluate" --targets "$runs/targets.json" \
    --replay "$src/phase6a/replay_results.json" --out "$runs/analysis.json"
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
