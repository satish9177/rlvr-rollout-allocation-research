#!/usr/bin/env bash
# Phase 7C on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time:
#   CPU tests -> for each of six seeds: serial fixed4, then batched fixed4 (24 qualified updates within 96 groups)
#   -> held-out evaluation of the control and all twelve v24 endpoints with the serial evaluator -> analysis.
# The held-out bank is read only by the evaluation step, after every training process has exited.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID
set -uo pipefail
archive=$1 run=$2
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase7c-runs/$run
mkdir -p "$root/phase7c-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
workload=(--workload "$src/phase7c/workload_c_v2_heldout3.json")
admission=(--admission-workload "$src/phase5d/workload_c_v2.json"
           --calibration "$src/phase5d/evidence/phase5d-local-001/d-confirm/calibration")
seeds=(84121 84143 84163 91578 38882 10138)
smi=/usr/lib/wsl/lib/nvidia-smi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$runs/board-start.csv"
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=500 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
step() {
    # step NAME ALLOWED_EXIT_CODES COMMAND...: stop the campaign on any other exit code.
    local name=$1 allowed=$2
    shift 2
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s 5400 "$@" > "$runs/$name.console.log" 2>&1
    local status=$?
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    if [[ " $allowed " != *" $status "* ]]; then
        printf 'STOPPED at %s (exit %s)\n' "$name" "$status" >> "$runs/campaign.txt"
        exit "$status"
    fi
}
train() {
    local name=$1 seed=$2
    shift 2
    step "$name" 0 "$py" -u -B "$src/phase5c/run.py" train --allocation fixed4 --seed "$seed" --max-updates 24 \
        --max-groups 96 "${workload[@]}" "${admission[@]}" --model "$model" --base-fingerprint --out "$runs/$name" "$@"
}
analyze() {
    step analyze "0 47 48" env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase7c/analyze.py" "$runs" \
        --bank "$src/phase7c/bank_c_v2_heldout3.json" --archives "$src/phase6b/evidence/phase6b-local-001/fixed4" \
        --out "$runs/phase7c.json"
}
step tests 0 env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase7c/test_phase7c.py"
for seed in "${seeds[@]}"; do
    train "serial-$seed" "$seed"
    train "batched-$seed" "$seed" --rollout-backend batched
done
# Endpoints are fixed in advance (v24 of every run). Evaluation runs only if all twelve runs reached v24;
# otherwise the training-only analysis records the blocker.
entries=() missing=0
for seed in "${seeds[@]}"; do
    for arm in serial batched; do
        "$py" -c "import json,sys; sys.exit(json.load(open('$runs/$arm-$seed/result.json'))['status'] != 'update_target_reached')" \
            || missing=1
        entries+=("{\"name\": \"$arm-$seed\", \"dir\": \"$runs/$arm-$seed\", \"versions\": [24]}")
    done
done
if (( missing )); then
    printf 'SKIPPED evaluate: a run did not reach v24\n' >> "$runs/campaign.txt"
    analyze
    exit 0
fi
( IFS=,; printf '{"purpose": "Phase 7C held-out evaluation: control plus every v24 endpoint", "runs": [%s]}\n' \
    "${entries[*]}" ) > "$runs/eval-targets.json"
step evaluate 0 "$py" -u -B "$src/phase5c/run.py" evaluate-targets "${workload[@]}" --targets "$runs/eval-targets.json" \
    --model "$model" --out "$runs/evaluate"
analyze
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
