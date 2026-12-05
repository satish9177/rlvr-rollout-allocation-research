#!/usr/bin/env bash
# Phase 7B on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time:
#   CPU tests -> fresh serial fixed4 control (seed 84121, 24 updates) -> batched fixed4 (same command + backend)
#   -> development-only evaluation-integration smoke (serial, batched) -> analysis.
# No held-out data is read: the smoke workload's held_out slot holds development items only.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID
set -uo pipefail
archive=$1 run=$2
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase7b-runs/$run
mkdir -p "$root/phase7b-runs"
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
archived=$src/phase6b/evidence/phase6b-local-001/fixed4/train-84121
smi=/usr/lib/wsl/lib/nvidia-smi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$runs/board-start.csv"
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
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
    local name=$1
    shift
    step "$name" 0 "$py" -u -B "$src/phase5c/run.py" train --allocation fixed4 --seed 84121 --max-updates 24 \
        --max-groups 96 "${workload[@]}" "${admission[@]}" --model "$model" --base-fingerprint --out "$runs/$name" "$@"
}
step tests 0 env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase7b/test_phase7b.py"
train serial
train batched --rollout-backend batched
cat > "$runs/eval-targets.json" <<EOF
{"purpose": "Phase 7B evaluation-integration smoke on development prompts only",
 "runs": [{"name": "serial-84121", "dir": "$runs/serial", "versions": [24]},
          {"name": "batched-84121", "dir": "$runs/batched", "versions": [24]}]}
EOF
smoke=(--workload "$src/phase7b/workload_eval_smoke.json" --targets "$runs/eval-targets.json" --model "$model")
step eval-serial 0 "$py" -u -B "$src/phase5c/run.py" evaluate-targets "${smoke[@]}" --out "$runs/eval-serial"
step eval-batched 0 "$py" -u -B "$src/phase5c/run.py" evaluate-targets "${smoke[@]}" --out "$runs/eval-batched" \
    --rollout-backend batched
# Exit 47 records a failed gate; the analysis is still written.
step analyze "0 47" env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase7b/analyze.py" "$runs" --archive "$archived" \
    --archive-timing "$src/phase7a/evidence/archive_timing.json" \
    --phase7a-decision "$src/phase7a/evidence/phase7a-local-001/decision.json" \
    --smoke-bank "$src/phase7b/bank_eval_smoke.json" --heldout-bank "$src/phase6a/bank_c_v2_heldout2.json" \
    --out "$runs/phase7b.json"
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
