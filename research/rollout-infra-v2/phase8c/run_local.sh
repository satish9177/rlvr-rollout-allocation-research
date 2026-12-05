#!/usr/bin/env bash
# Phase 8C on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time:
#   CPU tests -> environment check -> fresh eager batched fixed4 reference (seed 84143) -> environment check ->
#   CUDA-graph fixed4 candidate (seed 84143) -> receipt analysis (CPU). No held-out evaluation.
# smoke: CPU tests, then the graph backend on extension seed 91578 to v1, and a resumed process to v2
#        (checkpoint resume must capture fresh graph state); no analysis.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID [smoke]
set -uo pipefail
archive=$1 run=$2 mode=${3:-full}
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase8c-runs/$run
mkdir -p "$root/phase8c-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
workload=(--workload "$src/phase7c/workload_c_v2_heldout3.json")
admission=(--admission-workload "$src/phase5d/workload_c_v2.json"
           --calibration "$src/phase5d/evidence/phase5d-local-001/d-confirm/calibration")
smi=/usr/lib/wsl/lib/nvidia-smi
step() {
    # step NAME ALLOWED_EXIT_CODES COMMAND...: stop on any other exit code.
    local name=$1 allowed=$2
    shift 2
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s 1500 "$@" > "$runs/$name.console.log" 2>&1
    local status=$?
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    if [[ " $allowed " != *" $status "* ]]; then
        printf 'STOPPED at %s (exit %s)\n' "$name" "$status" >> "$runs/campaign.txt"
        exit "$status"
    fi
}
environment() {
    {
        echo "== $1 $(date -u +%FT%TZ)"
        echo "power online: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')"
        "$smi" --query-gpu=pstate,power.draw,enforced.power.limit,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used \
            --format=csv
        "$smi" --query-compute-apps=pid,process_name,used_memory --format=csv
        echo "load: $(cat /proc/loadavg)"
    } >> "$runs/environment.txt" 2>&1
    grep -q "power online: 1" <(tail -n 8 "$runs/environment.txt") || { echo "NOT ON AC at $1" >> "$runs/campaign.txt"; exit 5; }
}
train() {
    local name=$1 seed=$2
    shift 2
    step "$name" 0 env CUDA_VISIBLE_DEVICES=0 "$py" -u -B "$src/phase5c/run.py" train --allocation fixed4 --seed "$seed" \
        "${workload[@]}" "${admission[@]}" --model "$model" --base-fingerprint --out "$runs/$name" "$@"
}
"$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" \
    > "$runs/environment.txt" 2>&1
for t in phase8c/test_phase8c.py phase8b/test_phase8b.py phase7c/test_phase7c.py phase7a/test_phase7a.py; do
    step "tests-$(basename "$(dirname "$t")")" 0 env CUDA_VISIBLE_DEVICES= "$py" -B "$src/$t"
done
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu,pstate,power.draw,temperature.gpu \
    --format=csv,noheader,nounits --loop-ms=500 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
if [[ $mode == smoke ]]; then
    environment smoke
    train graph-91578 91578 --rollout-backend graph --max-updates 1 --max-groups 96
    train graph-91578-resume 91578 --rollout-backend graph --max-updates 2 --max-groups 96 --out "$runs/graph-91578"
    printf 'SMOKE COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    exit 0
fi
environment before-batched
train batched-84143 84143 --rollout-backend batched --max-updates 24 --max-groups 96
environment before-graph
train graph-84143 84143 --rollout-backend graph --max-updates 24 --max-groups 96
kill $monitor 2>/dev/null
step analyze "0 47" env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase8c/analyze.py" "$runs" \
    --archived "$src/phase7c/evidence/phase7c-local-001/batched-84143" \
    --archived-summary "$src/phase7c/evidence/phase7c-local-001/phase7c.json" --out "$runs/phase8c.json"
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
