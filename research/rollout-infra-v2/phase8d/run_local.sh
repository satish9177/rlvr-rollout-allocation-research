#!/usr/bin/env bash
# Phase 8D on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time:
#   CPU tests -> for each of six seeds, in the frozen counterbalanced order (order.json), fixed4 with the eager
#   batched backend and with the graph backend (24 qualified updates within 96 groups), with an AC/GPU environment
#   check before every run -> held-out evaluation of the control and all twelve v24 endpoints with the serial
#   evaluator (only after every training process has exited, only if all twelve reached v24) -> analysis.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID
set -uo pipefail
archive=$1 run=$2
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase8d-runs/$run
mkdir -p "$root/phase8d-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
workload=(--workload "$src/phase8d/workload_c_v2_heldout4.json")
admission=(--admission-workload "$src/phase5d/workload_c_v2.json"
           --calibration "$src/phase5d/evidence/phase5d-local-001/d-confirm/calibration")
smi=/usr/lib/wsl/lib/nvidia-smi
step() {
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
environment() {
    {
        echo "== $1 $(date -u +%FT%TZ)"
        echo "power online: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')"
        "$smi" --query-gpu=pstate,power.draw,enforced.power.limit,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used \
            --format=csv,noheader
        echo "gpu processes: $("$smi" --query-compute-apps=pid --format=csv,noheader | wc -l)"
        echo "load: $(cat /proc/loadavg)"
    } >> "$runs/environment.txt" 2>&1
    grep -q "power online: 1" <(tail -n 5 "$runs/environment.txt") || { echo "NOT ON AC before $1" >> "$runs/campaign.txt"; exit 5; }
}
train() {
    local arm=$1 seed=$2
    environment "$arm-$seed"
    step "$arm-$seed" 0 env CUDA_VISIBLE_DEVICES=0 "$py" -u -B "$src/phase5c/run.py" train --allocation fixed4 \
        --seed "$seed" --max-updates 24 --max-groups 96 "${workload[@]}" "${admission[@]}" --model "$model" \
        --base-fingerprint --rollout-backend "$arm" --out "$runs/$arm-$seed"
}
analyze() {
    step analyze "0 47 48" env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase8d/analyze.py" "$runs" \
        --bank "$src/phase8d/bank_c_v2_heldout4.json" --archives "$src/phase7c/evidence/phase7c-local-001" \
        --archived-summary "$src/phase7c/evidence/phase7c-local-001/phase7c.json" --out "$runs/phase8d.json"
}
"$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" \
    > "$runs/environment.txt" 2>&1
for t in phase8d/test_phase8d.py phase8c/test_phase8c.py phase8b/test_phase8b.py phase7c/test_phase7c.py phase7a/test_phase7a.py; do
    step "tests-$(basename "$(dirname "$t")")" 0 env CUDA_VISIBLE_DEVICES= "$py" -B "$src/$t"
done
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu,pstate,power.draw,temperature.gpu \
    --format=csv,noheader,nounits --loop-ms=500 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
mapfile -t plan < <("$py" -c "import json; [print(e['seed'], *e['arms']) for e in json.load(open('$src/phase8d/order.json'))]")
for line in "${plan[@]}"; do
    read -r seed first second <<< "$line"
    train "$first" "$seed"
    train "$second" "$seed"
done
entries=() missing=0
for line in "${plan[@]}"; do
    read -r seed _ <<< "$line"
    for arm in batched graph; do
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
( IFS=,; printf '{"purpose": "Phase 8D held-out evaluation: control plus every v24 endpoint", "runs": [%s]}\n' \
    "${entries[*]}" ) > "$runs/eval-targets.json"
environment evaluate
step evaluate 0 env CUDA_VISIBLE_DEVICES=0 "$py" -u -B "$src/phase5c/run.py" evaluate-targets "${workload[@]}" \
    --targets "$runs/eval-targets.json" --model "$model" --out "$runs/evaluate"
kill $monitor 2>/dev/null
analyze
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
