#!/usr/bin/env bash
# Phase 9C on the local RTX 5050 (Ubuntu WSL2), one GPU process, bounded, AC power only.
# CPU tests (9C, 9B, 9A, 8B, 7A), environment check, then qualify_chunked.py under a GPU board monitor with a
# hard timeout equal to the GPU budget, then the CPU analysis. Inference only.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID [full|smoke] [SECTIONS] [BUDGET_SECONDS]
set -uo pipefail
archive=$1 run=$2 mode=${3:-full} sections=${4:-validate,perf} budget=${5:-1500}
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase9c-runs/$run
mkdir -p "$root/phase9c-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ $mode == smoke ]]; then
    export PHASE9C_SMOKE=1 PHASE9A_SMOKE=1   # reduced validation and trace sets (development only)
fi
smi=/usr/lib/wsl/lib/nvidia-smi
{
    echo "kernel $(uname -r)"
    "$smi" --query-gpu=name,driver_version,compute_cap,memory.total,power.default_limit,enforced.power.limit,pstate,temperature.gpu,clocks.sm,utilization.gpu,memory.used \
        --format=csv,noheader
    echo "gpu processes: $("$smi" --query-compute-apps=pid --format=csv,noheader | wc -l)"
    echo "power online: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')"
    echo "load: $(cat /proc/loadavg)"
    "$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
} > "$runs/environment.txt" 2>&1
grep -q "power online: 1" "$runs/environment.txt" || { echo "NOT ON AC" >> "$runs/campaign.txt"; exit 5; }
for t in phase9c/test_phase9c.py phase9b/test_phase9b.py phase9a/test_phase9a.py phase8b/test_phase8b.py phase7a/test_phase7a.py; do
    CUDA_VISIBLE_DEVICES= "$py" -B "$src/$t" >> "$runs/tests.console.log" 2>&1 || exit 4
done
export CUDA_VISIBLE_DEVICES=0
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu,pstate,power.draw,temperature.gpu,clocks.sm \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
printf 'qualify start %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
timeout --signal=TERM --kill-after=10s "$budget" "$py" -u -B "$src/phase9c/qualify_chunked.py" --model "$model" \
    --out "$runs/qualify" --sections "$sections" --budget-s "$budget" > "$runs/qualify.console.log" 2>&1
status=$?
printf 'qualify exit=%s %s\n' "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
kill $monitor 2>/dev/null
echo "power online after: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')" >> "$runs/environment.txt"
if [[ $sections == *perf* ]]; then
    CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase9c/analyze_chunked.py" "$runs" --out "$runs/phase9c.json" \
        > "$runs/analyze.console.log" 2>&1
    printf 'analyze exit=%s %s\n' "$?" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
fi
exit "$status"
