#!/usr/bin/env bash
# Phase 8B on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time, bounded.
# CPU tests, then qualify_graph.py (lifecycle, equivalence, bench), then (when the isolated Nsight Systems is
# present) a separate traced process for the nsys section. Development prompts only; no training campaign.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID [smoke]
set -uo pipefail
archive=$1 run=$2 mode=${3:-full}
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
nsys=${NSYS:-"$HOME/phase8a-tools/nsys-2026.5.2/opt/nvidia/nsight-systems/2026.5.2/target-linux-x64/nsys"}
out=$root/phase8b-runs/$run
mkdir -p "$root/phase8b-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
[[ $mode == smoke ]] && export PHASE8B_SMOKE=1
smi=/usr/lib/wsl/lib/nvidia-smi
{
    echo "kernel $(uname -r)"
    "$smi" --query-gpu=name,driver_version,compute_cap,memory.total,power.default_limit,enforced.power.limit,pstate,temperature.gpu \
        --format=csv,noheader
    echo "power online: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')"
    "$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
    [[ -x $nsys ]] && echo "isolated nsys: $("$nsys" --version)" || echo "isolated nsys: absent"
} > "$runs/environment.txt" 2>&1
CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase8b/test_phase8b.py" > "$runs/tests.console.log" 2>&1 || exit 4
export CUDA_VISIBLE_DEVICES=0
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu,pstate,power.draw,temperature.gpu \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
printf 'qualify start %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
timeout --signal=TERM --kill-after=10s 1200 "$py" -u -B "$src/phase8b/qualify_graph.py" --model "$model" \
    --out "$runs/qualify" --sections lifecycle,equivalence,bench > "$runs/qualify.console.log" 2>&1
status=$?
printf 'qualify exit=%s %s\n' "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
if [[ -x $nsys ]]; then
    mkdir -p "$runs/nsys"
    printf 'nsys start %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s 300 "$nsys" profile -t cuda,nvtx -s none --cpuctxsw=none \
        --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true \
        -o "$runs/nsys/phase8b" "$py" -u -B "$src/phase8b/qualify_graph.py" --model "$model" \
        --out "$runs/nsys-qualify" --sections nsys > "$runs/nsys.console.log" 2>&1
    printf 'nsys exit=%s %s\n' "$?" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    kill $monitor 2>/dev/null
    "$nsys" export --type sqlite -f true -o "$runs/nsys/phase8b.sqlite" "$runs/nsys/phase8b.nsys-rep" \
        >> "$runs/nsys.console.log" 2>&1
    "$nsys" stats -f csv -o "$runs/nsys/phase8b" --force-export=false -r cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum \
        "$runs/nsys/phase8b.sqlite" >> "$runs/nsys.console.log" 2>&1
fi
exit "$status"
