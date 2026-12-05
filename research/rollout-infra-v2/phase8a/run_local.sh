#!/usr/bin/env bash
# Phase 8A GPU profiling on the local RTX 5050 (Ubuntu WSL2), one GPU process, bounded to 25 minutes.
# Development prompts only; frozen zero and trained adapters; no training campaign, no held-out data.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID [smoke]
set -uo pipefail
archive=$1 run=$2 mode=${3:-full}
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase8a-runs/$run
mkdir -p "$root/phase8a-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
budget=1320
if [[ $mode == smoke ]]; then export PHASE8A_SMOKE=1; budget=300; fi
smi=/usr/lib/wsl/lib/nvidia-smi
{
    echo "kernel $(uname -r)"
    "$smi" --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader
    for tool in nsys ncu nvcc; do printf '%s: %s\n' "$tool" "$(command -v $tool || echo 'not installed')"; done
    "$py" -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)"
    "$py" -c "from importlib.metadata import version; print('cupti wheel', version('nvidia-cuda-cupti-cu12'))"
} > "$runs/environment.txt" 2>&1
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
printf 'profile start %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
timeout --signal=TERM --kill-after=10s 1500 "$py" -u -B "$src/phase8a/profile_gpu.py" --model "$model" \
    --out "$runs/profile" --budget-s "$budget" > "$runs/profile.console.log" 2>&1
status=$?
printf 'profile exit=%s %s\n' "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
exit "$status"
