#!/usr/bin/env bash
# Phase 8A GPU profiling on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time, bounded.
# Development prompts only; frozen zero and trained adapters; no training campaign, no held-out data.
# Stage 1: profile_gpu.py (all sections except nsys), uninstrumented and CUDA-event measurements.
# Stage 2 (when Nsight Systems is present): profile_gpu.py --sections nsys under `nsys profile`, a separate
#          process, so tracing overhead never touches the stage 1 numbers.
# Tools are used from isolated locations and only through this script's environment:
#   CC        the Phase 3 sysroot gcc wrapper ($root/bin/gcc), for Triton's launcher stub only;
#   NSYS      Nsight Systems unpacked under ~/phase8a-tools (not installed system-wide).
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID [smoke]
set -uo pipefail
archive=$1 run=$2 mode=${3:-full}
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
nsys=${NSYS:-"$HOME/phase8a-tools/nsys-2026.5.2/opt/nvidia/nsight-systems/2026.5.2/target-linux-x64/nsys"}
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
export CC=$root/bin/gcc TRITON_CACHE_DIR=$out/triton-cache
budget=1080 sections=env,bench,steps,ops,matrix,sync,graph nsys_budget=240
if [[ $mode == smoke ]]; then export PHASE8A_SMOKE=1; budget=150 sections=sync,graph nsys_budget=120; fi
smi=/usr/lib/wsl/lib/nvidia-smi
{
    echo "kernel $(uname -r)"
    "$smi" --query-gpu=name,driver_version,compute_cap,memory.total,power.default_limit,enforced.power.limit \
        --format=csv,noheader
    for tool in nsys ncu nvcc; do printf '%s on PATH: %s\n' "$tool" "$(command -v $tool || echo 'not installed')"; done
    [[ -x $nsys ]] && echo "isolated nsys: $("$nsys" --version)" || echo "isolated nsys: absent"
    echo "CC: $CC ($("$CC" --version | head -1))"
    "$py" -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)"
    "$py" -c "from importlib.metadata import version; print('cupti wheel', version('nvidia-cuda-cupti-cu12'))"
    echo "power: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')"
} > "$runs/environment.txt" 2>&1
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu,pstate,power.draw,temperature.gpu \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
printf 'profile start %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
timeout --signal=TERM --kill-after=10s $((budget + 180)) "$py" -u -B "$src/phase8a/profile_gpu.py" --model "$model" \
    --out "$runs/profile" --budget-s "$budget" --sections "$sections" > "$runs/profile.console.log" 2>&1
status=$?
printf 'profile exit=%s %s\n' "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
if [[ -x $nsys ]]; then
    mkdir -p "$runs/nsys"
    printf 'nsys start %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s $((nsys_budget + 180)) "$nsys" profile -t cuda,nvtx -s none \
        --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o "$runs/nsys/phase8a" \
        "$py" -u -B "$src/phase8a/profile_gpu.py" --model "$model" --out "$runs/nsys-profile" \
        --budget-s "$nsys_budget" --sections nsys > "$runs/nsys.console.log" 2>&1
    nstatus=$?
    printf 'nsys exit=%s %s\n' "$nstatus" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    kill $monitor 2>/dev/null  # the GPU work is over; the rest is CPU-side export
    "$nsys" export --type sqlite -f true -o "$runs/nsys/phase8a.sqlite" "$runs/nsys/phase8a.nsys-rep" \
        >> "$runs/nsys.console.log" 2>&1
    "$nsys" stats -f csv -o "$runs/nsys/phase8a" --force-export=false \
        -r cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
        "$runs/nsys/phase8a.sqlite" >> "$runs/nsys.console.log" 2>&1
    [[ $status == 0 ]] && status=$nstatus
fi
exit "$status"
