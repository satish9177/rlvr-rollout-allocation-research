#!/usr/bin/env bash
# Phase 9E on the local RTX 5050 (Ubuntu WSL2): one GPU process at a time, bounded, AC power only, no limit changes.
# CPU tests (9E with the Triton interpreter, 9C, 9B, 9A, 8B, 7A) with no GPU visible; environment check; symmetric
# pre-launch cooling (outside any GPU process); then
#   dev    dev_gpu.py (budget B1) and qualify_varlen.py in smoke mode (budget B2): checkpoint-1 development only
#   full   qualify_varlen.py validate,perf (budget B1), then analyze_varlen.py: checkpoint 2 only
# under a GPU board monitor and an external watchdog (88 C, AC loss, telemetry loss: stop file + SIGTERM). B1/B2 are
# hard wall limits including the 10 s kill grace; the in-process stop-rule budget is the limit minus 25 s. Completed
# per-run evidence is written as each run ends, so it survives any stop.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID dev|full B1 [B2] [K0_MODE]
set -uo pipefail
archive=$1 run=$2 mode=$3 b1=$4 b2=${5:-0} k0=${6:-}
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase9e-runs/$run
mkdir -p "$root/phase9e-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export TRITON_CACHE_DIR=$out/triton-cache CC=$root/bin/gcc     # fresh Triton cache: compile cost is measured
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
smi=/usr/lib/wsl/lib/nvidia-smi
{
    echo "kernel $(uname -r)"
    "$smi" --query-gpu=name,driver_version,compute_cap,memory.total,power.default_limit,enforced.power.limit,pstate,temperature.gpu,clocks.sm,utilization.gpu,memory.used \
        --format=csv,noheader
    echo "gpu processes: $("$smi" --query-compute-apps=pid --format=csv,noheader | wc -l)"
    echo "power online: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')"
    echo "load: $(cat /proc/loadavg)"
    "$py" -c "import torch, transformers, triton; print('torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__)"
    echo "cc: $CC"
} > "$runs/environment.txt" 2>&1
grep -q "power online: 1" "$runs/environment.txt" || { echo "NOT ON AC" >> "$runs/campaign.txt"; exit 5; }
[[ $("$smi" --query-compute-apps=pid --format=csv,noheader | wc -l) == 0 ]] || { echo "GPU BUSY" >> "$runs/campaign.txt"; exit 6; }
for t in phase9e/test_phase9e.py phase9c/test_phase9c.py phase9b/test_phase9b.py phase9a/test_phase9a.py \
         phase8b/test_phase8b.py phase7a/test_phase7a.py; do
    CUDA_VISIBLE_DEVICES= "$py" -B "$src/$t" >> "$runs/tests.console.log" 2>&1 || exit 4
done
cooldown() {   # enforced symmetric pre-launch cooling outside any GPU process: <= 60 C within 180 s, else abort
    local waited=0 t=""
    while (( waited <= 180 )); do
        t=$("$smi" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        [[ $t =~ ^[0-9]+$ ]] && (( t <= 60 )) && break
        sleep 5; waited=$((waited + 5))
    done
    printf 'cooldown %s s, %s C %s\n' "$waited" "${t:-unavailable}" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    [[ $t =~ ^[0-9]+$ ]] && (( t <= 60 ))
}
ac_online() { [[ $(cat /sys/class/power_supply/*/online 2>/dev/null | tr -d ' \n') == *1* ]]; }
watchdog() {   # external: polls once a second; on 88 C, AC loss or 3 consecutive telemetry failures it writes the
    local pid=$1 misses=0 t reason   # stop file and terminates the GPU process (never instruments a forward)
    while kill -0 "$pid" 2>/dev/null; do
        reason=""
        t=$("$smi" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        if [[ $t =~ ^[0-9]+$ ]]; then
            misses=0
            (( t >= 88 )) && reason="thermal stop: ${t} C"
        else
            misses=$((misses + 1))
            (( misses >= 3 )) && reason="telemetry unavailable"
        fi
        ac_online || reason="AC power lost"
        if [[ -n $reason ]]; then
            echo "$reason $(date -u +%FT%TZ)" > "$PHASE9E_STOP_FILE"
            printf 'watchdog: %s; terminating %s %s\n' "$reason" "$pid" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
            kill -TERM "$pid" 2>/dev/null
            return
        fi
        sleep 1
    done
}
export CUDA_VISIBLE_DEVICES=0 PHASE9E_STOP_FILE=$runs/STOP
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu,pstate,power.draw,temperature.gpu,clocks.sm,clocks_event_reasons.active \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
gpu() {   # name limit command...   limit = hard wall limit including the 10 s kill grace
    local name=$1 limit=$2; shift 2
    cooldown || { echo "$name not started: pre-launch cooling target not reached" >> "$runs/campaign.txt"; return 7; }
    ac_online || { echo "$name not started: not on AC" >> "$runs/campaign.txt"; return 5; }
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s "$((limit - 10))" "$@" > "$runs/$name.console.log" 2>&1 &
    local pid=$!
    watchdog "$pid" &
    local dog=$!
    wait "$pid"
    local status=$?
    kill "$dog" 2>/dev/null
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    return $status
}
status=0
if [[ $mode == dev ]]; then
    if (( b1 > 0 )); then
        gpu dev "$b1" "$py" -u -B "$src/phase9e/dev_gpu.py" --model "$model" --out "$runs/dev" --budget-s "$((b1 - 25))" \
            --sections "${DEV_SECTIONS:-kernel,k0,micro,decode,cooling}" || status=$?
    fi
    if (( b2 > 0 )); then
        (export PHASE9E_SMOKE=1 PHASE9A_SMOKE=1
         gpu smoke "$b2" "$py" -u -B "$src/phase9e/qualify_varlen.py" --model "$model" \
            --out "$runs/qualify" --sections validate,perf --budget-s "$((b2 - 25))" ${k0:+--k0 "$k0"}) || status=$?
    fi
else
    gpu qualify "$b1" "$py" -u -B "$src/phase9e/qualify_varlen.py" --model "$model" --out "$runs/qualify" \
        --sections validate,perf --budget-s "$((b1 - 25))" ${k0:+--k0 "$k0"} || status=$?
fi
kill $monitor 2>/dev/null
echo "power online after: $(cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' ')" >> "$runs/environment.txt"
if [[ -d $runs/qualify ]]; then
    CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase9e/analyze_varlen.py" "$runs" --out "$runs/phase9e.json" \
        > "$runs/analyze.console.log" 2>&1
    printf 'analyze exit=%s %s\n' "$?" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
fi
exit "$status"
