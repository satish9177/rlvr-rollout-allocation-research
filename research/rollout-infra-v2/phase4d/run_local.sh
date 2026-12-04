#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 || ! $1 =~ ^(alignment|learning)$ || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo 'Usage: bash run_local.sh {alignment|learning} NEW_RUN_ID' >&2
    exit 2
fi
grep -qi microsoft /proc/sys/kernel/osrelease
mode=$1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
src="$root/src/phase4d/research"
v2="$src/rollout-infra-v2"
out="$root/phase4d-runs/$2"
cache="$root/cache/phase4a/shared"
py="$root/venv/bin/python"
model="$root/qwen3-0.6b"
smi=/usr/lib/wsl/lib/nvidia-smi
[[ -x $py && -d $model && -d $cache ]]
exec 9>"$root/local-gpu.lock"
flock --wait 3 9
mkdir -p "$root/phase4d-runs" "$v2/"{phase4d,phase4d-fixtures,phase4c,phase4b,phase3,phase2a} "$src/"{experiments,sara-grpo-training}
for path in "$py" "$model" "$cache" "$src" "$root/phase4d-runs"; do
    [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") == ext4 ]]
done
mkdir "$out"
cp "$here/"*.py "$here/"*.json "$v2/phase4d/"
cp "$here/../"{grpo_update,sampling_contract,collector,rollout_policy}.py "$v2/"
cp "$here/../phase4c/"{common,reference}.py "$v2/phase4c/"
cp "$here/../phase4b/"{adapter,contract,rollout,trainer}.py "$v2/phase4b/"
cp "$here/../phase3/"{infra_v1,startup_timing}.py "$v2/phase3/"
cp "$here/../phase2a/protocol.json" "$v2/phase2a/"
cp "$here/../../experiments/verifier.py" "$src/experiments/"
cp "$here/../../sara-grpo-training/grpo_core.py" "$src/sara-grpo-training/"
prior="$here/../phase4b/evidence/phase4b-local-v1-rank8"
cp -R "$prior/adapters" "$prior/synthetic" "$v2/phase4d-fixtures/"
(cd "$src" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$out/source.sha256"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_MODULE_LOADING=LAZY TZ=UTC
export CUDA_CACHE_PATH="$cache/cuda" TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export VLLM_CACHE_ROOT="$cache/vllm" VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=INFO
export HF_HOME="$root/cache/hf" TMPDIR="$root/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ -x "$root/bin/gcc" && -x "$root/bin/g++" ]]; then export CC="$root/bin/gcc" CXX="$root/bin/g++"; fi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$out/board-start.csv"
stdbuf -oL -eL "$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits --loop-ms=500 > "$out/board.csv" 2> "$out/board.stderr" 9>&- &
monitor=$!
start=$(date +%s.%N)
finish() {
    local status=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    printf 'start_unix=%s end_unix=%s exit=%s\n' "$start" "$(date +%s.%N)" "$status" > "$out/pipeline.txt"
    sync "$out/pipeline.txt"
}
trap finish EXIT

launch() {
    local label=$1 limit=$2 program=$3 status=0
    shift 3
    local avail start
    avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( avail >= 5 * 1024 * 1024 ))
    start=$(date +%s.%N)
    printf 'start_unix=%s timeout_s=%s host_available_kib=%s\n' "$start" "$limit" "$avail" > "$out/$label.launch.txt"
    sync "$out/$label.launch.txt"
    timeout --signal=TERM --kill-after=5s "${limit}s" "$py" -u -B "$v2/phase4d/$program.py" "$@" --model "$model" --out "$out/$label" > "$out/$label.console.log" 2>&1 || status=$?
    printf 'end_unix=%s exit=%s\n' "$(date +%s.%N)" "$status" >> "$out/$label.launch.txt"
    sync "$out/$label.launch.txt"
    cat "$out/$label.launch.txt"
    if (( status )); then tail -12 "$out/$label.console.log"; fi
    return "$status"
}

if [[ $mode == alignment ]]; then
    for version in 0 1; do
        launch "generate-$version" 180 align generate --policy "$version"
        launch "fresh-$version" 180 align fresh --policy "$version"
        launch "score-$version" 180 align score --policy "$version"
    done
else
    profile=${LEARNING_PROFILE:-original}
    launch calibration 300 learn calibrate --profile "$profile"
    for seed in 71011 71023 71047; do
        if launch "train-$seed" 240 learn train --seed "$seed" --profile "$profile"; then
            continue
        fi
    done
    launch evaluation 540 learn evaluate --profile "$profile"
fi
