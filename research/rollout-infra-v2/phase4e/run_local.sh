#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo 'Usage: bash run_local.sh NEW_RUN_ID' >&2
    exit 2
fi
grep -qi microsoft /proc/sys/kernel/osrelease
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
src="$root/src/phase4e/research"
v2="$src/rollout-infra-v2"
out="$root/phase4e-runs/$1"
cache="$root/cache/phase4a/shared"
py="$root/venv/bin/python"
model="$root/qwen3-0.6b"
smi=/usr/lib/wsl/lib/nvidia-smi
[[ -x $py && -d $model && -d $cache ]]
exec 9>"$root/local-gpu.lock"
flock --wait 3 9
mkdir -p "$root/phase4e-runs" "$v2/"{phase4e,phase4e-fixtures,phase4c,phase4b,phase4d,phase3,phase2a} "$src/"{experiments,sara-grpo-training}
for path in "$py" "$model" "$cache" "$src" "$root/phase4e-runs"; do
    [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") == ext4 ]]
done
mkdir "$out"
cp "$here/"{design,integrate}.py "$here/manifest.json" "$v2/phase4e/"
cp "$here/../"{grpo_update,sampling_contract,collector,rollout_policy}.py "$v2/"
cp "$here/../phase4c/"{common,reference}.py "$v2/phase4c/"
cp "$here/../phase4b/"{adapter,contract,rollout,trainer}.py "$v2/phase4b/"
cp "$here/../phase4d/arithmetic_v1.py" "$v2/phase4d/"
cp "$here/../phase3/"{infra_v1,startup_timing}.py "$v2/phase3/"
cp "$here/../phase2a/protocol.json" "$v2/phase2a/"
cp "$here/../../experiments/verifier.py" "$src/experiments/"
cp "$here/../../sara-grpo-training/grpo_core.py" "$src/sara-grpo-training/"
cp -R "$here/../phase4b/evidence/phase4b-local-v1-rank8/adapters/v000" "$v2/phase4e-fixtures/"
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
gpu=$!
(
    printf 'unix_s,available_kib,total_kib\n'
    while true; do
        stamp=$(date +%s.%N)
        awk -v stamp="$stamp" '/^MemTotal:/ {total=$2} /^MemAvailable:/ {available=$2} END {print stamp "," available "," total}' /proc/meminfo
        sleep 0.5
    done
) > "$out/host.csv" 9>&- &
host=$!
start=$(date +%s.%N)
finish() {
    local status=$?
    kill "$gpu" "$host" 2>/dev/null || true
    wait "$gpu" "$host" 2>/dev/null || true
    printf 'start_unix=%s end_unix=%s exit=%s\n' "$start" "$(date +%s.%N)" "$status" > "$out/pipeline.txt"
    sync "$out/pipeline.txt"
}
trap finish EXIT

launch() {
    local label=$1 status=0 avail tick exited free
    avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( avail >= 5 * 1024 * 1024 ))
    tick=$(date +%s.%N)
    printf 'start_unix=%s timeout_s=235 kill_grace_s=5 host_available_kib=%s\n' "$tick" "$avail" > "$out/$label.launch.txt"
    sync "$out/$label.launch.txt"
    timeout --signal=TERM --kill-after=5s 235s "$py" -u -B "$v2/phase4e/integrate.py" "$label" --model "$model" --out "$out/$label" > "$out/$label.console.log" 2>&1 || status=$?
    exited=$(date +%s.%N)
    free=$("$smi" --query-gpu=memory.free --format=csv,noheader,nounits)
    printf 'end_unix=%s exit=%s free_after_mib=%s after_sample_unix=%s\n' "$exited" "$status" "$free" "$(date +%s.%N)" >> "$out/$label.launch.txt"
    sync "$out/$label.launch.txt"
    cat "$out/$label.launch.txt"
    if (( status )); then tail -15 "$out/$label.console.log"; fi
    return "$status"
}

for stage in pre-generate pre-score reward-generate update post-generate post-score; do
    launch "$stage"
done
