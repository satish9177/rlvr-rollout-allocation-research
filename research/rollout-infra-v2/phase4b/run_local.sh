#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo 'Usage: bash run_local.sh NEW_RUN_ID' >&2
    exit 2
fi
grep -qi microsoft /proc/sys/kernel/osrelease
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
src="$root/src/phase4b/research"
v2="$src/rollout-infra-v2"
cache="$root/cache/phase4a/shared"
out="$root/phase4b-runs/$1"
model="$root/qwen3-0.6b"
py="$root/venv/bin/python"
smi=/usr/lib/wsl/lib/nvidia-smi
[[ -x $py && -d $model && -d $cache ]]
exec 9>"$root/local-gpu.lock"
flock --nonblock 9
mkdir -p "$root/phase4b-runs" "$v2/"{phase4b,phase4,phase3,phase2a} "$src/"{experiments,sara-grpo-training} "$root/tmp"
for path in "$py" "$model" "$cache" "$src" "$root/phase4b-runs"; do
    [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") == ext4 ]]
done
mkdir "$out"
cp "$here/"{qualify,contract,adapter,trainer,rollout}.py "$v2/phase4b/"
cp "$here/../"{grpo_update,sampling_contract,collector,rollout_policy}.py "$v2/"
cp "$here/../phase4/lab.py" "$v2/phase4/"
cp "$here/../phase3/"{infra_v1,startup_timing}.py "$v2/phase3/"
cp "$here/../phase2a/protocol.json" "$v2/phase2a/"
cp "$here/../../experiments/verifier.py" "$src/experiments/"
cp "$here/../../sara-grpo-training/grpo_core.py" "$src/sara-grpo-training/"
find "$src" -type f \( -name '*.py' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum > "$out/source.sha256"
export VLLM_CACHE_ROOT="$cache/vllm" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export HF_HOME="$root/cache/hf" TMPDIR="$root/tmp" TZ=UTC VLLM_NO_USAGE_STATS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ -x "$root/bin/gcc" && -x "$root/bin/g++" ]]; then export CC="$root/bin/gcc" CXX="$root/bin/g++"; fi
fields=timestamp,memory.used,memory.free,memory.total,utilization.gpu
stdbuf -oL "$smi" --query-gpu="$fields" --format=csv,noheader,nounits --loop-ms=500 > "$out/board.csv" 2> "$out/board.stderr" 9>&- &
board=$!
(
    printf 'unix_s,available_kib,total_kib\n'
    while true; do
        printf '%s,' "$(date +%s.%N)"
        awk '/^MemTotal:/ {total=$2} /^MemAvailable:/ {available=$2} END {print available "," total}' /proc/meminfo
        sleep 0.5
    done
) > "$out/host.csv" 9>&- &
host=$!
started=$(date +%s.%N)
finish() {
    status=$?
    kill "$board" "$host" 2>/dev/null || true
    wait "$board" "$host" 2>/dev/null || true
    printf 'start_unix=%s end_unix=%s exit=%s\n' "$started" "$(date +%s.%N)" "$status" | tee "$out/pipeline.txt"
    sync "$out/pipeline.txt"
}
trap finish EXIT

launch() {
    local action=$1 suite=$2 policy=$3 status=0
    local stage="$action-$suite" start stop before after avail
    avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( avail >= 5 * 1024 * 1024 ))
    before=$("$smi" --query-gpu=memory.free --format=csv,noheader,nounits)
    start=$(date +%s.%N)
    printf 'start_unix=%s free_before_mib=%s host_available_kib=%s\n' "$start" "$before" "$avail" > "$out/$stage.launcher.txt"
    sync "$out/$stage.launcher.txt"
    local worker=("$action" --suite "$suite" --model "$model" --out "$out/$stage" --policy-version "$policy")
    timeout --signal=TERM --kill-after=5s 420s "$py" -u -B "$v2/phase4b/qualify.py" "${worker[@]}" > "$out/$stage.console.log" 2>&1 || status=$?
    stop=$(date +%s.%N)
    after=$("$smi" --query-gpu=memory.free --format=csv,noheader,nounits)
    printf 'worker_exit_unix=%s free_after_mib=%s observed_unix=%s exit=%s\n' "$stop" "$after" "$(date +%s.%N)" "$status" >> "$out/$stage.launcher.txt"
    sync "$out/$stage.launcher.txt"
    cat "$out/$stage.launcher.txt"
    if (( status )); then tail -20 "$out/$stage.console.log"; fi
    return "$status"
}

launch generate smoke 0
launch fresh smoke 1
launch score smoke 0
launch generate expand 0
launch score expand 0

version=0
for cycle in cycle1 cycle2; do
    launch generate "$cycle" "$version"
    launch update "$cycle" "$version"
    status=$("$py" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$out/update-$cycle/update.json")
    if [[ $status == homogeneous ]]; then exit 43; fi
    [[ $status == updated ]]
    version=$((version + 1))
done
launch generate cycle3 "$version"
launch score cycle3 "$version"
