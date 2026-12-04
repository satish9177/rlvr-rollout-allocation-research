#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 || ! $1 =~ ^(numerics|gemm_probe|reference)$ || ! $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo 'Usage: bash run_local.sh {numerics|gemm_probe|reference} NEW_RUN_ID' >&2
    exit 2
fi
grep -qi microsoft /proc/sys/kernel/osrelease
mode=$1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
src="$root/src/phase4c/research"
v2="$src/rollout-infra-v2"
out="$root/phase4c-runs/$2"
cache="$root/cache/phase4a/shared"
evidence="$v2/phase4b-replay"
py="$root/venv/bin/python"
model="$root/qwen3-0.6b"
smi=/usr/lib/wsl/lib/nvidia-smi
[[ -x $py && -d $model && -d $cache ]]
exec 9>"$root/local-gpu.lock"
flock --wait 2 9
mkdir -p "$root/phase4c-runs" "$v2/"{phase4c,phase4b,phase3,phase2a} "$src/"{experiments,sara-grpo-training}
for path in "$py" "$model" "$cache" "$src" "$root/phase4c-runs"; do
    [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") == ext4 ]]
done
mkdir "$out"
cp "$here/common.py" "$here/$mode.py" "$v2/phase4c/"
cp "$here/../"{grpo_update,sampling_contract,collector,rollout_policy}.py "$v2/"
cp "$here/../phase4b/"{adapter,contract}.py "$v2/phase4b/"
cp "$here/../phase3/"{infra_v1,startup_timing}.py "$v2/phase3/"
cp "$here/../phase2a/protocol.json" "$v2/phase2a/"
cp "$here/../../experiments/verifier.py" "$src/experiments/"
cp "$here/../../sara-grpo-training/grpo_core.py" "$src/sara-grpo-training/"
args=(--model "$model" --out "$out/raw")
limit=720
if [[ $mode == reference ]]; then
    args+=(--workload "${REFERENCE_WORKLOAD:-original}")
else
    prior="$here/../phase4b/evidence/phase4b-local-v1-rank8"
    mkdir -p "$evidence"
    cp "$prior/generate-smoke/serial.json" "$prior/score-smoke/numerics.json" "$evidence/"
    cp -R "$prior/adapters" "$prior/synthetic" "$evidence/"
    args+=(--prior "$evidence")
    limit=300
    if [[ $mode == gemm_probe ]]; then
        cp "$here/numerics.py" "$v2/phase4c/"
        limit=120
    fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_MODULE_LOADING=LAZY TZ=UTC
export CUDA_CACHE_PATH="$cache/cuda" TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export HF_HOME="$root/cache/hf" TMPDIR="$root/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( avail >= 5 * 1024 * 1024 ))
printf '%q ' "$mode" "${args[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$out/board-start.csv"
stdbuf -oL -eL "$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits --loop-ms=500 > "$out/board.csv" 2> "$out/board.stderr" 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
start=$(date +%s.%N)
printf 'start_unix=%s timeout_s=%s\n' "$start" "$limit" > "$out/launch.txt"
sync "$out/launch.txt"
status=0
timeout --signal=TERM --kill-after=5s "${limit}s" "$py" -u -B "$v2/phase4c/$mode.py" "${args[@]}" > "$out/console.log" 2>&1 || status=$?
printf 'end_unix=%s exit=%s\n' "$(date +%s.%N)" "$status" >> "$out/launch.txt"
sync "$out/launch.txt"
cat "$out/launch.txt"
if (( status )); then tail -20 "$out/console.log"; fi
exit "$status"
