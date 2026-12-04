#!/usr/bin/env bash
# Run one persistent-engine configuration on the already staged WSL2 runtime.
set -euo pipefail
if [[ $# -lt 2 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo 'Usage: bash run_local_lab.sh RUN_ID --backend ... --suite ...' >&2
    exit 2
fi
grep -qi microsoft /proc/sys/kernel/osrelease
name=$1
shift
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
cache_tag=${LOCAL_LAB_CACHE:-shared}
checkpoint=${LOCAL_LAB_CHECKPOINT:-0.6b}
seconds=${LOCAL_LAB_SECONDS:-540}
[[ $cache_tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
[[ $checkpoint == 0.6b || $checkpoint == 1.7b ]]
[[ $seconds =~ ^[0-9]{2,3}$ ]] && (( seconds <= 900 && seconds >= 30 ))
py="$root/venv/bin/python"
model="$root/qwen3-$checkpoint"
cache="$root/cache/phase4a/$cache_tag"
src="$root/src/phase4a/research/rollout-infra-v2"
out="$root/phase4a-runs/$name"
[[ -x $py && -d $model ]]
mkdir -p "$root/phase4a-runs" "$src/phase2a" "$src/phase3" "$src/phase4" "$cache" "$root/tmp"
exec 9>"$root/local-gpu.lock"
flock --nonblock 9
for path in "$py" "$model" "$cache" "$src" "$root/tmp" "$root/phase4a-runs"; do
    [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") == ext4 ]]
done
mkdir "$out"
cp "$here/"{lab,engines,run_lab}.py "$src/phase4/"
cp "$here/../phase3/"{infra_v1,startup_timing}.py "$src/phase3/"
cp "$here/../phase2a/protocol.json" "$src/phase2a/"
(cd "$src" && sha256sum phase4/*.py phase3/*.py phase2a/protocol.json) > "$out/source.sha256"
printf '%q ' "$@" > "$out/arguments.txt"
printf '\n' >> "$out/arguments.txt"
export VLLM_CACHE_ROOT="$cache/vllm" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export HF_HOME="$root/cache/hf" TMPDIR="$root/tmp" TZ=UTC
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
if [[ -x "$root/bin/gcc" && -x "$root/bin/g++" ]]; then
    export CC="$root/bin/gcc" CXX="$root/bin/g++"
fi
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
smi=/usr/lib/wsl/lib/nvidia-smi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$out/board-start.csv"
fields=timestamp,memory.used,memory.free,memory.total,utilization.gpu
stdbuf -oL -eL "$smi" --query-gpu="$fields" --format=csv,noheader,nounits --loop-ms=500 > "$out/board.csv" 2> "$out/board.stderr" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
cd "$src/phase4"
tick=$SECONDS
set +e
timeout --signal=TERM --kill-after=5s "${seconds}s" "$py" -u -B "$src/phase4/run_lab.py" "$@" --checkpoint "$checkpoint" --model "$model" --out "$out/raw" 2>&1 | tee "$out/console.log"
status=$?
set -e
printf 'wall_limit_s=%s launcher_seconds=%s exit=%s\n' "$seconds" "$((SECONDS - tick))" "$status" | tee "$out/launcher.txt"
exit "$status"
