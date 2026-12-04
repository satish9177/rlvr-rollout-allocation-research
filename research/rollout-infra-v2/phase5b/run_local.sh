#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
parent="$root/phase5b-runs"
py="$root/venv/bin/python"
model="$root/qwen3-0.6b"
cache="$root/cache/phase4a/shared"
smi=/usr/lib/wsl/lib/nvidia-smi
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Usage: bash run_local.sh NEW_RUN_ID" >&2
    exit 2
fi
grep -qi microsoft /proc/sys/kernel/osrelease
mkdir -p "$parent"
for path in "$py" "$model" "$cache" "$parent"; do
    [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") == ext4 ]]
done
exec 9>"$root/local-gpu.lock"
flock --wait 3 9
out="$parent/$1"
mkdir "$out"
src="$out/src"
mkdir "$src"
v2=research/rollout-infra-v2
inputs=(
    "$v2/phase5b/calibrate.py" "$v2/phase5b/design.py" "$v2/phase5b/run_local.sh"
    "$v2/phase5a/hf_arithmetic_bank_v3.json" "$v2/phase4d/arithmetic_v1.py"
    "$v2/phase4c/common.py" "$v2/phase4c/reference.py" "$v2/phase4b/adapter.py" "$v2/phase4b/contract.py"
    "$v2/phase3/infra_v1.py" "$v2/phase3/startup_timing.py" "$v2/phase2a/protocol.json"
    "$v2/grpo_update.py" "$v2/collector.py" "$v2/rollout_policy.py" "$v2/sampling_contract.py"
    research/experiments/verifier.py research/sara-grpo-training/grpo_core.py
)
revision=$(git -C "$repo" rev-parse HEAD)
printf '%s\n' "$revision" > "$out/revision.txt"
# The Windows checkout is a partial clone. Resolve object IDs without opening
# absent blobs, then verify each existing checkout file against its Git identity.
export GIT_NO_LAZY_FETCH=1
stage_start=$(date +%s.%N)
printf 'staging_start_unix=%s\n' "$stage_start" > "$out/staging.txt"
for path in "${inputs[@]}"; do
    expected=$(git -C "$repo" rev-parse "$revision:$path")
    actual=$(git -C "$repo" -c core.autocrlf=true hash-object --path="$path" "$path")
    if [[ $actual != "$expected" ]]; then
        printf 'Git identity mismatch for %s: expected %s, found %s\n' "$path" "$expected" "$actual" \
            | tee -a "$out/staging.txt" >&2
        exit 1
    fi
    mkdir -p "$src/$(dirname "$path")"
    cp "$repo/$path" "$src/$path"
    [[ $(git -C "$repo" -c core.autocrlf=true hash-object --path="$path" "$src/$path") == "$expected" ]]
done
(cd "$src" && sha256sum "${inputs[@]}") > "$out/source.sha256"
printf 'staging_end_unix=%s\n' "$(date +%s.%N)" >> "$out/staging.txt"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_MODULE_LOADING=LAZY TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_CACHE_PATH="$cache/cuda" TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export HF_HOME="$root/cache/hf" TMPDIR="$root/tmp"
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$out/board-start.csv"
stdbuf -oL "$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=1000 > "$out/board.csv" 2> "$out/board.stderr" 9>&- &
monitor=$!
start=$(date +%s.%N)
finish() {
    local status=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    printf 'start_unix=%s end_unix=%s exit=%s\n' "$start" "$(date +%s.%N)" "$status" > "$out/launcher.txt"
    sync "$out/launcher.txt"
}
trap finish EXIT
printf 'Phase 5B run directory %s\n' "$out"
timeout --signal=TERM --kill-after=5s 5400s "$py" -u -B "$src/$v2/phase5b/calibrate.py" \
    --model "$model" --out "$out/calibration" 2>&1 | tee "$out/calibration.console.log"
