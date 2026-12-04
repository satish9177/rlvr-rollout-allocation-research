#!/usr/bin/env bash
# One bounded laptop diagnostic. The package environment and checkpoint are staged separately.
set -euo pipefail
if [[ $# != 2 || ! $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo 'Usage: bash run_local_wsl_smoke.sh {kernel|hf|eager|compiled} RUN_NAME' >&2
    exit 2
fi
mode=$1
name=$2
case "$mode" in
    kernel) seconds=90 ;;
    hf | eager) seconds=180 ;;
    compiled) seconds=300 ;;
    *) echo 'Unknown local smoke mode' >&2; exit 2 ;;
esac
grep -qi microsoft /proc/sys/kernel/osrelease
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py="$root/venv/bin/python"
model="$root/qwen3-0.6b"
out="$root/runs/$name"
src="$root/src/research/rollout-infra-v2"
[[ -x "$py" && -d "$model" ]]
mkdir -p "$root/runs" "$root/cache" "$root/tmp" "$src/phase3" "$src/phase2a"
exec 9>"$root/local-gpu.lock"
flock --nonblock 9
for path in "$py" "$model" "$root/cache" "$root/runs" "$root/tmp" "$src"; do
    if [[ $(findmnt -n -o FSTYPE -T "$(realpath -- "$path")") != ext4 ]]; then
        echo "Expected native WSL2 ext4 storage for $path" >&2
        exit 2
    fi
done
if [[ $mode == compiled ]]; then
    : "${LOCAL_EAGER_RUN:?Set LOCAL_EAGER_RUN to the successful eager run name}"
    eager_result="$root/runs/$LOCAL_EAGER_RUN/smoke/result.json"
    if [[ ! -f "$eager_result" ]]; then
        echo 'A successful pinned eight-token eager run is required' >&2
        exit 2
    fi
    "$py" - "$eager_result" <<'PYCODE'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as handle:
    row = json.load(handle)
expected = dict(status='complete', revision='c1899de289a04d12100db370d81485cdf75e47ca',
                backend='vllm', backend_version='0.11.0', engine_mode='eager', dtype='float16',
                generated_count=8)
if any(row.get(key) != value for key, value in expected.items()):
    raise SystemExit('A successful pinned eight-token eager run is required')
PYCODE
fi

mkdir "$out"
for script in startup_diagnostic.py infra_v1.py startup_timing.py local_cuda_probe.py; do
    cp "$here/$script" "$src/phase3/$script"
done
cp "$here/../phase2a/protocol.json" "$src/phase2a/protocol.json"
(cd "$src" && sha256sum phase3/*.py phase2a/protocol.json) > "$out/source.sha256"
export VLLM_CACHE_ROOT="$root/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor"
export TRITON_CACHE_DIR="$root/cache/triton"
export CUDA_CACHE_PATH="$root/cache/cuda"
export HF_HOME="$root/cache/hf"
export TMPDIR="$root/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
if [[ -x "$root/bin/gcc" && -x "$root/bin/g++" ]]; then
    export CC="$root/bin/gcc" CXX="$root/bin/g++"
fi
if [[ $mode == compiled ]]; then
    # Both compiled processes must reuse these paths. Eager and the kernel probe have separate caches.
    export VLLM_CACHE_ROOT="$root/cache/compiled/vllm" TORCHINDUCTOR_CACHE_DIR="$root/cache/compiled/inductor"
    export TRITON_CACHE_DIR="$root/cache/compiled/triton" CUDA_CACHE_PATH="$root/cache/compiled/cuda"
fi
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
cache_contents() {
    for cache in "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"; do
        printf '[%s]\n' "${cache##*/}"
        (cd "$cache" && find . -type f -printf '%P %s\n' | LC_ALL=C sort)
    done
}
cache_contents > "$out/cache-before.txt"
smi=/usr/lib/wsl/lib/nvidia-smi
{
    uname -r
    "$py" --version
    "$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.used --format=csv
    findmnt -n -o FSTYPE -T "$root"
    free -b
    if [[ -n ${CC-} ]]; then "$CC" --version | sed -n '1p'; fi
    if [[ -n ${CXX-} ]]; then "$CXX" --version | sed -n '1p'; fi
} > "$out/host.txt"
memory_fields=timestamp,memory.used,memory.free,memory.total
stdbuf -oL -eL "$smi" --query-gpu="$memory_fields" --format=csv,noheader,nounits --loop-ms=1000 > "$out/board-memory.csv" 2> "$out/board-memory.stderr" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT

if [[ $mode == kernel ]]; then
    command=("$src/phase3/local_cuda_probe.py" --out "$out/smoke")
else
    command=("$src/phase3/startup_diagnostic.py" smoke --model "$model" --out "$out/smoke"
             --device cuda --tokens 8)
    if [[ $mode == hf ]]; then
        command+=(--backend hf --dtype float32)
    else
        command+=(--backend vllm --dtype float16 --engine-mode "$mode" --engine-log-level INFO)
        if [[ $mode == compiled ]]; then
            command+=(--warm-requests 2)
        fi
    fi
fi
tick=$SECONDS
cd "$src/phase3"
set +e
timeout --signal=TERM --kill-after=5s "${seconds}s" "$py" -u -B "${command[@]}" 2>&1 | tee "$out/console.log"
status=$?
set -e
printf 'mode=%s wall_limit_s=%s launcher_seconds=%s exit=%s\n' "$mode" "$seconds" "$((SECONDS - tick))" "$status" |
    tee "$out/launcher.txt"
cache_contents > "$out/cache-after.txt"
exit "$status"
