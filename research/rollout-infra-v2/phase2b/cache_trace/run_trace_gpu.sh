#!/usr/bin/env bash
# Separate cache trace only. Never calls the original scheduler entry point.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$here/../../../../.." && pwd)
if [[ ${1-} != --inside ]]; then
    if [[ $# -lt 3 || ! $2 =~ ^[0-9]+$ ]] || (( 10#$2 < 1 || 10#$2 > 1500 )); then
        echo 'Usage: bash run_trace_gpu.sh {smoke|full} SECONDS NEW_OUT [--capture]' >&2
        exit 2
    fi
    exec timeout --signal=TERM --kill-after=15 "${2}s" bash "$here/run_trace_gpu.sh" --inside "$@"
fi
shift
start=$SECONDS
mode=$1; seconds=$2; out=$3
shift 3
if [[ $mode != smoke && $mode != full ]]; then
    echo "Unknown mode: $mode" >&2
    exit 2
fi
if [[ -e $out ]]; then
    echo "Output already exists: $out" >&2
    exit 2
fi
python="$HOME/v2-frozen-runtime/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
if [[ ! -x $python ]]; then
    bash "$workspace/v2-stage/bootstrap_gpu_env.sh" "$workspace"
fi
remaining=$((10#$seconds - (SECONDS - start)))
if (( remaining < 20 )); then
    echo 'Insufficient time after runtime bootstrap' >&2
    exit 1
fi
exec "$python" -B "$here/benchmark_trace.py" "$mode" --out "$out" --seconds "$remaining" "$@"
