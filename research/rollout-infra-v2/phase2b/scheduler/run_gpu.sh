#!/usr/bin/env bash
# Use the coordinator's exact CPython/locked-vLLM archive, extracted to GPU-local disk.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$here/../../../../.." && pwd)
if [[ $# -lt 5 ]]; then
    echo 'Usage: bash run_gpu.sh PYTHON SITE_PACKAGES {smoke|primary|fallback|cache} SECONDS NEW_OUT [EXTRA...]' >&2
    exit 2
fi
python=$1; site=$2; mode=$3; seconds=$4; out=$5
shift 5
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
exec timeout --signal=TERM --kill-after=15 "$seconds" "$python" "$here/benchmark.py" \
    --model "$workspace/qualia-phase2a/inputs/primary" \
    --prior "$workspace/qualia-phase2a/inputs/primary-workload.json" \
    --workload "$here/development-workload.json" \
    --mode "$mode" --seconds "$seconds" --out "$out" "$@"
