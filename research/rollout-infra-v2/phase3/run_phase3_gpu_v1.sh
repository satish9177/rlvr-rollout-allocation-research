#!/usr/bin/env bash
# Run one pre-staged job with a hard wall bound and a separate, retained console receipt.
set -euo pipefail
if [[ $# -lt 3 || ! $2 =~ ^[1-9][0-9]{0,3}$ ]] || (( $2 > 1500 )); then
    echo 'Usage: run_phase3_gpu_v1.sh {cap|cache} SECONDS OUT [runner arguments]' >&2
    exit 2
fi
case $1 in
    cap) runner=cap_vllm_v1.py ;;
    cache) runner=cache_trace_ops_v1.py ;;
    *) echo 'Choose cap or cache' >&2; exit 2 ;;
esac
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
seconds=$2
out=$3
shift 3
: "${PHASE3_PYTHON:?Set PHASE3_PYTHON to the staged Python 3.11 executable}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one full A100 UUID}"
if [[ ! -x $PHASE3_PYTHON || $CUDA_VISIBLE_DEVICES != GPU-* || $CUDA_VISIBLE_DEVICES == *,* ]]; then
    echo 'Missing staged Python or invalid GPU UUID' >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
log=$(mktemp "${out%/}.runner.XXXXXX")
printf 'Started UTC %s, wall limit %ss, GPU %s\n' "$(date -u +%FT%TZ)" "$seconds" "$CUDA_VISIBLE_DEVICES" | tee -a "$log"
started=$SECONDS
export PYTHONUNBUFFERED=1
export PHASE3_STARTUP_JOURNAL="$log.startup"
printf 'Launching interpreter %s with startup journal prefix %s\n' "$PHASE3_PYTHON" "$PHASE3_STARTUP_JOURNAL" | tee -a "$log"
set +e
timeout --signal=TERM --kill-after=10s "${seconds}s" "$PHASE3_PYTHON" -B "$here/$runner" \
    run "$@" --out "$out" --seconds "$seconds" 2>&1 | tee -a "$log"
status=$?
set -e
printf 'Finished UTC %s, launcher seconds %s, exit %s\n' "$(date -u +%FT%TZ)" "$((SECONDS - started))" "$status" | tee -a "$log"
exit "$status"
