#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 8 ]]; then
    echo "Usage: $0 HF_PYTHON MODEL_DIR WORKLOAD_JSON NEW_JOB_DIR GPU_INDEX_OR_UUID HF_JOB VLLM_JOB SGLANG_JOB" >&2
    exit 2
fi
python=$1 model=$2 workload=$3 out=$4 gpu=$5
source "$here/scripts/job_common.sh"
init_job "$out" "$gpu" "$python"
run_measured audit 600 "$gpu" "$python" "$here/score_backend_audits.py" --model-dir "$model" \
    --workload "$workload" --out "$out/backend_scores.json" --input \
    "$6/full/selected_logprobs.json" "$7/full/selected_logprobs.json" "$8/full/selected_logprobs.json"
