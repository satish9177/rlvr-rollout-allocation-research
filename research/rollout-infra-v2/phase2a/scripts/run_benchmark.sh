#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 6 || ! $1 =~ ^(hf|vllm|sglang)$ ]]; then
    echo "Usage: $0 hf|vllm|sglang PYTHON MODEL_DIR WORKLOAD_JSON NEW_JOB_DIR GPU_INDEX_OR_UUID" >&2
    exit 2
fi
engine=$1 python=$2 model=$3 workload=$4 out=$5 gpu=$6
source "$here/scripts/job_common.sh"
init_job "$out" "$gpu" "$python"
limit=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["benchmark_lane_seconds"])' "$here/protocol.json")
for suite in smoke full; do
    run_measured "$suite" "$limit" "$gpu" "$python" "$here/benchmark.py" --engine "$engine" \
        --model-dir "$model" --workload "$workload" --device cuda --dtype bfloat16 --suite "$suite" --out "$out/$suite"
done
