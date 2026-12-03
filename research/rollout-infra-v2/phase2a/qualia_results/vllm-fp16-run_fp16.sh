#!/usr/bin/env bash
# Copy of frozen scripts/run_benchmark.sh with --dtype float16 (Phase 2A amendment 02). Usage: run_fp16.sh ENGINE PYTHON MODEL_DIR WORKLOAD NEW_JOB_DIR GPU
set -euo pipefail
here=$HOME/p2a/research/rollout-infra-v2/phase2a
engine=$1 python=$2 model=$3 workload=$4 out=$5 gpu=$6
source "$here/scripts/job_common.sh"
init_job "$out" "$gpu" "$python"
limit=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["benchmark_lane_seconds"])' "$here/protocol.json")
for suite in smoke full; do
    run_measured "$suite" "$limit" "$gpu" "$python" "$here/benchmark_fp16_amendment02.py" --engine "$engine" \
        --model-dir "$model" --workload "$workload" --device cuda --dtype float16 --suite "$suite" --out "$out/$suite"
done
