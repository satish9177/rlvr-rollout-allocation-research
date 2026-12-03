#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 4 ]]; then
    echo "Usage: $0 HF_PYTHON MODEL_ROOT NEW_JOB_DIR GPU_INDEX_OR_UUID" >&2
    exit 2
fi
python=$1 models=$2 out=$3 gpu=$4
source "$here/scripts/job_common.sh"
init_job "$out" "$gpu" "$python"
limit=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["numerics"]["lane_seconds"])' "$here/protocol.json")
run_measured numerics "$limit" "$gpu" "$python" "$here/numerics.py" --model-root "$models" --out "$out/cases" --suite full
