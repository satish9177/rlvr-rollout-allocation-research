#!/usr/bin/env bash
# Run only on the separately authorized A100. No training, download, or publish.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "Usage: $0 PACKAGE_ARCHIVE CPYTHON_3_11_ARCHIVE MODEL_DIR FROZEN_WORKLOAD OUT_DIR" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
archive=$(realpath "$1")
python_archive=$(realpath "$2")
model=$(realpath "$3")
workload=$(realpath "$4")
out=$(realpath "$5")
[[ -s $out/audit-plan.json ]]
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
local_stage=$(mktemp -d "$HOME/fp16-audit.XXXXXX")
trap 'rm -rf -- "$local_stage"' EXIT
printf 'GPU audit start: '; date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
printf 'Extracting CPU-staged dependencies\n'
tar -xf "$archive" -C "$local_stage"
mkdir "$local_stage/cpython"
tar -xf "$python_archive" -C "$local_stage/cpython"
base_python="$local_stage/cpython/bin/python3.11"
printf 'Copying verified model to node-local disk\n'
cp -a "$model" "$local_stage/model"
run() {
    local env=$1; shift
    local stage=$1; shift
    local py="$local_stage/$env/bin/python"
    timeout --kill-after=30s 16m "$py" "$here/run_fp16_audit.py" "$stage" \
        --model-dir "$local_stage/model" --workload "$workload" --out "$out" "$@"
}
for e in hf vllm; do
    "$base_python" -m venv --without-pip "$local_stage/$e"
    "$local_stage/$e/bin/python" -c 'import sys, torch; assert sys.version_info[:2] == (3, 11) and torch.cuda.is_available(); print(sys.version, torch.__version__, torch.version.cuda)'
done
# Smoke checks structural integrity (token alignment, finite scores), not the numerical gate.
for e in hf vllm; do run "$e" generate --engine "$e" --smoke-only; done
run hf score --smoke-only
for e in hf vllm; do run "$e" generate --engine "$e"; done
run hf score
"$base_python" "$here/run_fp16_audit.py" summarize --out "$out"
printf 'GPU audit end: '; date -u
