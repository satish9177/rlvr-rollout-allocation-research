#!/usr/bin/env bash
# HF Jobs entry for the parallel campaign. Restores named run subdirectories, then runs one job and
# mirrors only that job's own subdirectory to the private dataset, every 120 s and at exit.
# Usage: bash cloud_job.sh RUN_ID DATASET_REPO SUBDIR JOB [WORKLOAD] [SEED]
#   PHASE5C_RESTORE="sub1 sub2" restores runs/RUN_ID/sub1 ... from the dataset before starting.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$1 repo=$2 sub=$3
shift 3
root=/tmp/phase5c
runs=$root/runs/$run
model=$root/qwen3-0.6b
mkdir -p "$runs/$sub" "$model"
receipt=$runs/$sub/job-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$receipt"
{
    date -u +%FT%TZ
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv
    python -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda)'
    printf 'revision=%s job=%s\n' "${PHASE5C_REVISION:-}" "$*"
} > "$receipt/board-start.txt" 2>&1
[[ $(python -c 'import torch; print(torch.__version__)') == 2.8.0+cu128 ]]
pip install --no-cache-dir transformers==4.57.1 safetensors==0.8.0 > "$receipt/pip.log" 2>&1
pip freeze > "$receipt/pip-freeze.txt"
python - "$model" "$repo" "runs/$run" "$root" ${PHASE5C_RESTORE:-} <<'EOF'
import sys
from huggingface_hub import snapshot_download
files = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
         'merges.txt', 'vocab.json', 'model.safetensors']
snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca',
                  local_dir=sys.argv[1], allow_patterns=files)
model, repo, prefix, root, *restore = sys.argv[1:]
if restore:
    snapshot_download(repo, repo_type='dataset', local_dir=root,
                      allow_patterns=[f'{prefix}/{name}/**' for name in restore])
EOF
printf 'setup_done %s\n' "$(date -u +%FT%TZ)" >> "$receipt/board-start.txt"
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=2000 > "$receipt/board.csv" 2>/dev/null &
python -B "$here/sync.py" "$runs/$sub" "$repo" "runs/$run/$sub" 120 &
set +e
bash "$here/jobs.sh" "$1" "$runs" "$model" "${@:2}"
status=$?
printf 'job_exit=%s %s\n' "$status" "$(date -u +%FT%TZ)" >> "$receipt/board-start.txt"
python -B "$here/sync.py" "$runs/$sub" "$repo" "runs/$run/$sub" once
exit $status
