#!/usr/bin/env bash
# HF Jobs entry: pinned packages, pinned checkpoint, board monitor, periodic durable sync, gated pipeline.
# Usage: bash cloud_entry.sh RUN_ID DATASET_REPO [FIRST_STAGE]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$1
repo=$2
first=${3:-screen}
root=/tmp/phase5c
out=$root/runs/$run
model=$root/qwen3-0.6b
mkdir -p "$out" "$model"
export PHASE5C_SYNC_REPO=$repo PHASE5C_SYNC_PATH=runs/$run
{
    date -u +%FT%TZ
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv
    python -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda)'
} > "$out/board-start.txt" 2>&1
if [[ $(python -c 'import torch; print(torch.__version__)') != 2.8.0+cu128 ]]; then
    pip install --no-cache-dir torch==2.8.0 triton==3.4.0 --index-url https://download.pytorch.org/whl/cu128
fi
pip install --no-cache-dir transformers==4.57.1 safetensors==0.8.0 > "$out/pip.log" 2>&1
pip freeze > "$out/pip-freeze.txt"
python - "$model" <<'EOF'
import sys
from huggingface_hub import snapshot_download
files = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
         'merges.txt', 'vocab.json', 'model.safetensors']
snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca',
                  local_dir=sys.argv[1], allow_patterns=files)
EOF
if [[ $first != screen ]]; then
    # Resume: restore the durable run state before continuing from the named stage.
    python - "$repo" "runs/$run" "$root" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type='dataset', allow_patterns=[sys.argv[2] + '/**'], local_dir=sys.argv[3])
EOF
fi
printf 'setup_done %s\n' "$(date -u +%FT%TZ)" >> "$out/board-start.txt"
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=2000 > "$out/board.csv" 2>/dev/null &
python -B "$here/sync.py" "$out" "$repo" "runs/$run" 180 &
set +e
bash "$here/pipeline.sh" "$out" "$model" "$first"
status=$?
python -B "$here/sync.py" "$out" "$repo" "runs/$run" once
exit $status
