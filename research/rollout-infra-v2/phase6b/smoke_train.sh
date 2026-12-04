#!/usr/bin/env bash
# Software smoke of one allocation arm on training data only (two updates, no held-out access).
# Usage (WSL): bash smoke_train.sh SOURCE_ARCHIVE.tar.gz NEW_DIR ARM
set -euo pipefail
archive=$1 dir=$2 arm=$3
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
mkdir "$dir"
mkdir "$dir/runs"
tar -xzf "$archive" -C "$dir"
s=$dir/src/research/rollout-infra-v2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
"$root/venv/bin/python" -B "$s/phase5c/run.py" train --allocation "$arm" --seed 84143 --max-updates 2 --max-groups 8 \
    --workload "$s/phase6a/workload_c_v2_heldout2.json" --admission-workload "$s/phase5d/workload_c_v2.json" \
    --calibration "$s/phase5d/evidence/phase5d-local-001/d-confirm/calibration" --model "$root/qwen3-0.6b" \
    --out "$dir/runs/$arm" > "$dir/console.log" 2>&1
python3 - "$dir/runs/$arm" <<'EOF'
import json, sys
from pathlib import Path
home = Path(sys.argv[1])
result = json.loads((home / 'result.json').read_text())
print(result['status'], {k: result['state'][k] for k in ('version', 'groups', 'skipped', 'train_tokens', 'qualification_tokens')})
for line in (home / 'updates.jsonl').read_text().splitlines():
    u = json.loads(line)
    print('update group', u['group'], 'size', u.get('group_size', 4), 'target', u['target']['version'])
print('qualified', sorted(p.name for p in home.glob('qualified-v*.json')))
print('checkpoints', sorted(p.name for p in home.glob('checkpoint-*.json')))
EOF
