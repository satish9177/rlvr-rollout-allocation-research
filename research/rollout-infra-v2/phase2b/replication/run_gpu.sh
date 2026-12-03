#!/usr/bin/env bash
# Invoke from workspace root under an outer timeout of 25 minutes.
set -euo pipefail
w=$PWD
s="$w/v2-stage"
out="$s/replication"
r="$w/qualia-phase2a/inputs"
p="$HOME/v2-frozen-runtime/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
printf 'Start: '; date -u
trap 'rc=$?; printf "Finish: "; date -u; echo "Exit: $rc"' EXIT
if [[ ! -x "$p" ]]; then
    bash "$s/bootstrap_gpu_env.sh" "$w"
fi
uv pip install --python "$p" --offline --no-index --no-deps "$s"/wheels/accelerate-1.16.0-*.whl "$s"/wheels/peft-0.17.1-*.whl
"$p" -m pip check
"$p" -m pip freeze | tee "$out/environment.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv | tee "$out/device.csv"
file="$w/phase2a-repo/research/rollout-infra-v2/phase2b/replication/replicate.py"
opts=(--model "$r/primary" --packet "$r/primary-workload.json" --out "$out")
"$p" "$file" generate "${opts[@]}" --smoke
"$p" "$file" score "${opts[@]}" --smoke
"$p" "$file" generate "${opts[@]}"
"$p" "$file" score "${opts[@]}"
