#!/usr/bin/env bash
# Phase 7A on the local RTX 5050 (Ubuntu WSL2), one GPU process at a time: CPU tests, equivalence gates,
# padded-geometry diagnostic, throughput benchmark, summary. No training and no held-out data.
# Usage (WSL): bash run_local.sh SOURCE_ARCHIVE.tar.gz NEW_RUN_ID
set -uo pipefail
archive=$1 run=$2
root=${LOCAL_WSL_ROOT:-"$HOME/phase3-local-vllm-0110-cu128"}
py=$root/venv/bin/python
model=$root/qwen3-0.6b
out=$root/phase7a-runs/$run
mkdir -p "$root/phase7a-runs"
mkdir "$out" || exit 2
tar -xzf "$archive" -C "$out"
(cd "$out/src" && sha256sum -c --quiet SOURCE.sha256) || exit 3
src=$out/src/research/rollout-infra-v2
runs=$out/runs
mkdir -p "$runs"
export PHASE5C_REVISION=$(cat "$out/src/REVISION") CUDA_CACHE_PATH=$root/cache/phase4a/shared/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
smi=/usr/lib/wsl/lib/nvidia-smi
"$smi" --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$runs/board-start.csv"
"$smi" --query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=200 > "$runs/board.csv" 2>/dev/null &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT
step() {
    # step NAME ALLOWED_EXIT_CODES COMMAND...: stop the campaign on any other exit code.
    local name=$1 allowed=$2
    shift 2
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    timeout --signal=TERM --kill-after=10s 5400 "$@" > "$runs/$name.console.log" 2>&1
    local status=$?
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
    if [[ " $allowed " != *" $status "* ]]; then
        printf 'STOPPED at %s (exit %s)\n' "$name" "$status" >> "$runs/campaign.txt"
        exit "$status"
    fi
}
step tests 0 env CUDA_VISIBLE_DEVICES= "$py" -B "$src/phase7a/test_phase7a.py"
# Exit 44 records failed equivalence gates; the benchmark still runs so the evidence is complete.
step equivalence "0 44" "$py" -u -B "$src/phase7a/hf_batched.py" equivalence --model "$model" --out "$runs/equivalence"
step diagnose 0 "$py" -u -B "$src/phase7a/diagnose_geometry.py" --model "$model" --out "$runs/diagnose"
step bench 0 "$py" -u -B "$src/phase7a/hf_batched.py" bench --model "$model" --out "$runs/bench"
step summarize 0 "$py" -B "$src/phase7a/summarize.py" "$runs" --archive "$src/phase7a/evidence/archive_timing.json" \
    --out "$runs/decision.json"
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" >> "$runs/campaign.txt"
