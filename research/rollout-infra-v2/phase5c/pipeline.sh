#!/usr/bin/env bash
# Gated Phase 5C pipeline. Each stage is a fresh process; a failed gate stops all dependent stages.
# Usage: bash pipeline.sh OUT_DIR MODEL_DIR [FIRST_STAGE]
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out=$1
model=$2
first=${3:-screen}
py=${PYTHON:-python}
mkdir -p "$out"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
order=(screen confirm qualify-v0 qualify-synthetic pilot seeds evaluate)
active=0

sync_now() {
    if [[ -n ${PHASE5C_SYNC_REPO:-} ]]; then
        HF_HUB_OFFLINE=0 "$py" -B "$here/sync.py" "$out" "$PHASE5C_SYNC_REPO" "$PHASE5C_SYNC_PATH" once || true
    fi
}

stage() {
    local name=$1 limit=$2
    shift 2
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$out/stages.txt"
    timeout --signal=TERM --kill-after=10s "$limit" "$py" -u -B "$here/run.py" "$@" 2>&1 \
        | grep --line-buffered -v '"scope":' | tee -a "$out/$name.console.log"
    local status=${PIPESTATUS[0]}
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$out/stages.txt"
    sync_now
    return "$status"
}

stop() {
    printf 'STOPPED at %s (exit %s)\n' "$1" "$2" | tee -a "$out/stages.txt"
    sync_now
    exit "$2"
}

runs() {
    [[ $active == 1 || $1 == "$first" ]] && active=1
    [[ $active == 1 ]]
}

cal=(--calibration "$out/confirm")
if runs screen; then
    stage screen 1800 screen --model "$model" --out "$out/screen" || stop screen $?
fi
if runs confirm; then
    stage confirm 3600 confirm --model "$model" --out "$out/confirm" || stop confirm $?
fi
if runs qualify-v0; then
    stage qualify-v0 1800 qualify --kind v0 --model "$model" "${cal[@]}" --out "$out/qualify-v0" \
        || stop qualify-v0 $?
fi
if runs qualify-synthetic; then
    stage qualify-synthetic 1800 qualify --kind synthetic --model "$model" "${cal[@]}" \
        --out "$out/qualify-synthetic" || stop qualify-synthetic $?
fi
pilot_updates=8 pilot_groups=32 seed_updates=24 seed_groups=96
if [[ ${PHASE5C_SMOKE:-} == 1 ]]; then
    pilot_updates=2 pilot_groups=6 seed_updates=3 seed_groups=8
fi
if runs pilot; then
    stage pilot-84121 5400 train --seed 84121 --max-updates "$pilot_updates" --max-groups "$pilot_groups" \
        --model "$model" "${cal[@]}" --out "$out/train-84121" || stop pilot $?
    cp "$out/train-84121/result.json" "$out/train-84121/pilot-result.json"
    "$py" -u -B "$here/run.py" pilot-gate --out "$out/train-84121" | tee -a "$out/pilot-gate.console.log"
    status=${PIPESTATUS[0]}
    sync_now
    [[ $status == 0 ]] || stop pilot-gate "$status"
fi
if runs seeds; then
    # Independent seeds run as concurrent processes on the one device. Each keeps its own policy chain.
    # PHASE5C_PARALLEL=0 runs them one at a time where board memory cannot hold three processes.
    pids=()
    failed=0
    for seed in 84121 84143 84163; do
        if [[ ${PHASE5C_PARALLEL:-1} == 1 ]]; then
            stage "train-$seed" 5400 train --seed "$seed" --max-updates "$seed_updates" \
                --max-groups "$seed_groups" --model "$model" "${cal[@]}" --out "$out/train-$seed" > /dev/null &
            pids+=($!)
        else
            stage "train-$seed" 5400 train --seed "$seed" --max-updates "$seed_updates" \
                --max-groups "$seed_groups" --model "$model" "${cal[@]}" --out "$out/train-$seed" > /dev/null \
                || { failed=$?; break; }
        fi
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=$?
    done
    [[ $failed == 0 ]] || stop seeds "$failed"
fi
if runs evaluate; then
    stage evaluate 5400 evaluate --model "$model" "${cal[@]}" --runs "$out" --out "$out/evaluate" \
        || stop evaluate $?
fi
printf 'COMPLETED %s\n' "$(date -u +%FT%TZ)" | tee -a "$out/stages.txt"
sync_now
