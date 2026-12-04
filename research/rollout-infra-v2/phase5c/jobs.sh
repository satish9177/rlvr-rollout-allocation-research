#!/usr/bin/env bash
# Phase 5C parallel campaign jobs. Each job writes only its own subdirectory of RUN_ROOT.
# Usage: bash jobs.sh JOB RUN_ROOT MODEL [WORKLOAD b|c] [SEED]
#   infra                      rank-8 Q/V LoRA infrastructure qualification at cap 64   -> a-infra
#   confirm W                  fresh development confirmation of workload W             -> W-confirm
#   qualify W                  v0 and synthetic qualification at W's admitted cap       -> W-qualify
#   pilot W                    seed-84121 eight-update feasibility pilot and gate        -> train-84121
#   seed W S                   seed S to 24 qualified updates (84121 resumes the pilot)  -> train-S
#   evaluate W                 frozen control and qualified endpoints, held-out          -> evaluate-W
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
job=$1 root=$2 model=$3 w=${4:-} seed=${5:-}
py=${PYTHON:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TZ=UTC
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case $w in
    b) workload=(--workload "$here/workload_b_verifier_v2.json") ;;
    c) workload=(--workload "$here/workload_c_easy_v1.json") ;;
    d) workload=(--workload "$here/../phase5d/workload_c_v2.json") ;;
    '') workload=() ;;
    *) echo "Unknown workload $w" >&2; exit 2 ;;
esac
cal=(--calibration "$root/$w-confirm/calibration")

run() {
    local sub=$1 name=$2 limit=$3
    shift 3
    mkdir -p "$sub"
    printf '%s start %s\n' "$name" "$(date -u +%FT%TZ)" >> "$sub/stages.txt"
    timeout --signal=TERM --kill-after=10s "$limit" "$py" -u -B "$here/run.py" "$@" 2>&1 \
        | grep --line-buffered -v '"scope":' | tee -a "$sub/$name.console.log"
    local status=${PIPESTATUS[0]}
    printf '%s exit=%s %s\n' "$name" "$status" "$(date -u +%FT%TZ)" >> "$sub/stages.txt"
    return "$status"
}

case $job in
    infra)
        s=$root/a-infra
        run "$s" qualify-v0 1200 qualify --kind v0 --cap 64 --model "$model" --out "$s/qualify-v0" || exit $?
        run "$s" qualify-synthetic 1200 qualify --kind synthetic --cap 64 --model "$model" \
            --out "$s/qualify-synthetic" || exit $?
        run "$s" infra-first 1200 infra --phase first --cap 64 --model "$model" --out "$s/infra-first" || exit $?
        run "$s" infra-resume 1200 infra --phase resume --cap 64 --model "$model" --runs "$s/infra-first" \
            --out "$s/infra-resume" ;;
    confirm)
        s=$root/$w-confirm
        run "$s" confirm 3600 confirm "${workload[@]}" --model "$model" --out "$s/calibration" ;;
    qualify)
        s=$root/$w-qualify
        run "$s" qualify-v0 1800 qualify --kind v0 "${workload[@]}" "${cal[@]}" --model "$model"             --out "$s/qualify-v0" || exit $?
        run "$s" qualify-synthetic 1800 qualify --kind synthetic "${workload[@]}" "${cal[@]}" --model "$model"             --out "$s/qualify-synthetic" ;;
    pilot)
        s=$root/train-84121
        run "$s" pilot 5400 train --seed 84121 --max-updates 8 --max-groups 32 "${workload[@]}" "${cal[@]}" \
            --model "$model" --out "$s" || exit $?
        cp "$s/result.json" "$s/pilot-result.json"
        "$py" -u -B "$here/run.py" pilot-gate --out "$s" | tee -a "$s/pilot-gate.console.log"
        exit "${PIPESTATUS[0]}" ;;
    seed)
        s=$root/train-$seed
        run "$s" "train-$seed" 5400 train --seed "$seed" --max-updates 24 --max-groups 96 "${workload[@]}" \
            "${cal[@]}" --model "$model" --out "$s" ;;
    evaluate)
        s=$root/evaluate-$w
        run "$s" evaluate 5400 evaluate "${workload[@]}" "${cal[@]}" --runs "$root" --model "$model" \
            --out "$s/evaluate" ;;
    *) echo "Unknown job $job" >&2; exit 2 ;;
esac
