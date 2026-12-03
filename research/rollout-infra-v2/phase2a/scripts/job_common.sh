#!/usr/bin/env bash
# Source from one Phase 2A GPU job, after checking its arguments.

init_job() {
    local out=$1 gpu=$2 python=$3
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -- "$out"
    export CUDA_VISIBLE_DEVICES="$gpu"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
    export HF_HOME="${HF_HOME:-$(realpath "$out")/cache/huggingface}"
    export XDG_CACHE_HOME="$(realpath "$out")/cache"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    export PHASE2A_JOB_DIR="$out"
    probe_pid=
    start_seconds=$SECONDS
    trap finish_job EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    timeout 60s "$python" -m pip check > "$out/pip-check.txt" 2>&1
    timeout 60s "$python" -m pip freeze > "$out/pip-freeze.txt"
    timeout 90s "$python" "$here/collect_env.py" --gpu "$gpu" --out "$out/hardware.json" \
        > "$out/hardware-check.log" 2>&1
}

stop_telemetry() {
    if [[ -n ${probe_pid:-} ]]; then
        kill "$probe_pid" 2>/dev/null || true
        wait "$probe_pid" 2>/dev/null || true
        probe_pid=
    fi
}

finish_job() {
    local rc=$?
    stop_telemetry
    printf '{"exit_code": %s, "wrapper_elapsed_seconds": %s}\n' \
        "$rc" "$((SECONDS - ${start_seconds:-0}))" > "$PHASE2A_JOB_DIR/job_exit.json"
}

run_measured() {
    local name=$1 limit=$2 gpu=$3
    shift 3
    local remaining=$((limit - (SECONDS - start_seconds)))
    if ((remaining <= 0)); then
        echo 'Phase 2A lane time limit reached.' >&2
        return 124
    fi
    nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw \
        --format=csv,noheader,nounits --loop-ms=200 \
        > "$PHASE2A_JOB_DIR/$name.telemetry.csv" 2> "$PHASE2A_JOB_DIR/$name.telemetry.stderr.log" &
    probe_pid=$!
    local rc=0
    timeout --kill-after=20s "${remaining}s" "$@" > "$PHASE2A_JOB_DIR/$name.console.log" 2>&1 || rc=$?
    stop_telemetry
    return "$rc"
}
