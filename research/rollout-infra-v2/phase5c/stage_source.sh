#!/usr/bin/env bash
# Build the job's source archive from checkout files verified against the committed Git blob IDs.
# Usage: bash stage_source.sh OUTPUT.tar.gz
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
archive=$(realpath -m "$1")
v2=research/rollout-infra-v2
inputs=(
    "$v2/phase5c/run.py" "$v2/phase5c/adapter8.py" "$v2/phase5c/pipeline.sh" "$v2/phase5c/cloud_entry.sh"
    "$v2/phase5c/sync.py" "$v2/phase5c/workload_answer_only_v1.json" "$v2/phase5c/jobs.sh" "$v2/phase5c/cloud_job.sh"
    "$v2/phase5c/arithmetic_v2.py" "$v2/phase5c/bank_b_v2.json" "$v2/phase5c/bank_c_easy_v1.json"
    "$v2/phase5c/workload_b_verifier_v2.json" "$v2/phase5c/workload_c_easy_v1.json"
    "$v2/phase5d/bank_c_v2.json" "$v2/phase5d/workload_c_v2.json"
    "$v2/phase5d/evidence/phase5d-local-001/d-confirm/calibration/calibration.json"
    "$v2/phase6a/bank_c_v2_heldout2.json" "$v2/phase6a/workload_c_v2_heldout2.json" "$v2/phase6a/replay_results.json"
    "$v2/phase6b/allocation.py" "$v2/phase6b/decide.py" "$v2/phase6b/endpoints.py" "$v2/phase6b/reproduce_check.py"
    "$v2/phase6b/analyze.py" "$v2/phase6b/run_local.sh"
    "$v2/phase7a/batched.py" "$v2/phase7a/hf_batched.py" "$v2/phase7a/diagnose_geometry.py" "$v2/phase7a/summarize.py"
    "$v2/phase7a/test_phase7a.py" "$v2/phase7a/run_local.sh" "$v2/phase7a/archive_timing.py"
    "$v2/phase7a/evidence/archive_timing.json"
    "$v2/phase7a/integration_check.py" "$v2/phase7a/integration_local.sh"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/groups.jsonl.gz"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/updates.jsonl"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v000.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v001.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v002.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024/policy.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024/adapter_config.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024/adapter_model.safetensors"
    "$v2/phase5b/design.py" "$v2/phase5a/hf_arithmetic_bank_v3.json" "$v2/phase5a/freeze_hf_bank.py"
    "$v2/phase4d/arithmetic_v1.py" "$v2/phase4d/learning_manifest_answer_v2.json"
    "$v2/phase4c/common.py" "$v2/phase4c/reference.py" "$v2/phase4b/adapter.py" "$v2/phase4b/contract.py"
    "$v2/phase3/infra_v1.py" "$v2/phase3/startup_timing.py" "$v2/phase2a/protocol.json"
    "$v2/grpo_update.py" "$v2/collector.py" "$v2/rollout_policy.py" "$v2/sampling_contract.py"
    research/experiments/verifier.py research/sara-grpo-training/grpo_core.py
)
revision=$(git -C "$repo" rev-parse HEAD)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
export GIT_NO_LAZY_FETCH=1
for path in "${inputs[@]}"; do
    expected=$(git -C "$repo" rev-parse "$revision:$path")
    actual=$(git -C "$repo" -c core.autocrlf=true hash-object --path="$path" "$repo/$path")
    [[ $actual == "$expected" ]] || { echo "Git identity mismatch for $path" >&2; exit 1; }
    mkdir -p "$stage/src/$(dirname "$path")"
    # Normalize text to LF so shell scripts and hashes match the committed blobs on Linux; copy binaries as is.
    case "$path" in
        *.safetensors|*.gz) cp "$repo/$path" "$stage/src/$path" ;;
        *) tr -d '\r' < "$repo/$path" > "$stage/src/$path" ;;
    esac
    [[ $(git -C "$repo" hash-object --no-filters "$stage/src/$path") == "$expected" ]] \
        || { echo "Staged bytes differ from the Git blob for $path" >&2; exit 1; }
done
printf '%s\n' "$revision" > "$stage/src/REVISION"
(cd "$stage/src" && sha256sum "${inputs[@]}") > "$stage/src/SOURCE.sha256"
tar -C "$stage" -czf "$archive" src
echo "$revision $archive"
