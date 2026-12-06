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
    "$v2/phase7b/run_local.sh" "$v2/phase7b/analyze.py" "$v2/phase7b/test_phase7b.py" "$v2/phase7b/make_eval_smoke.py"
    "$v2/phase7b/bank_eval_smoke.json" "$v2/phase7b/workload_eval_smoke.json"
    "$v2/phase7a/evidence/phase7a-local-001/decision.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/groups.jsonl.gz"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/updates.jsonl"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/iterations.jsonl.gz"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/result.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/optimizer/v024.pt"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v000.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v001.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v002.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v003.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v004.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v005.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v006.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v007.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v008.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v009.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v010.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v011.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v012.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v013.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v014.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v015.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v016.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v017.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v018.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v019.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v020.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v021.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v022.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v023.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/qualified-v024.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-001.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-002.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-003.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-004.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-005.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-006.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-007.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-008.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-009.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-010.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-011.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-012.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-013.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-014.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-015.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-016.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-017.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-018.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-019.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-020.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-021.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-022.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-023.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/checkpoint-024.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v019/policy.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v019/adapter_config.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v019/adapter_model.safetensors"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024/policy.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024/adapter_config.json"
    "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024/adapter_model.safetensors"
    "$v2/phase5b/design.py" "$v2/phase5a/hf_arithmetic_bank_v3.json" "$v2/phase5a/freeze_hf_bank.py"
    "$v2/phase4d/arithmetic_v1.py" "$v2/phase4d/learning_manifest_answer_v2.json"
    "$v2/phase4c/common.py" "$v2/phase4c/reference.py" "$v2/phase4b/adapter.py" "$v2/phase4b/contract.py"
    "$v2/phase3/infra_v1.py" "$v2/phase3/startup_timing.py" "$v2/phase2a/protocol.json"
    "$v2/grpo_update.py" "$v2/collector.py" "$v2/rollout_policy.py" "$v2/sampling_contract.py"
    research/experiments/verifier.py research/sara-grpo-training/grpo_core.py
    "$v2/phase7c/schedules.py" "$v2/phase7c/freeze.py" "$v2/phase7c/analyze.py" "$v2/phase7c/test_phase7c.py"
    "$v2/phase7c/run_local.sh" "$v2/phase7c/bank_c_v2_heldout3.json" "$v2/phase7c/workload_c_v2_heldout3.json"
    "$v2/phase7c/freeze_audit.json" "$v2/phase5c/freeze_banks.py" "$v2/phase4d/learning_manifest.json"
    "$v2/phase8a/profile_gpu.py" "$v2/phase8a/instrumented.py" "$v2/phase8a/run_local.sh"
    "$v2/phase8b/graph_decode.py" "$v2/phase8b/qualify_graph.py" "$v2/phase8b/test_phase8b.py" "$v2/phase8b/run_local.sh"
    "$v2/phase8c/analyze.py" "$v2/phase8c/test_phase8c.py" "$v2/phase8c/run_local.sh"
    "$v2/phase7c/evidence/phase7c-local-001/phase7c.json"
    "$v2/phase8d/freeze.py" "$v2/phase8d/analyze.py" "$v2/phase8d/test_phase8d.py" "$v2/phase8d/run_local.sh"
    "$v2/phase8d/bank_c_v2_heldout4.json" "$v2/phase8d/workload_c_v2_heldout4.json"
    "$v2/phase8d/freeze_audit.json" "$v2/phase8d/order.json"
    "$v2/phase9a/simulator.py" "$v2/phase9a/engine.py" "$v2/phase9a/test_phase9a.py" "$v2/phase9a/freeze.py"
    "$v2/phase9a/benchmark.json" "$v2/phase9a/qualify.py" "$v2/phase9a/analyze.py" "$v2/phase9a/run_local.sh"
    "$v2/phase9b/blocks.py" "$v2/phase9b/paged_sim.py" "$v2/phase9b/paged_engine.py" "$v2/phase9b/test_phase9b.py"
    "$v2/phase9b/freeze.py" "$v2/phase9b/pressure.json" "$v2/phase9b/qualify_paged.py" "$v2/phase9b/analyze_paged.py"
    "$v2/phase9b/run_local.sh"
    "$v2/phase9c/chunked.py" "$v2/phase9c/chunked_sim.py" "$v2/phase9c/chunked_engine.py" "$v2/phase9c/test_phase9c.py"
    "$v2/phase9c/freeze.py" "$v2/phase9c/validation.json" "$v2/phase9c/qualify_chunked.py" "$v2/phase9c/analyze_chunked.py"
    "$v2/phase9c/predict.py" "$v2/phase9c/run_local.sh" "$v2/phase9c/references.json"
    "$v2/phase9e/varlen.py" "$v2/phase9e/oracle.py" "$v2/phase9e/cases.py" "$v2/phase9e/varlen_engine.py"
    "$v2/phase9e/board.py" "$v2/phase9e/dev_gpu.py" "$v2/phase9e/qualify_varlen.py" "$v2/phase9e/analyze_varlen.py"
    "$v2/phase9e/shapes.json" "$v2/phase9e/test_phase9e.py" "$v2/phase9e/run_local.sh"
)
# Phases 8C/8D: the archived Phase 7C batched receipts, reproduction references of the fresh batched arms.
while IFS= read -r path; do inputs+=("$path"); done < <(git -C "$repo" ls-files "$v2/phase7c/evidence/phase7c-local-001/batched-*")
# Phase 7C: the archived Phase 6B fixed4 runs of the other two historical seeds, for the reproduction gate.
for seed in 84143 84163; do
    while IFS= read -r path; do inputs+=("$path"); done         < <(git -C "$repo" ls-files "$v2/phase6b/evidence/phase6b-local-001/fixed4/train-$seed")
done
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
        *.safetensors|*.gz|*.pt) cp "$repo/$path" "$stage/src/$path" ;;
        *) tr -d '\r' < "$repo/$path" > "$stage/src/$path" ;;
    esac
    [[ $(git -C "$repo" hash-object --no-filters "$stage/src/$path") == "$expected" ]] \
        || { echo "Staged bytes differ from the Git blob for $path" >&2; exit 1; }
done
printf '%s\n' "$revision" > "$stage/src/REVISION"
(cd "$stage/src" && sha256sum "${inputs[@]}") > "$stage/src/SOURCE.sha256"
tar -C "$stage" -czf "$archive" src
echo "$revision $archive"
