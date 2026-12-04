#!/usr/bin/env bash
# Launch one Phase 5C job on an HF A100 from a staged, uploaded source archive. Prints the job ID.
# Usage: bash launch_hf.sh REVISION RUN_ID SUBDIR TIMEOUT "RESTORE_SUBDIRS" JOB [WORKLOAD] [SEED]
set -euo pipefail
rev=$1 run=$2 sub=$3 timeout=$4 restore=$5
shift 5
repo=AILegend123/rlvr-phase5c-evidence
boot="set -euo pipefail
pip install -q --no-cache-dir transformers==4.57.1 safetensors==0.8.0
python -c \"from huggingface_hub import hf_hub_download as d; d('$repo', 'src/$rev.tar.gz', repo_type='dataset', local_dir='/tmp/boot')\"
tar -xzf /tmp/boot/src/$rev.tar.gz -C /tmp
(cd /tmp/src && sha256sum -c --quiet SOURCE.sha256)
test \"\$(cat /tmp/src/REVISION)\" = $rev
export PHASE5C_REVISION=$rev
bash /tmp/src/research/rollout-infra-v2/phase5c/cloud_job.sh $run $repo $sub $*"
HF_TOKEN=$(cat ~/.cache/huggingface/token) hf jobs run -d --flavor a100-large --timeout "$timeout" \
    --name "$run-$sub" --secrets HF_TOKEN -e "PHASE5C_RESTORE=$restore" \
    pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime bash -c "$boot" 2>&1 | grep -o 'id=[0-9a-f]*'
