# Qualia Phase 3 handoff

**Execution paused.** Both GPU launches timed out before they produced comparison data. The follow-up is a standalone bounded startup diagnostic. [Failure investigation and validation plan](PHASE_03_FAILURE_ROOT_CAUSE.md)

Run the batched cap calibration first if only one experiment fits. The calibration and cache trace can use separate assigned GPUs in parallel. Within the cache lane, smoke and full must run on the same assigned GPU and runtime in that order. This handoff does not allocate hardware or spending. The protocols freeze the settings and acceptance checks. [Cap protocol](phase3/CAP_VLLM_PROTOCOL_V1.md) · [Cache protocol](phase3/CACHE_TRACE_OPERATIONS_PROTOCOL_V1.md) · [CPU objective protocol](phase3/BEHAVIOR_IS_CPU_PROTOCOL_V1.md)

## Stage on Linux CPU

Use the commit containing this handoff on `research/v2-rollout-infra`. Run from the repository root. Use Linux x86-64 and Python 3.11, with roughly 30 GiB of free disk for wheels, checkpoint, environment and artifacts. Each GPU job expects one exclusive, full NVIDIA A100 80 GB with MIG disabled and a driver compatible with CUDA 12.8. The staged runtime pins vLLM 0.11.0, CUDA 12.8 PyTorch 2.8.0, Transformers 4.57.1 and `nvidia-ml-py==13.580.82`. Keep the venv and snapshot on fast storage accessible from the assigned node.

```bash
set -euo pipefail
P="$PWD/research/rollout-infra-v2/phase3"
STAGE="$HOME/phase3-v1-stage"
MODEL="$STAGE/qwen3-1.7b"
PACKET="$STAGE/cap-packet.json"
mkdir -p "$STAGE"
git rev-parse HEAD | tee "$STAGE/source-commit.txt"
python3.11 -m venv "$STAGE/venv"
PY="$STAGE/venv/bin/python"
"$PY" -m pip install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --report "$STAGE/pip-install-report.json" -r "$P/requirements-vllm-v1.txt"
"$PY" -m pip check
"$PY" -m pip freeze --all > "$STAGE/resolved-requirements.txt"

"$PY" - "$P" "$MODEL" <<'PYCODE'
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

phase, destination = map(Path, sys.argv[1:])
manifest = json.loads((phase / 'cap-calibration/manifest-budget-v2.json').read_text())
snapshot_download(repo_id=manifest['policy']['model'], revision=manifest['policy']['model_revision'],
                  local_dir=destination, allow_patterns=list(manifest['model_file_sha256']))
PYCODE

"$PY" -B "$P/cache_trace_ops_v1.py" verify-model --model "$MODEL"
"$PY" -B "$P/cap_vllm_v1.py" stage --model "$MODEL" --packet "$PACKET"
(cd "$P" && "$PY" -B -m unittest -v test_phase3_v1 test_behavior_is_v1)
bash -n "$P/run_phase3_gpu_v1.sh"
"$PY" -B "$P/cap_vllm_v1.py" plan | tee "$STAGE/cap-plan.json"
"$PY" -B "$P/cache_trace_ops_v1.py" plan --mode smoke | tee "$STAGE/cache-smoke-plan.json"
"$PY" -B "$P/cache_trace_ops_v1.py" plan --mode full | tee "$STAGE/cache-full-base-plan.json"
```

CPU staging should report context `2178` and packet digest `41c5d8a0afd8566d65f62949e8fdff7a23c31782c20890264ecd02a6737efa86`. An existing venv or pinned snapshot can be reused after the same checks. The run directory must support Linux file locking, atomic replacement, and file and directory `fsync`. Stage on the intended durable volume and verify its behavior before starting. Retain the checkout SHA and resolution report with the artifacts.

## Run cap calibration on the assigned A100

In each GPU job shell, set `P`, `STAGE`, `MODEL` and `PACKET` to the paths staged above. Set `OUT` to a durable directory under the job workspace. Use the quote for the assigned host as `RATE`. The names below identify one campaign. Choose new names for a new campaign.

```bash
set -euo pipefail
export PHASE3_PYTHON="$STAGE/venv/bin/python"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv
export CUDA_VISIBLE_DEVICES='GPU-REPLACE-WITH-ASSIGNED-UUID'
RATE=2.87
mkdir -p "$OUT"
bash "$P/run_phase3_gpu_v1.sh" cap 540 "$OUT/cap-vllm-v1-a100" \
  --model "$MODEL" --packet "$PACKET" --rate "$RATE"
```

The command includes the eight-token smoke in the same engine process. After a complete bank, release GPU time and score on CPU using the same tokenizer files and source checkout. The same staged venv can score on a CPU Linux host.

```bash
"$PHASE3_PYTHON" -B "$P/cap_vllm_v1.py" analyze \
  --model "$MODEL" --out "$OUT/cap-vllm-v1-a100"
```

Keep the sibling `*.runner.*` receipt and `identity.json`, `environment-packages.json`, `attempt-*.json` and `wave-00.json` through `wave-02.json`. CPU scoring creates `cap-rows.json` and `comparison.json` only for a complete, verified bank. Accept exactly 24 planned requests, 96 prefix rows, valid EOS and no missing wave. For a recoverable time stop, use the same command and directory only with the same identity and remaining authorized budget. Prior committed batches stay in place. One unfinished batch can repeat up to 16,384 generated tokens and the new process repeats startup and the eight-token smoke. Keep failed identities and incomplete banks, and allow a new version or output path only as appropriate. Never fill a vLLM bank with historical HF rows.

## Run cache trace on its assigned A100

Use the same shell setup, with that job's own assigned GPU UUID. First run both cache settings in smoke. Replan from the actual smoke receipt, then proceed only if the full forecast fits 1,500 active seconds and the remaining monetary envelope.

```bash
bash "$P/run_phase3_gpu_v1.sh" cache 520 "$OUT/cache-trace-ops-v1-smoke" \
  --mode smoke --model "$MODEL" --rate "$RATE"
SMOKE="$OUT/cache-trace-ops-v1-smoke/summary.json"
"$PHASE3_PYTHON" -B "$P/cache_trace_ops_v1.py" plan --mode full \
  --smoke-summary "$SMOKE" --rate "$RATE" | tee "$OUT/cache-trace-ops-v1-full-plan.json"

# Run the next command only after the replanned budget and actual remaining spend both fit.
bash "$P/run_phase3_gpu_v1.sh" cache 1500 "$OUT/cache-trace-ops-v1-full" \
  --mode full --smoke-summary "$SMOKE" --model "$MODEL" --rate "$RATE"
```

Keep the sibling runner receipts, both configurations, environment manifests, startup and engine details, per-cell ledgers, block timing, failure receipts and summaries. The smoke acceptance status is `smoke_passed`. Full acceptance requires `complete`, all 12 cells, all cold/cache and trace parity checks, matched KV allocation, and all three pairs. Report the four cell types within each repeat and the ratio of ratios, using only the completed summary. A timeout can leave fewer artifacts than the soft stop. Preserve the directory and stdout and stop. A new cache execution starts in a fresh directory and keeps the six-engine order. The historical table and partial evidence remain separate.

## Budget before provisioning

| Lane | Token ceiling or frozen volume | Active planning estimate | Example hard wall |
| --- | ---: | ---: | ---: |
| Cap calibration | 49,152 bank + 8 smoke | 476 s at 200 generated tok/s, 353 s at 400, 291 s at 800 | 540 s |
| Cache smoke | 6,244 timed + 820 probe | 494 s | 520 s |
| Cache full | 456,648 timed + 3,072 probe | 1,482 s before the smoke-based adjustment | 1,500 s |

The cap throughput figures are planning scenarios, using all 24 responses at the maximum length. At the conservative rate the figure includes 200 seconds for preflight and startup, 246 for decoding, 15 for wave overhead, and 15 for finalization. The cache smoke and full limits separately include two and six engine starts. The cap engine reserves 50% of board memory for vLLM and uses eight request slots. The cache lane retains its historical 75% memory fraction and 32 slots.

At $2.87/h, cap's 540-second wall plus 10 seconds of kill grace and 300 seconds of provider setup, transfer and idle allowance is about **$0.68**. Cache smoke plus full, two kill-grace allowances and 300 seconds of external allowance is about **$1.87**. These are prospective upper windows at the example rate. Compare the actual quoted rate and available headroom with prior charges and any additional provisioned time. Charge the setup and shutdown of each separate GPU, as well as any failed or repeated work. If either envelope does not fit, stop at the completed stage and release the GPU promptly. Retain provider timing and billing receipts separately from process estimates. No incomplete file becomes a completed comparison, and no run here authorizes live GRPO or a new correction objective.
