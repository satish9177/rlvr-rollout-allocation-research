# FP16 selected-token follow-up: predeclared protocol

This audit isolates the FP16 inference-to-training score discrepancy from Phase 2A. It does not modify Phase 2A, replace its decision, measure throughput, or run GRPO.

## Population and gate

- **Fresh:** From the pinned development manifest, exclude every Phase 2A warmup and benchmark prompt by ID and rendered token sequence. Order remaining rows by canonical SHA-256 of `["fp16-fresh-audit-v1", id]`; take the first 32 unique eligible rendered prompts at the original prompt-token cap. These are fresh to the Phase 2A packet, not an untouched model-evaluation holdout. Save IDs, tokenized texts, level and subject before generation. The pinned plan digest is `2df364f0936b1a528af38d8889c46f35057dbed2622a697b6dde35dca86da311`.
- **Fresh sampling:** Each engine independently generates 32 trajectories per trial seed (`1729` and `8675309`), one draw per prompt and seed. Run four ordered waves of eight requests per seed, temperature 1, unfiltered sampling, stop on EOS or 128 generated tokens. vLLM uses hashed per-request seeds; Hugging Face uses the first hashed request seed as its wave RNG seed, as in Phase 2A. Seed labels pair requested conditions; they do not imply matched sampled trajectories across engines.
- **Original replay:** Rescore the original raw captured tokens against a new pinned HF FP16 forward, including the previous outlier. Separately regenerate the original eight-request sampled wave with its original prompt IDs, draw order, seeds and 8-token cap; compare token prefixes, and compare regenerated backend scores to archived backend scores only when the full token sequence matches. The regenerated wave does not reproduce the prior full throughput benchmark warmup history. These observations and smoke rows never count toward the fresh gate.
- **Reference:** Use the original A100 80 GB class and pinned FP16 primary Qwen checkpoint, existing Phase 2A HF/vLLM adapters, and `score_response` on each engine's own exact emitted IDs in an unpadded, dropout-free HF training-mode SDPA forward with KV cache disabled. Gate against the emitted selected-token scores using the original FP32 comparator. Each engine requires all 64 fresh trajectories to score finite, within maximum absolute log-probability error ≤ 0.05 and mean absolute error ≤ 0.02 per response. Report missing rows as incomplete, and never rerun or retune because a valid row failed. A fresh pass is scoped to these conditions and does not override an unresolved original failure or authorize live training.
- **Diagnosis:** Keep the per-token backend and forward log probabilities, the largest signed delta and token index/ID, and a repeated same-token forward for failed rows. For original stored tokens, compare the archived teacher to the replayed teacher. Recompute the differences and importance ratios independently from the stored FP32 vectors in FP64, compare to the training code's FP32 subtraction followed by FP64 exponentiation, and count ratios outside `[0.8, 1.2]`. A stable log-score delta that survives both arithmetic paths indicates disagreement in selected scores; it does not identify the upstream kernel or establish an effect on the GRPO objective. The clip check is descriptive and never changes the log-probability gate.

## CPU staging and verification

Run from the workspace root. Staging uses the recorded Phase 2A FP16 freeze files and one local uv cache so identical CUDA wheels can be hard-linked. The archive contains only both environments' `site-packages`; venv executables are created after extraction using the separately archived CPython. GPU execution does not install packages or download weights.

```bash
set -eu
W=$PWD
D="$W/phase2a-repo/research/rollout-infra-v2/phase2b/numerics"
R="$W/phase2a-repo/research/rollout-infra-v2/phase2a/qualia_results"
S="$W/phase2a-stage/fp16-audit"
P="$HOME/fp16-audit-stage"
mkdir -p "$P" "$S"
for e in hf vllm; do
    uv venv --python /usr/bin/python3.11 "$P/$e"
    uv pip install --link-mode hardlink --python "$P/$e/bin/python" -r "$R/$e-fp16/pip-freeze.txt"
    uv pip check --python "$P/$e/bin/python"
done
tar -C "$P" -cf "$S/packages.tar.partial" hf/lib/python3.11/site-packages vllm/lib/python3.11/site-packages
mv "$S/packages.tar.partial" "$S/packages.tar"
uv python install 3.11.17
py=$(uv python find --managed-python 3.11.17)
tar -C "$(dirname "$(dirname "$py")")" -cf "$S/cpython311.tar.partial" .
mv "$S/cpython311.tar.partial" "$S/cpython311.tar"
"$P/hf/bin/python" "$D/run_fp16_audit.py" prepare --out "$S/run" \
    --model-dir "$W/qualia-phase2a/inputs/primary" --workload "$W/qualia-phase2a/inputs/primary-workload.json"
python -m unittest discover -s "$D" -v
bash -n "$D/run_fp16_gpu.sh"
```

## Authorized GPU run and CPU publication

Budget: one reserved 80 GB A100 at $2.87/h; hard cap $4. Use a **45-minute outer deadline** including archive extraction and local model copy; the script also has per-command timeouts. The 45-minute command allowance plus up to 15 minutes automatic idle plus a 10-minute billed startup allowance totals about $3.35. The planned workload is shorter than the deadline. Do not launch another node or retry an exhausted run using a new budget. Track actual startup and idle separately and stop follow-on GPU work once the job ends.

```bash
W=$PWD
D="$W/phase2a-repo/research/rollout-infra-v2/phase2b/numerics"
S="$W/phase2a-stage/fp16-audit"
timeout --kill-after=30s 45m bash "$D/run_fp16_gpu.sh" \
    "$S/packages.tar" "$S/cpython311.tar" "$W/qualia-phase2a/inputs/primary" \
    "$W/qualia-phase2a/inputs/primary-workload.json" "$S/run"
```

Both engines finish a short structural smoke and the reference scores it before full waves start. A valid numerical miss is recorded and does not abort the observational audit. An invalid or missing wave cannot be scored as a pass. The SHA-256-protected raw and score artifacts are committed a whole wave at a time; to resume within the same authorization, rerun the same command in the same output directory on the same GPU class/runtime. Do not run concurrent writers in that directory. `summarize` is CPU-only and distinguishes incomplete coverage. If fresh generation is interrupted, `score --allow-partial` may score completed fresh waves while still requiring original and smoke, when the same authorized GPU is available.

Run the following on workspace CPU once scored, with the application's Python. It publishes only the fresh waves to `v2-fp16-fresh-audit-20261203` with stable row IDs. Independent original and smoke sections remain in the local files. An incomplete run refuses publication by default; only use `--allow-partial` explicitly and label its coverage. Do not republish already recorded rows.

```bash
python "$D/run_fp16_audit.py" publish --out "$S/run"
```
