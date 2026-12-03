# RLVR rollout infrastructure Version 2

Phase 1 fixes the shared rollout and GRPO infrastructure for `fixed_grpo`, `dapo_ds_grpo`, and `sara_n23_grpo`. The repository's Version 1 MATH split and exact verifier supply the development data. The [Phase 1 report](PHASE_01_REPORT.md) records the starter audit, CPU evidence, and bounded CUDA smoke commands.

## CPU checks

Run from the repository root with a supported Python and CPU PyTorch environment.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research/rollout-infra-v2/requirements.txt
python research/rollout-infra-v2/test_sampling_contract.py -v
(cd research/rollout-infra-v2 && python -m unittest discover -s tests -v)
```

The integration tests create a tiny Qwen3 model locally and exercise actual autoregressive sampling, an adapter update and reload, all three trainers, and per-question outputs.

## Entry points and artifacts

- `verify_sampling.py` checks generation scores against the train-forward path before and after a synthetic mixed-reward LoRA update. It saves a JSON receipt to the supplied `--out` path.
- `train_arm.py` accepts an allocation arm, training and evaluation seeds, a generated-token budget, wave and batch sizes, and an output directory. The run writes `config.json`, `steps.jsonl`, `run_summary.json`, baseline and final evaluation JSONs, and the final adapter. Midpoint evaluation and an adapter are saved when another collection is feasible after the midpoint.
- Both entry points support CPU and CUDA. Use `--model` with a local Qwen3 checkpoint, or use the default pinned Qwen3-1.7B checkpoint. `--cache-dir` and `--local-files-only` configure model loading.
- `sampling_contract.py` defines unfiltered temperature-1 rollout sampling and the historical filtered evaluation sampling. The starter's `prepare_v2.py` is kept for provenance. The checked-in `train_arm.py` is the Phase 1 trainer.

The experimental gate for this phase is the bounded smoke run in the report. Formal comparisons need a confirmatory protocol and a fresh split.

## Phase 2A inference and numerical checks

The [frozen Phase 2A protocol](PHASE_02A_PROTOCOL.md) and [Qualia handoff](QUALIA_HANDOFF.md) describe the independent Linux jobs for Hugging Face, vLLM, SGLang and the precision matrix. The benchmark and verification harness is under `phase2a/`. With the Hugging Face dependencies installed, its unit tests run from the repository root.

```bash
(cd research/rollout-infra-v2/phase2a && python -m unittest discover -s tests -v)
```
