# RLVR Rollout Allocation Research

**Result so far (one seed, exploratory):** with the same ~360k generated-token budget, adaptive rollout allocation raised sampled accuracy a little on `Qwen/Qwen3-1.7B` (LoRA, MATH Levels 3–5), but greedy accuracy fell 1–2 pp for every arm, and sequential probing needed 50% more A100 training time than fixed GRPO. The accuracy differences are within the noise of a 100-prompt evaluation; more seeds are planned.

| Arm | Charged tokens | Train time (A100) | Greedy | avg@2 | pass@2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base model (step 0) | – | – | 63.0% | 61.5% | 68.0% |
| Fixed GRPO | 369,546 | 49.0 min | 62.0% | 62.5% | 69.0% |
| DAPO dynamic sampling | 363,088 | 48.7 min | 62.0% | 64.0% | 71.0% |
| Sequential probing (SARA-style, n=2→3) | 381,017 | 73.4 min | 61.0% | 66.0% | 71.0% |

Source: [`research/sara-grpo-training/sara-grpo-report.md`](research/sara-grpo-training/sara-grpo-report.md). An earlier frozen-policy screen of cost-aware ranking missed its preregistered gate (+3.4% informative groups per 1,000 tokens, against the +10% required); see [`research/rlvr-research-report.md`](research/rlvr-research-report.md).

Empirical investigation of cost-aware versus cost-blind adaptive rollout allocation for group-relative reinforcement learning with verifiable rewards (RLVR), using frozen `Qwen/Qwen3-1.7B` response banks on GSM8K and MATH Levels 3–5.

## Key Documents

- **Live GRPO training study (Seed 0: Fixed GRPO vs DAPO Dynamic Sampling vs SARA n=2→3 on fresh MATH Levels 3–5):** [`research/sara-grpo-training/sara-grpo-report.md`](research/sara-grpo-training/sara-grpo-report.md) (protocol: [`research/sara-grpo-training/protocol.md`](research/sara-grpo-training/protocol.md))
- **Master research report (prior frozen-policy study):** [`research/rlvr-research-report.md`](research/rlvr-research-report.md)
- **Bounded follow-up report (512/1024/2048 length-cap audit, zero-leakage MATH Level 3–5 calibration, and 12-method replay):** [`research/hard-math-followup/followup-report.md`](research/hard-math-followup/followup-report.md)
- **Related work & baselines (DAPO, AERO, SARA, CERO, Pilot-Commit, PAIR, DUET, HORA, TRACE):** [`research/related-work.md`](research/related-work.md)
- **Predeclared protocols:** [`research/experiment-protocol.md`](research/experiment-protocol.md), [`research/hard-math-followup/protocol.md`](research/hard-math-followup/protocol.md)
- **512-token hard-math smoke stop report:** [`research/hard-math/hard-math-report.md`](research/hard-math/hard-math-report.md)
- **Reproduction guide & compute safeguards:** [`research/README.md`](research/README.md), [`research/compute-policy.md`](research/compute-policy.md)

## Structure

- `research/experiments/` — deterministic verifier (`verifier.py`), data prep, and causal replay harness
- `research/tests/` — verifier and replay causality unit tests
- `research/validation/` — 100×4 frozen GSM8K validation bank, replay outputs, and validation report
- `research/hard-math/` — initial 512-token MATH Level 3–5 manifest, smoke bank (`quality_fail`), and report
- `research/hard-math-followup/` — setup audit, matched-seed 512/1024/2048 smoke, independent 80-prompt calibration + fresh 4-sample replay bank, 12-method extended replay (`replay_extended.py`), unit tests, notebook, and report
- `research/sara-grpo-training/` — separate live GRPO LoRA training study (protocol, untouched 500-train/100-eval MATH Level 3–5 split, trainer, mechanical verification, Seed 0 runs/logs/figures, and final report)
- `research/figures/` — exported SVG figures

> Note: Cached base model weights (`research/models/`), temporary logs (`.bg-logs/`), and local reproduction scratch directories (`research/reproduction/`) are excluded via `.gitignore`. All six Seed 0 LoRA checkpoints (`ckpt_mid` and `ckpt_final` for `fixed_grpo`, `dapo_ds_grpo`, and `sara_n23_grpo`) are tracked under `research/sara-grpo-training/runs/`.
