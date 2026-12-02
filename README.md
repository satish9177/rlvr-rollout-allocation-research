# RLVR Rollout Allocation Research

Empirical investigation of cost-aware versus cost-blind adaptive rollout allocation for group-relative reinforcement learning with verifiable rewards (RLVR), using frozen `Qwen/Qwen3-1.7B` response banks on GSM8K and MATH Levels 3–5.

## Key Documents

- **Master research report:** [`research/rlvr-research-report.md`](research/rlvr-research-report.md)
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
- `research/figures/` — exported SVG figures

> Note: Cached model weights (`research/models/`), temporary logs (`.bg-logs/`), and local reproduction scratch directories (`research/reproduction/`) are excluded via `.gitignore`.
