# Phase 5B HF FP32 learning feasibility

**NO-GO for the full learning experiment.** None of the frozen development caps met the admission gate. The run ended at calibration with zero optimizer steps.

[Frozen protocol](phase5a/HF_FP32_BASELINE_PROTOCOL_V1.md) · [320-question manifest](phase5a/hf_arithmetic_bank_v3.json) · [Calibration runner](phase5b/calibrate.py) · [CPU receipt audit](phase5b/audit_calibration.py)

## Development calibration

Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca` ran in FP32 under the existing Ubuntu WSL2 environment. The RTX 5050 Laptop GPU reported driver 592.82, compute capability 12.0 and 8,151 MiB total VRAM. Native WSL storage held the offline checkpoint, environment, caches, code snapshot and raw run. PyTorch 2.8.0+cu128 and Transformers 4.57.1 reused the historical sampler and actual multinomial tap. Both TF32 flags were disabled.

The calibration used the frozen base and the exact 32 development questions. Each cap used the same four independent request seeds per question, native EOS, temperature 1, full support, the frozen instruction and the non-thinking chat template. The verifier graded the visible output with exact arithmetic even at a cap stop. It recorded exact correctness, parse status and strict formatting independently. Admission charged every emitted token, including sampled EOS, and reserved the worst-case length of each complete four-draw group.

| Cap | Groups | Informative | Parseable | Exact correct | Strict format | Cap stops | Tokens | Panel wall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | 0/32 | 0/128 | 0/128 | 0/128 | 128/128 | 4,096 | 126.39 s |
| 48 | 32 | 0/32 | 0/128 | 0/128 | 0/128 | 128/128 | 6,144 | 170.49 s |
| 64 | 32 | 0/32 | 0/128 | 0/128 | 0/128 | 128/128 | 8,192 | 249.81 s |

Each cap failed all three criteria. The prespecified minima were 8 informative groups and 96 parseable responses. At most 32 cap stops were permitted. The independent audit regraded all 384 responses and reproduced all decisions. It found 383 missing final answers and one invalid answer. For example, the first modular arithmetic response at cap 64 reached “Step 2: Divide 120 by” before truncating. The measured zero exact correctness is verifier reward on these outputs. Arithmetic accuracy conditional on a completed, parseable answer is undefined. All 128 cap-32 and all 128 cap-48 continuations exactly matched the corresponding prefixes of cap-64 draws. [Calibration summary](phase5b/evidence/phase5b-calibration-003/calibration/calibration.json) · [Independent audit](phase5b/evidence/phase5b-calibration-003/audit.json) · [Per-group rollouts and grades](phase5b/evidence/phase5b-calibration-003/calibration/development.jsonl.gz) · [Raw sample captures](phase5b/evidence/phase5b-calibration-003/calibration/draws.jsonl.gz)

The launcher completed in **560.71 seconds** after starting its worker window and recorded protocol exit **42** for calibration rejection. The worker charged all 18,432 scheduled tokens. Actual generation took 545.16 seconds, reward verification 0.012 seconds, pinned weights loaded in 2.81 seconds and CUDA initialization took 1.07 seconds. Maximum actual sampled log-probability disagreement with the generation observer was `2.04e-6` against `1e-5`. The independent trainer-forward limits remain `1e-4` maximum and mean per response. [Launcher receipt](phase5b/evidence/phase5b-calibration-003/launcher.txt) · [Startup journal](phase5b/evidence/phase5b-calibration-003/calibration/startup.563.jsonl)

Peak sampled board use was 2,442 MiB over 559 one-second samples. PyTorch peak allocation and reservation were 2.26 and 2.28 GiB. Minimum CUDA free memory at a measured group boundary was 4.59 GiB. Minimum observed guest RAM available was 14.95 GiB and worker peak RSS was 5.08 GiB. These measurements describe frozen generation. [Board samples](phase5b/evidence/phase5b-calibration-003/board.csv) · [Group-boundary memory](phase5b/evidence/phase5b-calibration-003/audit.json)

## Broader LoRA qualification and single-seed pilot

Stage 2 requires an admitted cap, so the rank-eight Q/V configuration on layers 20–27 was untested. Stage 3 was unopened, with zero training groups, zero updates and no qualified checkpoint or resumable optimizer/RNG state. Independent training-forward agreement, synthetic adapter synchronization, maximum-shape backward memory and update runtime remain unmeasured. The v0 and step-eight greedy development probes were gated with the pilot. Held-out evaluation was unopened.

The blocker is the frozen workload's reward and completion signal at its allowed caps. A later version would need a separately frozen prompt or cap design and an independently passing development calibration before broader placement or training is attempted.

## Complete-experiment resource estimate

The original cap-64 ceilings for the three-seed comparison after calibration are 73,728 training tokens, 19,200 policy-requalification tokens, 5,120 development-curve tokens and 40,960 held-out tokens. These total 139,008 tokens before the reserved synthetic qualification and warmup allowance. The full protocol caps all generated tokens at 170,000. With zero successful steps, training tokens per update and a pilot-based duration estimate are undefined.

At the observed cap-64 decode rate of 32.86 generated tokens/s, the nominal 139,008-token ceiling would consume roughly **70 minutes of generation**. This extrapolation assumes all stages decode at the calibration rate. It omits startup, scoring, backward, optimizer, publication, readback and synthetic warmup. Both training cost and maximum-shape training memory require an admitted pilot before the 90-minute per-seed ceiling can be assessed.

## Reproduction

From the repository root in Ubuntu WSL2, with the validated environment and checkpoint in `$HOME/phase3-local-vllm-0110-cu128`:

```bash
p=research/rollout-infra-v2/phase5b
python -B -m unittest discover -s "$p"
bash -n "$p/run_local.sh"
bash "$p/run_local.sh" phase5b-local-reproduction-001
```

The launcher uses its Git HEAD to verify the source snapshot and requires a new run directory. Experiment source revision `35f6ab5da24ad213626b114f51bf9d07af1f186b` and the exact staged-file hashes are recorded. Five Phase 5B CPU tests passed both the frozen-design checks and the replay of the published evidence. To audit the preserved evidence without a GPU:

```bash
p=research/rollout-infra-v2/phase5b
python -B "$p/audit_calibration.py" "$p/evidence/phase5b-calibration-003/calibration"
```

The first attempt stalled in the Windows partial clone's Git fetch before CUDA initialized. The local-file retry stopped at the Windows line-ending mismatch on a historical source file. The final launcher checks local files against Git blob IDs with equivalent line-ending normalization, records their native-copy hashes and requires no runtime network fetch. Both startup attempts generated zero tokens. [Startup evidence](phase5b/evidence/startup_attempts.json)
