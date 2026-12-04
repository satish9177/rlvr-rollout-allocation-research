# Phase 4E vLLM reward integration

**NO-GO at the cap-32 pre-update numerical gate.** The frozen run produced 16 complete v0 trajectories. Two of the 32 required response comparisons exceeded the unchanged 0.05 maximum absolute log-probability error. The launcher exited 42 before opening a reward-group worker. It took zero optimizer steps. [Frozen inputs and execution rules](phase4e/EXECUTION_FREEZE.md) · [Original protocol](phase4d/VLLM_REWARD_INTEGRATION_PROTOCOL_V1.md) · [Terminal audit](phase4e/evidence/summary.json)

## Frozen configuration and passing checks

Both workers ran on the existing native-ext4 Ubuntu WSL2 environment and RTX 5050 Laptop GPU, compute capability 12.0, driver 592.82 and 8,151 MiB of device memory. The pinned stack was PyTorch 2.8.0+cu128, Transformers 4.57.1 and vLLM 0.11.0, with Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`. Rollout used eager FP16 vLLM, temperature one, no filtering and prefix caching disabled. The independent HF worker used FP16, default SDPA, TF32 disabled and FP16 reduced-precision reductions disabled. The verified LoRA master artifact is FP32. The workers loaded and released the card in sequence. [Rollout identity](phase4e/evidence/phase4e-local-v1/pre-generate/identity.json) · [Scorer decision and flag](phase4e/evidence/phase4e-local-v1/pre-score/result.json)

- vLLM's live Q-projection device slices matched the published v0 tensors exactly after casting to FP16. All padded and sibling K/V slices were zero. The adapter digest was `2e245052ec828c8cad1e0acff03066b112ac3c0283cff6e69e5424a21e1f9900`. [Device readback](phase4e/evidence/phase4e-local-v1/pre-generate/resident.json) · [Archived v0 identity](phase4e/evidence/phase4e-local-v1/policies/v000/policy.json)
- The frozen panel yielded 250 tokens, with 15 EOS stops and one length stop. Each EOS is included in its score sequence. The actual sampled-token log probabilities agreed with the processed vLLM export to `2.38e-7` maximum and with vLLM's raw scores to `4.77e-7` maximum, below the `1e-5` limit. Both rollout widths supplied all eight planned trajectories. [Raw waves and generation receipt](phase4e/evidence/phase4e-local-v1/pre-generate/)

## Exact failing gate

Both detached HF geometries consumed all 16 exact response token sequences. Each scored all 250 sampled positions. Fifteen of 16 responses passed at each width, with one different failure per width. The largest response-mean errors were 0.007971 for HF width one and 0.009969 for HF width four, both below 0.02.

| Response | vLLM width | HF width | Seed | Response position | Token ID | vLLM raw and captured | HF forward | Response max error | Response mean error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre-w1-q1` | 1 | 1 | 91001 | 3 | 366 | −2.259912 | −2.204505 | **0.055408** | 0.007038 |
| `pre-w4-q5` | 4 | 4 | 91013 | 19 | 20 | −3.485685 | −3.425042 | **0.060643** | 0.003876 |

The first row passed under HF width four with response max error 0.025935. The second passed under HF width one with response max error 0.015535. The error at position 19 is outside the eight-token scope of Phase 4D. These observations show that the required scoring geometry affects this cap-32 result. They do not identify a new mechanism or overturn the Phase 4D confirmation on its own frozen panels. Genuine sampler capture succeeded on both failing responses. [HF width-one scores](phase4e/evidence/phase4e-local-v1/pre-score/width-1.json) · [HF width-four scores](phase4e/evidence/phase4e-local-v1/pre-score/width-4.json)

## Cost and termination

| Measured operation | Wall time |
| --- | ---: |
| vLLM constructor, including 1.737 s to load weights | 6.844 s |
| Initial cache invalidation / adapter load / CUDA readback | 0.34 / 5.90 / 2.46 ms |
| Actual preflight generation | 9.491 s |
| Complete rollout worker | 31.966 s |
| HF load and transfer | 1.571 s |
| Detached HF scoring, widths one / four | 0.816 / 0.200 s |
| Complete scoring worker | 7.927 s |
| Exit after the terminal rejection | 40.408 s |

Sampled board use peaked at **3,620 MiB**, with at least **4,291 MiB** free. Board memory returned to 7,910 MiB free after each worker. Peak process RSS was 2.44 GiB in the rollout worker and 3.68 GiB in the scorer. Minimum sampled WSL guest available RAM was 15.01 GiB of 17.56 GiB. Guest availability and process RSS are different measurements. Charged tokens were **250 of 2,048**. [Launcher, RAM and VRAM receipts](phase4e/evidence/phase4e-local-v1/)

The measured stages end at detached preflight. No reward groups were admitted, so the run has no reward, differentiable-forward, backward, optimizer, trained publication, reload, stale-request or post-update numerical receipt. No trained adapter was created. The archived v0 is the initial artifact. The post-update implementation is included for reproducibility and remains unexercised on GPU. The conditional multi-cycle protocol was not opened.

## Reproduction and verification

From the repository root inside the existing Ubuntu WSL2 environment, use a fresh run ID. Exit 42 denotes a failed qualification gate.

```bash
p="$PWD/research/rollout-infra-v2/phase4e"
r="$HOME/phase3-local-vllm-0110-cu128"
bash "$p/run_local.sh" phase4e-reproduce-001
"$r/venv/bin/python" -B "$p/audit_run.py" "$r/phase4e-runs/phase4e-reproduce-001"
(cd "$p" && bash -n run_local.sh && "$r/venv/bin/python" -B -m unittest -q test_phase4e)
```

The reusable sampler accepts the explicit cap and retains its eight-token default. The validator recognizes the pinned V1 cap-before-EOS ordering when both occur at the same position, while retaining that token and checking its score. All 61 CPU tests passed, including five Phase 4E tests and the Phase 3 through 4D regression suites. Independent archived readback verified both score panels, the total token count, the v0 file hashes, and that the launcher never entered any later stage.
