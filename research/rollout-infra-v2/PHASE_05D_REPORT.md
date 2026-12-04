# Phase 5D — Easier workload with verifier V2: first admitted learning run

**The C-V2 workload passed development admission. All three seeds completed 24 qualified updates, and the preregistered held-out learning criterion passed.** Greedy exact match improved by **+11.5 pp**, with a joint prompt-and-seed bootstrap 95% interval of **[+5.2, +17.7]**. Sampled accuracy improved by +8.3 pp [+3.1, +14.1]. There were 26 net wrong-to-correct transitions among answers parseable at both endpoints, and no correct-to-wrong transitions. Most of the gain is in operator precedence. Roughly half of the greedy gain comes from correcting already-parseable wrong answers, and the rest from newly parseable correct ones.

[Frozen workload](phase5d/workload_c_v2.json) · [Bank](phase5d/bank_c_v2.json) · [Freeze script](phase5d/freeze.py) · [Local driver](phase5d/run_local.sh) · [Evidence](phase5d/evidence/phase5d-local-001/) · [Summary](phase5d/evidence/phase5d-local-001/summary.json)

## Expiring coupon

The billing API listed the $11 `hfxlexsi-hackathon-2026-participants` coupon (expiring 2026-12-04 18:00 UTC) without any service scope. The signed-in browser belonged to a different HF account, so the coupon's eligible services could not be checked before it expired. All Phase 5C Jobs charges, $0.50 for 12 billed minutes according to the [usage receipt](phase5c/evidence/phase5c-002/jobs_usage_receipt.json), were drawn from PRO credits while the coupon stayed at $11.00. An Inference Providers test call could have spent PRO credit if the coupon did not apply, so none was made. The coupon expired unused. Phase 5D ran entirely on the local RTX 5050 and used no HF compute.

## Diagnostic regrade of Job C (before freezing)

The archived Job C development responses were regraded under the frozen verifier V2. These grades are diagnostic only and not admission evidence. [Regrade](phase5d/regrade_c_v2.json)

| Verifier | Parseable / 128 | Exact correct | Informative / 32 |
| --- | ---: | ---: | ---: |
| V1 (Job C admission) | 92 | 62 | 18 |
| V2 (diagnostic) | 104 | 67 | 20 |

Of the 12 changed gradings at cap 64, 5 became correct. All five are true arithmetic, for example `Answer: 477 − 90 = 387. An exact fraction is allowed.` and `<46 + 27>`. The other 7 became parseable but wrong, all bracketed values such as `<214>`. The audit found no false positive. V2 still rejected 24 responses. Sixteen of those are correctly rejected: false statements such as `4 + 5 × 7 = 49` or garbled output. The other eight are valid and correct but rejected by design. Six use TeX fractions with compound numerators (`\frac{46 + 27}{1} = 73`) and two end in free-prose restatements. V2 was not changed.

## Frozen workload and confirmation

C-V2 uses the Job C questions, answers, training schedules, held-out bank and evaluation seeds. It is graded by the frozen V2 verifier and uses fresh development-confirmation seeds in namespace `phase5d-c-v2`, with no overlap with Job C's seeds. The workload was frozen and pushed (`4575836`) before any generation. The job ran from a Git-verified LF source archive of that commit on the RTX 5050 (driver 592.82, compute capability 12.0), with the historical torch `2.8.0+cu128` / transformers 4.57.1 pins and TF32 disabled.

| Cap | Informative / 32 (≥ 8) | Parseable / 128 (≥ 96) | Exact correct | Strict format | Cap stops (≤ 32) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 19 | 100 | 66 | 2 | 10 |
| 48 | 19 | 100 | 66 | 2 | 5 |
| 64 | 19 | 100 | 66 | 2 | 1 |

The unchanged rule selected **cap 32**. All 32 actual cap-32 regenerations matched the derived prefixes. [Calibration](phase5d/evidence/phase5d-local-001/d-confirm/calibration/calibration.json)

## Qualification, pilot and training

A fresh process qualified the rank-8 Q/V adapter (layers 20–27, 327,680 FP32 scalars) on the RTX 5050 at cap 32. The maximum v0 forward disagreement was `2.96e-5`, and the synthetic adapter's was `1.55e-5`. The maximum-shape warmup (192-token envelope plus 32 tokens) peaked at 2.66 GiB. The earlier A100 infrastructure qualification was not repeated.

The seed-84121 pilot reached 8 qualified updates in 17 groups, using 911 training tokens and 78 s, for a projected 234 s per seed. Every gate passed. Seed 84121 then resumed from its verified step-8 adapter, AdamW state and next schedule row. Seeds 84143 and 84163 started from zero adapters. The seeds ran one after another because three concurrent processes exceed the 8 GB board's memory gate.

| Seed | Groups / informative / qualified updates | Training tokens | Mean reward | Wall | Max train-forward error | Max post-update qualification error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 84121 | 60 / 24 / 24 | 3,200 | 0.492 | 245 s | `6.7e-5` | `7.1e-5` |
| 84143 | 53 / 24 / 24 | 2,698 | 0.585 | 211 s | `6.5e-5` | `4.9e-5` |
| 84163 | 56 / 24 / 24 | 2,947 | 0.504 | 222 s | `6.2e-5` | `5.2e-5` |

All 72 published versions passed fresh four-draw qualification against the `1e-4` gate. Maximum actual-multinomial capture error was `2.0e-6`. Pre-clip gradient norms ranged from 0.92 to 9.49, and parameter steps from 0.0086 to 0.0222. Peak PyTorch allocation was 2.42 GiB, minimum free board memory was 4.02 GiB, and peak board use was 3,028 MiB. Every seed stayed far inside the 90-minute and 24,576-token ceilings.

## Held-out evaluation

The Job C held-out bank had never been generated before this stage. All three zero-adapter initializations reproduced the frozen-control logits bit for bit. The frozen control and each seed's v24 endpoint were scored on all 96 greedy prompts and on two sampled draws for each of the 32 sampled prompts, at cap 64. Evaluation generated 8,961 tokens.

| Endpoint | Greedy correct / 96 | Greedy parsed | Sampled correct / 64 | Sampled parsed |
| --- | ---: | ---: | ---: | ---: |
| Frozen control | 61 | 77 | 38 | 54 |
| 84121 v24 | 66 | 81 | 43 | 55 |
| 84143 v24 | 75 | 85 | 44 | 59 |
| 84163 v24 | 75 | 87 | 43 | 57 |

| Locked criterion | Result |
| --- | --- |
| Mean paired greedy improvement ≥ +5 pp | **+11.46 pp** (per seed +5.2, +14.6, +14.6) |
| Lower two-sided 95% bound > 0 | **+5.21 pp**, joint over prompts within family/level and seeds, 10,000 replicates, seed 84517. Prompt-only interval [+7.99, +15.28]. |
| Sampled mean change ≥ 0 | **+8.33 pp** [+3.13, +14.06] |
| Net wrong-to-correct among responses parseable at both endpoints > 0 | **+26** (greedy 1 + 7 + 10, sampled 3 + 2 + 3), with zero correct-to-wrong |

**Correctness, parseability and semantic validity, held-out greedy (out of 96):**

| Endpoint | Parsed correct | Parsed wrong | Semantically false statements | Syntactically unparseable |
| --- | ---: | ---: | ---: | ---: |
| Frozen control | 61 | 16 | 5 | 14 |
| 84121 v24 | 66 | 15 | 4 | 11 |
| 84143 v24 | 75 | 10 | 1 | 10 |
| 84163 v24 | 75 | 12 | 3 | 6 |

Of the 33 greedy gains summed over seeds, 18 were parseable wrong answers that became correct. The other 15 were unparseable responses that became correct. Precedence improved most: greedy correct went from 8/24 to 11, 20 and 21 per seed. Addition/subtraction (22 → 23, 23, 23) and fractions (19 → 19, 20, 19) barely moved, and word problems were flat (12 → 13, 12, 12). The eight-prompt development curve stayed at 4–5/8 at every checkpoint, which is descriptive only. [Validity breakdown](phase5d/evidence/phase5d-local-001/validity_breakdown.json) · [Per-prompt records](phase5d/evidence/phase5d-local-001/evaluate-d/evaluate/)

## Scope and caveats

This is a positive, preregistered result for one admitted workload, one model and one local GPU. Two caveats matter:

- **Workload selection.** C-V2 was chosen after three earlier workloads failed admission on development data: Phase 5C answer-only, Job B and Job C with V1. V2 was designed after reading run-001 development failures. The held-out bank was never generated before the final endpoints, so the held-out estimate is uncontaminated. The workload-selection path is still part of the result.
- **Where the gain comes from.** The gain is mostly arithmetic correctness on operator precedence, plus improved parseability. It is not evidence of broader reasoning gains.

## Reproduction

The milestone adapters (v0/v8/v16/v24) and the v8/v24 optimizer states are committed. Every one of the 72 adapters and its optimizer state is in the private dataset `AILegend123/rlvr-phase5c-evidence` under `runs/phase5d-local-001`. To reproduce:

```bash
p=research/rollout-infra-v2
bash $p/phase5c/stage_source.sh /tmp/src.tar.gz          # at commit 4575836
bash $p/phase5d/run_local.sh /tmp/src.tar.gz NEW_RUN_ID   # in Ubuntu WSL2 with the validated environment
python -B $p/phase5c/summarize.py RUN_DIR/runs
```
