# Phase 5C parallel campaign: LoRA infrastructure, verifier V2 and easier workload

**Infrastructure qualification passed; both new workloads failed admission. No learning stage was opened.** The rank-8 Q/V adapter on layers 20–27 passed every numerical, gradient, memory and resume check on an A100 at cap 64. That evidence covers infrastructure only. Job B (verifier V2) reached 4/32 informative groups. Job C (easier bank) reached 92/128 parseable responses. The original admission thresholds were applied unchanged, so the pilot, training and held-out evaluation remained closed. The earlier [Phase 5C NO-GO](PHASE_05C_RECOVERY_REPORT.md) stands.

[Evidence](phase5c/evidence/phase5c-002/) · [Runner](phase5c/run.py) · [Job driver](phase5c/jobs.sh) · [Cloud entry](phase5c/cloud_job.sh) · [Launcher](phase5c/launch_hf.sh)

## Credit and cost receipts

The billing API showed the expiring balance as an $11 hackathon coupon ending **2026-12-04 18:00:00 UTC**, plus $1.67 of PRO monthly credit expiring 2027-01-01. The account is prepaid. Every job ran on `a100-large` ($2.50/h). The jobs used: 3 min 41 s for run 001, 1 min 26 s for Job A, 36 s plus 1 min 35 s for Job B, and 1 min 42 s for Job C. That is about 9 min in total, or about $0.38 at list price. The 17:46 UTC balance snapshot still showed the coupon at $11.00, while the PRO credit had fallen to $1.50. The coupon therefore did not appear to pay for HF Jobs. [Job receipt](phase5c/evidence/phase5c-002/hf_jobs_receipt.tsv) · [Credit snapshot](phase5c/evidence/phase5c-002/credit_receipt.json)

## Job A — rank-8 LoRA infrastructure qualification (infrastructure only)

Revision `80d86af` ran on an A100-SXM4-80GB with the pinned torch `2.8.0+cu128`, transformers 4.57.1, triton 3.4.0 and safetensors 0.8.0. TF32 was disabled. Each check ran in a fresh process at cap 64, with no workload admission:

| Check | Result |
| --- | --- |
| Trainable scalars and keys | 327,680 FP32 parameters in 32 PEFT-keyed factors (q_proj and v_proj, layers 20–27). No base gradients. |
| v0 qualification | Zero adapter left the base distribution bit-identical. Max teacher-forward disagreement `2.65e-5` (gate `1e-4`). |
| Synthetic adapter | Finite nonzero adapter changed the fixed development log-distribution by up to 7.52. Max disagreement `2.81e-5`. |
| Maximum-shape warmup | 192-token prefill envelope plus 64 response tokens, 4 rows, finite gradients. Peak PyTorch allocation 2.73 GiB. |
| Gradient correctness | Central finite difference along the normalized autograd gradient. Relative error `4.4e-4` at ε = 1e-3 (gate 1e-2), also `8.9e-4` at 1e-2 and `4.1e-3` at 1e-4. |
| Two real optimizer steps | Synthetic fixed advantages, never rewards. Pre-clip gradient norms 1.148 and 0.633. Parameter deltas 0.0222 and 0.0199. Post-update qualification max `2.00e-5`. |
| Checkpoint and optimizer readback | A fresh process resumed from the step-1 adapter and AdamW state. It reproduced the step-2 draws, adapter and both Adam moments with zero difference. |

The ε = 1e-3 gate was fixed after a local RTX 5050 development run, before any A100 execution. That run failed at ε = 1e-2 because perturbed token ratios left the 0.2 clip region. Its error is recorded above as descriptive. [Job A evidence](phase5c/evidence/phase5c-002/a-infra/)

## Job B — statement-level exact verifier V2

[Verifier V2](phase5c/arithmetic_v2.py) keeps the V1 expression grammar. After the `Answer:` marker, every statement must be true exact arithmetic: equality chains, `mod`/`modulo`, congruences, `is` as equality, `x =` solutions, parenthetical justifications and a fixed set of restatement phrases. It also strips template brackets and echoed instruction sentences. Unrecognized words, false statements, ambiguous alternatives and disagreeing final claims fail the whole response, and nothing is extracted from prose. [Seven adversarial test groups](phase5c/test_arithmetic_v2.py) passed before any V2 generation. The [frozen workload](phase5c/workload_b_verifier_v2.json) pins the verifier, the Phase 4D answer-only suffix and a [bank](phase5c/bank_b_v2.json) that keeps the V3 development and training questions. The bank adds fresh confirmation seeds and a fresh held-out bank.

The [diagnostic regrade](phase5c/diagnostics/regrade_v2.json) of the archived run-001 responses moved cap 64 from 7/32 informative and 95/128 parseable to 9/32 and 123/128. It changed 28 gradings: 3 correct statement chains, 24 bracketed template answers and one `$x = 11$`, all 25 of the latter wrong. The archived Phase 5B responses stayed at zero. This regrade is diagnostic only.

The fresh-seed confirmation failed:

| Cap | Informative / 32 (≥ 8) | Parseable / 128 (≥ 96) | Exact correct | Cap stops (≤ 32) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 113 | 11 | 7 |
| 48 | 4 | 113 | 11 | 4 |
| 64 | 4 | 113 | 11 | 2 |

All exact answers came from signed fractions and precedence. Modular and linear-equation groups scored zero. Of the 15 unparsed responses at cap 64, many contained false arithmetic, for example `Answer: 68 + 69 modulo 9 equals 82.` The first Job B launch was a software failure. The frozen verifier hash had been computed over a CRLF working copy, while the job checks the LF Git blob. It stopped at the workload identity check before generating anything, and it was relaunched with identical content and an LF hash. [Job B evidence](phase5c/evidence/phase5c-002/b-confirm/)

## Job C — independent easier workload

The [frozen bank](phase5c/bank_c_easy_v1.json) uses the Phase 4D answer-only families (addition/subtraction, operator precedence, word problems, fractions) with new instances. It has 32/192/96 questions, unique against the V3 and Phase 4D banks, with its own seed namespace. It is graded by the historical V1 verifier. Its [workload](phase5c/workload_c_easy_v1.json) was frozen before generation.

| Cap | Informative / 32 (≥ 8) | Parseable / 128 (≥ 96) | Exact correct | Cap stops (≤ 32) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 18 | 92 | 62 | 8 |
| 48 | 18 | 92 | 62 | 2 |
| 64 | 18 | 92 | 62 | 0 |

Job C had ample learning signal but missed parseability by four responses. Rejected outputs include bracketed answers, echoed instruction sentences and false equalities such as `4 + 5 × 7 = 49`. Under the prespecified rules this is a NO-GO. Redesigning the bank or switching its verifier after seeing these results was out of scope. [Job C evidence](phase5c/evidence/phase5c-002/c-confirm/)

## Held-out integrity

Neither run 001 nor this campaign generated any held-out response. The earlier local software smoke did. It evaluated four greedy and two sampled V3 held-out items under smoke-only adapters, and its aggregate was printed during debugging. Job B therefore uses a fresh held-out bank. Job C's bank is new. The V3 held-out bank should be treated as partially exposed for any future protocol. The B and C smoke confirmations ran locally on four development groups before launch, with no change to either workload afterwards.

## Status

| Stage | Status |
| --- | --- |
| Rank-8 Q/V numerical and adapter qualification (cap ≤ 64, prefill ≤ 192) | Passed, infrastructure only |
| Workload admission: B (verifier V2) | NO-GO, 4/32 informative |
| Workload admission: C (easy V1) | NO-GO, 92/128 parseable |
| Seed-84121 pilot, three-seed training, development curves, held-out evaluation | Not opened |

Every stage needed for a later admitted workload is implemented and resumable: [`jobs.sh`](phase5c/jobs.sh) `pilot|seed|evaluate`. Durable copies of all raw evidence are in the private dataset `AILegend123/rlvr-phase5c-evidence`.
