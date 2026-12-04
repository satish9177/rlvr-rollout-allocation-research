# Phase 5C workload recovery on an HF A100

**NO-GO at development confirmation.** The corrected answer-only workload fixed Phase 5B's truncation failure but missed two of the three unchanged admission criteria by one item each. Following the frozen stop rule, broader LoRA qualification, the pilot, three-seed training and held-out evaluation were not opened. Held-out outcomes were never generated.

[Runner](phase5c/run.py) · [Gated pipeline](phase5c/pipeline.sh) · [Frozen corrected workload](phase5c/workload_answer_only_v1.json) · [Run evidence](phase5c/evidence/phase5c-a100-001/)

## Environment and cost

One HF Jobs `a100-large` instance (A100-SXM4-80GB, driver 595.112.13, compute capability 8.0) ran the `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` image. The packages matched the historical pins: torch `2.8.0+cu128`, transformers 4.57.1, triton 3.4.0 and safetensors 0.8.0. vLLM was not installed. TF32 was disabled for both matmul and cuDNN. The pinned Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca` was downloaded and verified against the Phase 2A file hashes. The job ran source revision `6a714a3`, shipped as an archive checked against Git blob IDs. Evidence was mirrored to a private HF dataset repository while the job ran.

The job ran for 3 min 41 s, roughly $0.15 at $2.50/h. Setup took 12 s after the container started, the screen took 134 s and confirmation took 62 s. Peak PyTorch allocation was 2.26 GiB and peak board use was 2,841 MiB. The account is on prepaid billing, and the job's hard timeout was 150 minutes. The same pipeline had first run end to end in smoke mode on the local RTX 5050 without using any credit.

## Instruction screen

The screen used the lowest development ID per family and level (eight questions). Each question reused the four frozen development seeds for both instructions. Every draw was generated once at cap 128, and the cap-32 and cap-64 outcomes were derived from exact token prefixes. The Phase 5B prompt was `question\nGive your final answer as Answer: followed by an integer or fraction.`. The Phase 4D prompt was the question followed by its exact answer-only suffix, ` Reply with one short line in this format: Answer: <number>. An exact fraction is allowed. Do not include any explanation.`

| Instruction | Cap | Informative / 8 | Parseable / 32 | Exact correct | Cap stops | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 5B | 32 | 0 | 0 | 0 | 32 | 1,024 |
| Phase 5B | 64 | 0 | 0 | 0 | 32 | 2,048 |
| Phase 5B | 128 | 1 | 2 | 2 | 18 | 3,774 |
| Phase 4D answer-only | 32 | 1 | 23 | 1 | 2 | 335 |
| Phase 4D answer-only | 64 | 2 | 24 | 2 | 0 | 374 |
| Phase 4D answer-only | 128 | 2 | 24 | 2 | 0 | 374 |

The prespecified "promising" rule was the unchanged thresholds scaled to eight groups at cap 32 or 64. The answer-only instruction met it at cap 64, exactly at each bound. The omitted no-explanation instruction explains Phase 5B's caps: even at cap 128, 18 of 32 original-instruction responses were still stopped by the cap. [Screen summary](phase5c/evidence/phase5c-a100-001/screen/screen.json)

## Full development confirmation

All 32 development groups ran under the frozen corrected workload, with the frozen four seeds per question. Draws were generated at cap 64, and caps 32 and 48 were derived from exact prefixes. On this device, the first eight groups were also regenerated at an actual cap of 32. All 32 regenerated draws matched the derived token IDs and stop reasons exactly, with zero log-probability difference. The Phase 5B `select_cap` rule was applied unchanged.

| Cap | Informative / 32 (≥ 8) | Parseable / 128 (≥ 96) | Exact correct | Strict format | Cap stops (≤ 32) | Tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 6 | 94 | 12 | 1 | 4 | 1,311 |
| 48 | 7 | 95 | 13 | 1 | 3 | 1,366 |
| 64 | 7 | 95 | 13 | 1 | 1 | 1,413 |

No cap passed, and the runner recorded protocol exit 42. All unparsed cap-64 responses were classified as invalid rather than missing. Example: `Answer: 52 + 68 = 120. 120 modulo 18 = 12.` contains the correct value, but the frozen verifier rejects its prose tail. At cap 64, informative groups came only from three cells: precedence level 1 (3/4), signed fractions level 1 (3/4) and modular level 2 (1/4). The other five family/level cells had zero exact answers. The maximum multinomial capture disagreement was `2.03e-6` against `1e-5`. [Calibration summary](phase5c/evidence/phase5c-a100-001/confirm/calibration.json) · [Per-group grades](phase5c/evidence/phase5c-a100-001/confirm/development.jsonl.gz)

## Dependent stages

The protocol makes broader-placement qualification depend on an admitted cap. So the rank-8 Q/V adapter for layers 20–27 has no admitted qualification. The seed-84121 pilot, the 24-update three-seed run, the development curves and held-out evaluation also have zero groups, updates or draws. The implemented adapter asserts 327,680 trainable FP32 scalars. The local smoke run is not protocol evidence, because it used reduced counts and a smoke-only cap. It did exercise every stage: v0 and synthetic qualification, finite adapter gradients with no base gradients, checkpoint readback, optimizer-state resume and evaluation. Its maximum teacher-forward disagreement was `5.1e-5`.

## Interpretation

The Phase 4D answer-only instruction resolves the completion problem: truncation falls from 100% to at most 3%. However, on the harder Phase 5A arithmetic bank, base exact accuracy is about 10%. Many correct values are also placed in formats the conservative verifier rejects. The learning signal therefore sits just below the 8/32 informative-group admission threshold. Choosing another instruction or verifier would be a new, separately frozen version. It would need its own development confirmation, and this campaign did not try one.

## Reproduction

```bash
p=research/rollout-infra-v2/phase5c
bash "$p/stage_source.sh" src.tar.gz              # verified source archive for the job
bash "$p/pipeline.sh" OUT_DIR MODEL_DIR           # same gated pipeline locally (PHASE5C_SMOKE=1 for a fast check)
python -B "$p/summarize.py" "$p/evidence/phase5c-a100-001"
```

The cloud entry is [cloud_entry.sh](phase5c/cloud_entry.sh) `RUN_ID DATASET_REPO [FIRST_STAGE]`. When given a later first stage, it restores the durable run state from the dataset repository before continuing.
