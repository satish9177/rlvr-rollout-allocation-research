# Phase 7 — Final conclusions: HF batched rollout qualification (7A, 7B, 7C)

**Status: closed as successful within its tested scope.**
- The opt-in batched HF rollout backend (`--rollout-backend batched`) is qualified for the tested multi-seed `fixed4` workload.
- The historical `hf-serial` backend remains the default, the exact-reproduction reference and the fallback.
- No numerical gate was relaxed at any point.

**Reports:**
- [`PHASE_07A_HF_BATCHED_ROLLOUT_REPORT.md`](PHASE_07A_HF_BATCHED_ROLLOUT_REPORT.md)
- [`PHASE_07B_BATCHED_E2E_REPORT.md`](PHASE_07B_BATCHED_E2E_REPORT.md)
- [`PHASE_07C_MULTISEED_LEARNING_REPORT.md`](PHASE_07C_MULTISEED_LEARNING_REPORT.md)

## What was built

[`phase7a/batched.py`](phase7a/batched.py) is a custom FP32 decode loop over Transformers' `DynamicCache`.

**Sampling and capture:**
- Each request owns a CUDA generator seeded with its historical seed, and gets its own `torch.multinomial` call on a `[1, V]` row per token. So its random stream is the serial one in any batch geometry.
- Behavior probabilities are captured from the exact tensor passed to the sampler.

**Batching:**
- **Training groups** (four draws of one prompt) are prefilled once, then the cache is replicated: the "shared prefill".
- **Distinct prompts** (qualification, evaluation) are prefilled one at a time and their caches left-aligned: the "separate prefill".
- **Finished rows** leave the batch (KV-cache compaction).

**Integration and testing:**
- It is integrated into [`phase5c/run.py`](phase5c/run.py) as an opt-in for:
  - `fixed4` training groups (B = 4, shared prefill);
  - post-update qualification (B = 4, separate prefill);
  - held-out evaluation (B = 8 chunks per mode, separate prefill).
- The teacher stays the historical B = 1 no-cache `score_response`.
- B = 1 is bitwise identical to the historical path; this is verified by tests and by GPU gate G1.

## Numerical gates (all preserved, all passed)

| Gate | Threshold | Worst observed |
| --- | --- | --- |
| Behavior capture (sampler tensor vs log-softmax) | ≤ 1e-5, max and mean | 2.15e-6 (7C, both arms) |
| Historical singleton teacher | ≤ 1e-4, max and mean | 9.79e-5 (7A trained-adapter row, a property of cached-vs-uncached scoring); 7.30e-5 in 7B/7C training |
| Identical-history replay (G4) | chosen Δlog p ≤ 1e-4, TV ≤ 1e-4 | 3.28e-5 / 1.26e-5 |
| Random-stream attribution (G5) | any divergence explained by one exponential race | 0 divergences on GPU |
| Greedy near ties (G6) | flips only between top-2 with gap ≤ 1e-4 | 0 flips |
| Policy identity after reload (G7) | first-step distribution within 1e-4 | ≤ 4.0e-5 |
| RL receipts (7B/7C) | published and read back, fresh qualification after every update, no stale policy, finite updates, frozen base unchanged, 24 updates within 96 groups | 120 of 120 per-run gates passed in 7C |

## Measured results

| Phase | Measurement | Result |
| --- | --- | --- |
| 7A (controlled, matched requests) | `fixed4` rollout generation, B = 4 shared | 2.97× (zero adapter) / 3.59× (trained) |
| | Qualification, B = 4 plus the historical teacher | 2.01× / 1.91× |
| | Evaluation, B = 8 separate prefill | greedy 3.30× / 3.04×; sampled 2.72× / 2.84× |
| 7B (one seed, end to end) | Training loop vs a fresh serial control | 2.10× (124.9 s → 59.5 s); generation 2.78×; process 1.92× |
| | Serial control vs Phase 6B | bitwise identical |
| 7C (six paired seeds) | Training loop / full process | **1.99× / 1.84×** (per seed 1.41–2.19×) |
| | Held-out learning, batched − serial | **0.00 pp**, joint 95% interval [0.00, 0.00]: non-inferior at −3 pp |
| | Historical seeds 84121/84143/84163, serial | bitwise reproduction of Phase 6B |
| | Training gain over the untrained control (both arms) | +10.24 pp greedy (per seed +1.0 to +18.8) |

## How the two backends relate

**What differs.** Batched and serial differ at the FP32 reduction-order level:
- captured behavior probabilities by up to 1.5e-5 to 3.0e-5;
- adapter weights by ‖ΔW_b − ΔW_s‖_F ≈ 1e-5 to 3e-5, flat over 24 updates.

**What never differed.** On this workload (answers capped at 32 training and 64 evaluation tokens), that difference never changed:
- a sampled token, in 308 training groups and 150 qualifications;
- a reward or group decision;
- any of 960 held-out outputs.

**What this does not mean.**
- The trajectories are not identical, and the backends are not claimed to be equivalent.
- Token identity is an observation about short outputs, not a guarantee. Phase 7A gate G5 explicitly allows a token flip that can be explained by the random stream.

## Rejected and non-promoted configurations

| Configuration | Decision | Reason |
| --- | --- | --- |
| Joint left-padded prefill of distinct prompts | **NO-GO** | Full-vocabulary log-probability differences of 1.16–1.73e-4 at the first step and up to 3.03e-4 later, with 8–27 rows per cell above 1e-4 (separate prefill: bitwise first step). It would be 3.73–3.81× on greedy evaluation. |
| Batched teacher (`score_group`, one forward per group) | **NO-GO** | Disagrees with the B = 1 teacher by up to 1.96e-4; it would be 1.57–1.63× on teacher time |
| `until_mixed` with the batched backend | Refused | It draws sequentially by design |
| B = 8 for training (two groups per batch) | Reported only | 3.45× / 4.64× in 7A, but outside the frozen group geometry |
| Batched as the global default | Not done | `hf-serial` is the exact-reproduction reference |

## Limitations carried forward

- **One model and precision:** Qwen3-0.6B FP32 with TF32 off. One LoRA placement (rank 8, q/v, layers 20–27), AdamW at lr 5e-5.
- **One workload:** C-V2 arithmetic, cap 32, 24 updates within 96 groups.
- **No coverage of:** longer contexts, other caps, other allocators, longer training or other models.
- **Short responses.** Token identity may not survive longer sequences.
- **The 7C non-inferiority interval is degenerate:** no paired difference occurred. It is not a rate estimate for other settings.
- **Teacher margin.** The worst teacher error (9.79e-5) sits close to its 1e-4 gate under either backend. A different workload could cross it.
- **Timing comes from a single laptop GPU** with visible run-to-run variation; 7C timing was reported, not gated.
- **Where the time remains.** Remaining loop time is dominated by pieces batching did not touch:
  - the unbatched teacher, update and publication: about a quarter of the batched loop;
  - the per-step host work inside the decode loop.

  These pieces are the subject of Phase 8A.

## Preserved assets

- **Evidence:** in the repository under `phase7a/`, `phase7b/` and `phase7c/` (`evidence/`). Full checkpoints for 7B (`runs/phase7b-local-001`) and 7C (`runs/phase7c-local-001`) are in the private dataset `AILegend123/rlvr-phase5c-evidence`, verified file by file.
- **Code:**
  - [`phase7a/batched.py`](phase7a/batched.py);
  - the opt-in backend in [`phase5c/run.py`](phase5c/run.py);
  - the Phase 7C extension-schedule validation, admission check unchanged in substance ([`phase7c/schedules.py`](phase7c/schedules.py)).
