# Phase 7B (prepared, not executed): bounded end-to-end fixed-four comparison with the batched backend

**Prerequisite.** The Phase 7A decision promotes the fixed-four rollout path. If it does not, this protocol is void.
- It was written before any batched-backend training run.
- Running it needs the user's approval; Phase 7A does not execute it.

## Question

When the qualified `fixed4` reference runs end to end with `run.py train --rollout-backend batched`, does it keep every historical numerical gate and the full qualification cadence while reducing loop time? The batched backend generates each four-draw group at B = 4 with a shared prefill, and each post-update qualification at B = 4 with separate prefills.

This is an **infrastructure comparison, not a learning comparison**:
- A different execution geometry yields different, equally valid, sampled tokens (Phase 7A, gate G5), so training trajectories diverge from the serial ones.
- Learning equivalence would need a new held-out bank and several seeds. That is out of scope.

## Fixed design

| Item | Value |
| --- | --- |
| Reference arm | The archived Phase 6B `fixed4` run of seed 84121 (`phase6b/evidence/phase6b-local-001/fixed4/train-84121`), reproducible bit for bit |
| Candidate arm | The same command with `--rollout-backend batched` |
| Seed, schedule | 84121, the frozen held-out-2 workload schedule; admission inherited from Phase 5D (unchanged) |
| Budget | 24 updates, at most 96 groups; 4 responses per group; cap 32 |
| Objective and gates | Unchanged: capture ≤ 1e-5, teacher (B = 1 `score_response`) ≤ 1e-4, post-update qualification after every update |
| Hardware | Local RTX 5050; one GPU process; no HF Jobs, Qualia or vLLM |
| Held-out data | None. The run reads training and development prompts only. |

## Acceptance (all required)

1. Every training and qualification row passes capture and teacher agreement, and all published versions v1–v24 pass fresh qualification.
2. The run reaches 24 qualified updates within 96 groups.
3. Loop time to v24 is ≤ 0.75 × the archived serial loop time for seed 84121 (140.3 s).
4. Reported descriptively: informative-group rate, pre-clip gradient norms, parameter-step sizes and per-component times, against the three archived serial `fixed4` runs. A value outside the serial range is flagged for review, not tuned.

**Estimated cost.** About 1.5 minutes of GPU time, plus model load.

**If accepted.** A larger multi-seed campaign would need its own frozen protocol, including a fresh held-out bank for any learning claim.
