---
qualia: writeup
---

# Phase 2B protocol (proposed, not executed)

Status: **not run.** The brief allows Phase 2B only if Phase 2A produces a validated optimized inference candidate. It did not (see PHASE_02A_REPORT.md). This file freezes a design so the experiment can be run without redesign if a candidate is later validated.

## Question

Can a continuous, budget-aware rollout scheduler recover the wall-clock efficiency that round-synchronous sequential probing loses relative to fixed-size groups?

## Fixed conditions

- Frozen Qwen3-1.7B, one A100 80 GB, one engine per comparison, the Phase 2A prompt format, exact verifier, context limit 1,024 and cap 256 generated tokens.
- A fresh workload: 128 training-pool questions not used in Phase 2A or the Phase 2A warm-up, one development evaluation of the scheduler only (no training).
- Three repeats per policy with different question orders. Budget per run: 40,000 charged generated tokens, charged for every token of every discarded or abandoned rollout.
- No policy update, so there is one policy version throughout and no weight synchronization.

## Policies (same engine, same hardware)

1. Fixed groups of 4.
2. Dynamic filtering: groups of 4, homogeneous groups discarded.
3. Round-synchronous sequential probing: 2 initial rollouts, one more if unmixed, abandon at 3 unmixed, complete mixed groups to 4, waves submitted synchronously.
4. Event-driven sequential probing: the same stopping rule, but any finished request immediately admits the next request while the engine runs, with a cap on in-flight sequences.

Policies 3 and 4 use identical decisions; only the submission schedule differs, which isolates scheduling.

## Measures

Funded complete mixed groups per 100,000 generated tokens and per timed GPU-hour, end-to-end completion time, mean active sequences, partial-wave idle fraction, scheduler overhead, abandoned rollouts, share of Level 5 prompts among funded groups, budget utilization, and peak memory. Report all repeats.

## Decision rule

Event-driven probing is a systems win only if its median end-to-end time is at least 20 percent below round-synchronous probing in all three repeats, with funded groups per 100,000 tokens within 5 percent of it. Prefix caching across independent completions of the same prompt is a separate arm and is reported separately; it is not continuation of a sampled trajectory.

## Preconditions

A candidate engine and precision must pass the Phase 2A score gates on a larger audit before this phase starts. If no engine passes, run the same four policies on Hugging Face with a scheduler simulation and label the result as a scheduling analysis only.
