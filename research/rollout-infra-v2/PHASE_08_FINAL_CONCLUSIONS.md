# Phase 8 — Final conclusions: CUDA-graph rollout decoding

**Track status: closed.** Phase 8 asked whether the local RTX 5050 training loop could be made faster without changing what is learned. The answer is a qualified yes:
- a CUDA-graph rollout decoder roughly halves rollout generation time;
- it speeds the tested `fixed4` training loop by about 1.27×;
- across six seeds it produced identical training tokens and identical held-out outputs to the eager batched backend.

The track ends with `graph` as a qualified opt-in backend, not a new default.

## What each phase established

| Phase | Commit | Question | Result |
| --- | --- | --- | --- |
| 8A | `e87e1cd` | Where does the batched loop spend its time? | Decoding is **host-launch-bound**: about 1,700 launches per step, GPU idle about half of each step. CUDA graphs were the only candidate with a large ceiling (forward 2.04× at B = 4; loop Amdahl bound 1.28–1.37×). Host sync, sampler and KV copies were small. |
| 8B | `02fd3c6` | Can a CUDA-graph decoder be numerically qualified? | **GO.** A static-cache, per-width graph decoder with eager shared prefill and the historical eager sampler. All lifecycle checks (L1–L9) bitwise, numerical checks Q1–Q6 passed, **1.77×** complete decoding. It is not bitwise to serial: probabilities differ at the 1e-5 level, by design. |
| 8C | `1c24e64` | Does it hold end to end in RL training? | **QUALIFIED** on seed 84143. All gates passed, 0 recaptures over 24 in-place updates, tokens identical to batched, **1.35×** loop (1.32× with capture). |
| 8D | this commit | Does learning stay non-inferior across seeds? | **QUALIFIED** for six seeds. 164/164 gates, greedy held-out graph − batched **0.00 pp, [0.00, 0.00] (degenerate)**, non-inferior at −3 pp. 308/308 training groups token-identical. Pooled loop **1.27×**, generation **2.00×**, process wall 1.18×. |

## What is now true

**Backends**

| Backend | Status | Use |
| --- | --- | --- |
| `hf-serial` | Default; exact-reproduction reference | Historical results, evaluation |
| Phase 7 eager `batched` | Qualified fallback; reproduces Phase 7C bitwise (6/6 seeds, re-checked in 8D) | Faster training without graphs |
| `graph` (`--rollout-backend graph`) | Qualified opt-in for the tested configuration | `fixed4` training rollouts only |

**Scope of the graph qualification:**
- Qwen3-0.6B FP32 with TF32 off, rank-8 q/v LoRA on layers 20–27, AdamW 5e-5;
- workload C-V2, cap 32, shared-prompt groups of at most 4, prompt + cap ≤ 128;
- 24 updates within 96 groups, the six Phase 7C seeds;
- post-update qualification on the eager batched decoder, the singleton teacher, held-out evaluation on the serial evaluator;
- RTX 5050 under WSL2, on AC.

The code refuses every other allocation, size and action.

**Reproducibility:**
- Eager batched runs reproduce archived Phase 7C runs bitwise.
- The graph run for seed 84143 reproduced bitwise across sessions (8C → 8D): tokens, log probabilities, all 24 optimizer states and all 25 adapters.

## What is not established

- **Equivalence or an equivalence rate.** The 8D interval is degenerate because no paired difference occurred. That shows no observed difference on this bank and these seeds, not a bound on how different learning could be after a token flip.
- **Token identity in general.** The graph decoder changes behavior probabilities by up to about 4e-5. That never flipped a sampled token here, but a different cap, length, schedule or longer run could flip one, after which trajectories diverge (Phase 7A G5).
- **A measured serial→graph speedup.** The 2.54× figure is a projection across sessions (Phase 7C serial→batched × 8D batched→graph).
- **Other models, GPUs, precisions, allocations (`until_mixed`), or graph-backed qualification, evaluation or teacher.**
- **Why** the untouched components (qualification, teacher, update) ran 4–8% slower in the 8D graph runs but 5–8% faster in 8C. The sign is session-dependent; it was not investigated.

## Where the time goes now

Graph arm, pooled Phase 8D training loop (298.9 s):

| Component | Share | Notes |
| --- | --- | --- |
| Post-update qualification | 32% | Eager batched, separate prompts |
| Rollout generation | 31% | Graph |
| Teacher scoring | 19% | Singleton, under the 1e-4 gate |
| Update | 14% | |
| Publication | 2% | |

The rollout is no longer the dominant cost.

## If work resumes later (not started, each needs new approval)

1. **Graph decoding for post-update qualification**, now the largest component. It needs a separate-prefill graph path (four distinct prompts, a left-padded static mask) and its own Phase 8B-style qualification, then an 8C/8D-style check.
2. **Leave the teacher alone** under the current 1e-4 gate (Phase 8A).
3. **Any change of scope** (cap, length, allocation, model) means re-qualifying the graph backend. The 8D result does not transfer.

No Phase 9 or further optimization campaign has been started.

## Reports

- [`PHASE_08A_GPU_PROFILING_REPORT.md`](PHASE_08A_GPU_PROFILING_REPORT.md)
- [`PHASE_08B_CUDA_GRAPH_REPORT.md`](PHASE_08B_CUDA_GRAPH_REPORT.md)
- [`PHASE_08C_GRAPH_TRAINING_REPORT.md`](PHASE_08C_GRAPH_TRAINING_REPORT.md)
- [`PHASE_08D_GRAPH_MULTISEED_REPORT.md`](PHASE_08D_GRAPH_MULTISEED_REPORT.md)
