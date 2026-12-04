# Phase 6A — Rollout allocation review against the Phase 5D reference

**Summary.** Under the qualified Phase 5D setup (G = 4, ~13-token answers), adaptive allocation offers modest headroom.
- **Waste:** 58% of training tokens went to homogeneous groups. Post-update qualification adds another 28% of tokens and 21% of loop time.
- **Reward-based early stopping (the Version 1 direction) cannot recover much.** A sequential stopper must spend three of four draws to recognize a homogeneous group. The exact analysis shows SARA-style n = 2→3 probing and two-draw screening deliver less expected signal per draw than fixed four at every success probability.
- **Best candidate.** Stopping a group at its first reward-mixed prefix (`until_mixed`) keeps every informative group. Replay predicts +17% updates per training token and +12% per loop minute. Its per-update gradient is noisier, so only real training can show whether learning per token improves.
- **Protocol.** A three-arm matched-budget protocol is frozen with a fresh held-out bank. It has not been executed.

Phase 5D remains the unchanged reference: [report](PHASE_05D_REPORT.md), [evidence](phase5d/evidence/phase5d-local-001/). Phase 6A artifacts are in [`phase6a/`](phase6a/).

## Stage 1 — What the Phase 5D training stream spent

The analysis covers all **169 training groups (676 draws)** across the three seeds, in archived sampling order. [Analysis](phase6a/archive_analysis.json) · [Loader](phase6a/archive.py) · [Script](phase6a/analyze.py)

| Group outcome | Groups | Training tokens |
| --- | ---: | ---: |
| Homogeneous correct (4/4) | 53 | 2,366 (26.7%) |
| Homogeneous incorrect (0/4) | 44 | 2,769 (31.3%) |
| Mixed 1/4, 2/4, 3/4 | 25, 23, 24 (72 updates) | 3,710 (41.9%) |
| **Total** | **169** | **8,845**, plus 2,440 qualification tokens (75 versions) |

**Informative rate by cell.**
- Family: addition/subtraction 30% (mean reward 0.81, saturated), fractions 50%, precedence 50%, word problems 41%.
- Cells: word level 2 produced **1 informative group in 20** (mean reward 0.0125); word level 1 produced 76%.
- Policy version: 47% for v0–v7, 57% for v8–v15, 32% for v16–v23. Late addition/subtraction groups were 89% correct and only 16% informative.

**Response lengths.** Mean 13.1 tokens, median 11, p90 24. Correct responses average 12.0 tokens and incorrect 14.3. 34 of 676 hit the 32-token cap, and 33 of those were incorrect. Word problems are longest (15.9) and addition/subtraction shortest (8.8). As in Version 1, incorrect responses are longer, so length-normalized allocation would favor easy prompts.

**Time.** Loop time summed to 647 s over three seeds:

| Component | Seconds | Share |
| --- | ---: | ---: |
| Generation | 432 | 66.7% |
| Post-update qualification | 135 | 20.9% |
| Teacher-forward gate | 43 | 6.7% |
| Autograd forward and backward | 28.5 | 4.4% |
| Publication and readback | 4.9 | 0.8% |
| Optimizer | 0.4 | 0.1% |
| Reward | 0.08 | 0.0% |

A least-squares fit gives **48.1 ms per generated token plus 9.2 ms per draw**, and each update costs 2.35 s (1.88 s of it qualification). Sampling is one sequence at a time, so token savings convert almost linearly into time savings. Version 1's static-batching straggler penalty does not arise here.

**Ordered reward prefixes**, which are what a sequential allocator can see:
- The first two draws agreed in 127 groups, and 30 of those still became mixed.
- The first three draws agreed in 107 groups, and **10 of those still became mixed**.

**Learning by family is not proportional to informative groups.** Held-out greedy results (out of 24):

| Family | Control | After training | Updates spent |
| --- | ---: | --- | ---: |
| Precedence | 8 | 11, 20, 21 | 22 |
| Addition/subtraction | 22 | 23 | 13 |
| Fractions | 19 | 19, 20, 19 | 20 |
| Word problems | 12 | 13, 12, 12 | 17 |

Word problems took 24% of all updates and produced no held-out gain. Informative-group frequency is therefore a cost proxy, not a learning measure.

## Stage 2 — Version 1 methods and why their informative-group gains did not establish learning

Sources: the [live GRPO study](../sara-grpo-training/sara-grpo-report.md) and the [bounded follow-up](../hard-math-followup/protocol.md). The follow-up report was read from local Git objects. The master report blob is not present in this partial clone and was not fetched.

1. **Replay rankings inverted in live training.** Frozen-policy replay ranked sequential n = 2→3 probing first (0.138 informative groups per 1,000 tokens). Live, it delivered 5.25 useful groups per 100k tokens against 8.66 for fixed GRPO and ran 50% longer, for three reasons:
   - straggler latency in static batched decoding;
   - mixed groups discarded by `effective[:4]` truncation;
   - an unfinishable final wave.

   Replay holds the policy fixed and omits systems costs.
2. **The arms differed in more than allocation.** Version 1's fixed GRPO averaged token loss over all 32 responses, including zero-advantage groups. That diluted gradient norms about 2.5×, which amounts to a different effective learning rate. Phase 5D's control already charges and skips homogeneous groups with one step per mixed group, so that confound is absent here.
3. **Cost-normalized allocation failed its gate** (−3.8% vs cost-blind ranking, 3/10 seeds). Length correlated with correctness, so dividing by predicted length favored short, saturated prompts.
4. **Selection bias.** The adaptive arms shifted updates toward balanced 2/4 groups and easier prompts; the Level 5 share fell from 65.6% to 45%. That changes the objective's prompt weighting.
5. **Evidence was too weak to separate arms.** It came from a single seed and 100 evaluation prompts, and greedy and sampled metrics disagreed.

**DAPO-style filtering is already the Phase 5D baseline.** Every homogeneous group is charged and excluded, and each mixed group gets its own update.

## Stage 3 — Objectives induced by allocation rules

[Math](phase6a/allocation_math.py) · [Report](phase6a/allocation_math_report.json) · [Tests](phase6a/test_allocation.py)

**Reward-only rules.** With binary rewards, `E[∇log π(y)·1{r=1}] = ∇p` and `E[∇log π(y)·1{r=0}] = −∇p`. Hence, for any rule whose stopping and admission depend only on observed rewards, with 1/n group normalization, the expected update for a prompt is exactly `W_rule(p)·∇p`. This is verified by exact enumeration against the Phase 5A trajectory toy. Consequences:

- **Every such rule ascends each prompt's success probability** (`W > 0` for all p). None of them is "biased" in sign.
- **No adaptive rule is equivalent to fixed-group GRPO.** Each changes `W(p)`, the weight a prompt of difficulty p receives. The induced objective is `Σ_x Φ_rule(p_x)` with `Φ' = W_rule`. Adaptive stopping bias is exactly `W_rule − W_fixed4`.
- **Closed form for the reference:** `W_fixed4(p) = E[std_k] / (p(1−p))` with `k ~ Bin(4, p)`.

| Rule | `W / W_fixed4` (p = .05 … .5) | Expected draws per prompt | Expected signal per draw vs fixed4 | Per-update SNR vs fixed4 (toy, p = .572) |
| --- | --- | --- | --- | --- |
| `seq23` (abandon if first three agree, else complete to 4) | 0.77–0.87 | `4 − p³ − (1−p)³` | **0.92–0.98, below fixed4 everywhere** | 0.71 |
| `screen2` (abandon if first two agree) | 0.51–0.58 | `4 − 2(p² + (1−p)²)` | 0.77–0.94 | 0.34 |
| `until_mixed` (stop at first mixed prefix, variable n) | 1.04–1.09 | 2.75–3.76 | **1.16–1.52** | 0.85 |

**Token normalization is not reward-only.** Phase 5D divides each group's update by its token total, and length correlates with reward. On the toy, token normalization versus 1/n normalization changes the expected update by 76% relative L2 (mostly scale: norm ratio 1.75, cosine 0.999). That makes it a different objective, and the direction diverges further across prompts whose lengths differ. Each rule's enumerated token-normalized update equals the finite-difference gradient of its frozen-sampling surrogate, so every rule's induced objective is explicit.

**Variable group sizes.** Groups of 2–3 responses give larger per-prompt weight (`W`) and fewer draws, but higher per-update variance. In the toy, the variance trace is 0.034 versus 0.025, and SNR is 0.78–1.0× of fixed4's depending on the policy.

**Prompt selection from reward history (`cellskip`).** Skipping decisions use only earlier, independent draws, so there is no within-group stopping bias. Instead the prompt distribution changes from `D` to `s_t·D`: an explicit, history-dependent curriculum that can starve cells which later become learnable.

## Allocation replay on the archived stream

[Simulator](phase6a/replay.py) · [Results](phase6a/replay_results.json)

Each rule sees a draw only after deciding to take it. Tests confirm that its decisions are invariant to unrevealed draws and that `fixed4` reproduces the archive exactly. Skipping or truncating homogeneous groups leaves the archived policy path unchanged, so each replay is **exact until its first divergence**: the first group whose update decision or content differs from the archive. Every within-group stopping rule diverges almost immediately (groups 0–7), and history skipping diverges at groups 17–46, so the full-stream figures below are approximations that hold the archived policy fixed. They are predictions, not training results.

| Rule (3 seeds) | Updates | Lost updates | Training tokens | Total tokens incl. qualification | Updates / 1k training tokens | Updates / 1k total tokens | Updates / loop minute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed4` | 72 | 0 | 8,845 | 11,285 | 8.14 | 6.38 | 6.71 |
| `seq23` | 62 | 10 | 7,416 | 9,540 | 8.36 (+2.7%) | 6.50 | 6.84 |
| `screen2` | 42 | 30 | 5,479 | 6,963 | 7.67 (−5.8%) | 6.03 | 6.42 |
| `until_mixed` | 72 | 0 | 7,572 | 10,012 | **9.51 (+16.8%)** | **7.19 (+12.7%)** | **7.52 (+12.0%)** |
| `cellskip2` | 54 | 18 | 6,638 | 8,492 | 8.14 (0%) | 6.36 | 6.72 |
| `cellskip3` | 65 | 7 | 7,509 | 9,725 | 8.66 (+6.3%) | 6.68 | 7.02 |

The ceiling is far higher than any causal rule achieves. Free oracle knowledge of homogeneity would give 19.4 updates per 1,000 training tokens (2.4×). Causal stopping cannot approach it at G = 4, because recognizing homogeneity takes most of a group's draws.

## Ranked candidates

1. **`until_mixed`, primary.**
   - **Validity:** a reward-only ascent rule with nearly uniform reweighting (`W` 1.04–1.09× fixed4). It loses no informative group.
   - **Evidence:** the largest replay gain (+17% updates per training token, +12% per loop minute) and the highest exact signal per draw.
   - **Risk:** noisier 2–3-response updates. It also does nothing about the 58% of tokens spent on homogeneous groups.
2. **`cellskip3`, secondary and exploratory.**
   - **Validity:** no within-group bias, but an explicit history-based curriculum.
   - **Evidence:** +6% replay gain. It targets the dead word level 2 cell and saturated addition/subtraction.
   - **Risk:** starving cells, and dependence on task-family metadata.
3. **Rejected:**
   - `seq23`: dominated per draw in the exact analysis, lower per-update SNR, loses 14% of updates.
   - `screen2`: worse on every measure.
   - Cost-normalized ranking: failed in Version 1; the length–correctness correlation recurs here.
   - DAPO-style filtering: already the control.

## Stage 4–5 — Frozen controlled experiment

**Protocol:** [ALLOCATION_COMPARISON_PROTOCOL_V1](phase6a/ALLOCATION_COMPARISON_PROTOCOL_V1.md), frozen and not executed.

- **Arms:** `fixed4` (control), `until_mixed` (primary) and `cellskip3` (secondary).
- **Shared setup:** three matched seeds with identical v0 adapters, schedules and per-draw seeds, on the qualified FP32 trainer with all Phase 5D gates. A determinism gate requires the `fixed4` arm to reproduce the archived Phase 5D stream token for token.
- **Held-out bank:** a **fresh, independent** one ([bank](phase6a/bank_c_v2_heldout2.json), [freeze](phase6a/freeze_heldout.py)): 96 new questions with zero overlap with any earlier bank or evaluation seed. The Phase 5D bank is retired.
- **Endpoints:**
  - matched updates: v24;
  - matched tokens: the last qualified version within 3,000 total generated tokens, qualification included.
- **Criteria:** learning per token (P1) and cost at non-inferior learning (P2) are frozen, as are all the Stage 5 efficiency metrics.

The variable-size update needs a small generalization of `reference.step`. It must be implemented, tested and frozen before Phase 6B runs.

**Estimated runtime** ([estimate](phase6a/runtime_estimate.json)): about 33 minutes of training plus about 39 minutes of evaluation on the local RTX 5050, roughly 73 minutes, $0.

**Power caveat.** Three seeds can only resolve large learning differences. P2's token and time criteria at non-inferior held-out accuracy are the result most likely to be decisive.

## Reproduction

```bash
cd research/rollout-infra-v2/phase6a
python -B -m unittest -v test_allocation          # 14 exact-enumeration and causality tests
python -B analyze.py && python -B replay.py && python -B estimate_runtime.py
python -B freeze_heldout.py                       # regenerates the frozen bank byte for byte
```
