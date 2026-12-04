# Phase 6B — Matched-budget adaptive rollout allocation comparison

**Decision: no demonstrated efficiency improvement for either adaptive allocator (outcome 4 for both).**
- **`until_mixed`** cut the tokens needed for 24 qualified updates by 12% and loop time by 12% on average. It missed the ≥10% saving in seed 84143, and its learning at 24 updates was not shown non-inferior: −1.4 pp, joint 95% interval [−5.2, +2.4], against a −3 pp margin.
- **`cellskip3`** was non-inferior at 24 updates (+0.7 pp [−1.0, +3.5]) and led at the matched token budget (+2.4 pp [0.0, +6.3]). Neither its savings (mean 6%) nor its learning gain met the frozen thresholds.

The fixed-four reference reproduced Phase 5D bit for bit, and learned +8.0 pp greedy on a fresh, independent held-out bank.

[Protocol](phase6a/ALLOCATION_COMPARISON_PROTOCOL_V1.md) · [Execution supplement](phase6b/EXECUTION_SUPPLEMENT_V1.md) · [Phase 6A review](PHASE_06A_ROLLOUT_ALLOCATION_REVIEW.md) · [Evidence](phase6b/evidence/phase6b-local-001/) · [Analysis](phase6b/evidence/phase6b-local-001/analysis.json)

## Implementation and freeze

`run.py train --allocation {fixed4,until_mixed,cellskip3}` uses [`allocation.py`](phase6b/allocation.py).
- **`fixed4` and the visited rows of `cellskip3`** run the unchanged Phase 5D path.
- **`until_mixed`** uses `step_group`, a 2–4-response generalization of `reference.step`. Its advantages are computed over the admitted responses, its denominator is their token total, and it keeps the same validity, stale-policy and capture checks.
- **CPU tests** ([11](phase6b/test_phase6b.py) plus the 14 Phase 6A tests) verify:
  - `step_group` at n = 4 is bit-identical to `reference.step`;
  - variable-size gradients equal the token-normalized objective;
  - stopping decisions match the Phase 6A analysis and only read revealed rewards;
  - skip decisions match the Phase 6A replay on the archive;
  - homogeneous, stale, duplicate-seed and undersized groups are rejected;
  - resume state round-trips the cell history;
  - endpoint accounting, the Holm ordering and stop, and the P2 gating are correct;
  - the held-out-2 workload inherits Phase 5D's admission and the Job C workload does not.

The objective trained here is the token-normalized clipped surrogate. The Phase 6A identity `E[g] = W(p)·∇p` is the separate 1/n-normalized reward-only result, and neither is claimed equivalent to fixed-group GRPO.

**Freeze order:** implementation, tests and supplement at `8f4707e`, then the fix below at `d94ef28`, then the experiment from a Git-verified archive of `d94ef28`.

**Software defect found before the experiment.** A two-update `until_mixed` smoke on training data showed optimizer steps without publication, readback or post-update qualification. My patch had placed publication under the `fixed4` branch only. Both rules now share one publication and qualification block. The `fixed4` path was unaffected, and the determinism gate confirms it. No held-out data was touched by the smoke runs. [Smoke script](phase6b/smoke_train.sh)

## Fixed-four reproduction audit

| Seed | Groups (new / archived) | Token mismatches | Update decisions | Policy identities v1–v24 | Adapter tensors v0/8/16/24 | AdamW v8/v24 |
| --- | --- | ---: | --- | --- | --- | --- |
| 84121 | 60 / 60 | 0 | identical | identical | identical | identical |
| 84143 | 53 / 53 | 0 | identical | identical | identical | identical |
| 84163 | 56 / 56 | 0 | identical | identical | identical | identical |

Seed 84121 ran as one process here. In Phase 5D it ran as a pilot followed by a resumed process, and it still matched bit for bit. [Reproduction receipt](phase6b/evidence/phase6b-local-001/reproduction.json)

## Training (local RTX 5050, one process at a time)

Every run reached **24 qualified updates**, and all 216 published versions passed fresh qualification. Maximum train-forward error was `7.5e-5` and maximum qualification error `7.1e-5` (gate `1e-4`); maximum capture error was `2.0e-6` (gate `1e-5`).

| Arm | Seed | Groups visited (skipped) | Mixed / all-correct / all-incorrect | Sizes of update groups (2/3/4) | Training tokens | Qualification tokens | Total tokens to v24 | Loop to v24 | Process wall |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed4 | 84121 | 60 | 24 / 17 / 19 | 0/0/24 | 3,200 | 815 | 4,015 | 140.3 s | 150 s |
| fixed4 | 84143 | 53 | 24 / 18 / 11 | 0/0/24 | 2,698 | 809 | 3,507 | 127.0 s | 138 s |
| fixed4 | 84163 | 56 | 24 / 18 / 14 | 0/0/24 | 2,947 | 816 | 3,763 | 138.4 s | 149 s |
| until_mixed | 84121 | 53 | 24 / 11 / 18 | 14/4/6 | 2,508 | 817 | 3,325 | 119.9 s | 132 s |
| until_mixed | 84143 | 56 | 24 / 20 / 12 | 13/8/3 | 2,470 | 806 | 3,276 | 120.0 s | 130 s |
| until_mixed | 84163 | 53 | 24 / 17 / 12 | 10/11/3 | 2,463 | 833 | 3,296 | 118.7 s | 129 s |
| cellskip3 | 84121 | 51 (12) | 24 / 14 / 13 | 0/0/24 | 2,741 | 815 | 3,556 | 128.3 s | 139 s |
| cellskip3 | 84143 | 50 (10) | 24 / 17 / 9 | 0/0/24 | 2,624 | 823 | 3,447 | 128.3 s | 139 s |
| cellskip3 | 84163 | 54 (7) | 24 / 19 / 11 | 0/0/24 | 2,756 | 809 | 3,565 | 133.0 s | 143 s |

**Update group sizes.** Across seeds, `until_mixed` updates used 2 responses 51% of the time, 3 responses 32% and 4 responses 17%.

**Qualification overhead.** Post-update qualification cost about 810–830 tokens per run (25–34% on top of training tokens) and 27–29 s, or 19–24% of loop time, in every arm.

**Gradients.** Pre-clip gradient norms ranged 0.92–9.49 for `fixed4` and 0.78–9.00 for `until_mixed`, whose per-seed maxima were lower (4.7, 5.1, 9.0). Parameter steps were 0.0076–0.0222 for every arm.

**Wall time.** End-to-end wall was **49.4 minutes**: 20.8 minutes of training processes, 28.5 minutes of evaluation, and a few seconds of gates. The frozen estimate was 73 minutes.

**`cellskip3` visitation.**
- **Word level 2** was visited 4 times per seed and skipped 3–4 times. That is a systematic down-weighting by design, since it had a 5% informative rate in Phase 5D.
- **Precedence level 2** was visited only 4 times and skipped 4 times in seed 84121, so this learnable cell was partly starved early in that seed. It was not skipped in the other seeds.
- **Addition/subtraction** was skipped 2–7 times per seed.
- No family went unvisited.

## Held-out evaluation (fresh bank, cap 64)

The frozen control scored **58/96 greedy and 35/64 sampled** (addition/subtraction 24/24, fractions 12/24, precedence 10/24, word problems 12/24). All nine zero-adapter initializations reproduced the control logits bit for bit. Endpoints were chosen from training receipts before evaluation:
- **`E_tok`** is the last fully qualified version within 3,000 cumulative tokens: v19/21/19 for `fixed4`, v23/23/21 for `until_mixed` and v21/21/19 for `cellskip3`.
- **`E_upd`** is v24.

| Arm | Endpoint | Mean tokens | Mean loop | Greedy gain vs control | Sampled gain | Greedy gain per 1k tokens | Per loop minute | Math wrong→right / right→wrong | Unparsed→correct |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| fixed4 | E_tok | 2,836 | 1.71 min | +5.2 pp (0.0, 7.3, 8.3) | +8.3 | 1.84 | 3.0 | 11 / 1 | 5 |
| until_mixed | E_tok | 2,931 | 1.78 min | +5.9 pp (2.1, 6.3, 9.4) | +6.3 | 2.01 | 3.3 | 13 / 2 | 7 |
| cellskip3 | E_tok | 2,912 | 1.79 min | +7.6 pp (2.1, 12.5, 8.3) | +9.4 | 2.62 | 4.3 | 17 / 1 | 6 |
| fixed4 | E_upd | 3,762 | 2.25 min | **+8.0 pp** (2.1, 10.4, 11.5) | +9.9 | 2.12 | 3.5 | 18 / 1 | 7 |
| until_mixed | E_upd | 3,299 | 1.99 min | +6.6 pp (2.1, 6.3, 11.5) | +7.3 | 2.00 | 3.3 | 15 / 2 | 7 |
| cellskip3 | E_upd | 3,523 | 2.16 min | +8.7 pp (2.1, 12.5, 11.5) | +10.4 | 2.46 | 4.0 | 19 / 1 | 7 |

Gains per token and per minute are descriptive ratios; they are not tested.

**By family (greedy, out of 24, per seed at v24):**
- **Precedence:** control 10. `fixed4` reached 11/18/19, `until_mixed` 11/14/20 and `cellskip3` 11/20/19.
- **Fractions:** control 12, rising to 13–14 in every arm.
- **Addition/subtraction:** at the ceiling of 24, except 23 for `until_mixed` seed 84163.
- **Word problems:** flat at 12 in every arm.

As in Phase 5D, learning is almost entirely in precedence, mostly correcting already-parseable wrong answers. Seed 84121 learns least in every arm.

## P1 and P2 (frozen rules, exact thresholds)

Paired candidate minus `fixed4`, held-out greedy, 10,000 joint prompt-within-stratum and seed replicates, generator seed 86011.

| Comparison | Estimate | Per seed | Joint 95% | Prompt-only 95% | One-sided p |
| --- | ---: | --- | --- | --- | ---: |
| until_mixed, E_tok | +0.69 pp | +2.1, −1.0, +1.0 | [−2.4, +3.8] | [−1.0, +2.4] | 0.349 |
| cellskip3, E_tok | +2.43 pp | +2.1, +5.2, 0.0 | [0.0, +6.3] | [+0.7, +4.2] | 0.078 |
| until_mixed, E_upd | −1.39 pp | 0.0, −4.2, 0.0 | [−5.2, +2.4] | [−3.5, +1.0] | 0.815 |
| cellskip3, E_upd | +0.69 pp | 0.0, +2.1, 0.0 | [−1.0, +3.5] | [−1.0, +2.4] | 0.487 |

The sampled comparisons are descriptive. `until_mixed` was −2.1 pp at `E_tok` and −2.6 pp at `E_upd`; `cellskip3` was +1.0 and +0.5.

- **P1, learning at matched tokens (Holm over two candidates).**
  - `cellskip3` ranks first. Its 1.25th percentile is exactly 0.0, which is not > 0, so it is not Holm-rejected; its estimate of +2.4 pp is also below +3 pp. **Fail.**
  - Holm testing stops there, so `until_mixed` (+0.7 pp) is not rejected. **Fail.**
- **P2, cost at matched updates.** Every run reached v24.

  | Criterion | `until_mixed` | `cellskip3` |
  | --- | --- | --- |
  | Token ratio vs fixed4 (seeds 84121, 84143, 84163; needs ≤ 0.90) | 0.83, **0.93**, 0.88 | 0.89, **0.98**, **0.95** |
  | Loop-time ratio (needs ≤ 0.90) | 0.85, **0.94**, 0.86 | **0.91**, **1.01**, **0.96** |
  | Non-inferiority lower bound (needs ≥ −3 pp) | −5.2 pp, **fails** | −1.0 pp, passes |
  | Result | **Fail** | **Fail** (non-inferior, but the cost criteria fail) |

- **Outcome for both: 4, no demonstrated efficiency improvement.**
  - `until_mixed` saved compute in two of three seeds, but learning non-inferiority was not established. It does not qualify as outcome 3 either, because the cost criteria themselves failed in seed 84143.
  - `cellskip3`'s learning was non-inferior, but its savings were too small.
  - Non-significant differences are not equivalence.

## Replay prediction versus live training

| Arm | Updates per 1k training tokens (replay / live) | Per 1k total tokens (replay / live) | Loop-minute rate vs fixed4 (replay / live) |
| --- | --- | --- | --- |
| fixed4 | 8.14 / 8.14 | 6.38 / 6.38 | 1.00 / 1.00 |
| until_mixed | 9.51 / 9.68 | 7.19 / 7.28 | 1.12 / 1.13 |
| cellskip3 | 8.66 / 8.87 | 6.68 / 6.81 | 1.05 / 1.04 |

The Phase 6A replay predicted the live cost side accurately: within 2% on update yield, and on the relative loop-time ratios. Absolute loop times were about 37% shorter than in Phase 5D on the same hardware, for identical bits, so only the ratios are comparable across days.

What replay could not predict is learning per update. `until_mixed`'s cheaper updates come from 2- and 3-response groups. Its learning at 24 updates trailed `fixed4` by 1.4 pp, and by 4.2 pp in seed 84143 on precedence (14 vs 18). That is consistent with the higher per-update variance identified in Phase 6A.

## Conclusions

1. **The qualified fixed-four reference is exactly reproducible.** It learned again on independent held-out questions: +8.0 pp greedy and +9.9 pp sampled at v24, against +11.5 pp on the retired Phase 5D bank.
2. **Allocation savings at G = 4 with short answers are real but small (6–12%),** and they did not convert into demonstrated learning efficiency under the frozen criteria. Stopping at the first mixed prefix trades update quality for cost. History-based cell skipping preserves update quality but saves little.
3. **The direction most worth further study is outside this protocol.** `cellskip3` was the best arm descriptively: highest gain at both endpoints, and greedy gain per 1,000 tokens of 2.46–2.62 against 1.84–2.12. Its paired advantage did not reach the frozen thresholds. Any follow-up needs a newly frozen protocol with more seeds; no allocator tuning was done after the held-out results.

## Limitations

- Three seeds, with seed 84121 weak in every arm. P1 can resolve only large differences, and a null result is inconclusive.
- One model, one workload (four arithmetic families, about 13-token answers) and G = 4. Results may differ for longer responses or larger groups, where the cost of homogeneous groups and stopping savings scale differently.
- Per-update qualification is a fixed protocol overhead of 19–24% of loop time in every arm, which dilutes relative savings.
- `cellskip3` uses task-family metadata and can starve learnable cells early, as precedence level 2 was in seed 84121.
- Loop times vary between sessions. All arms ran in one session, sequentially.

## Reproduction

```bash
p=research/rollout-infra-v2
bash $p/phase5c/stage_source.sh /tmp/src.tar.gz                  # at d94ef28
bash $p/phase6b/run_local.sh /tmp/src.tar.gz NEW_RUN_ID $p/phase5d/evidence/phase5d-local-001
python3 $p/phase6b/tables.py RUN_DIR/runs/analysis.json
```

The repository keeps every receipt, plus the `E_tok` and v24 adapters and the v24 AdamW state of each run. All 216 checkpoints and optimizer states are in the private dataset `AILegend123/rlvr-phase5c-evidence` under `runs/phase6b-local-001`.
