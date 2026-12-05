# Phase 7B — Bounded end-to-end batched `fixed4` comparison

**Decision.**
- **The batched backend is QUALIFIED for bounded `fixed4` training.** All 24 frozen gates passed: per-arm correctness, bitwise reproduction of Phase 6B, both timing gates, and the evaluation-integration smoke.
- **`hf-serial` stays the default**, the reproducibility reference and the fallback.
- **Multi-seed comparison: prepared, not launched.** A learning comparison with a fresh held-out bank is in [`phase7b/MULTISEED_LEARNING_PROTOCOL.md`](phase7b/MULTISEED_LEARNING_PROTOCOL.md).
- **No learning-equivalence claim** is made: this is one seed and an infrastructure comparison.

**Execution.**
- Run `phase7b-local-001`, from the frozen archive `a81e3c8`, on 2026-12-05 between 06:22 and 06:28 UTC.
- Local RTX 5050, one GPU process at a time.
- No held-out data, no HF Jobs, Qualia, vLLM or paid resources.

**Protocol.**
- [`phase7a/BOUNDED_E2E_PROTOCOL.md`](phase7a/BOUNDED_E2E_PROTOCOL.md), plus the supplement [`phase7b/PROTOCOL.md`](phase7b/PROTOCOL.md).
- The supplement adds the fresh same-session serial control and the second timing gate.
- It was frozen and committed before any Phase 7B generation.

**Evidence:** [`phase7b/evidence/phase7b-local-001/`](phase7b/evidence/phase7b-local-001/).

## What ran

| Step | Command | Wall |
| --- | --- | --- |
| tests | 13 CPU tests ([`test_phase7b.py`](phase7b/test_phase7b.py)) | 6 s |
| serial | `run.py train --allocation fixed4 --seed 84121 --max-updates 24 --max-groups 96 --base-fingerprint` | 142 s |
| batched | The same command with `--rollout-backend batched` | 74 s |
| eval-serial | `run.py evaluate-targets` on the development-only smoke workload | 84 s |
| eval-batched | The same with `--rollout-backend batched` | 33 s |
| analyze | [`phase7b/analyze.py`](phase7b/analyze.py) → `phase7b.json` | 3 s |

**Identical inputs in both training arms:**
- zero-adapter v0;
- the frozen held-out-2 workload's seed-84121 schedule, with its per-draw sampling seeds;
- Phase 5D admission (cap 32);
- AdamW settings, objective and verifier;
- qualification seeds and every historical tolerance.

**Batched geometry:**
- training groups run at B = 4 with a shared prefill;
- qualification runs at B = 4 with separate prefills;
- the teacher is the historical singleton (B = 1, no cache);
- joint padded prefill is never used.

## Gates

| Gate | Serial | Batched |
| --- | --- | --- |
| Actual sampler capture ≤ 1e-5 (max and mean), every training and qualification row | Pass (max 2.03e-6) | Pass (max 2.03e-6) |
| Historical singleton teacher ≤ 1e-4 (max and mean) | Pass (max 7.06e-5) | Pass (max 7.30e-5) |
| Backend tag on every row | Pass | Pass |
| Every update published and read back: v0–v24 files hash to receipts equal to checkpoints and update targets; in-process `torch.equal` readback | Pass | Pass |
| Fresh qualification after every update: v0–v24, four rows on exactly that policy, frozen seeds | Pass (25/25) | Pass (25/25) |
| No stale-policy responses | Pass (0 stale rows) | Pass (0) |
| Finite, positive gradients and parameter changes | Pass | Pass |
| Frozen base unchanged: in-memory SHA-256 of all base weights before and after; one base in every receipt | Pass (`ae438cd4…` both) | Pass (`ae438cd4…` both) |
| 24 qualified updates within 96 groups | Pass (24 in 60) | Pass (24 in 60) |
| Complete four-row groups with distinct seeds | Pass | Pass |

**Fresh serial control reproduces Phase 6B: pass.** Bit for bit, it matches the archived `fixed4-84121` run on:
- all 60 groups: task, decision and every row field;
- all 24 updates: source, target, optimizer SHA-256, gradient norm and step size;
- all 24 checkpoint identities and all 25 qualifications;
- the v019 and v024 adapter tensors;
- the v024 AdamW state.

**Timing gates:**

| Gate | Limit | Batched loop | Result |
| --- | --- | --- | --- |
| Archived (original): ≤ 0.75 × 140.34 s | 105.26 s | **59.47 s** (0.424×) | Pass |
| Same session: ≤ 0.75 × fresh serial loop of 124.87 s | 93.65 s | **59.47 s** (0.476×) | Pass |

The fresh serial loop was 11% faster than the archived one: 124.9 s against 140.3 s, on identical work. This is the session-to-session variation the same-session control was added for. Both gates pass with wide margins.

**Evaluation-integration smoke: pass** (details below).

## Measurements

### Components

Loop = sum of iteration times; 24 updates each.

| Component | Serial (s) | Batched (s) | Realized speedup |
| --- | --- | --- | --- |
| Rollout generation | 83.75 | 30.12 | **2.78×** |
| Post-update qualification (24 checks, singleton teacher included) | 24.28 | 12.23 | **1.99×** |
| Teacher forward on training rows | 9.58 | 9.69 | 0.99× (unchanged path) |
| Update: autograd forward + backward + optimizer | 5.81 (3.83 + 1.89 + 0.09) | 5.96 (3.96 + 1.94 + 0.06) | 0.97× (unchanged path) |
| Publication and readback | 0.91 | 0.94 | 0.97× (unchanged path) |
| Reward | 0.02 | 0.02 | — |
| **Training loop** | **124.87** | **59.47** | **2.10×** |
| Process startup (load, attach, v0 qualification, fingerprint) | 10.97 | 7.97 | — |
| **Full process wall time** | **142 s** | **74 s** | **1.92×** |

**Loop composition.**
- Serial: generation 67%, qualification 19%, teacher 8%, update 5%.
- Batched: generation 51%, qualification 21%, teacher 16%, update 10%.

The unchanged singleton teacher and the update are now about a quarter of the loop, which bounds further gains from generation alone.

### Workload

The workload was identical in both arms:

| Measure | Value (each arm) |
| --- | --- |
| Groups | 60 |
| Informative (mixed) groups | 24 |
| Homogeneous groups | 36 |
| Responses | 240 |
| Generated training tokens | 3,200 |
| Qualification tokens | 815 |
| AdamW steps (from the v24 state) | 24 |

**Throughput:**

| Path | Serial | Batched |
| --- | --- | --- |
| Generation | 38.2 tok/s | 106.3 tok/s |
| Qualification | 32.0 tok/s | 63.6 tok/s |
| Teacher | 334 tok/s | 330 tok/s |

### Realized vs controlled speedup

| Kind | Rollout generation | Qualification |
| --- | --- | --- |
| Controlled, matched requests (Phase 7A benchmark, zero / trained adapter) | 2.97× / 3.59× | 2.01× / 1.91× |
| Controlled in situ: groups with identical requests and tokens in both arms | 2.78× (all 60 groups) | — |
| **Realized training workload** (this run) | **2.78×** | **1.99×** |

In this seed the two trajectories generated **identical tokens in every group**, so the realized workload equals the matched-request workload, and the two in-situ figures coincide.
- Realized generation speedup (2.78×) is slightly below the Phase 7A benchmark (2.97–3.59×). The fixed4 run includes per-group admission, ledger, receipt and host work that the benchmark's tight loop does not.
- With other seeds or workloads the token streams could differ. Realized and controlled figures would then separate, and must be reported separately.

### GPU and memory (`nvidia-smi`, 200 ms)

| | Serial | Batched |
| --- | --- | --- |
| Mean / median board utilization | 46.8% / 49% | 48.1% / 52% |
| Board memory max | 2,974 MiB | 3,012 MiB |
| Peak allocated (training) | 2,587 MB | 2,587 MB |
| Peak reserved (training) | 2,993 MB | 3,035 MB |

- The peak is set by the update and teacher, not by B = 4 generation.
- Nothing approached the 8 GB board limit or the 0.65 per-process memory fraction.
- Utilization stays below 50% in both arms: the 0.6B FP32 model remains launch- and latency-bound.

### Numerical error distributions

340 rows per arm: 240 training and 100 qualification.

| Arm | Capture p50 / p99 / max | Teacher (max per row) p50 / p99 / max | Closest margin |
| --- | --- | --- | --- |
| Serial | 1.04e-6 / 1.91e-6 / 2.03e-6 | 7.4e-6 / 5.5e-5 / 7.06e-5 | Teacher at 70.6% of the 1e-4 gate |
| Batched | 1.02e-6 / 1.91e-6 / 2.03e-6 | 8.2e-6 / 4.9e-5 / 7.30e-5 | Teacher at 73.0% of the 1e-4 gate |

- Capture uses at most 20% of its 1e-5 gate in both arms.
- Mean-teacher error is at most 14% (serial) and 10% (batched) of its gate.
- The batched distributions are indistinguishable from serial.

## Divergence between the serial and batched trajectories

| Event | Where |
| --- | --- |
| First difference in captured probabilities | Group 0. The B = 4 geometry changes FP32 reduction order. Maximum \|Δ behavior log p\| over all 60 groups: 1.55e-5. |
| First differing update target (adapter hash) | **Update 1**, and every update after it |
| First differing sampled token | **None** in 60 groups × 4 rows |
| First differing group decision or task | None; the same 24 groups were informative |
| First differing qualification tokens | None in v0–v24 |
| Pre-clip gradient norms | Maximum relative difference 1.6e-5 |
| Parameter step sizes | Maximum relative difference 1.6e-6 |
| Policy drift, ‖ΔW_batched − ΔW_serial‖_F over all LoRA modules (ΔW = B·A) | 1.06e-5 at v1 to 1.08e-5 at v24. Relative to ‖ΔW_serial‖: 1.9e-4 at v1, falling to 3.1e-5 at v24. |

**The policies are not bitwise identical.** The batched trajectory differs from the first update. Identical tokens did **not** imply identical training trajectories.
- The numerical gap stayed at FP32 rounding scale and did not grow over 24 updates.
- It never moved a sampled token in this seed.

This is one seed on short arithmetic responses. Longer runs, other seeds or other workloads can produce token divergence (Phase 7A G5), after which trajectories diverge for real.

## Evaluation-integration smoke (development only)

**Manifest:** [`phase7b/bank_eval_smoke.json`](phase7b/bank_eval_smoke.json) and [`workload_eval_smoke.json`](phase7b/workload_eval_smoke.json), from [`make_eval_smoke.py`](phase7b/make_eval_smoke.py).
- The `held_out` slot contains only the 32 development items; the analysis verified there is no held-out ID or question.
- The plan has 30 greedy requests plus 15 prompts × 2 sampled draws, with fresh `phase7b-eval-smoke` seeds. Both modes end in a partial batch-8 chunk.
- Targets: the zero-adapter control, serial v24 and batched v24. Each arm made 180 requests.

| Check | Serial | Batched |
| --- | --- | --- |
| Request identities and output order equal the frozen plan | Pass | Pass |
| Each draw's seed equals its planned seed | Pass | Pass |
| Recorded grading equals a fresh re-grade of the recorded text | Pass | Pass |
| Sampled rows pass capture; backend tagged | Pass | Pass |
| Receipts per target, draws, ledger (2,910 tokens), zero-adapter check | Pass | Pass |

**Cross-arm comparison:**
- prompts identical;
- greedy tokens identical in 90/90 requests, sampled tokens in 90/90;
- gradings identical in 180/180.

Evaluation time over the three targets was 76.6 s serial against 24.8 s batched (**3.09×**). No held-out outcome was generated.

### Phase 7A projection label: corrected

The Phase 7A projection of 1,696 s → 572 s was labelled "per target". It describes the **complete** Phase 6B held-out evaluation stage: 19 targets and 3,040 requests (`archive_timing.json` → `evaluation.target_seconds`). One target averaged about 89 s, projected to about 30 s.

[`PHASE_07A_HF_BATCHED_ROLLOUT_REPORT.md`](PHASE_07A_HF_BATCHED_ROLLOUT_REPORT.md) was corrected in the Phase 7B freeze commit, with a note. The smoke's 3.09× agrees with the 2.97–3.07× blended figure used in that projection.

## GO / NO-GO

| Item | Decision |
| --- | --- |
| Batched backend for bounded `fixed4` training (`--rollout-backend batched`) | **GO: qualified** |
| Batched backend as the default | **NO-GO.** `hf-serial` stays the default, the bitwise reproducibility reference and the fallback. |
| Batched evaluation integration | **GO** on the development smoke: identities, seeds, ordering, grading and receipts verified. Any held-out use falls under a frozen protocol. |
| Multi-seed learning comparison (Phase 7C) | **Prepared, not launched** ([protocol](phase7b/MULTISEED_LEARNING_PROTOCOL.md)). It needs your approval, a freeze commit with a fresh held-out bank and new schedules, and a small `run.py` seed change. |
| Learning-equivalence claim | **None.** One seed, no held-out evaluation. |
| `until_mixed` with the batched backend | Not supported; `run.py` rejects it. No allocator work was done. |

## Limitations

- **One seed and one workload.** Token identity across all groups here does not carry over to other seeds, longer responses or other workloads.
- **Loop time varies between sessions** (11% here). Both timing gates passed, but absolute times should be compared only within a session.
- **The teacher's closest margin (≈ 73% of its gate) is the same in both arms.** It is a property of the workload and the singleton teacher, not of batching.
- **Utilization stays below 50%**, so further throughput would need different techniques (for example CUDA graphs or a cheaper teacher), which would require new correctness qualification.
- **Full checkpoint set kept locally.** The repository keeps:
  - every receipt;
  - v001 and v024 adapters for both arms, and batched v001 and v024 AdamW states. The serial v024 adapter and AdamW state are bitwise equal to the archived Phase 6B files already in the repository;
  - a SHA-256 manifest of all 98 checkpoint files ([`checkpoints.sha256`](phase7b/evidence/phase7b-local-001/checkpoints.sha256)).

  The full set (25 adapters and 24 AdamW states per arm, about 190 MB) is in the local WSL run directory and has not been uploaded anywhere.

## Reproduction

```bash
p=research/rollout-infra-v2
bash $p/phase5c/stage_source.sh /tmp/src.tar.gz              # at a81e3c8
bash $p/phase7b/run_local.sh /tmp/src.tar.gz NEW_RUN_ID      # tests, serial, batched, eval smoke, analysis
```
