# Phase 7A — Correctness-preserving batched HF rollout

**Decision.**
- **Batched backend: GO**, as an opt-in for a bounded end-to-end comparison (Phase 7B), prepared and not executed.
- **Default training backend: NO-GO.** It stays `hf-serial` until Phase 7B passes.
- **Promoted paths.** All three candidate paths met every frozen equivalence gate (G1–G7) and the 1.5× rule on both adapters:
  - `fixed4` rollout generation: 2.97–3.59×;
  - post-update qualification: 1.91–2.01×;
  - held-out evaluation: 2.72–3.30×.
- **Integration.** A two-update `run.py` integration run gave:
  - the default backend equal to Phase 6B bit for bit;
  - the batched backend passing every historical gate on every row.

Phase 6B stays closed as a negative result for both adaptive allocators; see [Version 2 allocation conclusions](VERSION_2_ALLOCATION_FINAL_CONCLUSIONS.md). Phase 7A changed execution geometry only:
- not the objective, workload, verifier, sampled-response count, gates or qualification cadence;
- no allocator work.

Everything ran on the local RTX 5050, one GPU process at a time. Nothing ran on HF Jobs, Qualia or vLLM.

## Stage 1 — allocation findings consolidated

[`VERSION_2_ALLOCATION_FINAL_CONCLUSIONS.md`](VERSION_2_ALLOCATION_FINAL_CONCLUSIONS.md) consolidates the following:
- Version 1: the live SARA inversion, the unresolved held-out result and the failed cost-normalized gate.
- Version 2 phases 4C–6B.

It also preserves:
- the qualified `fixed4` reference configuration;
- every gate;
- all evidence locations.

## Stage 2 — where the time went (archived Phase 6B receipts, no new runs)

Source: [`phase7a/archive_timing.py`](phase7a/archive_timing.py), output in [`phase7a/evidence/archive_timing.json`](phase7a/evidence/archive_timing.json).

| Component (`fixed4`, 3 seeds, 24 updates) | Share of loop | Note |
| --- | --- | --- |
| Rollout generation | 64.5–67.8% | One `generate` call per request: 29.6 ms/token + 13.3 ms/request (least-squares fit), about 33 tok/s |
| Post-update qualification | 19.3–22.1% | 4 requests + B = 1 teacher after every update: 28.8 ms/token + 59.7 ms/request |
| Teacher forward (training rows) | 7.0–7.2% | B = 1 no-cache `score_response`, about 300 tok/s |
| Update + publication | 5.2–5.8% | |

- **Held-out evaluation (whole stage, 19 targets):**
  - 1,707 s of the 2,965 s Phase 6B campaign (stage window; the per-target times sum to 1,696 s);
  - 3,040 requests at about 0.56 s each, 23.7 tok/s.
- **GPU utilization (board):** 43.6% mean in training, 33.7% in evaluation. Board memory peaked at 3,028 MiB.
- **Diagnosis:** the path is latency-bound. A 0.6B model at B = 1 cannot occupy the GPU, and every token pays for:
  - a full kernel-launch sequence;
  - the multinomial validity check's host sync;
  - per-step Python.

Of these, only batching attacks the dominant term without touching numerics.

Responses are short: about 13 tokens in training and 12.7–13.6 in evaluation. Prefill therefore matters, and stragglers are bounded by the cap.

## Stage 3 — implementation

[`phase7a/batched.py`](phase7a/batched.py) is a hand-written decode loop over the same model call that HF `_sample` makes:
- `logits_to_keep=1` and a `DynamicCache`;
- float32 last-position logits, then softmax.

**Randomness and capture**
- **One RNG stream per request.** Each request has its own `torch.Generator(device='cuda')`, seeded with the request seed exactly as the serial path seeds the device generator.
- **Per-row draws.** Each row draws with its own `torch.multinomial(probs[j:j+1], 1, generator=g_j)`, so a request's random stream does not depend on its neighbours, its batch position or the batch size.
- **Captured probabilities** come from the exact tensor passed to that call:
  - `behavior_logp = log(probs[token])`;
  - `phase1_logp` is the log-softmax of the same float32 logits.

  Both are moved to the host in one transfer per step.

**Cache and termination**
- **Compaction.** Rows leave the batch at EOS or the cap (`cache.batch_select_indices`). Finish reasons and EOS/pad handling follow the serial contract.
- **Prefill:**
  - shared-prompt groups are prefilled once at B = 1 and the cache is replicated;
  - distinct prompts are prefilled one at a time at B = 1, left-aligned with masked zero padding, so only decode steps run padded (`prefill='separate'`).
- **B = 1 is the historical path:** bitwise-identical tokens, probabilities and finish on CPU (tests) and GPU (gate G1).

**Tests and integration**
- **Tests.** [`phase7a/test_phase7a.py`](phase7a/test_phase7a.py) holds 13 CPU tests on a tiny Qwen3. They cover:
  - bitwise B = 1 equality;
  - shared, padded and joint batches against serial;
  - separate-prefill first steps;
  - order and neighbour independence;
  - EOS and compaction;
  - forced replay with exponential-race reconstruction;
  - batched teacher agreement;
  - contract errors.
- **Integration.** [`phase5c/run.py`](phase5c/run.py) gains `--rollout-backend {hf-serial,batched}`, defaulting to `hf-serial`:
  - training groups run at B = 4 with a shared prefill;
  - qualification runs at B = 4 with separate prefill, keeping the historical B = 1 teacher;
  - evaluation runs in B = 8 chunks per mode;
  - the backend is recorded in the identity, state and every row;
  - `until_mixed` (sequential by design) is rejected with the batched backend.

**Pre-freeze disclosure.** A development-only smoke used a joint left-padded prefill. One synthetic-adapter row at B = 8 exceeded the 1e-4 tolerance:
- 1.75e-4 identical-history;
- 1.48e-4 teacher.

A development-only geometry diagnostic traced this to padded prefill, and the default became separate prefill before the protocol was frozen at `e807f1c`. **No gate or tolerance was changed.** See [`phase7a/PROTOCOL.md`](phase7a/PROTOCOL.md).

## Equivalence (`phase7a-local-001`, frozen archive `e807f1c`)

**Scope.**
- Requests: fresh development requests (`derived_seed('phase7a', …)`).
- Adapters: zero v0, the synthetic fixture, and the trained `fixed4-84121` v24.
- Geometries: B = 2, 4 and 8.
- Rows: 864 sampled batched rows, 288 greedy batched rows, and 384 B = 1 rows against the historical serial path.

Raw receipts: [`phase7a/evidence/phase7a-local-001/equivalence/`](phase7a/evidence/phase7a-local-001/equivalence/).

| Gate | Requirement | Result |
| --- | --- | --- |
| G1 serial identity | B = 1 bitwise equal to the historical path | **Pass**: 384 of 384 rows |
| G2 capture | \|behavior − phase-1\| ≤ 1e-5 (max and mean) | **Pass**: max 2.03e-6 |
| G3 teacher | B = 1 no-cache `score_response` ≤ 1e-4 (max and mean) | **Pass**: max 9.79e-5, mean ≤ 1.16e-5 |
| G4 identical history | Serial B = 1 replay of each batched row: chosen \|Δ log p\| ≤ 1e-4, TV ≤ 1e-4 | **Pass**: chosen ≤ 3.28e-5, TV ≤ 1.26e-5 |
| G5 random stream | Divergences reconstructed from one exponential race; shared-prefill first steps bitwise | **Pass**: 0 divergences, all first steps bitwise |
| G6 greedy near ties | Flips only between serial top-2 with gap ≤ 1e-4 | **Pass**: 0 flips |
| G7 policy identity | First-step distribution within 1e-4 of serial after reload; nonzero adapters move it > 1e-3 | **Pass**: ≤ 4.0e-5; synthetic moves it 6.85 and trained 0.78 |

**Token identity.** All 864 sampled and 288 greedy batched rows produced the same tokens and finish as the serial path under the same seed, so:
- G5's exponential-race attribution and G6's near-tie rule were never triggered in the formal run (they were exercised in the CPU tests);
- under these response lengths, the batched numerical noise never moved a sampled or greedy token.

Identical tokens are not assumed in general, and later training trajectories still diverge numerically (see Integration).

**Teacher margin.** The largest teacher error, 9.79e-5, is 2% under the limit. It belongs to one row: trained adapter, `development-precedence-1-00`, draw 10.
- That row gives 7.45e-5 at B = 4 and 8.29e-5 at B = 8 for the same tokens.
- At B = 4 its batched-vs-serial chosen-token difference is only 3.4e-6.

The margin is therefore a property of cached-versus-no-cache scoring on that row, not of batching. Median teacher error per geometry is about 1.2e-5.

**Ungated measurements, reported.**
- **Full vocabulary.** The maximum full-vocabulary \|Δ log p\| over all steps is 1.62e-4. It sits in low-probability tail tokens; TV stays ≤ 1.3e-5.
  - The geometry diagnostic shows shared-prompt (unpadded) batches reaching 1.03e-4 too, so this is batched-GEMM reduction order rather than padding.
  - G4 gates the chosen token and TV, as frozen.
- **Batched teacher (`score_group`).** It disagrees with the B = 1 teacher by up to 1.96e-4, so it **cannot** replace the historical teacher. It stays diagnostic, as the protocol required.

**Geometry diagnostic**

Source: [`diagnose/diagnose_geometry.json`](phase7a/evidence/phase7a-local-001/diagnose/diagnose_geometry.json). It replays serial histories in each geometry: 32 rows per cell, 3 adapters.

| Prefill | First step, full vocabulary | Later steps, chosen | Later steps, full vocabulary | Max TV | Rows > 1e-4 (full vocabulary) |
| --- | --- | --- | --- | --- | --- |
| Joint (left-padded), B = 4/8 | 1.16e-4 – 1.73e-4 | ≤ 6.35e-5 | ≤ 3.03e-4 | ≤ 3.78e-5 | 8–27 per cell |
| **Separate** (promoted), B = 4/8 | **0 (bitwise)** | ≤ 1.72e-5 | ≤ 1.05e-4 | ≤ 7.1e-6 | 0–1 per cell |
| Shared prompt, B = 4 | 0 (bitwise) | ≤ 1.79e-5 | ≤ 1.03e-4 | ≤ 4.6e-6 | 0–1 per cell |

The formal run confirms the pre-freeze finding:
- joint prefill is numerically worse;
- separate prefill is as accurate as unpadded shared-prompt batching.

## Stage 4 — controlled throughput benchmark

**Design.**
- Requests: fresh development requests.
- Schedule: four round-robin rounds over all configurations; round 0 is warmup, rounds 1–3 are steady state (medians).
- Adapters: zero and trained.
- Identity: identical requests in every round. Tokens were identical across trials in every configuration.
- Initialization: process start, weight load and adapter attach took 10.2 s, recorded separately.

Raw data: [`bench/`](phase7a/evidence/phase7a-local-001/bench/), [`decision.json`](phase7a/evidence/phase7a-local-001/decision.json), and [`board.csv.gz`](phase7a/evidence/phase7a-local-001/board.csv.gz) (`nvidia-smi` at 200 ms).

### Training rollout

8 groups × 4 draws, cap 32.

| Configuration | Zero: s (tok/s) | Zero: speedup | Trained: s (tok/s) | Trained: speedup | Occupancy | Board util. (zero / trained) | Peak alloc. MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HF serial (reference) | 11.18 (39.5) | 1.00× | 13.41 (31.9) | 1.00× | 1.00 | 47.9 / 43.0% | 2,310 |
| HF uninstrumented | 11.18 | 1.00× | 11.85 | 1.13× | 1.00 | 48.8 / 46.4% | 2,310 |
| B = 1 (custom loop) | 10.80 (40.9) | 1.03× | 12.19 (35.1) | 1.10× | 1.00 | 50.5 / 44.4% | 2,310 |
| B = 2 shared | 6.34 (69.8) | 1.76× | 6.65 (64.3) | 2.01× | 0.82–0.88 | 50.1 / 47.5% | 2,336 |
| **B = 4 shared (promoted)** | **3.77 (117.4)** | **2.97×** | **3.73 (114.7)** | **3.59×** | 0.71–0.74 | 49.3 / 49.8% | 2,380 |
| B = 8, two groups (reported only) | 3.24 (136.4) | 3.45× | 2.89 (148.1) | 4.64× | 0.56–0.58 | 51.3 / 55.8% | 2,449 |

**Per-group time:** 1.40 / 1.68 s serial against 0.47 / 0.47 s at B = 4.

B = 8 runs two groups at once. `fixed4` updates after every group, so B = 8 would change the on-policy schedule. It is therefore not a candidate.

### Held-out-style evaluation

32 development prompts, cap 64.

| Configuration | Greedy speedup (zero / trained) | Sampled speedup (zero / trained) | Occupancy | Peak alloc. MiB |
| --- | --- | --- | --- | --- |
| HF serial (s) | 14.29 / 15.73 s | 11.96 / 12.07 s | 1.00 | 2,310–2,314 |
| B = 1 | 0.97× / 1.08× | 1.05× / 0.99× | 1.00 | 2,310–2,314 |
| B = 2 | 1.68× / 1.71× | 1.58× / 1.48× | 0.82–0.86 | 2,349 |
| B = 4 | 2.43× / 2.43× | 2.25× / 2.15× | 0.65–0.71 | 2,415 |
| **B = 8, separate prefill (promoted)** | **3.30× / 3.04×** | **2.72× / 2.84×** | 0.47–0.55 | 2,541 |
| B = 8, joint prefill (fails tolerance; not a candidate) | 3.81× / 3.73× | 3.10× / 3.46× | 0.47–0.55 | 2,438–2,443 |

### Post-update qualification

4 development prompts, cap 32, including the teacher check.

| Configuration | Zero | Trained |
| --- | --- | --- |
| HF serial | 0.97 s | 1.13 s |
| **B = 4 + historical B = 1 teacher (promoted)** | **0.48 s, 2.01×** | **0.59 s, 1.91×** |
| B = 4 + batched teacher (diagnostic) | 0.42 s, 2.32× | 0.54 s, 2.09× |

### Teacher cost, instrumentation overhead, memory and utilization

- **Teacher.** One forward per group (`score_group`) is 1.57–1.63× faster than one per row, at 1.31–1.47 s per 428–442 tokens. It fails the 1e-4 agreement with the historical teacher (above), so the gain is not taken. The teacher is about 7% of the loop.
- **Instrumentation and capture overhead.** Not resolvable from noise:
  - HF instrumented against uninstrumented: 0% (zero adapter) and 13% (trained adapter; that cell's serial trials ranged 10.7–14.5 s);
  - B = 1 capture: 0.7% and 5.6%;
  - B = 4 capture: −14% and +0.6%.
- **B = 1 overhead.** The custom loop at B = 1 is 0.97–1.10× of HF serial. Every gain comes from batching, not from a leaner loop.
- **Memory.**
  - Peak allocated rises by 70 MiB at B = 4 and 231 MiB at B = 8 (2,310 → 2,380 / 2,541 MiB). Peak reserved did not grow beyond the serial working set (2,834 / 3,258 MiB per adapter window).
  - Board memory peaked at 3,368 MiB of 8,151 MiB.
  - The equivalence process, which held full-vocabulary replays, reserved 5.35 GB at peak.
  - Nothing approached exhaustion.
- **Utilization.** Board utilization rose only from 43–48% to 49–58%. Even batched, the 0.6B model is launch- and latency-bound.
- **Length imbalance.** Batch occupancy (row-steps / (steps × B)) falls to 0.71–0.74 at B = 4 and 0.47–0.55 at B = 8, because short responses finish while one straggler runs. Compaction keeps that cheap, but it caps the B = 8 evaluation gain near 3×. This is the same straggler effect that inverted Version 1's live result; here the net gain stays large because responses are short and capped.

## Stage 5 — paths, decisions and integration

Promotion rule, frozen before measurement:
- G1–G7 all pass;
- the steady-state speedup is ≥ 1.5× on **both** adapters.

| Path | Candidate | Gates | Speedup (zero / trained) | Decision |
| --- | --- | --- | --- | --- |
| `fixed4` rollout generation | B = 4 shared prefill | Pass | 2.97× / 3.59× | **Promoted** |
| Post-update qualification | B = 4 separate prefill, historical teacher | Pass | 2.01× / 1.91× | **Promoted** (frequency, thresholds and teacher unchanged) |
| Held-out evaluation | B = 8 separate prefill, per mode | Pass | greedy 3.30× / 3.04×; sampled 2.72× / 2.84× | **Promoted** (distribution and grading unchanged) |

### `run.py` integration

Run `phase7a-integration-001`, archive `203c37f`; evidence in [`phase7a/evidence/phase7a-integration-001/`](phase7a/evidence/phase7a-integration-001/).

**Setup.**
- `fixed4`, seed 84121, `--max-updates 2`, on the frozen held-out-2 training schedule.
- Training data and development qualification only; no held-out evaluation.
- Two arms, run with the same command: default (`hf-serial`) and `--rollout-backend batched`.

**Results** ([`integration_check.py`](phase7a/integration_check.py)):
- **Default backend.**
  - The 3 groups, all sampled tokens and probabilities, rewards, advantages and forward log probabilities are **identical bit for bit** to the archived Phase 6B run.
  - So are both update targets, both optimizer hashes, and all three qualifications (v0–v2).
  - Adding the option did not perturb the reference.
- **Batched backend.**
  - Every training and qualification row is tagged `batched` and passes capture (max 1.79e-6) and the historical teacher (max 3.96e-5).
  - Every qualification passes, and 2 updates are reached in 3 groups.
  - The tokens equal the serial run's, but the captured probabilities differ by up to 9.1e-6 (FP32 reduction order). The update targets and optimizer hashes therefore differ:
    - pre-clip gradient norms: 2.493446 vs 2.493443, and 1.920246 vs 1.920242;
    - parameter steps agree to 7 significant digits.
  - Training trajectories under the batched backend are thus **numerically different and equally valid**, not bitwise reproductions.
- **Timing.** Loop iteration time was 7.71 s serial vs 3.61 s batched over 3 groups (2.1×). This is descriptive only: three groups is far too few for a timing claim.

The `run.py` evaluation path (B = 8 chunks) is implemented, and its decoder geometry is the one gated and benchmarked above. It has **not** been run end to end through `run.py`, because that would read held-out data.

## Stage 6 — measured speedups vs projected savings

**Measured** (steady state, identical requests, both adapters; the worse adapter is listed first):

| Path | Speedup |
| --- | --- |
| Rollout generation | 2.97× |
| Qualification | 1.91× |
| Evaluation, greedy | 3.04× |
| Evaluation, sampled | 2.72× |

**Projected, not measured.** The projection applies the worse-adapter speedups to the archived Phase 6B component times. The teacher, update and publication components are unchanged.

| Quantity | Archived | Projected |
| --- | --- | --- |
| `fixed4` 24-update loop, seed 84121 | 140.3 s | 64.3 s (ratio 0.46) |
| `fixed4` 24-update loop, seed 84143 | 127.0 s | 59.4 s |
| `fixed4` 24-update loop, seed 84163 | 138.4 s | 63.8 s |
| Complete Phase 6B held-out evaluation stage (19 targets, 3,040 requests; sum of per-target times) | 1,696 s | 572 s (blended 2.97×) |

The projection ignores:
- session-to-session variation (Phase 6B loop times varied between sessions);
- any interaction with optimizer state;
- the slightly different token streams that a batched run produces after its first update.

The bounded comparison exists to replace it with a measurement.

**Label correction (Phase 7B).** An earlier version of this table labelled the 1,696 s → 572 s evaluation projection "per target". It describes the **complete** Phase 6B held-out evaluation stage: 19 targets, 3,040 requests, the sum of per-target `seconds` from `archive_timing.json` → `evaluation.target_seconds`. One target averaged about 89 s, projected to about 30 s.

## GO / NO-GO

| Item | Decision |
| --- | --- |
| Batched decoder for `fixed4` rollouts and qualification | **GO** for the bounded end-to-end comparison, Phase 7B ([protocol](phase7a/BOUNDED_E2E_PROTOCOL.md)): 1 seed, 24 updates, no held-out data, about 1.5 GPU-minutes. **Prepared, not run; it needs your approval.** |
| Batched backend as the default training backend | **NO-GO for now.** The default stays `hf-serial` until Phase 7B's acceptance criteria pass. |
| Multi-seed campaign on the batched backend | **Not authorized** by Phase 7A. It would need its own frozen protocol and a fresh held-out bank for any learning claim. |
| Batched held-out evaluation | **Promoted** on equivalence and speed; available through `--rollout-backend batched` for future evaluations. Grading and distribution are unchanged. |
| Batched teacher (`score_group`) | **NO-GO**: 1.96e-4 disagreement with the historical teacher. |
| Joint padded prefill | **NO-GO**: exceeds the 1e-4 tolerance on full-vocabulary and history checks. |
| B = 8 across two `fixed4` groups | **Not applicable**: it would change the per-group on-policy update schedule. |

## Limitations

- Single GPU (RTX 5050), single model (Qwen3-0.6B FP32), short arithmetic responses. Gains depend on response-length spread and will be smaller for long, uneven responses.
- G5's divergence attribution and G6's near-tie rule were never triggered on GPU, because no token diverged. They are verified only by the CPU tests.
- The teacher-error maximum (9.79e-5) sits close to the 1e-4 gate. The cause is row-specific scoring, not batching, but a longer or different workload could cross the gate under either backend.
- Instrumentation-overhead estimates are within run-to-run noise.
- The utilization gain is modest, and further speedups (CUDA graphs, fused sampling) were out of scope.
- Projected end-to-end savings are projections. Only the three-group integration run measured the full loop.

## Reproduction

```bash
p=research/rollout-infra-v2
bash $p/phase5c/stage_source.sh /tmp/src.tar.gz                       # at e807f1c
bash $p/phase7a/run_local.sh /tmp/src.tar.gz NEW_RUN_ID                # tests, equivalence, diagnose, bench, summarize
bash $p/phase5c/stage_source.sh /tmp/src2.tar.gz                      # at 203c37f
bash $p/phase7a/integration_local.sh /tmp/src2.tar.gz NEW_RUN_ID       # serial vs batched run.py integration
```

The repository keeps all JSON receipts, console logs and compressed per-row and board logs for both runs. The synthetic and zero adapters are regenerated deterministically, and their receipts are kept.
