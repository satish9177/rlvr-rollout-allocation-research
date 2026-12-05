# Phase 7A protocol: correctness-preserving batched HF rollout

This protocol was frozen before any Phase 7A measurement that it governs. The reference is the qualified Phase 5D / 6B `fixed4` HF FP32 path, which stays unchanged:
- Qwen3-0.6B `c1899de2`, FP32, TF32 off;
- torch 2.8.0+cu128, transformers 4.57.1;
- rank-8 Q/V LoRA on layers 20–27;
- full-support temperature-1 sampling, one `generate` call per request.

Phase 7A changes **execution geometry only**. It does not change the objective, the sampled-response count, the workload, the verifier, any gate, or qualification frequency. Phase 7A runs on the local RTX 5050 only, with no HF Jobs, Qualia or vLLM, and one GPU process at a time.

## Candidate backend (`batched.py`)

- **Random streams.** One `torch.Generator` per request, seeded with the request seed, as the serial path seeds the device generator. Every token is drawn with `torch.multinomial(probs[j:j+1], 1, generator=g_j)`, so a request's stream does not depend on its neighbours.
- **Probability capture.** `behavior_logp = log(probs[token])` is taken from the tensor passed to that call. `phase1_logp` is the log-softmax of the same float32 logits, exactly as in the serial capture.
- **KV cache.** A `DynamicCache` is used, and rows leave the batch at EOS or at the cap (compaction).
- **Prefill.** A group that shares one prompt is prefilled once at B = 1 and the cache is replicated. Distinct prompts are each prefilled alone at B = 1, and their caches are left-aligned with masked zero padding, so only decode steps run padded.

**Pre-freeze software history (disclosed).** The first software smoke used seed namespace `phase7a-smoke` on development prompts only.
- With a joint left-padded prefill, one synthetic-adapter row at B = 8 exceeded the historical 1e-4 tolerance: 1.75e-4 identical-history and 1.48e-4 teacher.
- A geometry diagnostic (namespace `phase7a-diagnose`, development only, `diagnose_geometry.py`) traced the excess to the joint padded prefill: the first step was off by up to 1.7e-4 over the full vocabulary, and later steps by up to 3.0e-4.
- Separate prefill made the padded decode as accurate as the unpadded shared-prompt geometry: the first step was bitwise identical, the chosen-token error stayed ≤ 1.7e-5, and the full-vocabulary error stayed ≤ 1.05e-4, against ≤ 1.03e-4 for shared prompts.
- The default was therefore changed to separate prefill. **No gate or tolerance was changed.** The joint variant is kept for diagnostics and timing only.

## Equivalence stage (`hf_batched.py equivalence`)

**Requests.** Development prompts of the frozen C-V2 workload, with seeds `derived_seed('phase7a', …)` drawn fresh and never used before.

**Adapters.** Three adapters: zero (v0), the preregistered synthetic fixture, and the trained `fixed4-84121` v24 adapter.

**Geometries.**

| Case | Requests | Cap | Geometries |
| --- | --- | --- | --- |
| Training | 8 probe prompts × 4 draws | 32 | B = 2 and 4 within a group (shared prompt); B = 8 = two groups (mixed) |
| Evaluation, sampled | 32 prompts × 2 draws | 64 | Mixed-prompt B = 2, 4, 8 |
| Evaluation, greedy | 32 prompts | 64 | Mixed-prompt B = 2, 4, 8 |

Every case also runs the historical serial path (`reference.draw`, `generate_batch(greedy=True)`) and the new decoder at B = 1.

**Gates.** All must pass. `1e-4` is the historical FP32 tolerance and `1e-5` the historical capture tolerance.

| Gate | Requirement |
| --- | --- |
| G1 serial identity | Every B = 1 decode is bitwise identical to the historical serial path: tokens, behavior and phase-1 log probabilities, and finish. |
| G2 capture | Every batched sampled row passes `validate_row`, and has `max` and `mean` of \|behavior − phase1\| ≤ 1e-5. |
| G3 teacher | Every batched sampled row passes the independent B = 1 no-cache teacher forward (`score_response`): max and mean \|Δ\| ≤ 1e-4. |
| G4 identical history | Each batched row's own tokens are replayed in the serial B = 1 geometry. Per step, the chosen-token \|Δ log p\| must be ≤ 1e-4 and the full-distribution total variation ≤ 1e-4, for sampled and greedy rows. |
| G5 random stream | Every serial/batched token divergence under one seed must be reproduced by replaying that request's generator: torch 2.8 single-sample multinomial is `argmax(p / q)` with `q ~ Exp(1)`, and both geometries' choices must be recovered from one `q`. Shared-prefill first steps must be bitwise identical. |
| G6 greedy near ties | Every batched greedy token that differs from serial must occur where the two tokens are the serial top 2, with a log-probability gap ≤ 1e-4. |
| G7 policy identity | After each adapter reload, the batched first-step distribution must match a fresh serial forward within 1e-4. Nonzero adapters must move it by more than 1e-3. Admission must drain every request, and `validate_row` must accept the policy receipt. |

Divergences and flips are reported, not gated. Identical seeds are not assumed to give identical tokens across geometries.

## Throughput stage (`hf_batched.py bench`)

- **Requests.** Fresh development requests (`derived_seed('phase7a', 'bench-…')`), with zero and trained adapters.
- **Repetition.** Four rounds, round-robin over configurations, with identical requests in every round. Round 0 is warmup; rounds 1–3 are steady state. Initialization (process start, weight load, adapter attach) is recorded separately.
- **Configurations:**
  - **Training rollout.** Eight 4-draw groups at cap 32, run as:
    - HF serial (instrumented);
    - HF uninstrumented;
    - B = 1, with and without capture;
    - B = 2 shared;
    - B = 4 shared, with and without capture;
    - B = 8 (two groups at once; reported only, because `fixed4` updates between groups).
  - **Evaluation.** 32 prompts at cap 64, sampled and greedy: HF serial and B = 1, 2, 4, 8, plus a B = 8 joint-prefill timing.
  - **Qualification.** Four prompts at cap 32 with the teacher check: HF serial, B = 4 with the serial teacher, and B = 4 with a batched teacher (diagnostic).
  - **Teacher scoring.** One forward per row versus one per group.
- **Measured.** Wall time with CUDA synchronization, generated tokens per second, per-group time, peak allocated and reserved VRAM, board memory and utilization (`nvidia-smi`, 200 ms), batch occupancy (row-steps / (steps × B)) and prefill rows.

## Promotion rules (fixed before measurement)

A path is **promoted** only if G1–G7 all pass **and** its steady-state speedup is at least **1.5×** for **both** adapters. Speedup is the serial median over rounds 1–3 divided by the batched median, on identical requests.

| Path | Candidate | Serial reference |
| --- | --- | --- |
| Fixed-four rollout generation | `train/b4_shared` | `train/hf_serial` |
| Post-update qualification | `qualify/b4_serial_teacher` (teacher unchanged) | `qualify/hf_serial` |
| Held-out evaluation | `eval_greedy/b8` and `eval_sampled/b8` | the HF serial configurations |

- The batched teacher (`score_group`) is diagnostic only. In every promoted path, the independent teacher stays the historical B = 1 `score_response`.
- **GO for a bounded end-to-end training comparison** requires the fixed-four rollout path to be promoted. Phase 7A prepares that comparison and does not run a multi-seed training campaign.
- **Reporting.** Measured speedups are reported separately from projected end-to-end savings. Projections apply measured speedups to the archived Phase 6B component times (`archive_timing.py`).
