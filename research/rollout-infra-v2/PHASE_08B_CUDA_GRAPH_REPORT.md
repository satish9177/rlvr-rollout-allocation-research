# Phase 8B — Numerically qualified CUDA-graph decoding

**Decision: GO.** Every gate of the frozen protocol passed:
- lifecycle L1–L9, all bitwise;
- numerical Q1–Q6;
- memory;
- speed: **1.77×** complete decoding on the frozen Phase 7A trained benchmark, against the 1.4× gate.

**What this enables and what it does not.** A GO only qualifies the decoder for drafting a bounded end-to-end protocol (§8). No training, reward-driven run or held-out evaluation was started. Nothing was integrated into `phase5c/run.py`. The historical serial and Phase 7 batched backends are unchanged.

**Run details:**
- Formal run `phase8b-local-001`, source archive `57fe0ef`. The protocol was frozen and pushed before it ran.
- Local RTX 5050 on AC power.
- About 8 GPU minutes: 1.6 for the development smoke, 6.3 for the formal run, 0.3 for Nsight.

## 1. Design (Stage 1)

**Production designs studied:**
- **vLLM's and SGLang's CUDA-graph runners:** capture per batch-size bucket, static input buffers, one shared memory pool captured largest first, decode-only graphs with eager prefill.
- **Transformers `StaticCache`:** preallocated `[B, H, max_len, D]` layers written with `index_copy_` at `cache_position`, attention over the full length with a mask.
- **gpt-fast:** static KV-cache module plus a mask buffer, compiled decode step, eager prefill.

The decoder ([`phase8b/graph_decode.py`](phase8b/graph_decode.py)) combines these.

**What runs eagerly.**
- **Prefill:** the qualified shared prefill, exactly as `batched.decode` does it. One B = 1 forward, logits repeated per row, so the first sampled distribution is bitwise serial.
- **Sampler:** never captured. Selection, behavior capture, EOS handling and compaction are `batched.decode`'s code line for line: per-request generators, and one `torch.multinomial` on a `[1, V]` row per request and token.

**What is static and captured.**
- **Static KV cache.** Buffers `[4, 8, 128, 128]` per layer, 112 MiB in total. For each width 1–4 there is a Transformers `Cache` of `StaticLayer` views of the first rows, so the addresses are fixed. The prompt's K/V are copied into positions `[0, P)`.
- **Graphs.** One captured decode forward per width, largest first, in one pool. Static inputs: ids, position ids, cache position and a boolean 4-D mask.
  - The 4-D mask reaches SDPA unchanged, which avoids Transformers' `padding_mask.all()` host synchronization (the Phase 8A capture blocker).
  - Slots at or beyond the current length are masked.

**Width transitions and policy changes.**
- **Compaction:** surviving rows are gathered into the first rows of every buffer, then the width-k graph is used.
- **Policy invalidation:** a fingerprint of every parameter and buffer address is checked before each group, and any change triggers a recapture. In-place updates keep addresses, so they need no recapture (proved below).
- **Scope:** shared-prompt groups of at most 4 rows, with prompt + cap ≤ 128 (longest training prompt 71 tokens + cap 32). Other requests are rejected; separate prefill, evaluation and the teacher are out of scope.

**Historical B = 1 identity.** That requirement (historical gate G1) belongs to the serial path and the Phase 7 batched decoder. Neither changed, and their tests still pass. The graph backend attends over the full static length with a mask and repeated K/V heads, so it is **not bitwise** to serial at any width: **0 of 24** width-1 rows are bitwise serial (all 24 have identical tokens). This was expected, is reported here, and was not a gate.

**Freeze and tests.**
- Protocol: [`phase8b/PROTOCOL.md`](phase8b/PROTOCOL.md).
- CPU tests: [`phase8b/test_phase8b.py`](phase8b/test_phase8b.py), 9 tests on a tiny Qwen3; the same static-cache code runs eagerly. They cover:
  - forced histories with 4→3→2→1 transitions;
  - bitwise first step;
  - sampled groups with EOS and compaction;
  - greedy decoding;
  - poisoned slots;
  - reuse and fresh instances;
  - in-place weight changes;
  - the fingerprint;
  - contract violations.
- They passed before each GPU run.

**Development disclosure.** One development smoke (`smoke-660c53a`, namespace `phase8b-smoke`) ran before the freeze. It led to one change, a check definition in L8 (§2), plus the memory gate. The decoder code did not change after the smoke.

## 2. Graph lifecycle and policy correctness (Stage 2)

Each check compares graph replay with the same static-cache decoder run eagerly, under the adapter state of that moment. The forced inputs are four real token histories of 5/11/19/32 tokens.

| Check | Result |
| --- | --- |
| L1 cache positions and width transitions (32 real positions, widths 4→3→2→1) | **bitwise**; vs the qualified `batched.decode`: identical widths, chosen Δlog p 7.7e-6, TV 2.5e-6, full-vocabulary 5.9e-5 |
| L2 sampled groups with real EOS (4 prompts) | **bitwise**; 2 groups with width transitions |
| L3 every static K/V slot poisoned with 1e3 | **bitwise** equal to the clean result: unused and future slots are masked |
| L4 group A, then B (other prompt, 3 rows), then A; plus a fresh decoder | **bitwise** identical: no stale request state |
| L5 adapter reload zero → synthetic (in-place `copy_`) | **bitwise**, **no recapture**, logits moved 6.53 |
| L6 in-place AdamW step | **bitwise**, **no recapture**, logits moved 0.177 |
| L7 publish, load zero, reload the published adapter | **bitwise**, equal to before publication |
| L8 parameter storage replaced (as a re-attached adapter would be) | Stale replay with the check bypassed differs from correct decoding by **3.61**: the hazard is real. The fingerprint check recaptured (1.23 s including the decode), then **bitwise** |
| L9 trained checkpoint restored into the original storage | **bitwise** (recaptured back) |

**Conclusion.**
- Graphs **stay valid** across in-place optimizer steps, `adapter8.reload` and publication round trips, because they read parameter storage by address.
- They **must be recaptured** if parameter storage is replaced, for example by a new `adapter8.attach` on resume. The decoder detects this and recaptures automatically.
- In the training loop, updates and reloads are in place, so **no recapture happens after policy updates**. In the benchmark, the zero-adapter reload caused 0 recaptures.

**L8 definition change.** The development smoke expected a stale replay to reproduce the old adapter exactly. Because the eager prefill reads the new storage, a stale replay mixes old and new weights. Before the freeze, the check was changed to require that a stale replay differs from correct decoding.

## 3. Numerical qualification (Stage 3)

**Inputs (fresh development seeds, namespace `phase8b`), per adapter:**
- the 8 probe prompts × 4 draws as 8 groups;
- 8 width-1 requests;
- all 32 development prompts greedy at widths 1 and 4.

**References:** the historical serial path, the historical singleton teacher, and the Phase 7 eager batched decoder.

| Gate | Threshold | Worst observed (all adapters) | Pass |
| --- | --- | --- | --- |
| Q1 behavior capture | ≤ 1e-5 | 1.80e-6 | ✓ |
| Q2 singleton teacher (max / mean) | ≤ 1e-4 | 5.20e-5 / 9.64e-6 | ✓ |
| Q3 identical history: chosen Δlog p / TV | ≤ 1e-4 | 1.97e-5 / 5.76e-6 (full vocabulary 1.63e-4, not gated) | ✓ |
| Q4 random-stream attribution, first step bitwise | every divergence explained | 0 divergences; first step bitwise in 96/96 | ✓ |
| Q5 greedy near ties | flips only between top 2 with gap ≤ 1e-4 | 0 flips; width-4 rows agree | ✓ |
| Q6 policy identity after reload | ≤ 1e-4, nonzero adapters moved > 1e-3 | 4.22e-5; moved 6.34 (synthetic) and 0.561 (trained) | ✓ |

**Agreement with serial and with the eager batched decoder:**

| Rows | Identical tokens |
| --- | --- |
| Sampled, vs serial | 96 / 96 |
| Sampled, vs eager batched | 96 / 96 |
| Greedy, vs serial | 192 / 192 |
| Width 1, vs serial | 24 / 24 |

**Loss of bitwise identity, stated explicitly:**
- 0/96 sampled rows are bitwise equal to the eager batched decoder (the captured log probabilities differ in low-order bits).
- 0/24 width-1 rows are bitwise serial.

**Per adapter**, teacher max (Q2) and history chosen Δlog p (Q3):

| Adapter | Teacher max | History chosen Δlog p |
| --- | --- | --- |
| Zero | 3.77e-5 | 1.97e-5 |
| Synthetic | 3.05e-5 | 1.08e-5 |
| Trained | 5.20e-5 | 9.99e-6 |

For reference, the Phase 7 batched decoder's worst teacher error on training rows was 7.30e-5.

## 4. Performance (Stage 4)

**Environment:** AC power (`power_supply online = 1`), 70 W enforced limit, P2 for most of the run, median 51 W, 77 °C median (86 °C max). The eager baseline (3.80 s) sits inside Phase 7A's trial range (3.67–4.41 s): the environment is comparable.

**Complete decoding, frozen Phase 7A trained `train/b4_shared`** (32 requests, 8 groups, cap 32). Both paths include admission, capture checks and row validation. One warmup round, then five alternating rounds.

| | Median wall | Spread | Tokens | ms/token |
| --- | --- | --- | --- | --- |
| Eager Phase 7 batched B = 4 | 3.802 s | 3.753–3.818 s | 428 | 8.88 |
| Graph decoder | 2.149 s | 2.142–2.152 s | 428 (identical tokens) | 5.02 |
| **Speedup** | **1.77×** (gate 1.4×) | | | |

**Reuse across policy versions:** after reloading the zero adapter in place, with no recapture, eager 3.804 s vs graph 2.159 s (1.76×).

**Setup and amortized costs** (reported separately, not in the timed rounds):

| Item | Cost |
| --- | --- |
| Capture, 4 widths, including warmup | 0.75 s once per process (0.72–1.04 s across instances) |
| Recapture after a storage change | 0.72–0.74 s (L8: 1.23 s including one decode) |
| Cold first run after capture (32 requests) | 2.24 s vs warm 2.15 s |
| Memory: static cache plus graph pool | +132 MB allocated (112 MiB is the K/V cache) |
| Peak reserved | 2.91 GiB (process cap 5.17 GiB); board peak 3,152 MiB used |
| Break-even | Each group saves about 0.21 s, so capture pays back after about 4 groups; a training seed has 39–60 groups |

**Component costs** (separate instrumented run, CUDA events):

| Component | GPU | Host |
| --- | --- | --- |
| Prompt load (eager prefill + K/V copy + mask reset) | 32.3 ms | 26.7 ms |
| Replay step (input writes + graph launch) | 12.3 ms median | 0.50 ms |
| Compaction | 1.37 ms | 1.04 ms |

Replay GPU time by width: 9.9 ms (w = 1), 11.1 ms (w = 2), 12.3 ms (w = 3), 13.3 ms (w = 4). The eager forward took about 25.7 ms in Phase 8A.

**Kernel launches** (Nsight Systems, one B = 4 group, 8 steps, separate traced process):

| | Wall (traced) | Kernel-launch API calls | Graph launches | Kernels executed | Kernel time | GPU busy |
| --- | --- | --- | --- | --- | --- | --- |
| Eager | 277.6 ms | 14,487 | 0 | 14,487 | 101.1 ms | 36% |
| Graph | 169.2 ms | 2,655 (prefill, sampler, copies) | 7 | 13,484 | 119.4 ms | 71% |

- Individual launches drop 5.5×.
- Kernel time rises by 18%: the graph path attends over all 128 slots with masked memory-efficient attention (`fmha_cutlassF_f32`, 17.1 ms) and repeats K/V heads, where the eager path uses unmasked GQA over the exact length.
- `cudaGraphLaunch` costs 0.9–2.4 ms of host time per launch under WSL2 with node-level tracing.

## 5. Decision (Stage 5)

| Gate | Result |
| --- | --- |
| Lifecycle L1–L9 | **pass** (all bitwise; hazard demonstrated and handled) |
| Numerical Q1–Q6 | **pass** |
| Memory M | **pass** (2.91 of 5.17 GiB) |
| Speed S | **pass** (1.77× ≥ 1.4×) |

**GO** for the opt-in graph decoder on shared-prefill `fixed4` training groups, within the tested scope:
- Qwen3-0.6B FP32, TF32 off;
- rank-8 q/v LoRA on layers 20–27;
- cap 32, prompts ≤ 96 tokens;
- one RTX 5050 under WSL2.

**Not established:**
- learning behavior over a training run (the trajectory will differ at the level of low-order bits);
- other caps, lengths, models or GPUs;
- evaluation or qualification geometries (separate prefill).

**Expected effect on the training loop (estimate).** Generation was 49.5% of the Phase 7C batched loop. A 1.77× decode would cut the loop by about 0.495 × (1 − 1/1.77) ≈ 21%, about 1.27×. Qualification (separate prefill), the teacher and the update are unchanged. That is an estimate to be measured end to end, not a result.

## 6. Limitations

- One laptop GPU, one formal run; timing spread under 2%.
- No pair of rows differed in tokens, so the random-stream and near-tie gates were satisfied vacuously (0 divergences, 0 flips), as in Phase 7C. This does not show that tokens always agree.
- Full-vocabulary log-probability differences reach 1.63e-4. That is not gated (Phase 7A gated chosen-token and TV, as here) and is reported for completeness.
- The teacher margin (5.20e-5 vs 1e-4) is smaller than Phase 7's worst (7.30e-5), but measured on fewer rows (96).
- Graph validity relies on parameters never being replaced between groups without the fingerprint check. The check exists and is tested; any future integration must keep it before every group.

## 7. Evidence

Everything is under [`phase8b/evidence/`](phase8b/evidence/).

**`phase8b-local-001/` (formal run):**

| File | Contents |
| --- | --- |
| `qualify.json` | All sections, gates and the decision inputs |
| `equivalence.jsonl.gz` | 312 receipts: 96 sampled, 192 greedy, 24 width-1 |
| `identity.json` | Run identity |
| `board.csv.gz` | GPU monitor at 200 ms: P-state, power, temperature |
| `environment.txt`, `campaign.txt` | Environment and timeline |
| `tests.console.log`, `qualify.console.log` | Console logs |
| `nsys/` | `phase8b.nsys-rep`, CSV summaries, `nsys_summary.json`, `nsys-section.json` |

**`development-smoke/smoke-660c53a/`:** the pre-freeze smoke, disclosed in the protocol.

**Code:** [`phase8b/`](phase8b/):
- `graph_decode.py`, `qualify_graph.py`, `test_phase8b.py`;
- `run_local.sh`, `archive_evidence.sh`, `PROTOCOL.md`.

## 8. Proposed bounded end-to-end protocol (Phase 8C — not started, needs approval)

**1. Integration.**
- Add an opt-in `--rollout-backend graph` to `phase5c/run.py`. It affects `fixed4` training groups only.
- Post-update qualification and evaluation stay on the Phase 7 batched path; the teacher stays the historical singleton.
- One `GraphDecoder` per process. The fingerprint is checked before every group, and recaptures are logged in the receipts.
- `hf-serial` stays the default. `until_mixed` is refused.

**2. Pre-run tests.**
- CPU tests.
- A dry run over the Phase 7C receipts.
- A GPU smoke on a smoke namespace.

**3. One seed.** Use a Phase 7C seed whose batched run is archived (for example 84143): 24 updates within 96 groups, cap 32. Compare against the archived Phase 7C `batched-84143` run.

**4. Gates, unchanged:**
- all Phase 7B/7C RL receipt gates: published and read back, fresh qualification after every update, no stale policy, finite updates, frozen base unchanged;
- capture ≤ 1e-5 and teacher ≤ 1e-4 on every training row;
- recapture count reported (expected 0 after the first capture).

Token identity with the batched run is reported, not required.

**5. Speed.** Reported, with a prespecified expectation: training-loop speedup over `batched-84143` of at least 1.15×. This is not a gate, because Phase 7C showed machine-level drift.

**6. Held-out evaluation.** Only if the gates pass, with the serial evaluator on the frozen held-out bank, under a separately approved multi-seed protocol.

**7. Budget and constraints.**
- At most 30 GPU minutes, on AC power, local only.
- No HF Jobs or Qualia.
- No allocator tuning or continuous batching.
- No gate changes.
