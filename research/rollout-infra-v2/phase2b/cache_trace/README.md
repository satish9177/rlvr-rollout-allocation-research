# Archived trace prefix-cache diagnostic

This is a separate, trace-driven inference benchmark, not the original Phase 2B cache arm. The original comparison stopped at its exact-token parity gate. Do not rerun it, invoke its cache or long-cap modes, treat trace parity as sampled-token parity, score new completions, or do a policy update.

## Frozen input and decisions

Use `qualia-phase2a/results/phase2b-original/round-20261203.json`, the first observed cache-off round-synchronous arm, because the deterministic round barrier makes the saved response set replayable without an archived completion order. The seed identifies the archive, not a new replicate population. The workload is the committed `../scheduler/development-workload.json` and its pinned provenance. `frozen_trace.py` validates that provenance and replays the original round algorithm and reservation budget against the saved response IDs and labels. It then retains all terminal groups in the original seed-hash order: homogeneous groups abandoned at draw 3 and mixed groups completed to draw 4. A terminal group that first turns mixed at draw 3 still gets draw 4. All partial budget-tail requests are excluded and enumerated in the manifest. Do not select groups based on cache results or change the archived lengths.

Frozen SHA-256 of canonical manifest payload: `1f40a356dc3aaebe2d1ca12d646ba5491254005825012e17523fcfd3593742b4`. The launcher reads and verifies the frozen manifest against the exact input files. The tiny smoke uses the first ordered contrasting pair with different maximum pilot lengths, selected from the same archived trace before execution. Smoke rows are separate from any full comparison.

## Execution contract

The 2×2 cells are round/event submission × native exact-prefix cache off/on. Both schedules use the original `Schedule`, 32 maximum request slots and 16 active sequential groups; there is no binding token budget on the trimmed trace. For every request send the exact archived prompt IDs to native `LLMEngine.add_request/step`, with vLLM 0.11.0, pinned Qwen3-1.7B FP16 on one A100 80 GB, 1,024-token context, greedy sampling, `ignore_eos=True`, `min_tokens=max_tokens=archived_length`, no stop list and no detokenization. Cache is the only intended engine setting varied. Attach archived binary labels on completion and feed those labels to the original scheduler. Every cell must independently reproduce the frozen key set, exact prompt IDs, emitted lengths, archived labels, and complete/abandon decisions; emitted token hash is recorded but need not agree. The main benchmark is three ordering repeats, with one fresh process/engine for each same-cache two-method block and reversed interleaved block/method orders; these repeat labels are not generation seeds.

Before timing, run an isolated identical-prompt cold→hot probe twice. With cache off both must report zero; with cache on the first must report zero and the second a positive exact-block hit. Verify the actual engine config, block size and GPU block count. Cache-on resets must succeed through the pinned in-process scheduler before each timed trial; all requests must drain before each reset. The default KV allocation is controlled by the same memory fraction and checked across all blocks. If block counts or sizes differ, mark the full result `allocation_mismatch` and report that confound rather than calling it a matched on/off timing result. Missing or invalid cache counters, nonzero cache-off counts, a failed cold→hot probe, or trace mismatch stops execution. An incomplete run is diagnostic only; there is no follow-on authorization.

## Prespecified readout

- Report native cache hit requests, cached prompt tokens and total submitted prompt tokens per cell, and the fraction of submitted prompt tokens served from cache. `total - cached` is the count of prompt tokens for which prefix reuse was not reported. This arithmetic is a prefill token-work proxy, not a prefill timer, measured FLOPs, or memory throughput. Exact-block rounding and native cache behavior matter; multiple hits on the same prompt are distinct request-level reuse.
- Report end-to-end wall seconds from first admission to drainage (submission, engine steps, output validation/archived-label attachment, and policy bookkeeping), excluding startup, probes, reset, board polling boundaries and artifact writes. Also report setup/probe time, allocated blocks and peak sampled board memory separately. Compare cache-on/off wall-time ratios within each schedule, and report event/round under each cache state plus their ratio of ratios. Give all three paired values and the median and range per contrast when all pairs complete; no population confidence interval or significance test. If an order reverses the trend, report it. Interpret only same-work timing with exact trace parity; changes to occupancy and cache hits are descriptive and do not by themselves establish the cause of a time difference.
- Report counts of archived mixed and abandoned groups as trace-integrity metadata only. Such counts are forced to agree by construction. New-generation rewards and natural stopping lengths are not measured. Token hashes can reveal output differences, but token identity is not an acceptance criterion and does not affect replayed decisions. This single work sample was chosen after the original experiment stopped and excludes the partial budget tail; timing does not extrapolate to other traces, longer contexts, stochastic/online scheduling, held-out workloads, or GRPO.

The full runtime table `v2-cache-trace-20261203` has `method:str`, `cache:bool`, `seed:int`, `generated_tokens:int`, `process_seconds:float`, `requests:int`, `cached_prompt_tokens:int`, `cache_hit_requests:int`, `parity_pass:bool`, with row IDs `method/cache0-or-cache1/seed`. Per-arm JSON includes the request ledger and extra diagnostics. Repeated launches must use fresh output paths; avoid re-publishing identical repeat IDs. A hard kill can leave per-arm JSON without a summary or table receipt; retain it as partial and do not claim a complete comparison.

## Reproduction

CPU only, from the workspace root:

```bash
C=phase2a-repo/research/rollout-infra-v2/phase2b/cache_trace
python -B "$C/frozen_trace.py"
(cd "$C" && python -B -m unittest -v test_cache_trace)
bash -n "$C/run_trace_gpu.sh"
```

GPU, only once separately assigned an A100 and a spend envelope. Use the staged exact runtime; the launcher bootstraps it if absent and applies an outer deadline including bootstrap. The prior archive shows engine startup can take minutes; use the smoke to estimate the remaining job, including six fresh engine blocks for full mode. Decrease the full deadline to the actual remaining budget. Do not start full mode after a failed smoke or if the projected blocks plus a 30% margin do not fit. Stop rather than provisioning another GPU.

```bash
C=phase2a-repo/research/rollout-infra-v2/phase2b/cache_trace
bash "$C/run_trace_gpu.sh" smoke 360 qualia-phase2a/results/cache-trace-smoke
bash "$C/run_trace_gpu.sh" full 1140 qualia-phase2a/results/cache-trace-full --capture
```

These are maximum example allocations, not observed costs. Budget target is under $2 including setup and idle; the hard study ceiling is $5. At $2.87/h, 1,500 active seconds plus up to 30 s timeout grace and 900 s idle would cost about $1.94, before any other charged time. Subtract previous allocation, setup outside the launcher, intervening idle, and any actual node-rate difference before choosing deadlines. Start the invocations consecutively only if smoke succeeds and time remains; otherwise report the stop and avoid billable idle. No new GPU is part of CPU preparation.

### Labeled infrastructure retry

The first full run stopped when an ancillary `nvidia-smi` memory poll timed out. Its partial cache-off cells remain unchanged. For one retry only, use `--telemetry nvml` with the CPU-staged `nvidia-ml-py==13.580.82` wheel (SHA-256 `4361db337b0c551e2d101936dae2e9a60f957af26818e8c0c3a1f32b8db8d0a7`). NVML reads the same board memory counter in process, with the existing polling cadence and A100 identity check. No scheduling, trace, timing-boundary, cache, quality, or pairing rule changes. Run a fresh smoke and all paired cells in new output directories without pooling the failed attempt's rows. Publish the retry only to `v2-cache-trace-nvml-20261203`. If native telemetry or another gate fails, preserve the partial evidence without a further retry.
