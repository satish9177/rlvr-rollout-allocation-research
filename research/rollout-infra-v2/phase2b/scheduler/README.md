# Frozen-policy scheduling benchmark (Phase 2B)

This development experiment compares native vLLM V1 event-driven and round-synchronous scheduling under the same frozen Qwen3-1.7B policy. It does not reopen the Phase 2A training-current/rollout score gate, qualify inference scores for GRPO, run a policy update, or touch held-out examples. The frozen-weight benchmark can be attempted under the separately authorized frozen-policy scope.

## Primary design

Use Phase 2A's pinned model revision, numeric verifier, prompt template and unfiltered temperature-1 sampling, with vLLM 0.11.0, FP16, one A100 80 GB, 1,024 context tokens, a 256-token completion cap and prefix caching disabled. The order is a hash of `(repeat seed, question ID)` over the same 128 development-only prompts. Prompt selection excludes Phase 2A benchmark and warm-up IDs and every non-training split. Four additional disjoint prompts are for GPU warm-up and smoke. The same `(repeat seed, question ID, draw index)` fixes the sampling seed in both arms. Verify exact Phase 2A token IDs before preparing the new packet.

Round and event modes both start with two samples per group. An unmixed group gets a third sample and is abandoned if still unmixed; a mixed group is completed to four. Round mode starts a cohort of up to 16 prompts and waits for each of its waves to drain; event mode uses the same active-group limit and 32-request maximum but immediately refills freed slots with eligible requests and admits new groups as old ones finish. The fixed and DAPO-style filter controls use identical rollouts and fixed groups of four. The filter counts only mixed groups as funded; fixed counts all completed groups as funded. The main comparison counts only complete mixed groups.

Each request reserves the whole completion cap before admission. It returns its unused reservation upon completion, and all emitted IDs, including EOS and tokens in discarded or budget-tail groups, are charged. No request is cancelled, so overshoot is zero. The residual budget is less than one cap when budget-bound and can be larger when the 128-question pool is exhausted. Abandoned requests count all generated draws in groups that did not reach four, including the paid budget tail. The budget is 40,000 generated tokens per arm/repeat.

The runner uses `LLM.llm_engine.add_request` and `step` for both schedules, with `FINAL_ONLY` token outputs and the same application-side decode and verifier. The exact GPU smoke compares all token IDs, rewards and requested keys on the separate warm-up prompts with no binding budget. Kernel/batch-size effects may make the same seed diverge. A smoke mismatch stops the claim-bearing runs and preserves smoke output. A successful smoke does not establish parity at larger width: each measured pair must have at least 64 common request keys, at least 95% exact token-sequence and 99% reward agreement on those keys, and each arm must use at least 95% of its token budget. Record both overlap size and concordance rather than silently assuming equivalent outcomes.

The original Phase 2B systems-win gate requires event time at most 80% of round time **in each of three paired orders**, with charged-token-normalized mixed yield between 95% and 105% of round yield in every pair. At least ten complete mixed groups must occur in each arm/repeat before that ratio is interpreted. This is a deterministic operational gate on these paired runs, not a confidence interval or a claim about variation across prompt populations or hardware. Stop after the first failed parity, budget-use or sparse-reward check. Finish all three paired orders before the fixed and filtering controls, and report incomplete controls if time runs out. Record completed arms even when gates fail. Alternate paired order as round/event, event/round, round/event.

Timed wall seconds include submission, native engine step, decoding and reward decisions, and budget accounting. Model construction, warm-up, cache reset and artifact writes are outside the timer. Report charged tokens, request and abandoned counts, complete mixed groups per 100,000 generated tokens and per timed GPU-hour, parsed and capped/truncated counts, mixed Level-5 count, scheduler submission and finish-bookkeeping time, peak sampled board memory, and time-weighted admitted in-flight occupancy. The latter includes engine-queued work and is not kernel occupancy. The underfilled-slot fraction records unused slots during engine stepping; for wave arms it also serves as the partial-wave idle-slot proxy. Do not infer full allocated dollars from timed seconds alone.

## Separately scoped fallback and cache comparison

Only a budget- and parity-qualified original pair that stops at the prespecified mixed-group floor authorizes the **long-cap fallback**. It keeps the same frozen model, prompts, ordering, scoring, and sequential policies but uses 2,048 new tokens, 3,072 context tokens and a 150,000-token budget per arm. These settings address clipping as a possible cause of sparse reward contrast; this experiment does not substitute for the 256-token result. Run round/event only, with the same three-order timing/yield gates and mechanical smoke. Stop after a sparse first pair. A subsequent pair requires 1.5 times the prior pair time to remain in the active-time allocation; do not claim a three-repeat result when that gate fails.

**Prefix caching** is a separate cache-on interaction against a completed cache-off 256-token run. Use the same paired round/event method and prompt orders. Reset the native cache outside each timer after all prior requests drain. vLLM reuses only exact matching token-prefix blocks; sampled trajectories are independent. Report cached prompt tokens, hit-request count, and the per-order cache-on versus cache-off ratio of event/round time ratios. Skip this secondary arm if the original workload is too sparse or the remaining spend does not cover it. Do not pool any cache-on or long-cap results with the original.

## Execution and cost stop

From the workspace root, use the coordinator's exact Phase 2A FP16 wheel lock and CPython 3.11 archive, staged on GPU-local disk. The primary entry point runs its own smoke, so a separate smoke invocation is optional rather than required twice. Use a new output directory for every invocation.

```bash
S=phase2a-repo/research/rollout-infra-v2/phase2b/scheduler
bash "$S/run_gpu.sh" "$PYTHON311" "$VLLM_SITE" primary 1800 qualia-phase2a/results/phase2b-original --capture
```

Only after an original `insufficient_mixed` summary and sufficient active allocation:

```bash
bash "$S/run_gpu.sh" "$PYTHON311" "$VLLM_SITE" fallback 3600 qualia-phase2a/results/phase2b-long-cap \
  --primary-summary qualia-phase2a/results/phase2b-original/summary.json --capture
```

The example ceilings total 90 active minutes, about $4.31 at $2.87/hour before archive extraction, startup outside the script, and idle. Start cache only within its separate authorization (e.g. 1,200 s at $2.87/hour, about $0.96 before idle) and preserve the overall dollar reserve. Reduce ceilings to actual time remaining following extraction and any smoke. The launcher enforces a hard wall-clock timeout, so completed-arm JSON remains if a run times out mid-arm; a partial run without `summary.json` qualifies for no follow-up. Do no work on a different GPU in this run. Live results use `v2-event-scheduling-20261203`; table method labels for long-cap rows carry the `fallback-` prefix, and cache rows carry a true cache flag.

CPU verification: `cd "$S" && python -m unittest -v test_scheduler`. These tests replay earlier actual Phase 2A responses strictly as fixtures and do not contribute measurements to this benchmark.
