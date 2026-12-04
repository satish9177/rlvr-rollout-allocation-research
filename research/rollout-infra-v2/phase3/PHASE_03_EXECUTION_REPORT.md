---
qualia: writeup
---

# Phase 3 execution report

## Outcome

The Phase 3 CPU preflight verified the pinned runtime, all nine checkpoint-file hashes, the canonical tokenizer-packet digest, and 20 frozen CPU contract tests. [[claim:C-f9f3727eba91]] The preflight record and staged inputs were pushed to `research/v2-rollout-infra` in commit `0daef82`. [[claim:C-13bd1b0f3978]]

A prior allocated cap task stopped before invoking the runner because an extra local guard compared raw packet bytes with a canonical-JSON digest; the staged packet had already passed the frozen canonical digest check, and this guard failure produced no generation output. [[claim:C-2a185eec0927]]

Neither GPU lane produced an accepted comparison. The cap runner reached its 540-second wall limit with no committed waves, and the cache smoke reached its 520-second limit without a usable summary. [[claim:C-8b237cf14462]] [[claim:C-159d9457b7d2]] The cap-by-cap effects on truncation, parsing, correctness, response length, and mixed groups therefore remain unmeasured; the cache-on/off timing and hit-rate comparison also remains unmeasured. No rows were written to either comparison table because neither run passed its acceptance gate. [[claim:C-aa041a9ec0d6]]

## Frozen workload and execution

The cap protocol used six development prompts, four independently seeded continuations per prompt, and the four exact prefixes 256, 512, 1,024, and 2,048 tokens from each 2,048-token completion; scoring was intended to run on CPU after GPU work. [[file:phase2a-repo/research/rollout-infra-v2/phase3/CAP_VLLM_PROTOCOL_V1.md]] The cache protocol required a two-setting smoke before any full trace and a smoke-based startup reforecast before admitting the 12-cell, three-repeat experiment. [[file:phase2a-repo/research/rollout-infra-v2/phase3/CACHE_TRACE_OPERATIONS_PROTOCOL_V1.md]]

| Lane | Phase | Start (UTC) | Finish (UTC) | Wall limit (s) | Launcher (s) | Exit | Process-window estimate (USD) | Accepted complete |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| vLLM cap | Calibration | 2026-12-04 06:52:26 | 2026-12-04 07:01:26 | 540 | 540 | 124 | 0.430500 | No |
| Prefix cache | Smoke | 2026-12-04 07:03:58 | 2026-12-04 07:12:38 | 520 | 520 | 124 | 0.414556 | No |

Table: GPU runner windows from retained receipts. The cost column is launcher time multiplied by $2.87 per hour; it excludes setup, provisioned idle, and shutdown time. [live] [[claim:C-f7c66e523709]]

The cap attempt receipt remained `started`, and none of the three expected wave files was committed before the wrapper exited. [[claim:C-8b237cf14462]] The attempt receipt and runner log are preserved at [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/cap-vllm-v1-a100/attempt-20261204T065239042821Z.json]] and [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/cap-vllm-v1-a100.runner.oWf6Lq]]. No cap analyzer was run and no cap-comparison rows were written. [[claim:C-8b237cf14462]]

## Cache smoke diagnostics and budget gate

The cache controller recorded 44.616 seconds of preflight, then only a cache-off worker-preflight receipt; that receipt measured 146.963 seconds before engine initialization and 808,976,384 bytes of board memory in use before the engine. [[claim:C-a2c29a111837]] No engine receipt or `summary.json` was produced, so the smoke did not pass and the smoke-based full planner could not run. [[claim:C-159d9457b7d2]]

| Seed | Cache setting | Controller preflight (s) | Worker preflight (s) | Board memory before engine (bytes) | Engine receipt | Summary |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 20261203 | Off | 44.616 | 146.963 | 808,976,384 | Missing | Missing |

Table: Persisted partial cache-smoke startup evidence; these are pre-engine measurements, not trial timings or peak memory. [live] [[claim:C-a2c29a111837]]

A conservative projection using the prior allocation reserve, observed idle interval, smoke window, the 1,482-second preflight base forecast for the full trace, final idle, and kill grace was 4,526 seconds or $3.6082 at the pinned rate, above the $3.00 campaign ceiling. [[claim:C-3ee11cab317f]] The full cache trace was not launched. [[claim:C-159d9457b7d2]]

## Interpretation and limits

The partial cache receipt contains no valid cache-hit counts, paired cell durations, or sampled trial memory; no prefix-cache speedup or scheduling interaction can be estimated from this run. [[claim:C-159d9457b7d2]] The incomplete cap bank supports no conclusion about which generation cap is preferable. [[claim:C-aa041a9ec0d6]] The frozen six-question protocol has no cap-selection threshold or superiority gate, so any complete result would remain descriptive rather than establish a generally optimal cap. [[file:phase2a-repo/research/rollout-infra-v2/phase3/CAP_VLLM_PROTOCOL_V1.md]]

These timeouts are operationally incomplete results, not evidence that either cap policy or prefix caching has no effect. [[claim:C-aa041a9ec0d6]] The preflight summary, package list, staged packet, partial cap receipt, cache configuration and startup receipt, and recovery ledgers are retained in [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/preflight/preflight_summary.json]], [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/preflight/resolved-requirements.txt]], [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/preflight/cap-packet.json]], [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/cap-vllm-v1-a100/attempt-20261204T065239042821Z.json]], [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/cache-trace-ops-v1-smoke/configuration.json]], [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/cache-trace-ops-v1-smoke/startup-20261203-cache0.json]], [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/partial-run-ledger.json]], and [[file:phase2a-repo/research/rollout-infra-v2/phase3/results/partial-cache-startup-diagnostics.json]]. The Phase 3 run ledger and cache-startup diagnostics are available as live tables. [[claim:C-f7c66e523709]] [[claim:C-a2c29a111837]]