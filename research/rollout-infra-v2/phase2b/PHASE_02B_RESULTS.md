---
qualia: writeup
---

# Version 2: FP16 score agreement and frozen-policy A100 scheduling

## Decision

The expanded FP16 audit did not qualify either Hugging Face or vLLM for live GRPO. The frozen scheduler experiment ran despite that training restriction, but stopped at its first measured pair because changing submission order changed too many sampled continuations. [[claim:C-3385f0d2b08a]] [[claim:C-755579d083ac]] No policy update, held-out evaluation, SGLang troubleshooting, or Version 1 rerun was part of this work.

## FP16: rare token errors survive exact replay

We scored the exact IDs emitted by each engine with a dropout-free Hugging Face FP16 training forward on the pinned Qwen3-1.7B checkpoint. The fresh set used 32 development prompts outside the Phase 2A packet and two sampling seeds, for 64 trajectories per engine. The paired conditions were prompt and seed labels; the engines did not have to generate the same continuations. The unchanged gate requires **maximum absolute log-probability error ≤ 0.05 and mean ≤ 0.02 on every response**. [[claim:C-86ebae2de7dc]]

| Engine       | Fresh trajectories passing | Worst maximum absolute error | Mean-error failures |
| ------------ | -------------------------: | ---------------------------: | ------------------: |
| Hugging Face | 60/64                      | 0.06097                      | 0                   |
| vLLM         | 59/64                      | 0.05748                      | 0                   |

Table: Selected-token agreement on fresh Phase 2B FP16 trajectories. All continuations reached the 128-token cap; these results characterize capped trajectories and are not reward-quality measurements. [[claim:C-86ebae2de7dc]]

The original vLLM failure reproduced at 0.054628849 on both stored and regenerated continuation IDs. Repeating the same HF forward on failure rows returned the same scores, and an FP64 recomputation from the stored scores did not remove the miss. The observed disagreement is therefore present in the scores before downstream ratio arithmetic. This does not identify the upstream operation responsible for the discrepancy. [[claim:C-fe1783a9c52c]]

The numerical runner, immutable wave receipts and token-level diagnostic fields are in `numerics/` and `results/fp16-fresh-audit/`. Do not interpret passing mean-error tests as agreement under the maximum-error gate.

## Independent replication on a second A100

The replication used 16 different development prompts, two new sampling seeds and a different A100 host. vLLM exceeded the 0.05 maximum-error threshold on **3 of 32** trajectories, with failures in both seeds. The worst maximum error was **0.09031**, and the worst trajectory mean was **0.00214**, below the 0.02 mean-error threshold. [[claim:C-bf428dc73f88]] The failure therefore recurred outside the primary audit's prompt bank and host, while leaving its rate on other checkpoints, precisions and workloads uncertain. [[claim:C-5fde7ffdd874]] The [replication protocol](replication/PROTOCOL.md) and [raw wave receipts](results/fp16-replication/) preserve the request and score arrays.

## Live frozen scheduling: one measured pair, no qualified speedup

Both round-synchronous and event-driven adaptive policies started with two samples, allowed another sample while rewards were homogeneous, and completed already mixed groups to four. They used the same engine, stopping logic, budget, prompts and request-level seed rule. The event-driven variant refilled free request slots without waiting for the entire wave to drain. All issued completions, including abandoned groups and the incomplete budget tail, were charged.

| Cache-off policy, first measured pair | Generated tokens | Timed seconds | Informative completed groups | Parsed responses | Truncated responses |
| ------------------------------------- | ---------------: | ------------: | ---------------------------: | ---------------: | ------------------: |
| Round-synchronous                     | 39,768           | 13.09         | 4                            | 13/158           | 145/158             |
| Event-driven                          | 39,843           | 11.63         | 4                            | 13/158           | 146/158             |

Table: One fresh development prompt order on the same A100 with 256-token completions, a 40,000-token charge cap and prefix caching off. [[claim:C-16263cc610b3]] [[claim:C-3099afd687ab]]

The native smoke preserved exact continuations, but at measured width only 147 of 157 shared request keys matched exactly, below the 95% threshold; reward agreement was 156 of 157. Event-driven execution took 11.1% less time in this pair, below the prespecified 20% target. Both arms fell short of the minimum ten mixed groups needed for yield interpretation. The first parity failure stopped the remaining repeats, the fixed/DAPO controls, and the original conditional longer-cap and cache-on arms. [[claim:C-755579d083ac]] The raw results are in `results/scheduler-original/`.

## Prefix reuse: trace-driven diagnostic

The original live-sampling study did not authorize its cache arm. A separate preregistered systems diagnostic replays the archived round-synchronous decisions, exact prompts and observed completion lengths while running real vLLM decoding. Archived reward labels, not newly emitted tokens, drive the same group stopping logic in both schedules. This isolates timing and native prefix reuse on fixed work without asserting stochastic continuation parity or a change in reward yield.

The first attempt passed its cache cold/hot smoke, then stopped when a board-memory polling subprocess timed out. It retained the cache-off round/event pair only; those cells do not estimate a cache effect. [[claim:C-6aae7006f507]] The timeout and partial receipts remain in `results/cache-trace-initial/`. An in-process NVML retry was staged with the same memory counter and polling cadence, but the cache arm has not been rerun; the retry's assigned execution is paused. The repaired launcher, wheel checksum and distinct-table plan are committed for continuation, but there are no cache-on measurements in this report.

## Budget and provenance

The requested baseline revision was `e0ab1956eebe68f038652890f017cd0890c1a6a3`. The experimental protocols and runners were committed before execution. The original scheduler protocol and Phase 2A score thresholds were preserved. See [execution scope](EXECUTION_SCOPE.md) for the reported $24.50 credit balance, the smaller $14 kickoff workspace headroom and the $2.50 protected reserve. Credit expiry and the order in which balances are drawn were not independently verified; no spending was planned against a future allocation. Provisioned time and active script or kernel time differ, and rate-based estimates are not billing receipts.
