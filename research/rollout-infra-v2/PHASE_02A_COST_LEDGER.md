---
qualia: writeup
---

# Phase 2A GPU cost and credit ledger

All numbers here are estimates from recorded job windows at the historical reserved A100 offer rate of $2.87 per hour. No provider billing records or credit-pool balances were readable from the agent tools, so actual billed spend and credit consumption are unverified.

## Credit verification status

| Item requested | Status |
| --- | --- |
| Monthly and promotional credit balances | Not readable by agents. The workspace budget display showed "$18 of $45 left" before the V2 start, "$25 of $52 left" after the owner raised the cap to $52, and later "$50 until spent". These displays disagree and were not reconciled. |
| Expiry and renewal timestamps, time zones | Not available. The public pricing page states that Free-plan monthly credits expire at month end and does not mention promotional credits. The December 4 allocation was treated as unavailable. |
| Credit consumption order | Not selectable and not documented on the pricing page. |
| Overage | Disabled (owner-approved budget with `allow_overage=false`). |
| Operating cap used | $25 for Phase 2A, as instructed, which is also the lowest balance display seen. |
| GPU offers | A100 80 GB reserved $2.87/hr (used). H100 and L40S are not sold on this plan. |

## Active job windows (UTC, 2026-12-03)

| Job | Window | Minutes |
| --- | --- | ---: |
| HF BF16 benchmark (smoke and full) | 11:24:59 to 11:48:03 | 23.1 |
| vLLM BF16 final run (retry 2) | 11:24:50 to 11:33:24 | 8.6 |
| vLLM BF16 failed attempts (setup issue, git timeout) | 11:21:47 to 11:22:42 | 1.0 |
| Numerics matrix (15 cases) | 11:27:39 to 11:35:04 | 7.4 |
| BF16 two-engine score audit | 11:49:12 to 11:49:44 | 0.5 |
| HF FP16 benchmark (smoke and full) | 11:52:12 to 12:14:48 | 22.6 |
| vLLM FP16 benchmark (smoke and full) | 11:52:14 to 12:04:33 | 12.3 |
| FP16 two-engine score audit | 12:15:05 to 12:15:37 | 0.5 |
| Total active job time | | 76.0 |

Active job time is 1.27 GPU-hours, about $3.64.

## Provisioned time (the likely billed basis)

Four A100 hosts were running from about 11:19 UTC. A machine is billed while running, including environment builds and the 15-minute idle timeout after the last work. Approximate provisioned windows: the HF lane host to about 12:30 (1.2 h), the numerics host to about 12:19 (1.0 h), the vLLM-lane host to about 11:48 (0.5 h), and the SGLang-lane host, which never ran a benchmark, to about 11:55 (0.6 h). That is about 3.3 GPU-hours, roughly **$9.5 as an approximate planning figure** for Phase 2A (the idle-timeout and start times are estimates, so it is not a verified upper bound), below the $25 cap. Setup and idle time were therefore about two thirds of the provisioned cost.

## Spend from earlier work (not part of this ledger)

The V1 live GRPO runs and earlier smoke tests had already used $27 of the $45 workspace budget before this V2 start.

## Lessons for cost

- The staged CPU virtual environments were unusable on the GPU hosts (they symlinked `/usr/bin/python3.11`). Building each environment on the GPU host with `uv` took about one to three minutes and is cheaper than a slow shared-storage build.
- Create GPU agents only when a lane's inputs are ready. Four hosts were up for about 30 minutes before the first benchmark started.
