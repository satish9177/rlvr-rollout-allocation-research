---
qualia: writeup
---

# Hard-math external-population smoke report

## Outcome and stop decision

**Verdict: stopped at the predeclared smoke quality gate; no main 100-prompt collection, replay comparison, or reinforcement learning training was run.** Under the frozen 512-token generation cap carried over from the GSM8K validation study, 20 of 32 smoke responses on MATH Levels 3–5 were truncated before producing a parseable final answer, exceeding the predeclared 50% truncation and unparseability stop threshold and producing zero mixed-outcome groups. [[claim:C-7cc935d8afd7]]

This check was launched as a post-hoc external-population sensitivity test after the main GSM8K frozen validation bank missed its training gate while exhibiting high accuracy saturation. [[claim:C-801f78ea4f02]] [[claim:C-ee89a0743d17]] Because the smoke bank failed the quality gate, the task, dataset filter, and token cap were not adjusted post-hoc to force a continuation on this run. [[claim:C-c9359649f74b]]

## Dataset selection and frozen setup

The source dataset is `EleutherAI/hendrycks_math` at pinned revision `21a5633873b6a120296cce3e2df9d5550074f4a3` (MIT license), using only the training split across all seven subjects while keeping the official test split untouched. [[claim:C-ab1a0eab436d]] [[claim:C-70251a5c61e8]] From 7,500 training rows with 7,500 unique question hashes and zero exact duplicates, the predeclared outcome-blind filter retained 3,317 Level 3–5 problems whose reference solutions contained exactly one literal `\boxed{...}` marker holding an exact integer. [[claim:C-ab1a0eab436d]]

Sorted lexicographically by stripped-question SHA-256, the first eight eligible problems formed the smoke split and the next 100 formed the reserved validation split (27 Level 3, 22 Level 4, and 51 Level 5), saved in [[file:research/hard-math/manifest.json]] with full policy details in [[file:research/hard-math/selection-policy.json]]. [[claim:C-ab1a0eab436d]] Inference reused the exact frozen GSM8K checkpoint (`Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16) and serial decoding settings (`enable_thinking=False`, temperature 0.7, top-p 0.8, top-k 20, `max_new_tokens=512`, four independently seeded samples per prompt). [[claim:C-3e4b1e69044b]] [[claim:C-457b4a5abf60]]

## Smoke quality and per-prompt outcomes

All 32 smoke responses were collected serially on an A100 GPU and verified against [[file:research/experiments/verifier.py]] and the saved bank hash in [[file:research/hard-math/smoke/metadata.json]]. Twelve responses (37.5%) contained a parseable final answer and all 12 were verifier-correct; the remaining 20 responses (62.5%) hit the 512-token limit without an end-of-sequence token and without any parseable answer marker. [[claim:C-eb970d476fcc]] Total generation across the 32 responses was 13,413 tokens. [[claim:C-eb970d476fcc]]

Every smoke prompt collapsed into a homogeneous group: five prompts had 0 of 4 correct responses, three prompts had 4 of 4 correct responses, and zero prompts had a mixed outcome. [[claim:C-eb970d476fcc]] Across prompts, truncation tracked problem level closely: all four Level 5 prompts and one Level 4 Intermediate Algebra prompt truncated on all four draws, whereas the remaining Level 3 and Level 4 prompts finished well below 512 tokens and answered correctly on all four draws. [[claim:C-8ddb37ed0832]]

| Prompt ID prefix | Level | Subject | Parsed (/4) | Truncated (/4) | Correct (/4) | Min tokens | Max tokens | Mean tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `000f29978b18` | Level 5 | Algebra | 0 | 4 | 0 | 512 | 512 | 512.00 |
| `0046d4d3fdc2` | Level 5 | Number Theory | 0 | 4 | 0 | 512 | 512 | 512.00 |
| `004fd6f7624d` | Level 4 | Intermediate Algebra | 0 | 4 | 0 | 512 | 512 | 512.00 |
| `006fa8668936` | Level 5 | Counting & Probability | 0 | 4 | 0 | 512 | 512 | 512.00 |
| `007e21a59f4d` | Level 4 | Algebra | 4 | 0 | 4 | 312 | 359 | 332.25 |
| `00803c215349` | Level 5 | Number Theory | 0 | 4 | 0 | 512 | 512 | 512.00 |
| `00b9613eecb5` | Level 4 | Number Theory | 4 | 0 | 4 | 307 | 405 | 337.75 |
| `00bcb89df519` | Level 3 | Algebra | 4 | 0 | 4 | 118 | 133 | 123.25 |

Table: Per-prompt outcomes from the eight-prompt hard-math smoke bank (`max_new_tokens=512`, four samples per prompt). [[claim:C-8ddb37ed0832]]

## Compute accounting and limitations

The 32-response smoke collection ran for 587.7 seconds of process time with 3.31 GiB peak allocated VRAM and 25.1% mean sampled GPU utilization, corresponding to a process-elapsed cost estimate of $0.47 at the $2.87/hr reserved A100 offer rate. [[claim:C-eb970d476fcc]] This figure is a process-time estimate only; it excludes machine setup, model loading outside the timed window, idle time, and the earlier two-sample resume check in [[file:research/hard-math/resume-pilot/metadata.json]], and actual provider billing was unavailable. [[claim:C-eb970d476fcc]]

Two limits govern interpretation. First, eight prompts cannot estimate the full 100-prompt MATH Level 3–5 accuracy or truncation distribution precisely, though a 62.5% truncation rate with zero completed incorrect responses already indicates that a 512-token cap confounds mathematical difficulty with length clipping for this model and prompt format. [[claim:C-7cc935d8afd7]] Second, because no main bank was collected, this smoke test provides no replay comparison of cost-normalized versus cost-blind allocation on competition math. Evaluating allocation on MATH Levels 3–5 would require a separate predeclared protocol with a higher token cap (for example, 1,024–2,048 tokens) and a fresh smoke check before committing GPU collection budget.
