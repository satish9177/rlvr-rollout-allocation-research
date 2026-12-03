# Budget amendment 01: six-prompt calibration

The v1 plan froze 12 prompts with four seeds per prompt. During the first A100 attempt, the first complete four-response prompt took 113.48 seconds; a simple first-prompt-pace projection is 1,361.76 seconds for 12 prompts, before variability or fixed overhead, which exceeds the 900-second active ceiling. [[claim:C-515e3d55fdf9]] [[claim:C-131a7aeb07e3]]

The run was stopped before inspecting any response correctness. Five response records were preserved across one complete four-sample prompt group and one partial group; both prompt IDs are excluded from the amendment. No cap comparison table was written. [[claim:C-a48f81004753]] [[claim:C-6888baaad0ac]]

The amended v2 plan selects six other prompts, two each from Levels 3, 4, and 5 in the existing outcome-blind hash order; it retains four independent seeds per prompt, the 256/512/1,024/2,048 caps, the exact same-prefix analysis, and the strict answer verifier. The amended manifest and plan summary are frozen at `manifest-budget-v2.json` and `phase3-cap-calibration-amendment-2026`. [[claim:C-bde386726a80]]

This is a budget-driven reduction in calibration breadth, not a result-driven change. With only two prompts per level and one seed set, report the result descriptively; it is neither a held-out evaluation nor support for a rollout-allocation or RL-training improvement. The follow-up hard-stops at 780 active seconds and preserves the campaign's $2 total estimated-use cap, including the partial attempt and startup/idle allowance.
