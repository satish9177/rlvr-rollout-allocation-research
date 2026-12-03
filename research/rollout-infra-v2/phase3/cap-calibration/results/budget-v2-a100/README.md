# Budget-amended cap run: incomplete

The A100 run used the six-prompt budget-amended manifest and stopped at the 780-second outer limit. It durably saved 19 of 24 responses: four complete four-sample prompt groups and one group with three responses. The process did not produce all required prefix rows, so no cap comparison table or accuracy/truncation summary was written. [[claim:C-93a8a06d6fae]] [[claim:C-8860a5f5b3a1]] [[claim:C-3fc57f910e0a]] [[claim:C-2988c44a8384]]

`bank.jsonl` and `smoke.json` preserve the generated tokens; `metadata.json` was finalized from its last atomic checkpoint and records the timeout as `incomplete_wall_timeout`. The launcher log is included. Do not treat these partial records as a cap comparison or held-out evaluation. No retry is authorized under this budget amendment.
