# NVML cache-trace retry outcome

This is a single infrastructure retry of the frozen cache-trace smoke on the existing A100, not a completed cache comparison. NVML telemetry initialized and the event/round cache-off smoke rows were saved, but the smoke summary ended as `insufficient_time` after the engine startup probe; it stopped before a cache-on arm, and the paired result list is empty. [[claim:C-cc129a0fdcbe]] [[claim:C-a3758722434c]]

The run retained the exact frozen trace hash in `summary.json`. Total smoke process time including setup was 199.67 seconds; engine startup/probe consumed 152.15 seconds, leaving too little time under the prespecified startup-fit gate. These timings are process measurements, not an invoice. [[claim:C-edc2e58a11d3]]

Artifacts in this directory include the smoke configuration, NVML engine telemetry, both cache-off result records, summary, and launcher log. No full trace run, cache-on measurement, matched cache estimate, new task-table rows, or further retry was produced. Continue with workload calibration independently; do not interpret the cache-off smoke pair as a cache-effect estimate.
