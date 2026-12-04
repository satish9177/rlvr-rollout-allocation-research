# Phase 4A local inference benchmark lab

December 4, 2026. Baseline `2004bc2a4fee46c5a895c88e027ba6e9254593c7`. The RTX 5050 (8,151 MiB reported, `sm_120`, driver 592.82) ran Ubuntu WSL2 kernel 6.18.58.1 from native ext4. The existing isolated stack provided Python 3.12.16, PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 4.57.1 and vLLM 0.11.0. The historical Phase 3 comparisons stayed paused. [Protocol](LOCAL_INFERENCE_BENCHMARK_PROTOCOL.md) · [GPU and runtime identity](phase4/evidence/matched-hf/)

## Persistent-engine benchmark

Each process verified checkpoint bytes once, loaded one engine, and ran the full sequence of workloads without restarting. vLLM uses V1 request admission, Flash Attention and delta outputs. HF uses a batched, CPU-visible token streamer with PyTorch SDPA. The timers use observed deliveries, so they include the relevant backend and callback overhead. HF requests in a batch share a delivery clock. Logical prompt throughput divides the submitted prompt tokens by total timed workload wall. Its numerator includes cached tokens.

The observation intervals below include per-cell warmups only in process totals. Controlled cell summaries use three measured trials. Initial HF admission traces used distinct seed names, so the admission pair was rerun. The matching audit checks all accepted prompt hashes and verifies that the serial and concurrent rows have identical prompts. It also checks the cache hit controls. [Matching audit](phase4/evidence/comparison-audit.json) · [Per-workload and per-request data](phase4/evidence/)

| Qwen3-0.6B FP16 ready and startup timing | HF eager | vLLM eager | vLLM compiled, cache off |
| --- | ---: | ---: | ---: |
| Python entry to engine ready | 8.27 s | 20.49 s | 55.53 s |
| Weight load scope | 1.36 s | 1.83 s | 1.81 s |
| Explicit Inductor calls, sum | — | — | 16.15 s |
| CUDA graph capture | — | — | 1.59 s |
| First 32-token request, whole API wall | 1.08 s | 55.22 s | 0.25 s |
| Total process through result publication | 113.19 s | 127.99 s | 83.20 s |
| Peak sampled used memory | 1,744 MiB | 4,110 MiB | 4,186 MiB |

The matched engines started with different amounts of cached work. Eager ran first on the new lab cache. Compiled ran after it. The constructor and first-request observations describe the actual starts and carry no controlled cold-start ranking. Nested startup spans overlap. The matched work itself ran after a first request and a separate warmup per cell. [HF journal](phase4/evidence/matched-hf/) · [vLLM eager journal](phase4/evidence/matched-vllm-eager/) · [vLLM compiled journal](phase4/evidence/matched-vllm-compiled/)

## Batch and admission results

The table uses 128 prompt tokens and 64 emitted tokens per request. Each entry gives median generated tokens per second and median per-request TTFT in milliseconds. TTFT covers delivery after actual admission. Sequential waiting before admission remains in total workload wall.

| Batch | HF eager tokens/s · TTFT | vLLM eager tokens/s · TTFT | vLLM compiled tokens/s · TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 44 · 27 | 83 · 14 | 162 · 25 |
| 2 | 81 · 29 | 162 · 16 | 334 · 30 |
| 4 | 152 · 39 | 335 · 28 | 652 · 27 |
| 8 | 362 · 63 | 582 · 50 | 1,112 · 48 |
| 16 | 631 · 123 | 1,234 · 101 | 1,804 · 97 |

At batch 16, median wall time was 1.622 / 0.830 / 0.568 s and median inter-token interval was 23.4 / 11.5 / 7.4 ms for HF eager / vLLM eager / compiled. Higher concurrency raised first-token latency on this fixed workload while shortening total time for a fixed set of requests. Three batch-16 workloads produced only three board samples in the compiled arm. Its 85% median sampled utilization is a coarse observation. Per-cell counts, latency ranges, end-to-end latency, logical prompt throughput and measured wall totals are in the summary. [Machine-readable summary](phase4/evidence/summary.jsonl)

| Eight matched 128/32 requests | Serial wall, median | Concurrent wall, median | Serial / concurrent TTFT |
| --- | ---: | ---: | ---: |
| HF eager, corrected input pair | 7.426 s | 1.025 s | 30.3 / 64.2 ms |
| vLLM eager | 3.241 s | 0.555 s | 14.4 / 52.0 ms |
| vLLM compiled | 1.620 s | 0.251 s | 23.0 / 48.1 ms |

## Prompt and output length

The length panel holds concurrency at four and uses common token IDs across engines. Prompt-length changes use exact leading slices of the same input bank. Generation-length changes reuse the whole 128-token input. Each entry shows median workload wall and median observed per-request TTFT.

| Prompt / output tokens per request | HF eager wall / TTFT | vLLM compiled wall / TTFT |
| --- | ---: | ---: |
| 32 / 32 | 0.779 s / 25.9 ms | 0.184 s / 12.6 ms |
| 128 / 32 | 0.759 s / 39.0 ms | 0.195 s / 25.9 ms |
| 512 / 32 | 0.899 s / 128.1 ms | 0.294 s / 96.2 ms |
| 128 / 64 | 1.544 s / 39.9 ms | 0.386 s / 25.7 ms |
| 128 / 256 | 6.034 s / 38.3 ms | 1.481 s / 25.6 ms |

Longer prompts raised observed TTFT. At a fixed prompt length, increasing the generation budget primarily increased total completion time. Median inter-token intervals across the three fixed-prompt settings were 22.7–23.6 ms in HF and 5.55–5.72 ms in compiled vLLM. These data describe the five tested cells. [HF shape panel](phase4/evidence/shape-hf/) · [Compiled shape panel](phase4/evidence/shape-vllm-compiled/)

## Prefix reuse

With four 512/32 requests and a fixed prime, the compiled cache-on arm reused **496 tokens per request** on the shared-prefix cell. The 504 common tokens contain 31 complete 16-token blocks. All 12 measured shared requests together reused 5,952 prompt tokens. Cache-off and cache-on unique controls had zero cached tokens. The prime is performed in all cells outside the measured window. Its duration is in every raw trial.

| Compiled vLLM prefix condition | Off wall / TTFT | On wall / TTFT |
| --- | ---: | ---: |
| Unique | 0.306 s / 99.8 ms | 0.313 s / 97.0 ms |
| Shared | 0.300 s / 100.5 ms | 0.221 s / 17.7 ms |

Native sampled active KV use peaked at 9.1% with the shared prefix cold and 2.9% with it reused. Allocation stayed roughly constant. The active fraction reflects blocks in use at step boundaries. It excludes the cost of the reserved pool and does not measure GPU memory saved by changing engine settings. This is a one-workload result with exact same-input cache arms. [Compiled cache-on data](phase4/evidence/prefix-vllm-compiled/)

## Slow first request

The historical eager run took 67.83 s for its first eight-token request. The separate Phase 4A diagnostic used the same prompt, one slot, a 128-token context limit and eager mode. CUDA initialization included a real Torch operation and synchronization before engine construction. The diagnostic measures the whole blocking generation call.

| Eager diagnostic | Python entry to ready | First eight tokens | Second request | Entry to durable result |
| --- | ---: | ---: | ---: | ---: |
| Lazy module loading, fresh cache namespace | 21.814 s | 69.141 s | 0.107 s | 91.080 s |
| Lazy module loading, new process with reused caches | 13.668 s | 0.192 s | 0.093 s | 13.974 s |
| Lazy module loading, fresh cache with profiler | 20.200 s | 53.793 s | 0.085 s | 75.187 s |

The slow first request reproduced with this workload. The fresh process completed Torch CUDA initialization in 0.912 s, then constructed its vLLM engine in 12.095 s. vLLM's eager profile and warmup ended before the 69.141 s request began. The CUDA driver cache went from zero files to three files totaling 35,706,834 bytes during the first request. The second request and the new-process repeat left that file-size inventory unchanged and generated the same eight token IDs. Triton and Inductor directories stayed empty throughout these eager runs. The measurements link the delay to first execution on a fresh cache namespace and make whole-device CUDA initialization an unlikely explanation. The driver may lazily load or compile individual modules long after the CUDA context is live. [Fresh lazy run](phase4/evidence/diag-lazy-cold/) · [Reused lazy run](phase4/evidence/diag-lazy-reuse/) · [NVIDIA CUDA lazy loading documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html)

The fresh `CUDA_MODULE_LOADING=EAGER` attempt reached `vllm.init_instrumentation_imports` at 12.40 s and timed out at 300 s without finishing that span. The span imports the startup instrumentation targets, including CUDA worker modules, before engine construction begins. The final board samples were about 802 MiB used and reported 0% utilization. This arm yielded no comparable request and cannot establish whether forcing eager module loading would move the 69 s delay into setup. [Timed-out EAGER-loading run](phase4/evidence/diag-module-eager/)

In the profiled run, two `_vllm_fa2_C::varlen_fwd` calls occupied 21.363 s and 32.098 s inside the CPU operator trace. Across 224 calls this operator accounted for 53.465 s, or 99.46% of profiled self CPU time. The same CUDA cache growth recurred. CUPTI failed with `CUPTI_ERROR_INVALID_DEVICE (2)`, so the trace contains host operator timings and no CUDA activity records. This localizes the observed wait to the first two slow calls inside Flash Attention's forward path without distinguishing module loading, driver JIT or a wait inside the operator. No native-Linux comparison was run, so the contribution of WSL remains unresolved. [Host profile and CUPTI receipt](phase4/evidence/diag-profile/)

The compiled shape process reused the original compiled engine settings and native caches. Its ready time dropped from 55.53 s to 22.16 s. The original ran 29 instrumented Inductor calls totaling 16.15 s. The reuse process ran zero of those calls and spent 0.90 s in 29 cache lookups. CUDA graph capture still took 1.25 s, compared with 1.59 s in the original. Its first 32-token request took 0.238 s, compared with 0.246 s in the original. Some startup scopes overlap and machine load can differ across runs. These journal spans provide direct cache-reuse evidence without assigning the entire ready-time difference to the compiler. [First compiled process](phase4/evidence/matched-vllm-compiled/) · [Compiled process reuse](phase4/evidence/shape-vllm-compiled/)

## Capacity boundaries

Both pinned Qwen3 models use 28 layers, eight KV heads and a head dimension of 128. An uncompressed KV token across all layers occupies `2 × 28 × 8 × 128 × bytes_per_element`, or 112 KiB at FP16/BF16 and 224 KiB at FP32. Eight 512/256 requests need at most 6,144 logical slots, before any block padding. The tested vLLM block size was 16 and this shape divides exactly. Some measured peak active fractions reflect one fewer cached token per sequence or allocator bookkeeping. The full vLLM pool is reserved independently of logical occupancy. HF allocates dynamic tensors and records the largest final live KV footprint in a work unit.

All five capacity configurations completed all three rungs, from 1×128/32 through 4×512/128 and 8×512/256, with two measured trials per rung. The VRAM columns cover the whole process. The KV measurements describe the largest rung.

| Eager capacity lane | vLLM memory fraction | KV at 8×512/256 | Board peak used | Board minimum free | Median output tokens/s |
| --- | ---: | --- | ---: | ---: | ---: |
| 0.6B HF FP16 | — | 0.655 GiB dynamic | 2,190 MiB | 5,721 MiB | 268 |
| 0.6B HF FP32 | — | 1.311 GiB dynamic | 5,560 MiB | 2,351 MiB | 130 |
| 0.6B vLLM FP16 | 0.48 | 2.608 GiB reserved, 25.18% active | 4,114 MiB | 3,797 MiB | 579 |
| 0.6B vLLM BF16 | 0.48 | 2.608 GiB reserved, 25.18% active | 4,114 MiB | 3,797 MiB | 476 |
| 1.7B vLLM FP16 | 0.64 | 1.745 GiB reserved, 37.65% active | 5,440 MiB | 2,471 MiB | 387 |

The two vLLM 0.6B precision controls had the same reserved pool and sampled board peaks. HF FP32 doubled the live KV footprint compared with HF FP16. The 0.6B compiled lane also completed 16 concurrent 128/64 requests and four 512/32 requests. The test matrix did not combine 16 concurrent requests with the largest context. At most 768 tokens per request and eight slots were exercised for 1.7B. One engine occupied the GPU at a time. [Raw capacity and length data](phase4/evidence/summary.jsonl)

The 1.7B snapshot was staged to ext4 in 29.86 s outside the engine run and its nine manifest files were verified again at startup. This lane followed the completed 0.6B baseline. vLLM loaded 3.215 GiB of 1.7B weights and reserved roughly 1.74 GiB of KV. At eight 512/256 requests the native active KV fraction peaked at 37.65%. A measured 2,471 MiB of minimum free board memory provided room for this exact configuration. The lab stopped at the declared cap. [Staging receipt](phase4/evidence/_stage-1.7b/) · [1.7B evidence](phase4/evidence/capacity-vllm-17b/)

## Local rollout infrastructure configuration

For local scheduler and collector infrastructure work, use the pinned 0.6B FP16 compiled engine as a long-lived process. Start at eight active slots, a 768-token context limit, a 2,048-token vLLM batched-token budget and the tested 0.48 memory fraction. The main matched arm was provisioned for 16 slots and exercised active widths of eight and 16. Keep the CUDA, Triton, Inductor and vLLM caches native to WSL2 and run a real warmup request before measured work. Allocate one engine at a time on this board. Use cache-on only for controlled shared-prefix workloads if cached-token telemetry confirms reuse.

Keep HF eager available for reference scoring and use a versioned, independently gated verification when adding behaviour-policy scores to a rollout backend. The fixed-length greedy workloads do not provide a sampled-policy comparison or optimizer evidence. Historical gates of 0.05 maximum and 0.02 mean absolute log-probability error per response still govern that qualification, and the existing BF16 NO-GO stands. [Phase 1B numerical findings](PHASE_01B_CUDA_REPORT.md) · [Phase 2A qualification](PHASE_02A_REPORT.md)

## Reproducing the lab

Run from the repository root inside Ubuntu WSL2, using the existing `$HOME/phase3-local-vllm-0110-cu128` tree. The wrapper checks ext4 paths, verifies model and runtime identity, and writes to `phase4a-runs/<run-id>` under that tree. The commands use the archived IDs. If those directories already exist, use new run IDs and pass the new paths explicitly to the summarizer. For the matching audit, alias those paths under their canonical names in a separate analysis directory. Use fresh cache namespaces for the cold arms. Launch one process at a time. Recorded launcher time totaled 21 minutes 10 seconds, including the 300-second diagnostic timeout.

```bash
p="$PWD/research/rollout-infra-v2/phase4"
r="$HOME/phase3-local-vllm-0110-cu128"
export LOCAL_LAB_CACHE=phase4a-reproduction

# If the pinned 1.7B snapshot was staged only on Windows, set SOURCE_17B to that snapshot first.
# python3 -B "$p/../phase3/startup_diagnostic.py" stage --checkpoint 1.7b --model "$SOURCE_17B" --destination "$r/qwen3-1.7b" --out "$r/logs/phase4-stage-1.7b"

bash "$p/run_local_lab.sh" matched-hf --backend hf --suite matched
bash "$p/run_local_lab.sh" matched-vllm-eager --backend vllm --suite matched
bash "$p/run_local_lab.sh" matched-vllm-compiled --backend vllm --mode compiled --suite matched
bash "$p/run_local_lab.sh" prefix-vllm-compiled --backend vllm --mode compiled --suite prefix --cache
bash "$p/run_local_lab.sh" matched-hf-admission --backend hf --suite admission

bash "$p/run_local_lab.sh" capacity-hf-fp32 --backend hf --suite capacity --dtype float32 --max-width 8 --repeats 2
bash "$p/run_local_lab.sh" capacity-vllm-bf16 --backend vllm --suite capacity --dtype bfloat16 --max-width 8 --repeats 2
LOCAL_LAB_CHECKPOINT=1.7b bash "$p/run_local_lab.sh" capacity-vllm-17b --backend vllm --suite capacity --max-width 8 --memory-fraction 0.64 --repeats 2

diag=(--backend vllm --suite diagnostic --context 128 --batched-tokens 128 --max-width 1 --memory-fraction 0.55)
export LOCAL_LAB_SECONDS=300
LOCAL_LAB_CACHE=diag-reproduction-lazy bash "$p/run_local_lab.sh" diag-lazy-cold "${diag[@]}"
LOCAL_LAB_CACHE=diag-reproduction-lazy bash "$p/run_local_lab.sh" diag-lazy-reuse "${diag[@]}"
CUDA_MODULE_LOADING=EAGER LOCAL_LAB_CACHE=diag-reproduction-eager bash "$p/run_local_lab.sh" diag-module-eager "${diag[@]}"
LOCAL_LAB_CACHE=diag-reproduction-profile bash "$p/run_local_lab.sh" diag-profile "${diag[@]}" --profile
unset LOCAL_LAB_SECONDS

bash "$p/run_local_lab.sh" shape-hf --backend hf --suite shape
bash "$p/run_local_lab.sh" shape-vllm-compiled --backend vllm --mode compiled --suite shape
bash "$p/run_local_lab.sh" capacity-vllm-fp16 --backend vllm --suite capacity --max-width 8 --repeats 2
bash "$p/run_local_lab.sh" capacity-hf-fp16 --backend hf --suite capacity --max-width 8 --repeats 2

"$r/venv/bin/python" -B "$p/summarize_lab.py" "$r"/phase4a-runs/* > "$r/phase4a-summary.jsonl"
"$r/venv/bin/python" -B "$p/summarize_lab.py" --audit "$r"/phase4a-runs/* > "$r/phase4a-audit.json"
(cd "$p" && bash -n run_local_lab.sh && "$r/venv/bin/python" -B -m unittest -q test_lab)
```

Raw evidence includes 16 launch receipts and 1,219 workload request records. The final audit verified request lengths and delivery counts, exact prompt matching and recorded admission headroom. Large logs are archived with lossless gzip. The original HF admission pilot remains in the archive. The final CLI preflight enforces the tested 1.7B envelope before CUDA startup. The nine Phase 4A CPU tests and 25 existing Phase 3 CPU tests passed in the isolated WSL2 Python environment. The Bash launcher passed syntax checking. [Raw evidence](phase4/evidence/)
