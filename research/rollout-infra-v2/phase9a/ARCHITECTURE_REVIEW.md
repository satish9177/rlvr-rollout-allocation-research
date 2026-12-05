# Phase 9A — Production inference scheduling: architecture review

This review covers how production engines schedule LLM inference: why they decide what they decide, not their APIs.

## Pinned sources

| Source | Revision | How it was read |
| --- | --- | --- |
| vLLM | **0.11.0**, PyPI wheel in the local venv (`_version.py`: `0.11.0`, commit id `gf71952c1c`) | Installed source files, read in place |
| SGLang | **v1.0.0**, commit `168f85b3a1d85935da845cef2dd7fdd777329db1` | Files fetched read-only from GitHub at that commit |
| Orca | Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022 | Paper only; no public source |
| Transformers | 4.57.1 (local) | `cache_utils.StaticLayer`, `masking_utils`, `integrations/sdpa_attention` (the prototype's substrate) |

**vLLM file SHA-256:**

| File | SHA-256 |
| --- | --- |
| `v1/core/sched/scheduler.py` | `357ac414a5b5da8c3423984dd1fdde860584a0d417c30ac2ee25874ea9e5a04c` |
| `v1/core/sched/async_scheduler.py` | `f982d4add72c8b695003a2a7721c531f9d4381ee82129a148a5e440ab27896d7` |
| `v1/core/sched/request_queue.py` | `73f7e18902fea1e38f540a11fe8289a691364e3311a2c69b5030506607db6c8e` |
| `v1/core/kv_cache_manager.py` | `f02d1d095365b83c5fcb9eff14ac887f35234495b8718f24718a218244dd5590` |
| `v1/core/block_pool.py` | `8cd4b2fe35a26dcf8aa7d8e8ec16922b7cd3e67e02c800026902dad9b1274368` |
| `v1/worker/gpu_model_runner.py` | `ea6b7bfe4082349e80042df4801c7ef9e18c80d1c3879eeb6ac6e9c476303574` |
| `config/scheduler.py` | `18b61535778e88eb03d4df22a4647a9101fd013e466dda594c197c618ea5b74d` |
| `config/compilation.py` | `79b8d3939cbac63bbcabcffb2553fe0e8aaed4e5e827ecb74742495a630c0c75` |

**SGLang file SHA-256** (as fetched):

| File | SHA-256 |
| --- | --- |
| `managers/scheduler.py` | `d7e82ea07e4a9a3c93ff8add1d3abdbedf59c7f437027696c3ec4c411d04b21b` |
| `managers/schedule_policy.py` | `749e44935560f934d47ef93b9c67f99e1243af4424e656d7851e8fc8597ec305` |
| `managers/schedule_batch.py` | `3e5c8578318fcf6612058653566f527b797c9324f029e5adf9f4be76b58cff58` |
| `mem_cache/radix_cache.py` | `221c4fec25357dc351acd9c73f1f26229432110c4f8eaaf82b6c69a99973997b` |
| `model_executor/runner/decode_cuda_graph_runner.py` | `d8203b8dc9106e165175ffc9acc985ec684af83f9a361a222ba2044c89089d75` |

Line references below are to these revisions.

## 1. The problem every scheduler solves

The decode step is the regime where batching pays.
- At small batch, an autoregressive decode step is bound by memory and kernel launches, not by FLOPs. It reads every weight once whatever the batch width.
- Phase 8A measured this directly on this GPU: about 1,700 kernel launches per step, with the GPU idle about half the step.
- So adding a request to a running decode step costs much less than running it alone.

**Request-level ("static") batching wastes that capacity in two ways:**
1. **Batch-tail waste.** A batch runs until its longest request finishes, and finished rows either keep computing as padding or leave the batch narrower and narrower.
2. **Head-of-line blocking.** A request that arrives during a batch waits for the whole batch to drain before it can even prefill.

Everything below is a different answer to the same three questions:

| Question | What it asks |
| --- | --- |
| Admission | When may a new request join? |
| Memory | How much KV memory does it get, and what happens when memory runs out? |
| Prefill vs decode | How is a long prompt's prefill shared with the decode steps of running requests? |

## 2. Orca (OSDI 2022): iteration-level scheduling

Orca introduced the two ideas production engines still use.

**Iteration-level scheduling.**
- The engine returns to the scheduler after every model iteration, not after every request batch.
- Finished requests leave and queued requests join at iteration boundaries.
- This removes both static-batching wastes.

**Selective batching.** Requests in one iteration have different lengths, and some are prefilling while others decode.
- Orca batches the non-attention operators (QKV projection, MLP, LayerNorm) over the *flattened* tokens of all requests, which are shape-independent per token.
- It splits the batch only for attention, which needs each request's own history.
- This is what makes mixing prefill and decode tokens in one iteration possible.

**Memory.** Orca reserves KV slots for a request's *maximum* length at admission, and admits FCFS only while reserved slots fit. No request ever runs out of KV memory mid-generation. The price is reserving memory that most requests never use: the fragmentation paged attention later removed.

**What the Phase 9A prototype takes and leaves.** It is Orca-like in scheduling (iteration-level admission, FCFS, max-length reservation). It is simpler in execution:
- attention is padded and masked per row, not selective batching;
- prefills run as separate B = 1 iterations, not mixed with decode tokens.

## 3. vLLM 0.11.0 (V1 engine)

### One token budget, no prefill/decode phases

`Scheduler.schedule` (`scheduler.py:179`) does not distinguish a prefill phase from a decode phase. Its design note says each request carries:
- `num_computed_tokens`, the KV it already has;
- a target of prompt plus output plus speculative tokens.

Each step hands out tokens so requests catch up to their targets. One rule therefore covers decoding (1 token), prefilling (many tokens), chunked prefill (part of a prompt), prefix-cache hits (the computed count starts above zero) and speculative decoding.

**Order of service:**
1. **Running requests first** (`:208`). Each gets `min(needed, token_budget)` tokens. A long prefill is cut at `long_prefill_token_threshold` (`:216–219`). The budget is `max_num_batched_tokens`.
2. **Waiting requests next**, only if no preemption happened this step (`:334–336`). The queue is FCFS, or by priority (`request_queue.py`). Admission stops at `max_num_seqs` running requests (`:337`). Without chunked prefill, a prompt that exceeds the remaining budget is skipped for this step (`:431–435`).

Decode latency is therefore protected by construction:
- running requests are served before new prefills consume the budget;
- chunked prefill caps how much prefill one step may carry.

### Optimistic, paged memory with preemption

**Allocation.**
- KV memory is a pool of fixed-size blocks (`block_pool.py`).
- `KVCacheManager.allocate_slots` (`kv_cache_manager.py`) allocates only the blocks the *scheduled* tokens need, not the maximum length.

**Preemption.** When allocation fails for a running request, the scheduler preempts (`scheduler.py:255–282`):
- the request chosen is the lowest-priority one, or the most recently added running request under FCFS (`self.running.pop()`);
- its blocks are freed and `num_computed_tokens` is set to 0;
- it is put back at the *front* of the waiting queue.

That is preemption by **recomputation**: the KV is rebuilt later from the tokens. Memory is optimistic (no reservation for unseen output), and correctness is kept by evicting and recomputing.

**Prefix caching.** `get_computed_blocks` (`kv_cache_manager.py:154`) looks up the longest cached prefix by block hashes before allocating. A shared prefix (a system prompt, a few-shot header) costs no prefill and no extra memory.

### Execution: flattened tokens, block tables

`GPUModelRunner._prepare_inputs` (`gpu_model_runner.py:923`) packs every scheduled token of every request into one flat batch:
- `query_start_loc` holds the cumulative per-request token offsets (`:1039–1040`);
- `slot_mapping` and the block table map each token's KV to its block (`:1033–1035`, `:664`).

The attention backend reads KV through the block table with a variable-length kernel. This is Orca's selective batching on top of paged memory: no row is padded and no KV is ever moved.

### CUDA graphs

`cudagraph_mode` defaults to **`FULL_AND_PIECEWISE`** in V1 (`compilation.py:225–248`).

| Batch type | Graph |
| --- | --- |
| Uniform decode (every request schedules exactly one token, `gpu_model_runner.py:1050`) | One full CUDA graph |
| Mixed prefill/decode | Piecewise graphs around eager attention |

The token count is padded to the nearest captured size (`pad_for_cudagraph`, `config/__init__.py:240`; `_get_num_input_tokens`, `gpu_model_runner.py:1927`).

Continuous batching and graphs are compatible because graphs are captured per *batch size bucket*, not per request mix, and attention metadata lives in static buffers. This is the same width-bucket idea as our Phase 8B decoder.

### Overlap

`AsyncScheduler` (`async_scheduler.py`) adds output placeholders, so the next step can be scheduled while the current step's tokens are not yet known. That hides CPU scheduling time behind the GPU.

## 4. SGLang v1.0.0

### Event loop: prefill and decode alternate

`event_loop_normal` (`scheduler.py:2190`) runs ingest → `get_next_batch_to_run` → `run_batch` → process results, once per iteration. `event_loop_overlap` (`:2225`) pipelines the CPU result processing of batch N with GPU execution of batch N+1.

`get_next_batch_to_run` (`:4316`):
1. Merges the previous prefill batch into the running decode batch.
2. Asks `get_new_batch_prefill` for a new prefill batch.
3. **If there is one, runs it first.** Otherwise it runs one decode step of the running batch (`update_running_batch`).

So by default an iteration is either a prefill batch or a decode batch.
- This favors time to first token.
- Mixing them is opt-in (`enable_mixed_chunk`, `:1466`), and long prompts are split by chunked prefill (`chunked_req`).

### Admission with a predicted future: `new_token_ratio`

`PrefillAdder` (`schedule_policy.py:876`) admits waiting requests against several budgets:
- the input tokens of this prefill batch (`rem_input_tokens`);
- the chunk size (`rem_chunk_tokens`);
- the total KV still free (`rem_total_tokens`).

**Future decode tokens of running requests are reserved, but only as an estimate** (`:1043–1050`): remaining `max_new_tokens`, clipped at `CLIP_MAX_NEW_TOKENS`, times `new_token_ratio`. The ratio is 1.0 when a request ignores EOS, because then its length is certain.

When decode later runs out of KV memory, `retract_decode` (`scheduler.py:5195`) does two things:
- moves requests back to the queue;
- *raises* the ratio, which then decays step by step (`decay_step`, `:5239`).

This is a feedback controller over how optimistic admission is. It sits between Orca's worst-case reservation and vLLM's no-reservation-plus-preemption.

### Memory and prefix sharing

**Memory.** KV lives in a token-granular pool: `req_to_token` maps each request's positions to pool indices (`schedule_batch.py`). It is paged with page size 1 by default, so nothing is reserved per request beyond its tokens.

**Prefix sharing.** `RadixCache` (`radix_cache.py`) stores cached prefixes in a radix tree. The default cache-aware policy is **LPM**, longest prefix match (`schedule_policy.py:172–176`): it orders the waiting queue to maximize prefix reuse, falling back to FCFS when the queue is too long.

### CUDA graphs

`decode_cuda_graph_runner.py` does the following:
- captures decode for a list of batch sizes (`capture_bs`, `:431`);
- pads a real batch to the next captured size (`raw_bs` vs `bs`, `:188–230`);
- runs eager when padding is disabled or the batch is too large.

Prefill graphs are a separate runner (`runner/prefill_cuda_graph_runner.py`).

## 5. What is and is not "continuous batching"

| Technique | What it changes | Without the others |
| --- | --- | --- |
| **Continuous batching** (iteration-level scheduling) | *When* requests join and leave: every iteration | Works with contiguous per-request KV slots (Orca; this prototype). Needs a way to give a joining request KV space and to remove a leaving one. |
| **Paged attention** (PagedAttention, block or token pools) | *Where* KV lives: non-contiguous blocks through a block table | Removes max-length reservation (internal fragmentation) and all KV copying on join/leave. Requires an attention kernel that reads through block tables. |
| **Prefix caching** (hashed blocks, radix tree) | *Whether* a prompt prefix is recomputed | Needs content-addressed KV storage. Naturally built on paging, because shared blocks are reference-counted rather than copied. |
| **Chunked prefill** | *How much* prefill one iteration carries | Bounds the latency spike a long prompt imposes on running decoders. Needs mixed prefill/decode iterations (selective batching or varlen attention). |
| **Speculative decoding** | *How many tokens* one model step can emit (draft, then verify) | Orthogonal to scheduling. Changes per-step token counts, and therefore the token-budget arithmetic and graph shapes. |

## 6. How the pieces interact

**Prefill vs decode.** Every admitted prompt must be prefilled before its first token, and that prefill occupies the GPU while running requests wait.

| Policy | Effect |
| --- | --- |
| Prefill-first (SGLang default; this prototype) | Minimizes time to first token, but every admission adds a stall to every running request's inter-token latency |
| Running-first with a token budget and chunking (vLLM V1) | Bounds the stall, at some cost in time to first token |

**Admission vs KV memory:**

| Strategy | Used by | Cost |
| --- | --- | --- |
| Worst-case reservation | Orca, this prototype | Wastes memory, never preempts |
| Optimistic allocation + preemption by recompute | vLLM | Uses memory fully, pays recompute under pressure |
| Estimated reservation + retraction with a learned ratio | SGLang | Adapts optimism to observed output lengths |

**KV layout vs join/leave cost.** With contiguous per-request KV, keeping the batch dense when a request leaves means moving KV (this prototype's swap-remove). Masking a hole instead wastes computation on an empty row. Paging makes join and leave pure metadata updates.

**CUDA graphs vs dynamic batches.** Graphs need fixed shapes and addresses. Engines therefore:
- capture per batch-size bucket and pad up to it;
- keep attention metadata (block tables, sequence lengths) in static buffers;
- leave ragged or mixed batches piecewise or eager.

Phase 8B's decoder applied the same bucket-and-pad idea to fixed shared-prompt groups. A continuous-batching graph path would additionally need per-row positions and masks in static buffers, plus a static block table.
