# Phase 9B — Paged KV memory: architecture review

The sources are the same pinned revisions as Phase 9A ([`phase9a/ARCHITECTURE_REVIEW.md`](../phase9a/ARCHITECTURE_REVIEW.md)):
- **vLLM 0.11.0**, the local wheel (`gf71952c1c`);
- **SGLang v1.0.0**, commit `168f85b3a1d85935da845cef2dd7fdd777329db1`.

Phase 9A already pinned `block_pool.py`, `kv_cache_manager.py` and `scheduler.py`. The additional files read for 9B are:

| File | SHA-256 |
| --- | --- |
| vLLM `v1/core/kv_cache_utils.py` | `0824beae09a3a8faeb54e8e0605d1661045e34a33a2026de537e6849a4c78ee4` |
| vLLM `v1/core/single_type_kv_cache_manager.py` | `90c94e5b7555af87cd6080b314e9fc272dd9f9749f84bcbf6a1d7d6d718b4c41` |
| vLLM `v1/core/kv_cache_coordinator.py` | `19285af400c0525b0855388a7a635111ec01bf728acaba9b72fbd793ed38b2dc` |
| vLLM `v1/worker/block_table.py` | `96b50fed617bad83975b1d7aa9e1163117190f150f11987bcb94854d9cbb89a4` |
| vLLM `v1/attention/backends/flash_attn.py` | `109910d63200b9e2f82af13dbf1ddff7a21d3b08d7792911c89646b243b14493` |
| vLLM `_custom_ops.py` | `8ce080429d7f1cd30d55b590e3ba5bb7ed6421c0fbf6668bcd45114e3d3f0e9f` |
| vLLM `attention/ops/paged_attn.py` | `3f4e2e81869a997268c88bb2a188478b4ad9c268cea82f5adeda00521cf7e94c` |
| SGLang `mem_cache/memory_pool.py` | `aea935b46c5a7f93954203b1ca7d82cd7c779ddb44793436df1ba4d10a1149f4` |
| SGLang `mem_cache/allocator/token.py` | `ee09d0021b69b111e3262811e2fdaf2f495ecfc2cf6ed142070a7f7e95a030ec` |
| SGLang `mem_cache/allocator/paged.py` | `2f9a8d713aa3397290cf8ee7aaa7bc658d9a607dc461a838a8ce2ecb3a8ee5bc` |
| SGLang `managers/schedule_batch.py` | `3e5c8578318fcf6612058653566f527b797c9324f029e5adf9f4be76b58cff58` |

## 1. vLLM: block allocation and block tables

### Blocks and the free queue

Each KV block is a `KVCacheBlock` object (`kv_cache_utils.py`) carrying:
- an id;
- a **reference count**;
- an optional **block hash**, used by prefix caching.

`BlockPool` (`block_pool.py:118`) owns all blocks. Free blocks sit in `FreeKVCacheBlockQueue` (`kv_cache_utils.py:216`), a doubly linked list that supports O(1) removal from the middle.

The queue's order is an **eviction order**: least recently used first, and within one request, tail blocks first. This is because a freed block keeps its hash and stays reusable by prefix caching until it is handed out again.

Block 0 is reserved as a `null_block` (`block_pool.py:157`).

**Allocation and freeing:**

| Operation | What it does |
| --- | --- |
| `get_new_blocks` (`:257`) | Pops from the head (evicting any cached hash) and sets `ref_cnt = 1` |
| `free_blocks` (`:338`) | Decrements reference counts and appends blocks that reach 0 back to the queue |
| `touch` (`:322`) | Increments the counts of shared prefix blocks |

### How many blocks a step needs

`KVCacheManager.allocate_slots` (`kv_cache_manager.py`, about `:250–273`):
1. Computes the tokens that need a slot: computed + new + lookahead, capped at the model length.
2. Asks the per-type manager for `cdiv(num_tokens, block_size)` minus the blocks already owned (`single_type_kv_cache_manager.py:59–76`).
3. **Returns `None` if that exceeds the free blocks.**

Allocation is **on demand**: a request owns only the blocks its tokens so far need, never its worst case.

### What happens when allocation fails

`None` makes the scheduler **preempt** (`scheduler.py:255–282`):
- **Victim:** the most recently added running request (`running.pop()`), or the lowest-priority request under the priority policy.
- **Freed:** all its blocks.
- **Reset:** `num_computed_tokens = 0`, so its whole context is **recomputed** when it is rescheduled.
- **Requeued:** at the front of the waiting queue.

This repeats until the allocation fits, or until the requester itself is the victim.

### Block tables in the worker

`BlockTable` (`block_table.py:16`) keeps one row of block ids per request. `compute_slot_mapping` (`:76`) turns each token position into a physical slot, `block_id × block_size + offset`.

New K/V are written straight into those slots: `reshape_and_cache_flash`, called from `flash_attn.py:498`.

## 2. vLLM: PagedAttention and block-table-aware kernels

**Read in place, no gather.** Attention reads K/V **in place through the block table**:
- The V1 FlashAttention backend calls `flash_attn_varlen_func(..., block_table=..., seqused_k=seq_lens)` (`flash_attn.py:518–539`).
- The kernel walks each request's block list and reads only that request's `seq_len` tokens.
- **No contiguous copy is made**, and no request pays for another request's longer context.

**The original kernels.** The original PagedAttention kernels (`paged_attention_v1` and `paged_attention_v2`, `_custom_ops.py:39`, `:68`, wrapped by `attention/ops/paged_attn.py`) take the same inputs: `block_tables` and `seq_lens`. They are custom CUDA kernels compiled into the wheel.

**What the kernel buys.** The block table is what makes paged memory *free* at attention time: gathering is folded into the kernel's memory reads.

## 3. SGLang: token-pool allocation and retraction

### Two-level indirection

| Level | Structure | What it maps |
| --- | --- | --- |
| Request | `ReqToTokenPool` (`memory_pool.py:382`): a `req_to_token[size + 1, max_context_len]` table and a `free_slots` list | Each request's positions to KV indices |
| Token | `TokenToKVPoolAllocator` (`allocator/token.py:28`), page size 1 | KV indices are token ids |

**The page-size-1 allocator.** `free_pages` is a tensor of token indices:
- `alloc(n)` slices off the first `n` (`:54–62`);
- `free` concatenates indices back (`:65–73`), with lazy sorting.

**The paged allocator.** `allocator/paged.py` generalizes to pages larger than 1 token. `alloc_extend` and `alloc_decode` align new tokens to partially filled last pages and take new pages only at page boundaries (`:37–118`).

**Storage.** KV buffers are per layer (`MHATokenToKVPool`, `:2285`), written by `set_kv_buffer`. The attention backends (FlashInfer, Triton, FA3) read them through the index table: **native, index-aware kernels**.

### Retraction

`retract_decode` (`schedule_batch.py:2947`) orders running requests by `_get_decode_retraction_order` (`:3044`):
- by (output length, −input length) by default, or by priority;
- it retracts from the least-preferred end until memory suffices;
- **it always keeps at least one request** (`:2960`), which guarantees progress.

Retracted requests return to the queue and are recomputed later, or offloaded in some modes. The scheduler then raises `new_token_ratio` (Phase 9A review, §4).

## 4. Admission, reservation, preemption, recomputation

| Approach | Admission | When memory runs out | Cost |
| --- | --- | --- | --- |
| **Reservation** (Orca; Phase 9A slots; 9B "reservation") | Only if prompt + cap fits | Never runs out | Reserved, unused memory |
| **Optimistic + preemption by recompute** (vLLM; 9B "optimistic") | If the prompt (plus a watermark) fits | Evict a request, free its blocks, recompute its context later | Recompute prefill; repeated work under pressure |
| **Estimated reservation + retraction** (SGLang) | Against a learned output-length ratio | Retract, then raise the ratio | Adaptive; occasional retraction |

**The recompute contract.** A recomputed request must continue *exactly* where it stopped:
- the same emitted tokens, none duplicated or lost;
- the same random stream.

Engines keep sampler state per request. In this project the sampler is one `torch.Generator` per request, so its state must be saved at preemption and restored at resumption.

## 5. Four things that are often conflated

| # | Technique | What it is | What it is *not* | In Phase 9B |
| --- | --- | --- | --- | --- |
| 1 | **Paged KV memory allocation** | A pool of fixed-size blocks, a free list, per-request block tables, allocation on demand or by reservation | It does not by itself change attention cost | **Implemented** (the block allocator) |
| 2 | **Gather-based attention over paged storage** | Each step copies (`index_select`) every row's blocks into a contiguous `[w, H, T, D]` tensor, then runs ordinary SDPA under a mask | **Not zero-copy.** It materializes a tensor proportional to width × the longest live row, still pads every row to that row, and adds gather traffic and a temporary workspace | **Implemented** as arm A1. Its costs are measured, not assumed away |
| 3 | **Native block-table-aware attention** (PagedAttention v1/v2, FlashAttention varlen with `block_table`, FlashInfer) | Reads K/V in place through the block table, per request's own length | Requires a custom kernel | **Not implemented.** Justified only if A1's gather dominates (§7 of the report) |
| 4 | **Prefix caching** | Content-addressed sharing of full blocks (hash or radix tree) across requests, with reference counts | Not required for paging, and paging is not prefix caching | **Not implemented** (excluded) |

**Implementing paged allocation does not implement PagedAttention.** Phase 9B builds #1 and #2. Any benefit it finds comes from **capacity**: more requests fit in the same KV memory. It does not come from faster attention.
