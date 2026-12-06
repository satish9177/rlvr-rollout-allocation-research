# Phase 9E architecture review — block-table-aware decode attention

**Scope:** Stage 2 of Phase 9E. Production sources were read to design K1; none is copied.
- K1 (`varlen.py`) is a minimal, correctness-first kernel written for this repository.
- It omits everything below that the experiment does not need: split-KV, CUDA graphs, logit caps, sinks, FP8, MLA, speculative decoding, prefill / mixed batches.

## 1. Pinned sources

| Source | Revision | Files (SHA-256) | How obtained |
| --- | --- | --- | --- |
| vLLM | 0.11.0 (the local wheel already used since Phase 3) | `vllm/attention/ops/triton_decode_attention.py` `8bc1fe6d…d208a`; `vllm/attention/ops/triton_unified_attention.py` `d1657e34…cf28f`; `vllm/attention/ops/paged_attn.py` `3f4e2e81…7e94c`; `vllm/v1/attention/backends/triton_attn.py` `c58ace79…e515d`; `vllm/attention/ops/triton_reshape_and_cache_flash.py` `e6c3c509…9a087` | Read in place (site-packages) |
| SGLang | v1.0.0 commit `168f85b3a1d85935da845cef2dd7fdd777329db1` (the Phase 9A pin) | `python/sglang/kernels/ops/attention/decode_attention.py` `b089fe69…a368`; `python/sglang/srt/layers/attention/triton_backend.py` `ad74ac83…5f4d` | Fetched read-only from raw.githubusercontent.com at that commit |
| Triton | v3.4.0 (tag `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`); installed 3.4.0 | `python/tutorials/06-fused-attention.py` `5f312a05…b6a7`; installed `triton/language/core.py` (the `tl.dot` precision contract) | Tutorial fetched read-only at the tag |
| Transformers | 4.57.1 (installed) | `integrations/sdpa_attention.py` `dc5abe49…a013`; `models/qwen3/modeling_qwen3.py` `4b95c371…305b`; `masking_utils.py` `7a963fee…78a6a` | Read in place |
| PyTorch | 2.8.0+cu128 (installed) | `torch/nested/_internal/sdpa.py` `e6545f4a…0e53` (jagged SDPA backend selection) | Read in place and probed |

Full hashes are in `ARCHITECTURE_SOURCES.json`.

## 2. Logical and physical KV positions

**This repository (Phase 9B allocator):**
- A request's KV occupies logical positions 0 … L−1.
- Logical position p lives in physical page `table[r][p // 16]` at offset `p % 16` of the pool `[256 pages, 16, Hkv, D]`, i.e. flat slot `page·16 + offset`.
- Pages are allocated in any order and never relocated (B6). A request's pages are therefore arbitrary and non-contiguous, and a freed page keeps stale data until it is reused.

**vLLM** (`triton_unified_attention`, FlashAttention layout `[num_blocks, block_size, kv_heads, head_size]`):
- Same mapping: `physical_block_idx = block_tables[seq, seq_offset // BLOCK_SIZE]`, and the offset within the block is `seq_offset % BLOCK_SIZE`.
- The kernel computes one physical block index per position lane (`TILE_SIZE` positions per iteration, which may span several blocks).

**SGLang** (`decode_attention`):
- Token-level indirection: `kv_indptr` (CSR row starts) and `kv_indices` list the physical *token* slot of every logical position. That is page size 1, or page-aware address math when `PAGE_SIZE > 1`.
- Each lane loads its own slot.

**K1:** the iteration tile equals the page (16 positions). Each iteration loads **one** scalar page number and reads that page's 16 × D slice for one KV head; the offset is the lane index.

## 3. Query-head to KV-head mapping (GQA)

**Shape:** Qwen3-0.6B has 16 query heads and 8 KV heads (group G = 2), head_dim 128. Transformers' `repeat_kv` defines the mapping `kv_head = q_head // G`.

**A1** (Phase 9B, via `sdpa_attention_forward`):
- Passes a 4-D mask, so `use_gqa_in_sdpa` is false (it requires `attention_mask is None`).
- KV is therefore **physically repeated** to 16 heads (`expand` + `reshape` copy) before masked SDPA.

**vLLM's "normal" decode kernel:**
- One program per (batch, query head); `cur_kv_head = cur_head // kv_group_num`.
- Each KV page is read once per query head, G times per KV head.

**vLLM / SGLang "grouped" kernels:**
- One program per (batch, KV-head tile) with `BLOCK_H = 16` query rows, padded when G < 16, and `tl.dot`.
- vLLM unified attention packs `num_queries_per_kv` heads × query positions into `BLOCK_M` rows per KV head.

**K1:**
- One program per (row, KV head) loads exactly the G = 2 query heads of that KV head (`heads = kv_head·G + arange(G)`).
- Each KV page slice is read once per KV head and never repeated.

## 4. Memory access and coalescing

**Pool layout** `[page, offset, kv_head, D]` (FP32):
- For a fixed (page, kv_head), each of the 16 positions is a contiguous 512-byte row of 128 floats.
- Consecutive positions are `Hkv·D·4 = 4 KiB` apart.
- K1 loads `[16, 128]` tiles with the D axis contiguous across lanes (coalesced 16-byte vectors); vLLM's FlashAttention layout behaves the same way.

**A1 per layer:**
1. `index_select` copies `[w, blocks(T_max), 16, Hkv, D]` for **all heads and all rows up to the longest row**.
2. SDPA reads that copy again after `repeat_kv` has written a G× expanded copy.
3. The mask tensor `[w, 1, 1, T_max]` is applied.

**Traffic:** about (gather read + gather write + repeat write + SDPA read) ∝ `w · T_max · Hkv · D`, plus the repeat factor.
- K1 reads `Σ_r L_r · Hkv · D` once, per KV head and never per query head.
- On the recorded Phase 9C C0 decode steps `w·T_max / ΣL` is **1.64** (bursty) and **1.62** (steady_4), and 1.02 on pressure (`shapes.json`).

**Launches per layer:**
- A1: two `index_select`, views, two `repeat_kv` copies, mask handling, SDPA.
- K1: one kernel.

On this host-launch-bound eager path (Phase 8A: about 1,700 launches and 21 ms of host dispatch per forward), fewer launches can matter as much as bytes.

## 5. Online softmax

**Recurrence** for each query head over tiles j: `m_j = max(m_{j−1}, max s_j)`, `α = exp(m_{j−1} − m_j)`, `l_j = α·l_{j−1} + Σ exp(s_j − m_j)`, `acc_j = α·acc_{j−1} + Σ exp(s_j − m_j)·v_j`; the output is `acc / l`.

**K1:** m starts at −∞; the first tile always contains a valid position, so `α = exp(−∞) = 0` is exact.

**vLLM / SGLang decode** write per-split partial results `(acc/l, m + log l)` for a second reduction kernel (split-KV). K1 does not split.

**The Triton tutorial:**
- folds `log2 e` into the scale and uses `exp2`;
- K1 uses `tl.exp` in FP32, which the compiler lowers to `ex2.approx` with the same folding.

**Differences from SDPA are reduction-order effects:**
- an order-of-ulp difference per term;
- bounded by the frozen per-(row, head) gate, measured against an FP64 oracle that uses an ordinary two-pass softmax.

## 6. Masking partial blocks

**K1:** loops `ceil(L / 16)` pages.
- In the last page, lanes with `16·b + t ≥ L` are masked in the load (`other = 0`, so memory is never touched) and set to −∞ before the max.
- A tile with no valid position cannot occur.
- So stale data, future positions and poison (1e3, NaN, inf) in unread lanes cannot reach the output. This is tested bitwise on CPU and GPU.

**vLLM unified:** masks with `seq_offset < context_len + query_pos + 1` (causal plus bounds).

**SGLang:** masks with `offs_n < split_kv_end`.

**A1:** reads every gathered position (including stale ones up to `T_max`) and relies on the mask after the scores. Masked lanes multiply by exactly zero probability, so 1e3 poison is harmless, but NaN or inf poison would propagate (`0 · NaN`). A1 is therefore poisoned only with 1e3, as in Phase 9B.

## 7. Why direct block-table access differs from gather-based attention

| | A1 (gather) | K1 (block table) |
| --- | --- | --- |
| Positions attended per row | `T_max` (padded to the longest row) | the row's own `L_r` |
| Materialized copies | gathered window + repeated heads | none |
| KV read per KV head | G times (after repetition) | once |
| Mask tensor | `[w, 1, 1, T_max]` | none (lengths only) |
| Launches per layer | several | one |
| Metadata per step | padded table, slots, mask | per-row table (int32), slots, lengths |
| Reads of positions ≥ L | yes (masked after scoring) | never |

The cache write is the same two statements in both (`flat[slots] = new K/V`). Phase 9E changes only what is read and how.

## 8. Precision: TF32 must be excluded explicitly

- Triton 3.4's `tl.dot` defaults to **TF32** for FP32 inputs on tensor-core GPUs (`input_precision` default `"tf32"`, `triton/language/core.py`).
- vLLM's grouped and unified kernels and SGLang's grouped kernel call `tl.dot` with no precision argument, so on FP32 inputs they would compute with a 10-bit mantissa.
- vLLM's and SGLang's non-grouped decode kernels use elementwise products (`tl.sum(q[None, :] * k, 1)`).

**K1 uses no `tl.dot`.** Scores and the weighted sum are elementwise FP32 multiplies and `tl.sum`. The compiled PTX is checked for `mma` and `tf32` instructions (`varlen.ptx_report`), and the numbers are in the checkpoint-1 development evidence. PyTorch's TF32 switches are off in every Phase 9E process.

## 9. PyTorch jagged (nested) SDPA — K0

`torch.nested.nested_tensor_from_jagged` builds `[rows, j, H, D]` tensors with a ragged sequence dimension, transposed to `[rows, H, j, D]`. Backend selection is in `torch/nested/_internal/sdpa.py`:
- flash requires FP16/BF16;
- efficient and math are candidates for FP32.

**CPU (installed torch 2.8):**
- `enable_gqa=True` fails: `RuntimeError: matmul: For nested tensors, batch dimensions must have the same sizes, no broadcasting is currently performed`.
- With KV heads repeated (16 heads), jagged SDPA runs and passes the oracle gate.

**GPU (RTX 5050, FP32):** see the checkpoint-1 development evidence (`k0` section) and the checkpoint-1 summary. K0 is never forced to work with a different precision or package.

## 10. What K1 deliberately is not

- No split-KV.
- No autotuning (frozen launch: grid `(rows, kv_heads)`, `num_warps = 4`, `num_stages = 1`).
- No CUDA graphs.
- No fusion of the cache write, projections, RoPE or output projection.
- No query length > 1; no mixed prefill/decode.
- FP32 only.
- Power-of-two head_dim and group size (Qwen3: 128 and 2) are checked at launch.
