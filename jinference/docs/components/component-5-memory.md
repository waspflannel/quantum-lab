# Component 5: Memory

**Background reading:** [Memory wiki](../memory/WIKI.md).

**Status:** Done. F16/Q8_0 K/V and paged KV are in every run; the StreamingLLM window and prompt cache exist but no script uses them. Results: `results/comp-05-memory-2026-11-10.md`. The sections below are the original plan.

Implementation and measured numbers: [Component 5 results](../../results/comp-05-memory-2026-11-10.md).

- F16 is the default. `-ctk` / `-ctv` independently select `f32`, `f16`, or `q8_0` on CPU and GPU. Q8_0 is 34 bytes per 32 values, quantized on write and dequantized inside attention. Placement budgets the selected formats at the full retained capacity, including GPU page tables and an optional RAM prompt snapshot.
- KV uses 16-token pages and a per-sequence page table on both devices. GPU session caches reserve planned capacity at startup, including uncapped runs; page growth updates only new page-table entries. Non-evicting attention keeps the contiguous reduction order. Pages remain in the single sequence's pool for subsequent requests.
- `--streaming-window N` opts into StreamingLLM sink/recent eviction: one 16-token sink page plus `ceil(N/16)` recent pages, including the page currently filling. Old recent pages recycle in a ring. Cached absolute RoPE keys and queries are re-rotated into compact sink/window positions during attention. The recent window contains up to N rounded-up tokens (15 fewer at a page boundary), rather than an exact token sliding window. Absolute input length can exceed 8K; retained attention stays within 8K. H2O is skipped: score tracking would add a separate policy and kernel plumbing.
- `--prompt-cache` keeps one packed prompt snapshot in host RAM. Repeated `--prompt` arguments submit successive requests; `--repeat N` repeats each request in the same process. Token prefixes match directly, restore from the snapshot, and process the suffix. A complete hit replays its last token for logits. With eviction, a mismatch before the snapshot's final token falls back to cold prefill because the earlier window may already be gone. Disk persistence is skipped.
- No automated tests were added or run, as requested. Fmt, check, release build, clippy and manual runs are recorded in the results. No KLD/PPL claim is made.
**Depends on:** Component 4.

Add each technique to the previous best. Quantization and eviction are lossy: report KLD/PPL. Paging and prefix reuse must preserve output.

## KV cache quantization

**Tag:** Lossy (small)

### What it is
Stores the KV cache in 8 or 4 bits instead of 16.

### Why it matters
At 8K the 32B KV cache is ~2 GB. Shrinking it frees VRAM for more GPU layers.

Consider and measure lower-precision KV before building elaborate paging: it helps both capacity (more GPU layers) and memory traffic. The engine's cache is F32 today, so F16 is the first step. See the wiki's [Muse research section](../memory/WIKI.md#muse-research-for-component-5).

### How it works
Quantize K/V per block when written; dequantize in the attention kernel. Consider and measure a lower-precision KV cache before building elaborate paging; see the [Muse takeaways](../muse-okc-ref.md).

### Reference (learn from and check against)
llama.cpp KV cache types (`-ctk`/`-ctv` q8_0/q4_0); vLLM FP8 KV cache; KIVI (jy-yuan/KIVI) as the research reference.

**Reading:** Liu et al. 2024, *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*.

### Check against reference
KLD/PPL vs 16-bit cache, compared with llama.cpp at the same KV type. Speed is judged against llama.cpp on Jaden's PC.

### Measure
VRAM saved, extra layers fit, gen tok/s, KLD.

### Done when
KV format chosen.

## Paged KV cache

### What it is
Stores the KV cache in fixed-size blocks with a block table, like virtual-memory pages, instead of one big buffer.

### Why it matters
No reserving the full context up front, and blocks are easy to share, reuse and evict. Small win at batch 1, but it's the base for prompt caching and eviction.

### How it works
Block allocator, per-sequence block table, attention kernel that follows the table.

### Reference (learn from and check against)
vLLM PagedAttention (vllm-project/vllm) is the reference design.

**Reading:** Kwon et al. 2023, *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP).

### Check against reference
Tokens identical to our contiguous KV cache. Speed is judged against llama.cpp on Jaden's PC.

### Measure
VRAM at various lengths, gen tok/s.

### Done when
Identical output, numbers recorded.

## KV eviction / compression (StreamingLLM, H2O)

**Tag:** Lossy

### What it is
Keeps only part of the KV cache: StreamingLLM keeps the first few "attention sink" tokens plus a recent window; H2O keeps the tokens that received the most attention.

### Why it matters
Caps KV memory so context can go past 8K without running out.

### How it works
Eviction policy on top of the paged cache; track attention scores for H2O.

### Reference (learn from and check against)
Official StreamingLLM code (mit-han-lab/streaming-llm) and H2O code (FMInference/H2O).

**Reading:** Xiao et al. 2023, *Efficient Streaming Language Models with Attention Sinks*; Zhang et al. 2023, *H2O: Heavy-Hitter Oracle*.

### Check against reference
Lossy: PPL on long text vs full cache, compared with the trends reported in the papers. Speed is judged against llama.cpp on Jaden's PC.

### Measure
KV memory, PPL, quality on long prompts.

### Done when
Tradeoff table recorded.

## Prompt caching

**Tag:** Lossless

### What it is
Saves the KV cache for prompt prefixes we've already processed (system prompt, chat history) and reuses it.

### Why it matters
Prompt processing with offloaded layers is slow; reusing it cuts time to first token.

### How it works
Hash prefixes, keep caches in RAM or on disk, restore matching prefix and process only the new part.

### Reference (learn from and check against)
vLLM automatic prefix caching and SGLang RadixAttention (sgl-project/sglang); llama.cpp server prompt cache for single-user behavior.

**Reading:** Zheng et al. 2023, *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention).

### Check against reference
Tokens identical to a cold run; warm TTFT vs llama.cpp server with cache. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Cold vs warm time to first token.

### Done when
Table recorded.
