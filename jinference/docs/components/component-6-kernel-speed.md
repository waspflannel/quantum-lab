# Component 6: Kernel speed

**Status:** Done and ongoing on Qwen3-14B: plain decode beats llama.cpp. Later kernel work is in `docs/kernel-speed/` and the `kernel-fix-*` and `rfix-*` results. The sections below are the original plan.

**Background:** [Kernel speed in plain words](../kernel-speed/WIKI.md).
**Depends on:** Component 5.

Measure each technique on its own against the previous best, then keep the best result. Record results even when slower. Replace superseded kernels; use recorded outputs for before/after checks.

**Technique source:** the [Muse takeaways](../muse-okc-ref.md) describe experiments that improved already-tuned kernels. Transferable ideas are reimplemented and measured on `sm_120`; Hopper-only ISA, MoE scheduling and multi-GPU plumbing do not transfer as-is.

## Fused / flash attention

**Tag:** Lossless (within rounding)

### What it is
One kernel computes attention in tiles with an online (running) softmax, never writing the full score matrix to memory.

### Why it matters
Less memory traffic, faster prompt processing and long contexts.

### How it works
Tile Q, K, V into shared memory; keep running max and sum per row; write only the output.

### Reference (learn from and check against)
FlashAttention (Dao-AILab/flash-attention) is the reference; llama.cpp's `-fa` CUDA kernels are a single-user secondary reference. The [Muse takeaways](../muse-okc-ref.md) are an additional source, not a replacement for these references.

**Reading:** Dao et al. 2022, *FlashAttention*; Dao 2023, *FlashAttention-2*; Milakov & Gimelshein 2018 (online softmax).

### Check against reference
Attention output vs our unfused kernel (max abs diff), KLD on full model; speed vs llama.cpp `-fa on`. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Prompt/gen tok/s at 2+ context lengths.

### Done when
Comparison recorded.

## Kernel fusion

**Tag:** Lossless (within rounding)

### What it is
Merges small back-to-back kernels (RMSNorm into matmul, RoPE into QKV, SwiGLU, residual adds) into one.

### Why it matters
Each kernel launch and memory round-trip costs time; at batch 1 there are many tiny ones.

### How it works
Identify chains, write fused kernels, keep intermediates in registers/shared memory.

### Reference (learn from and check against)
llama.cpp `ggml-cuda` fused ops and NVIDIA TensorRT-LLM (NVIDIA/TensorRT-LLM) fused kernels. The [Muse takeaways](../muse-okc-ref.md) are an additional source, not a replacement for these references.

**Reading:** CUDA Best Practices Guide (kernel launch overhead, memory traffic).

### Check against reference
Outputs vs our unfused kernels (within rounding); kernel count per token in Nsight Systems. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s, kernel count per token.

### Done when
Speedup recorded.

## CUDA graphs

**Tag:** Lossless

### What it is
Records the per-token sequence of GPU kernels once and replays it with one call.

### Why it matters
At batch 1, CPU launch overhead for hundreds of small kernels is a real fraction of token time.

### How it works
Capture the decode step into a graph, update positions via device memory, replay each token.

### Reference (learn from and check against)
NVIDIA CUDA Programming Guide, *CUDA Graphs* section; vLLM and llama.cpp both use CUDA graphs for decode. The [Muse takeaways](../muse-okc-ref.md) are an additional source, not a replacement for these references.

**Reading:** NVIDIA developer blog *Getting Started with CUDA Graphs*.

### Check against reference
Tokens identical with graphs on vs off; CPU time per token in Nsight Systems. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s, CPU time per token.

### Done when
Speedup recorded.

## Tensor-core GEMM for prefill

**Tag:** Lossless (within rounding)

### What it is
Uses tensor cores (MMA instructions) for prompt processing, which is a matrix-matrix multiply.

### Why it matters
Prompt processing is compute-bound, unlike generation, so tensor cores give big gains there.

### How it works
Tiled MMA GEMM with dequantized tiles in shared memory. Keep this path separate from decode; decode stays a packed quantized matvec.

### Reference (learn from and check against)
CUTLASS (NVIDIA/cutlass) for tensor-core GEMM design; llama.cpp `mmq` kernels for quantized prefill.

**Reading:** CUTLASS docs; PTX ISA `mma` instruction docs; Simon Boehm's matmul blog.

### Check against reference
Results vs our plain GEMM (within rounding); prompt tok/s vs llama.cpp. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Prompt tok/s.

### Done when
Recorded.

## Chunked prefill

**Tag:** Lossless

### What it is
Processes long prompts in chunks instead of all at once.

### Why it matters
Keeps memory bounded and lets offloaded CPU layers overlap with GPU work. (Continuous batching is a multi-user feature and doesn't apply at batch 1.)

### How it works
Split the prompt into chunks, run each through all layers, append to the KV cache.

### Reference (learn from and check against)
Sarathi-Serve (paper) and vLLM's chunked prefill; llama.cpp `-ub`/`-b` (micro-batch) for single-user prompt chunking.

**Reading:** Agrawal et al. 2024, *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*.

### Check against reference
Tokens identical to one-shot prefill; prompt tok/s vs llama.cpp at matching batch sizes. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Prompt tok/s, peak VRAM vs chunk size.

### Done when
Best chunk size chosen.

## CPU/GPU overlap

**Tag:** Lossless

### What it is
Runs CPU layers, GPU layers and transfers at the same time using pinned memory and async CUDA streams.

### Why it matters
With offload, the CPU and GPU otherwise wait on each other.

### How it works
Pinned host buffers, multiple streams and events, pipeline across layers and prefill chunks.

### Reference (learn from and check against)
CUDA streams/events and pinned memory (CUDA Programming Guide); FlexGen's overlapped offload schedule.

**Reading:** Sheng et al. 2023, FlexGen.

### Check against reference
Tokens identical with overlap on vs off; timeline in Nsight Systems shows CPU, GPU and copies overlapping. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen/prompt tok/s, GPU utilization.

### Done when
Speedup recorded.

## Packed decode matvec with bounded tile unpack

**Tag:** Lossless (within rounding)

### What it is
Decode keeps weights packed and unpacks only a tile or a block group into registers or a small shared buffer, never a full wide row or a full unpacked tensor.

### Why it matters
This is how 32B rows stay correct without a 3072-column cap or a huge register footprint.

### How it works
Walk each row in block groups; unpack, multiply and accumulate one group at a time.

### Reference (learn from and check against)
The [Muse takeaways](../muse-okc-ref.md) and the "bounded conversions" section of the [Component 4 wiki](../scale-to-32b/WIKI.md).

### Check against reference
Outputs vs the current packed matvec on 0.6B (within rounding); on wider rows, the full width must be used.

### Measure
Gen tok/s and VRAM.

### Done when
Recorded, including a 32B-width case once Component 4 needs it.

## Tiled GQA / split-KV

**Tag:** Lossless (within rounding)

### What it is
Tiles grouped-query attention and splits long KV across the GPU. This can sit next to flash attention; it does not repeat the flash-attention write-up.

### Why it matters
One unfused kernel that assumes the 0.6B shapes leaves the GPU underused on long KV.

### How it works
Tile the query heads that share a KV head, split the KV range across blocks, and merge the partial results.

### Reference (learn from and check against)
The [Muse takeaways](../muse-okc-ref.md) and the existing FlashAttention references above.

### Check against reference
Attention output vs the current kernel (max abs diff) and KLD on the full model.

### Measure
Gen/prompt tok/s at 2+ context lengths.

### Done when
Comparison recorded.

## Shape-specific dispatch

**Tag:** Lossless (within rounding)

### What it is
Picks kernels by prefill vs decode and by this model's known shapes, not one generic kernel for every case.

### Why it matters
A kernel tuned for one shape is slow on the others.

### How it works
Select the kernel from the phase and the tensor shape before launch.

### Reference (learn from and check against)
The [Muse takeaways](../muse-okc-ref.md).

### Check against reference
Tokens identical across the dispatched paths vs a single path where both exist.

### Measure
Prompt/gen tok/s.

### Done when
The chosen dispatch and numbers are recorded.

## Implementation decisions (2026-11-10)

Measurements, limitations and exact Windows commands are in [Component 6 results](../../results/comp-06-kernel-speed-2026-11-10.md).

- **Flash attention:** replaced the context-sized shared score array with 32-key online-softmax tiles. Reads all Component 5 formats and page/window mappings. No full score matrix or new cache format.
- **Fusion:** retained fused Q/K RMSNorm + RoPE + cache stores and projection residual adds; fused SwiGLU into the up-projection store and removed its standalone GPU kernel and intermediate. Standalone input RMSNorm remains: recomputing its whole-row reduction in each output tile repeats work; a cooperative persistent projection is outside this simplest implementation. No measured claim for that unimplemented fusion.
- **Graphs:** capture the GPU suffix and head for one-token passes. Pinned position input and device activations keep their addresses. Grow pages before capture/replay; recapture when split count changes. CPU layers, embedding, sampling and transfers remain outside capture.
- **Tensor cores:** prefill uses warp-level MMA, half operands and float accumulators. Decode keeps packed float-accumulating matvec. Bounded 16-row by 256-column shared tiles replace repeated prompt matvec for passes with at least 16 tokens. Half operand conversion changes rounding; full numerical/KLD validation is pending.
- **Chunking:** 512-token maximum chosen over 128 on the measured prompt; workspace is capped before placement and allocation. Streaming prefill still ends each pass at a page boundary to preserve eviction order.
- **CPU/GPU overlap:** pinned host staging and a nonblocking stream submit the GPU suffix asynchronously. The CPU can compute the next chunk while queued GPU work runs. Pinned-buffer events protect reuse; uploads of temporary page tables/norms and downloads explicitly finish before host storage is released/read. No separate copy stream or double-buffered GPU activations: one residual buffer and sequential layers make those copies dependent on the preceding GPU work. No Nsight overlap or isolated speedup claim.
- **Packed decode:** confirmed the existing full-width 256-weight block walk; retained it. No whole-row/model unpacking. No 32B-width run was possible without a 32B model.
- **GQA / split-KV:** implemented and timed shared-KV tiles across grouped query heads, then removed them because 0.6B decode slowed down. Kept per-query tiled attention and 16-way split-KV above 1,024 retained positions. Small streaming windows avoid splits even at large absolute positions. A 32B-specific shared-GQA choice still needs a real 32B run.
- **Dispatch:** head width 128, 16-by-16 tensor-core output tiles for prefill, eight-warp packed row blocks for smaller passes/decode, one or sixteen KV partitions according to retained context. Dimensions drive the tile grid and full packed-row loop for Qwen3's widths; no guessed 32B-only tuning constants or portability paths.

The slower GQA experiment and failed asynchronous-copy prototypes are recorded in the results and are not retained as alternate kernels. Hopper ISA, MoE and multi-GPU paths were not introduced.
