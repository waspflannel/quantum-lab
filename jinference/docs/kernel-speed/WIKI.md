# Kernel speed on this PC

Qwen3 runs two different workloads. Prefill processes many prompt tokens together, so it can reuse weights across a matrix of activations. Decode produces one token, so reading the packed weights dominates. A tensor-core prefill kernel should not replace the bounded-block decode matvec.

## Attention without a score matrix

Each query needs a weighted average of earlier values. Online softmax keeps a running largest score, sum of exponentials and weighted output. When a later tile raises the largest score, it rescales the earlier sums. The temporary storage depends on tile size rather than context length. Cache reads still follow Component 5's page tables and decode F32, F16 or Q8_0 at the point of use. Streaming attention keeps its sink and recent-page position mapping.

Long decode has few query heads and many cached tokens. Split-KV gives several blocks different pieces of that history, then merges their running softmax states. Grouped-query attention lets several query heads read the same KV head; sharing those reads can save bandwidth, but costs shared memory and synchronization.

## Launches and arithmetic

Fusion removes an intermediate write and a later read or a small launch. Residual additions already belong to projection output stores. Q/K normalization, RoPE and cache writes already share a launch. SwiGLU can belong to the up-projection store. RMSNorm before a projection is a reduction across the entire input, so blindly repeating it in every output tile can cost more than the launch it saves.

CUDA graphs record the GPU decode sequence and replay it. Input and position buffers must keep their addresses; page tables can change their contents but must keep their addresses too. Cache allocation and host CPU layers stay outside capture. A graph must be replaced when its launch shape changes.

Tensor cores multiply small matrices. Packed GGUF blocks must be decoded into bounded shared-memory tiles, never a full expanded model. Converting the operands to half precision changes rounding, even with float accumulation; greedy text alone cannot establish distribution accuracy.

## Bounded prompts and offload

Chunked prefill limits activation storage to a fixed number of tokens. Each chunk traverses all layers before the next chunk. CPU layers precede GPU layers here. With asynchronous GPU submission, the CPU can begin the next chunk while the previous chunk runs on the GPU, provided transfers protect shared device and host buffers. Pinned staging permits asynchronous copies; stream events express when a buffer can be reused. Decode has a true dependency between successive tokens and cannot overlap CPU and GPU layers in that way.

## Evidence

The [component scope](../components/component-6-kernel-speed.md) and [results](../../results/comp-06-kernel-speed-2026-11-10.md) distinguish implementations, measured choices and remaining limits. [Muse](../muse-okc-ref.md) supplies ideas, not speed claims for the RTX 5070. The [memory wiki](../memory/WIKI.md) explains cache formats and placement. Only runs on this PC establish speed; published H200 results do not.

## Sources and limits

The kernel uses the warp-level matrix instructions described in NVIDIA's [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-wmma). The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) explains capture restrictions, pinned transfers and stream ordering. [cudarc](https://github.com/chelsea0x3b/cudarc/tree/0.19.10/src/driver/safe) supplies the existing Rust bindings. These APIs were checked against current documentation and the installed 0.19.10 source.

Online softmax follows the running-normalizer idea in [Milakov and Gimelshein](https://arxiv.org/abs/1805.02867) and [FlashAttention](https://arxiv.org/abs/2205.14135). This implementation is a small scalar tiled attention kernel, not a port of FlashAttention's tensor-core scheduling. The shapes and memory claims above are code/design facts; only the results page contains measurements. No 32B model, KLD/PPL or profiler trace was available for this component.
