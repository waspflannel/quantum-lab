# GPU forward pass background wiki

> **Background, written 2026-11-01 for the old Qwen3-32B plan.** The engine now runs Qwen3-14B fully on the GPU (see [DESIGN.md](../DESIGN.md)). Code names and limits on this page describe the engine as it was then, and some (`kernels.cu`, `CONTEXT_LEN`, `MAX_PER_LANE`) no longer exist.

Read this before implementing [Component 3](../components/component-3-gpu-forward.md). It explains how Qwen3 turns token IDs into next-token scores, and what the GPU must do to compute them. Jaden's first target is Qwen3-0.6B Q4_K_M GGUF on an RTX 5070 with 12 GB VRAM; Qwen3-32B and CPU/GPU offload follow in Component 4. This is background knowledge, not another implementation plan. The [weight loader wiki](../weight-loader/WIKI.md) covers file containers and memory mapping.

## Table of contents

- [The forward pass in one picture](#the-forward-pass-in-one-picture)
- [The real Qwen3 dimensions](#the-real-qwen3-dimensions)
- [Shapes and dtypes through a layer](#shapes-and-dtypes-through-a-layer)
- [Embedding and the residual stream](#embedding-and-the-residual-stream)
- [RMSNorm and QK-norm](#rmsnorm-and-qk-norm)
- [Queries, keys, values, and GQA](#queries-keys-values-and-gqa)
- [RoPE and absolute positions](#rope-and-absolute-positions)
- [Causal attention and softmax](#causal-attention-and-softmax)
- [What the KV cache saves](#what-the-kv-cache-saves)
- [SwiGLU and the second residual](#swiglu-and-the-second-residual)
- [Final norm, logits, and sampling](#final-norm-logits-and-sampling)
- [Prefill, decode, and bandwidth](#prefill-decode-and-bandwidth)
- [CUDA kernels and the Rust boundary](#cuda-kernels-and-the-rust-boundary)
- [GPU memory and moving bytes](#gpu-memory-and-moving-bytes)
- [Launches, streams, and timing](#launches-streams-and-timing)
- [GEMM, GEMV, cuBLAS, and tensor cores](#gemm-gemv-cublas-and-tensor-cores)
- [Q4_K and Q6_K matmul](#q4_k-and-q6_k-matmul)
- [Numerical precision](#numerical-precision)
- [Checking against a reference](#checking-against-a-reference)
- [Glossary](#glossary)
- [Sources](#sources)

## The forward pass in one picture

A decoder predicts the next token from the tokens it has already seen. Its weights stay fixed during inference. Activations are the temporary numbers calculated from the current input; the KV cache retains some of those numbers for later tokens.

```text
token IDs -> embedding lookup -> hidden vectors
  repeat for every decoder layer:
    save residual -> RMSNorm -> Q, K, V projections
      -> Q/K head RMSNorm -> RoPE on Q/K -> append K/V cache
      -> causal grouped-query attention -> output projection
      -> add saved residual
    save new residual -> RMSNorm -> gate and up projections
      -> SiLU(gate) * up -> down projection -> add saved residual
  -> final RMSNorm -> vocabulary projection (lm_head) -> logits
  -> sampler -> next token ID -> tokenizer decode / next forward call
```

The [Transformers Qwen3 implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) is a readable statement of this math. Its `Qwen3DecoderLayer`, `Qwen3Attention`, and `Qwen3MLP` separate the same operations. Jinference computes them from packed GGUF weights; it does not need a temporary floating-point model backend to follow the equations.

## The real Qwen3 dimensions

These are the dense models, not Qwen3's mixture-of-experts variants. Values come from the official [0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) and [32B config](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json).

| Setting / symbol | Qwen3-0.6B | Qwen3-32B |
|---|---:|---:|
| Layers, L | 28 | 64 |
| Hidden width, H | 1024 | 5120 |
| MLP intermediate width, I | 3072 | 25600 |
| Query heads, Nq | 16 | 64 |
| KV heads, Nkv | 8 | 8 |
| Head width, D | 128 | 128 |
| Query width, Nq × D (derived) | 2048 | 8192 |
| Key/value width, Nkv × D (derived) | 1024 | 1024 |
| Query heads per KV head (derived) | 2 | 8 |
| Vocabulary, V | 151936 | 151936 |
| Tied embedding / output weights | Yes | No |
| RMSNorm epsilon | 0.000001 | 0.000001 |
| RoPE theta | 1000000 | 1000000 |
| Configured maximum positions | 40960 | 40960 |
| Declared checkpoint dtype | BF16 | BF16 |

Both configs use SiLU, no attention bias, no sliding-window attention, and no RoPE scaling. Configured positions are a model setting, not a promise that a particular VRAM budget can hold that context. The project targets 8K, meaning 8192 tokens in the calculations below.

In both sizes, H differs from Nq × D. Do not derive head width as H / Nq. Read `head_dim`. The output projection bridges the attention width back to H. GGUF metadata and actual tensor types describe the converted file; the HF dtype declaration does not turn its quantized tensors into BF16.

## Shapes and dtypes through a layer

Batch size is one, so tables omit that axis. T is the number of new tokens in this call, P the already cached prefix, and S = P + T the total accessible length. Decode usually has T = 1. Shapes are logical axes; a kernel can use a different physical layout with explicit strides.

Write a linear projection as `Y = X W^T`, with X shaped `[T, input]` and stored weight W shaped `[output, input]`. HF lists output rows first. GGML lists the contiguous dimension first, often `[input, output]`; this notation difference alone does not call for transposing bytes.

In this table, A means the chosen floating activation storage, such as F32 or F16/BF16, and C means the chosen floating cache storage. These are runtime choices to record, not dtypes dictated by Q4_K_M. Reductions and dot-product sums can use F32 even when A or C is sixteen-bit. Weights retain each GGUF tensor's actual Q4_K, Q6_K, or F32 type.

| Step | Weight shape | Output shape | Numeric work |
|---|---|---|---|
| Token IDs | None | `[T]` | Integer indices |
| Embedding lookup | `[V, H]` | `[T, H]` | Selected rows reconstructed into A |
| Attention RMSNorm | `[H]` | `[T, H]` | F32 square/sum; result in A |
| Q projection | `[Nq*D, H]` | `[T, Nq, D]` | Packed weight × A; F32 sums |
| K / V projections | `[Nkv*D, H]` each | `[T, Nkv, D]` each | Packed weight × A; F32 sums |
| Q / K RMSNorm | `[D]` each | Same Q / K shapes | Separate F32 reduction per head |
| RoPE on Q / K | No learned weight | Same Q / K shapes | Floating rotations; F32 angles |
| Append K / V | None | Each cache `[S, Nkv, D]` per layer | Store K after RoPE, V unrotated, in C |
| Q dot cached K | None | `[Nq, T, S]` logical scores | F32 accumulation and scaling |
| Mask and softmax | None | `[Nq, T, S]` probabilities | F32 maximum, exponentials, sum |
| Probabilities × V | None | `[T, Nq, D]` | Floating weighted sums, then A |
| Attention output projection | `[H, Nq*D]` | `[T, H]` | F32 dot sums; output A |
| First residual add | None | `[T, H]` | Elementwise add in residual storage |
| MLP RMSNorm | `[H]` | `[T, H]` | F32 square/sum; result A |
| Gate / up projections | `[I, H]` each | `[T, I]` each | F32 dot sums; output A |
| SiLU(gate) × up | None | `[T, I]` | Floating activation and multiply |
| Down projection | `[H, I]` | `[T, H]` | F32 dot sums; output A |
| Second residual add | None | `[T, H]` | Elementwise add in residual storage |
| Final RMSNorm, after all L layers | `[H]` | `[T, H]` | F32 square/sum; result A |
| lm_head | `[V, H]` | `[T, V]`, or last row `[1, V]` | F32 sums and logits for comparison/sampling |

For example, 0.6B's Q matrix is `[2048, 1024]`, K/V are `[1024, 1024]`, and attention output is `[1024, 2048]`. In 32B those become `[8192, 5120]`, `[1024, 5120]`, and `[5120, 8192]`. The equations and official configs above generate these shapes. No measured activation values are assumed here.

## Embedding and the residual stream

An embedding lookup selects one learned row for each token ID. It is a gather, not a multiplication over every vocabulary row. If the table is quantized, only the selected rows need reconstruction. Position information comes later through RoPE; Qwen3 does not add a learned position table here.

The resulting H-wide vector starts the residual stream, the running representation carried through all layers. A residual addition preserves the old representation while adding the attention or MLP result. Saving that input matters: normalization must not overwrite the only copy needed for the later add.

Each layer has two additions. The MLP residual is the result of the first addition, not the original layer input. There is no normalization after either addition inside the layer; the next sublayer normalizes its own input. This ordering is called pre-norm.

## RMSNorm and QK-norm

RMSNorm divides a vector by its root mean square and multiplies by a learned vector g:

```text
rms = sqrt(sum(x[j] * x[j]) / width + epsilon)
y[j] = g[j] * x[j] / rms
```

It does not subtract the mean, unlike LayerNorm. The attention-input, MLP-input, and final norms each reduce over H values independently for each token. Epsilon avoids dividing by zero. Their learned weights have H entries.

Qwen3 also normalizes Q and K after projection and head reshaping, before RoPE. Each head gets its own reduction over D = 128 values. The learned query norm vector has 128 entries shared across query heads; the key norm has another 128 shared across KV heads. Reducing across all heads at once computes a different model. V has no corresponding head norm.

The [RMSNorm paper](https://arxiv.org/abs/1910.07467) explains the normalization; the Qwen3 source fixes its placement and epsilon use. Its implementation computes the mean square in F32. GPU reduction order can change low bits even with the same formula.

## Queries, keys, values, and GQA

A projection is a learned weighted sum. Queries describe what a token seeks; keys describe what earlier tokens offer; values carry the content that attention combines. Q, K, and V all start from the same normalized hidden vector, using different matrices.

Grouped-query attention (GQA) shares K/V across groups of query heads. Query head h uses KV head `floor(h / (Nq / Nkv))` in the Transformers ordering. Thus 0.6B has pairs of Q heads sharing one KV head, while 32B has groups of eight. It still computes a separate score distribution for each query head.

Sharing saves cache capacity and K/V projection work. A GPU kernel can index the shared KV head directly; physically duplicating the cache to Nq heads defeats that saving. The reference's `repeat_kv` describes the logical broadcast, not a requirement to store repeated data. See [the GQA paper](https://arxiv.org/abs/2305.13245).

## RoPE and absolute positions

Rotary position embeddings rotate pairs of Q/K coordinates by position-dependent angles. Dot products then carry relative-position information. With Qwen3's half-split layout, coordinate i pairs with i + 64, for i from 0 through 63:

```text
angle = position * theta^(-2*i / D)
q_rot[i]      = q[i] * cos(angle) - q[i+64] * sin(angle)
q_rot[i+64]   = q[i] * sin(angle) + q[i+64] * cos(angle)
```

Apply the same formula to K, with theta = 1000000 and D = 128. V is unchanged. Adjacent-coordinate pairing would be wrong for this layout. These equations follow `rotate_half`, `apply_rotary_pos_emb`, and the default frequency construction in [Transformers](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_rope_utils.py); [RoFormer](https://arxiv.org/abs/2104.09864) gives the underlying idea.

Positions are absolute within the sequence: new tokens after a P-token prefix use P through P + T - 1, not zero again. K enters the cache after normalization and rotation. Reading an old K must not rotate it a second time. An in-place rotation must preserve both original coordinates until both outputs are calculated.

## Causal attention and softmax

For query head h at absolute position p, compute one score for each visible key position s:

```text
score[s] = dot(Q[p,h], K[s,kv_head(h)]) / sqrt(D)
score[s] = -infinity when s > p
prob[s] = exp(score[s] - max_visible_score) / sum_visible_exp
out[p,h] = sum_s(prob[s] * V[s,kv_head(h)])
```

The causal mask prevents looking into the future. It includes the token's own position. For a prefill chunk with prefix P, local query row t can see keys through P + t; a triangle starting at zero in the full `[T, S]` rectangle masks the wrong positions. A single decode token can see the full valid cache, including its newly appended K/V. Unused allocated slots are never visible.

Subtracting the maximum before exponentiation prevents overflow without changing softmax probabilities. F32 sums reduce rounding error. The score tensor is a useful logical picture, but storing all of `[Nq, T, S]` costs memory proportional to prompt length squared during full prefill. Tiled/online-softmax attention avoids that full intermediate; FlashAttention and its speed work belong to Component 6. This distinction does not change the required mathematical result.

Finally concatenate the Nq head outputs in head order and apply the output projection. That restores width H before the first residual add. The [original Transformer paper](https://arxiv.org/abs/1706.03762) introduces scaled dot-product attention; the Qwen3 implementation adds its specific norms and GQA.

## What the KV cache saves

Because attention is causal, old tokens' K/V do not change when a new token arrives. Each layer stores its own K and V. Decode computes projections only for the new token, appends them, then reads the retained prefix. It does not retain all old Q vectors or all attention scores.

A simple cache reserves a contiguous capacity and tracks its valid length. Capacity is allocation size; length is how many positions attention may read. Storage order, such as `[position, KV head, coordinate]` versus head-major, changes strides rather than the model math. A new unrelated sequence starts with an empty logical cache and positions reset. Cache lifetime must cover the whole generation.

For sixteen-bit K and V, cache payload is derived as `L * S * Nkv * D * 2 (K and V) * 2 bytes`. With the config dimensions above:

| Model | Bytes per cached token across all layers | At 8192 tokens |
|---|---:|---:|
| 0.6B | 114688 = 112 KiB | 939524096 bytes = 0.875 GiB |
| 32B | 262144 = 256 KiB | 2147483648 bytes = 2 GiB |

These are calculated payloads, excluding padding, allocator overhead, and working buffers. F32 cache doubles them. Weight quantization does not automatically quantize the cache. Paged storage and cache quantization are separate Component 5 topics. The [Transformers cache explanation](https://huggingface.co/docs/transformers/cache_explanation) illustrates the append-and-attend model.

## SwiGLU and the second residual

After adding attention back to the residual, normalize that updated vector and apply the feed-forward network:

```text
gate = X_norm * W_gate^T
up = X_norm * W_up^T
middle = SiLU(gate) * up
mlp_out = middle * W_down^T
X_next = X_after_attention + mlp_out
SiLU(z) = z / (1 + exp(-z))
```

The middle multiplication is elementwise, not a dot product. Gate and up each expand H to I; down maps I back to H. The gate controls how much of the up branch passes through. Applying SiLU to both branches, or adding them instead of multiplying, changes the network. The MLP works independently at each token position; attention provides the cross-token mixing. See [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) and `Qwen3MLP`.

## Final norm, logits, and sampling

After all layers, final RMSNorm feeds the vocabulary projection. Each output logit is an unnormalized score for one token ID. The head maps H values to V = 151936 scores. For normal generation, only the prompt's last position needs output logits, although every prompt position still contributes K/V. Reference comparisons and perplexity can require logits at all positions.

0.6B ties the output weight to the embedding table: the same learned rows serve lookup and output projection. They are used differently; producing logits reads all output rows. 32B has a separate `lm_head`. In GGUF, an absent separate output tensor can mean reuse of `token_embd.weight`; this must follow the model's tied-weight rule and the actual file inventory.

The sampler consumes logits and produces an integer token ID. Greedy sampling takes argmax and needs no softmax. Temperature divides logits before probabilistic sampling; top-k limits candidate count; top-p keeps a probability-ranked cumulative mass; min-p removes candidates below a fraction of the largest probability. Filtering order and renormalization affect results. A seed alone does not guarantee identical samples across different random generators or sampler chains.

The chosen ID goes to tokenizer decoding for text and becomes the next forward input. After prefill predicts the first generated ID, that ID has not yet entered the cache: the following decode call processes it. Generation also handles stop IDs and length limits. Match those choices before comparing generated text. The [llama.cpp sampler implementation](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/src/llama-sampler.cpp) supplies concrete filtering semantics; the [Transformers generation guide](https://huggingface.co/docs/transformers/generation_strategies) explains the forward/sampling boundary.

## Prefill, decode, and bandwidth

Prefill processes a known prompt, often many tokens together. All prompt positions can run their projections as matrix multiplications while the causal mask preserves dependencies. A weight tile can serve many token rows, giving much more arithmetic per weight byte. Long-prompt attention itself also becomes substantial.

Decode normally processes one new token per call. Each large projection is effectively a matrix-vector product: every output row reads its weights to produce one scalar. There is little reuse of each weight across tokens within that call, and the model is much larger than the GPU's on-chip cache. Moving weights from VRAM often limits throughput before arithmetic does. This is why smaller packed weights help even when unpacking takes extra instructions. It is a dominant-cost model, not a guarantee: launches, inefficient kernels, dequantization, and long-context KV reads can dominate particular cases.

NVIDIA's [Blackwell architecture whitepaper, Table 6](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) lists the desktop RTX 5070's 12 GB GDDR7, 192-bit interface, 28 Gbit/s memory data rate, and **672 GB/s theoretical memory bandwidth**. The calculation is `28 * 192 / 8 = 672` decimal GB/s, about 625.85 GiB/s. This is local VRAM bandwidth, not PCIe transfer bandwidth or a measurement of Jaden's card.

For a workload moving B bytes, ideal memory time is at least `B / (672 * 10^9)` seconds if those bytes really come from VRAM. Actual latency adds other costs. Estimate bytes from the tensors actually read, including packed scales; do not assume every tensor in the file is read in full for every token, since embedding lookup is selective. Report a clearly labeled weight-byte throughput estimate as `estimated bytes per token * tokens per second / 10^9`; it is not a hardware DRAM counter. Attention/cache traffic and redundant reads require separate accounting. NVIDIA's [bandwidth guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth) distinguishes useful bytes from actual memory traffic.

32B cannot reside entirely in 12 GB VRAM at either K-quant rate. The loader wiki derives 32,762,123,264 parameters: multiplying by uniform Q4_K's 144/256 bytes gives about 18.429 GB; Q6_K's 210/256 gives about 26.875 GB. These are illustrative payload estimates, not real GGUF file sizes: actual models mix tensor types. CPU-resident layers and device-boundary transfers introduce other limits in Component 4. Dividing a whole 32B model by GPU bandwidth would therefore give a misleading speed prediction for this PC.

## CUDA kernels and the Rust boundary

A CUDA kernel is a function launched on the GPU for many threads. A grid contains thread blocks; each block contains threads with indices that select their portion of the tensor. Streaming multiprocessors (SMs) execute blocks. Hardware schedules threads in warps of 32; each lane handles part of the work. A warp is neither an entire GPU nor a block.

For a row dot product, lanes can unpack different weight elements, multiply by matching activation elements, then reduce their partial sums. A reduction combines many values into a sum or maximum. Warp shuffle operations exchange register values between lanes; shared memory can combine results across warps. Correct synchronization and active-lane masks matter. Threads in a block may coordinate, but ordinary blocks cannot assume a global barrier inside a launch. Splitting dependent stages into launches on one stream provides a natural boundary.

More threads alone do not guarantee speed. Occupancy describes how many warps can be resident, limited by registers, shared memory, and hardware capacity. Enough independent work hides memory latency, but excessive per-thread state can spill into device memory. Divergent branches make lanes execute different paths with some lanes idle. The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) explains these execution rules.

Rust remains the host: it owns model metadata, allocations, and the generation loop. CUDA C++ kernels in `.cu` files do device work. `cudarc` wraps driver/module loading, device buffers, stream launches, and cuBLAS; plain FFI exposes the same underlying CUDA operations with more manual ownership. Neither option implements Qwen3 or understands GGUF automatically. The project's CUDA 12.8+ / `sm_120` target describes compilation for this Blackwell device, whose compute capability is [12.0](https://developer.nvidia.com/cuda-gpus).

At the boundary, argument order, pointer types, sizes, strides, and compiled kernel signatures must agree. A Rust host slice is not a device allocation. Packed GGUF bytes need an appropriate device representation, not a cast to a floating slice. An unsafe launch remains responsible for in-bounds accesses and correct synchronization even when the wrapper owns the buffers. See [cudarc's driver examples](https://github.com/chelsea0x3b/cudarc/tree/main/examples).

## GPU memory and moving bytes

| Storage | Scope and use here |
|---|---|
| Registers | Per-thread working values, unpacked weights, partial sums; very limited |
| Shared memory | On-chip storage for a block to exchange/reuse tiles and reductions |
| L1 / L2 caches | Hardware-managed reuse of device-memory accesses; not whole-model storage |
| Global device memory / VRAM | Packed weights, KV cache, activations, and scratch buffers |
| Host RAM | Mapped file pages, CPU state, and upload/download staging |

Coalescing means neighboring lanes access neighboring addresses so memory transactions carry useful data. Scattered loads waste transaction capacity. Quantized blocks should be loaded in contiguous pieces while preserving their exact unpack order. Reusing activation tiles in shared memory or registers can avoid repeated loads; copying data into shared memory with no reuse merely adds work.

VRAM allocations survive across launches until freed. Registers and ordinary shared memory do not preserve the KV cache between launches. Keep model weights and working buffers on device across tokens; repeatedly uploading weights or downloading intermediates pays PCIe and synchronization costs. Debug tensor downloads are useful for correctness but belong outside speed measurements. Pinned host staging enables asynchronous transfers, with lifetime rules explained in the loader wiki.

## Launches, streams, and timing

A launch queues GPU work; returning to Rust usually means submission completed, not computation completed. A stream orders its operations: an upload, kernel, and consumer on the same stream execute in that order. Different streams need explicit dependencies, such as events, when sharing produced data. Concurrent submission does not guarantee useful overlap.

A CUDA event marks progress in a stream. Waiting for completion is necessary before the host consumes a downloaded result or reuses a staging buffer still in flight. Buffers and loaded kernel modules must outlive their uses. Device faults may surface on a later synchronization call, so an error reported there can originate in an earlier kernel.

Small kernels can spend a significant part of each token on launch overhead. Fusing stages or replaying CUDA graphs may reduce that overhead, but those optimizations are Component 6. For timing, a host clock around an asynchronous launch measures submission; events around device work measure execution, and synchronized wall time measures end-to-end latency. Separate warmup, prefill, decode, sampling, and transfers when reporting results. `cudarc` exposes [stream and event operations](https://github.com/chelsea0x3b/cudarc/tree/main/src/driver); CUDA's execution model still applies.

## GEMM, GEMV, cuBLAS, and tensor cores

GEMM is matrix-matrix multiplication, typically `C = alpha * A * B + beta * C`. It describes multi-token projections in prefill. GEMV is matrix-vector multiplication, the usual single-token decode shape. Attention also contains products, but over token positions and head coordinates rather than learned matrix rows.

[cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) provides optimized dense operations. Its classic API uses column-major conventions; transpose flags and leading dimensions must match actual storage. cuBLASLt supports explicit layouts. Storage dtype, compute dtype, and output dtype are separate choices. A mathematically valid transpose can still be wrong if row strides are supplied in the wrong convention.

Tensor cores perform small matrix multiply-accumulate tiles at high throughput, using supported input formats and accumulation modes. Prefill has enough token rows to reuse tiles well; a single vector often cannot exploit the same throughput. Advertising AI TOPS does not predict autoregressive token speed. GGUF Q4_K is not NVIDIA FP4, and Q6_K is not a native six-bit floating type. cuBLAS cannot directly multiply these custom GGML blocks. They require format-aware unpacking, possibly into floating tiles for tensor-core computation later. Component 3's custom quantized matvec keeps packed weights; knowing cuBLAS does not imply adding a separate sixteen-bit backend.

## Q4_K and Q6_K matmul

Quantization replaces weights with compact codes and reconstruction data. Dequantization reconstructs an approximation, not the original training weight. GGUF is the container; Q4_K and Q6_K are particular block representations inside its tensors. A Q4_K_M model label describes a mixture of tensor types, so dispatch follows each tensor's type.

The pinned [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/ggml-common.h) and [dequantization routines](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/ggml-quants.c) define these layouts:

| Format | Logical weights per super-block | Stored components | Bytes | Effective bits/weight |
|---|---:|---|---:|---:|
| Q4_K | 256 | 128 code bytes, 12 packed scale/minimum bytes, F16 d and dmin | 144 | 4.5 |
| Q6_K | 256 | 128 low-bit bytes, 64 high-bit bytes, 16 signed scale bytes, F16 d | 210 | 6.5625 |
| F32 | 1 | One floating value | 4 | 32 |

Q4_K divides the super-block into eight groups of 32 weights. Each weight has a four-bit unsigned code q; each group has six-bit scale and minimum codes reconstructed from the 12-byte metadata. The numerical rule is `weight = d * scale_code * q - dmin * min_code`. The subtractive minimum term matters. It is not signed int4 times one scale.

Q6_K has sixteen groups of 16 weights. Combine the low four bits and high two bits into an unsigned six-bit code, subtract 32, then reconstruct `weight = d * signed_group_scale * (code - 32)`. High bits, low bits, and group scales are interleaved according to the source routines; consecutive packed nibbles are not necessarily consecutive output coordinates. Scales and minima are part of the weight byte budget.

For a quantized dot product, load a packed block, extract its codes and scale information, reconstruct a few weights in registers, multiply by the corresponding activation values, and accumulate. Discard the reconstructed weights after use. This avoids writing and rereading an expanded floating matrix in VRAM. For prefill, a dequantized tile can instead be reused across token rows; that reuse is why a good decode kernel is not automatically a good prefill kernel.

Rows contain whole blocks along the input dimension. With input width H, a Q4_K row occupies `(H / 256) * 144` bytes and a Q6_K row `(H / 256) * 210`; down projection uses I instead. File alignment padding is not another block. Small norm vectors commonly remain F32 and use their declared tensor type. The [CUDA mmvq kernels](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/ggml-cuda/mmvq.cu) show how the reference maps packed dots to GPU work. Read their format handling without assuming every reference optimization is needed now.

## Numerical precision

F16 and BF16 both occupy two bytes, but trade range for precision differently. F16 has five exponent bits and ten fraction bits; BF16 has eight and seven. F32 has eight and 23. BF16 has roughly F32's exponent range, while F16 can overflow at much smaller magnitudes. Widening stored values to F32 preserves their already-rounded values; it does not undo quantization.

Accumulation dtype controls the running sum, not necessarily the operands or stored result. F32 accumulation is valuable for long projection dot products, RMSNorm mean squares, attention scores, softmax sums, and weighted-value sums. Casting the final result to F16/BF16 introduces another rounding step. Residual adds repeat through many layers, so their storage precision also matters. Forming RoPE angles in F32 avoids needless position error; the checked HF implementation later casts sin/cos to activation dtype.

Floating addition depends on order. Warp reductions, fused multiply-add, tensor-core math modes, and approximate transcendental instructions can produce different low bits from a reference. Tensor cores with F32 accumulation do not make low-precision inputs exact. Select and record the actual activation, cache, reduction, and output types; the table above describes the roles rather than promising bitwise equality. [NVIDIA's floating-point guide](https://docs.nvidia.com/cuda/floating-point/index.html) explains rounding and fused operations.

Compare equivalent weights first. Comparing an original BF16 HF checkpoint with a Q4_K GGUF mixes quantization error with implementation error. llama.cpp on the identical GGUF is the primary numerical reference. HF is useful for confirming layer math and diagnosing operations with equivalent reconstructed weights; its ordinary BF16 logits are a different baseline.

## Checking against a reference

Correctness means following the same model on the same input, not merely producing plausible text. Record the GGUF identity/hash, llama.cpp commit and build, CUDA/device details, cache dtype, position settings, sampler settings, and exact input IDs. Chat template choices, thinking mode, BOS insertion, and stop behavior must agree. Capture expected tensors and logits from the reference; do not invent expected values or tolerances.

Start comparisons with identical fixed prefixes. Use the reference's [eval callback example](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/examples/eval-callback/eval-callback.cpp) to inspect intermediate tensors and identify the first differing stage: embedding, normalized input, projected Q/K/V, normalized/rotated Q/K, attention result, residuals, MLP, final norm, then logits. Align logical axes and dtypes before comparing dumps. A readable abbreviated printout is insufficient for a full logit comparison; retain the needed numerical data.

For each position, report maximum and mean absolute logit difference, top-1 agreement, and the reference margin between its best two logits. Compare distributions with `KL(p_ref || p_engine) = sum_v p_ref[v] * (log(p_ref[v]) - log(p_engine[v]))`, computed through stable log-softmax on the same prefix. State that direction. No universal small-error threshold is assumed: record observed errors and explain their source before accepting a divergence.

Free-running generation changes future inputs after the first differing token. Compare the component's first 128 greedy IDs as requested, then diagnose the first mismatch using teacher forcing: feed both engines the same recorded token prefix. Near-tied logits can change argmax after small rounding changes; that explanation needs the actual margin and error, not an assumption. Perplexity on the same fixed text is `exp(mean negative log probability of the next recorded token)`; align the one-token prediction shift and any excluded positions.

Cache correctness needs both prompt and continuation coverage. Full prefill and sequential cached processing of the same IDs should agree within the recorded precision behavior. A continuation after a nonempty prefix exposes RoPE offsets and rectangular causal masks; repeated generation on a fresh sequence exposes stale cache length. These are manual verification cases for implementation, not tests or benchmark results supplied by this documentation change.

Measure correctness and speed separately. Debug downloads and synchronization distort performance. Record prompt tokens/s, decode tokens/s, VRAM/RAM, context length, and clearly defined achieved-bandwidth estimates against llama.cpp on the same file and hardware. A correct 0.6B GPU result establishes the math; it does not establish 32B offload speed or memory fit.

## Glossary

| Term | Meaning |
|---|---|
| Activation | Temporary tensor produced while computing the model |
| Accumulation | Combining products or values into a running sum |
| Bandwidth / latency | Bytes moved per second / time until work completes |
| Causal mask | Rule hiding key positions later than a query position |
| Coalescing | Neighboring lanes accessing nearby memory efficiently |
| Decode | Processing a newly generated token using a cached prefix |
| Dequantization | Reconstructing approximate weights from packed codes and scales |
| GEMM / GEMV | Matrix-matrix / matrix-vector multiplication |
| GQA | Multiple query heads sharing fewer key/value heads |
| Head | One attention subspace with its own query scores |
| Kernel / launch | Device function / submission of that function's parallel work |
| KV cache | Per-layer retained keys and values for past tokens |
| Logit | Vocabulary score before probability normalization |
| Occupancy | Resident warps relative to the SM's supported capacity |
| Prefill | Processing prompt tokens and populating their KV cache |
| Residual stream | Hidden representation updated by additive sublayer outputs |
| RMSNorm | Learned scaling after root-mean-square normalization |
| RoPE | Position-dependent rotations of query/key coordinates |
| SM / warp / lane | GPU multiprocessor / group of 32 threads / a thread's place in it |
| Softmax | Conversion of scores into a normalized probability distribution |
| Stream / event | Ordered queue of GPU operations / marker of queued progress |
| Stride | Storage distance between neighboring elements along an axis |
| Super-block | Quantization group containing codes and shared reconstruction data |
| SwiGLU | SiLU-activated gate multiplied by a separate expansion branch |
| Teacher forcing | Comparing predictions while supplying the same recorded input tokens |
| Tensor core | Hardware for supported matrix multiply-accumulate tiles |

## Sources

Checked on 2026-11-01. Config links track main; capture their revisions with the actual downloaded checkpoint when implementing. Shapes, cache sizes, uniform weight estimates, and bandwidth conversions here are derived calculations, not measurements of Jaden's PC.

- Official Qwen [0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json), [32B config](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json), and [Qwen3 technical report](https://arxiv.org/abs/2505.09388): model identity and architecture. The downloaded GGUF's metadata and tensor inventory remain authoritative for its storage.
- Transformers [Qwen3 model at v4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) and [RoPE utilities at that tag](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_rope_utils.py): operation order, head dimensions, norms, rotations, cache updates, and output head. Context7 was also consulted for current Transformers cache/forward documentation.
- llama.cpp at `36cbf415f1c72c199e956c00fed0418f22ca53f2`, the revision used in the loader wiki: [block definitions](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/ggml-common.h), [reconstruction routines](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/ggml-quants.c), CUDA mmvq, sampling, and eval-callback sources linked above. These pin format explanations; record the commit actually used for reference runs separately.
- NVIDIA [RTX Blackwell architecture whitepaper v1.1](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), Table 6, and [RTX 5070 family specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/): desktop device capacity, data rate, bus width, and bandwidth.
- NVIDIA CUDA Programming Guide, Best Practices Guide, cuBLAS reference, and floating-point guide linked above: execution, memory, timing, dense matrix operations, and rounding. Live documentation can describe a newer toolkit than the project's CUDA 12.8 minimum; use the installed toolkit's supported APIs when implementing. Context7 was consulted for CUDA execution/memory and [cudarc](https://github.com/chelsea0x3b/cudarc) host integration; no crate version is selected here.
- Transformer, RMSNorm, RoFormer, GQA, and SwiGLU papers linked in their sections explain the underlying ideas; the concrete Qwen3 implementation fixes how they are combined here.
