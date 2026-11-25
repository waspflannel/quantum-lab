# Weight loader background wiki

> **Background, written 2026-10-29 for the old Qwen3-32B plan.** The engine now runs Qwen3-14B fully on the GPU (see [DESIGN.md](../DESIGN.md)). Code names and limits on this page describe the engine as it was then, and some (`kernels.cu`, `CONTEXT_LEN`, `MAX_PER_LANE`) no longer exist.

Read this before the implementation chapters (no longer in the repo). It explains the storage and memory ideas those chapters assume. The target is dense Qwen3-32B on an RTX 5070 with 12 GB VRAM and 32 GB system RAM. It is background knowledge, not another implementation plan.

## Table of contents

- [Weights, tensors, and shapes](#weights-tensors-and-shapes)
- [How Qwen3-32B weights fit together](#how-qwen3-32b-weights-fit-together)
- [Dtypes and bytes per weight](#dtypes-and-bytes-per-weight)
- [Safetensors](#safetensors)
- [Shards and the index](#shards-and-the-index)
- [GGUF](#gguf)
- [Endianness and alignment](#endianness-and-alignment)
- [Mapping and the page cache](#mapping-and-the-page-cache)
- [RAM, VRAM, and PCIe](#ram-vram-and-pcie)
- [The 32B memory budget and offload](#the-32b-memory-budget-and-offload)
- [Pinned memory and asynchronous copies](#pinned-memory-and-asynchronous-copies)
- [Glossary](#glossary)
- [Sources](#sources)

## Weights, tensors, and shapes

Weights are numbers learned during training. In inference they stay fixed while the engine uses them to transform token representations and predict the next token. A checkpoint stores these learned numbers. Model settings describe how to use them; tokenizer files describe how text becomes token IDs.

A tensor is an array of numbers. Its shape lists the length of each axis: a vector has one axis, a matrix has two. Multiplying the dimensions gives its number of elements. A 5120 by 5120 matrix holds 26,214,400 weights. A scalar has no axes and one element; a tensor with a zero-length axis has no elements.

Shape describes logical values. Dtype describes their stored representation. A tensor's name identifies its job, and its byte range identifies its location. All four matter: a correctly sized byte range can still hold the wrong layer's matrix.

For the Hugging Face matrices below, shape means output rows by input columns. Each row is stored contiguously. A projection takes an input vector and produces one value per output row. GGML describes the contiguous dimension first, so its dimension lists can look reversed without the stored matrix needing a transpose.

## How Qwen3-32B weights fit together

The [official config](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) declares 64 layers, hidden width 5120, feed-forward width 25600, 64 query heads, 8 key/value heads, and head width 128. Its vocabulary has 151936 entries. Embeddings are untied and attention biases are disabled.

The embedding table turns a token ID into a hidden vector. Each layer applies attention, then a feed-forward network, adding each result back into the running hidden vector. Normalization controls the vector's scale. After the last layer, a final normalization and output matrix produce vocabulary scores.

These are the weight shapes derived from that config and the chapter's tensor inventory:

| Role | Hugging Face name ending | Shape |
|---|---|---|
| Token lookup | model.embed_tokens.weight | 151936 by 5120 |
| Before attention | input_layernorm.weight | 5120 |
| Query projection | self_attn.q_proj.weight | 8192 by 5120 |
| Key projection | self_attn.k_proj.weight | 1024 by 5120 |
| Value projection | self_attn.v_proj.weight | 1024 by 5120 |
| Query/key normalization | self_attn.q_norm.weight, k_norm.weight | 128 each |
| Attention output | self_attn.o_proj.weight | 5120 by 8192 |
| Before feed-forward | post_attention_layernorm.weight | 5120 |
| Feed-forward gate and expansion | mlp.gate_proj.weight, up_proj.weight | 25600 by 5120 each |
| Feed-forward contraction | mlp.down_proj.weight | 5120 by 25600 |
| Final normalization | model.norm.weight | 5120 |
| Vocabulary scores | lm_head.weight | 151936 by 5120 |

Layer-local names have the prefix model.layers.N., where N runs from 0 through 63. The embedding, final norm, and output head are global.

Queries describe what each token is looking for; keys help find relevant tokens; values supply the information combined by attention. There are 64 × 128 = 8192 query values but only 8 × 128 = 1024 key or value values per token. Groups of query heads share key/value heads. The output projection returns attention's 8192-wide result to width 5120. Dividing hidden width by query-head count would give the wrong head width.

The gate and up projections both expand the hidden vector. The activated gate controls the expanded values before down projection returns them to hidden width. Their intermediate values are temporary activations, not more stored weights. The 128-element Q/K norm weights are reused across heads. Untied embeddings mean the output head owns separate weights rather than borrowing the lookup table.

The config also gives RMS normalization epsilon 0.000001, RoPE theta 1000000, and maximum positions 40960. Epsilon is a small stabilizing value; RoPE encodes position by rotating query/key values. These settings guide computation rather than adding learned matrices. The declared storage dtype is BF16, but each tensor's actual metadata remains authoritative. These values are specific to this size, not defaults for every Qwen3 model.

## Dtypes and bytes per weight

A floating-point value stores a sign, an exponent controlling range, and fraction bits controlling precision. More range does not mean more precision.

| Storage type | Bits per value or effective weight | Bytes per weight | Meaning |
|---|---:|---:|---|
| FP32 / F32 | 32 | 4 | 8 exponent and 23 fraction bits |
| FP16 / F16 | 16 | 2 | 5 exponent and 10 fraction bits; narrower range |
| BF16 | 16 | 2 | 8 exponent and 7 fraction bits; FP32-like exponent range |
| Q4_K | 4.5 | 0.5625 | 144 bytes per 256 weights |
| Q8_0 | 8.5 | 1.0625 | 34 bytes per 32 weights |

FP16 and BF16 have different bit meanings despite equal size. Widening either to FP32 preserves its finite value, but cannot restore precision already lost in storage. Storage and computation dtypes can differ; expanding a whole checkpoint to FP32 can exhaust RAM.

Quantization approximates weights using small integers plus shared reconstruction information. In [GGML's block definitions](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/ggml-common.h), Q8_0 holds 32 signed bytes and a two-byte scale. Q4_K holds 128 bytes of packed four-bit values, 12 bytes of packed scales/minima, and two two-byte scale values for 256 weights. That overhead explains the effective rates above.

Those are block payload rates, excluding file metadata and alignment. Row lengths must obey the format's block divisibility rules. A Q4_K_M model label describes a choice of tensor types across a model; it does not promise every tensor uses Q4_K. Kernels must understand the exact packed format. Keeping it packed avoids storing a full floating-point copy.

## Safetensors

[The safetensors format](https://github.com/huggingface/safetensors/blob/main/README.md#format) begins with an eight-byte unsigned little-endian header length, followed by that many UTF-8 JSON bytes and then tensor data. The length excludes its own eight bytes. There is no magic signature. The header starts with an opening brace and may end in space padding.

Each tensor entry names its dtype, shape, and start/end offsets relative to the data section; the end is exclusive. The reserved __metadata__ entry is a string-to-string map. Data is contiguous, row-major, and little-endian. Tensor ranges must cover the data without holes or overlap; duplicate names are invalid. Scalars and empty tensors are allowed.

For supported whole-byte types, shape product times bytes per element must equal the range length. Bounds and arithmetic need validation before allocation. A structurally valid file still needs model-specific shape checks. Header padding does not justify assuming every tensor address meets a backend's alignment needs.

## Shards and the index

A sharded checkpoint divides tensors among files. The [official Qwen3-32B index](https://huggingface.co/Qwen/Qwen3-32B/blob/main/model.safetensors.index.json) routes names through weight_map to 17 safetensors shards. Its metadata reports total_size as 65,524,246,528 tensor bytes; this excludes file headers.

The index is a directory, not a substitute for shard headers. A layer can cross shard boundaries: layer 10's gate and up matrices are in different shards. The loader resolves each name to its designated file, then validates that file's tensor metadata. It need not concatenate files or open a shard once per tensor. Missing shards, duplicate tensors, mismatched routes, and paths escaping the model directory are errors.

## GGUF

GGUF is a separate binary container used by llama.cpp. It can carry floating-point or quantized tensors plus model and tokenizer metadata. Choosing the container does not itself quantize weights.

In version 3, the fixed header has four magic bytes spelling GGUF, a four-byte version, an eight-byte tensor count, and an eight-byte metadata count. Metadata entries have length-prefixed keys, type tags, and typed values such as numbers, strings, or arrays. Unlike safetensors, this metadata is not JSON.

Tensor descriptors contain a length-prefixed name, dimension count, dimensions, a GGML type, and an eight-byte offset relative to the tensor-data section. Payload size follows from dimensions and type/block rules. Padding aligns the data section and tensor starts. The general.alignment metadata value sets alignment; absent that key, it is 32 bytes. The local parser requires a nonzero power of two and checks padded tensor offsets and size overflow. See [gguf.cpp](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/ggml/src/gguf.cpp).

GGUF uses different tensor names from Hugging Face. Names must map to the same semantic roles, rather than being treated as interchangeable strings. Unsupported versions and packed types must be rejected before attempting computation.

## Endianness and alignment

Endianness is the order of bytes within a multi-byte number. Little-endian puts the least significant byte first. It does not reverse matrix rows or axes. Safetensors specifies little-endian. The checked llama.cpp GGUF reader reads native-endian values and detects an apparent host/file mismatch through the version field; do not assume it automatically swaps a foreign-endian file.

Alignment means an address or offset is a multiple of a required boundary. File alignment, operating-system mapping alignment, Rust typed-value alignment, and GPU buffer alignment are different requirements. A valid file offset alone does not prove a pointer is safe to interpret as a typed slice. Converting into suitably aligned owned storage is sometimes necessary. Alignment padding consumes bytes but represents no learned weights.

## Mapping and the page cache

Memory-mapping gives a file a range of virtual addresses. Accessing a page can make the operating system bring its contents from storage into RAM. The page cache holds file contents in RAM so later reads can reuse them. A mapping can borrow those cached pages without first copying the whole checkpoint into a separate application buffer.

Virtual size is the address range reserved; resident size is the portion currently in physical RAM. A huge mapping can succeed even when touching all of it would exceed RAM. Repeated eviction and rereading can make inference very slow. Mapping creates neither extra physical memory nor GPU storage.

The loaded model must own each mapping until its last borrowed tensor view is gone. Changing or truncating a mapped checkpoint can invalidate access or fault the process. A buffered fallback needs its own bounded storage and ownership.

Read-ahead asks the system to fetch pages before demand. It may help sequential loading, but consumes bandwidth and cache space. A warm-cache run reuses cached pages; a cold-cache run must fetch them from storage. Measure time until weights are usable, not just time to create mappings. Record cache state and peak resident memory separately.

## RAM, VRAM, and PCIe

| Resource | What it does here | Limitation |
|---|---|---|
| Storage | Keeps checkpoint files | Reads may stall on uncached pages |
| System RAM | Holds cached pages, CPU weights, and staging buffers | Shared with the OS and other programs |
| VRAM | Holds GPU weights, KV cache, and working buffers | Only the available device budget can be allocated |
| PCIe | Carries transfers between host and discrete GPU | Transfer time and synchronization are real costs |

Bandwidth means bytes moved per second; latency means the delay before work completes. GPU access to its own VRAM is generally much faster than fetching equivalent bytes across PCIe. CPU RAM bandwidth, storage bandwidth, and PCIe bandwidth constrain different stages; they are not interchangeable.

No measured bandwidth for Jaden's PC is assumed here. Effective rates depend on the actual link, storage, transfer size, and concurrent work. Copy time cannot be less than transferred bytes divided by achieved bandwidth. Overlap helps only where stages can run independently. Mapped CPU bytes still require an upload to become ordinary GPU-resident weights.

## The 32B memory budget and offload

Here GB means 1,000,000,000 bytes and GiB means 1,073,741,824 bytes. Keep reported device capacities and measured allocation bytes explicit about units.

The shapes above yield 487,598,336 parameters per layer. Across 64 layers, two separate 151936 by 5120 embedding/output matrices, and the final 5120-element norm, the total is **32,762,123,264 parameters**. These are derived counts, not an assumption that “32B” means exactly 32 billion.

| Representation | Weight payload estimate | GiB |
|---|---:|---:|
| All FP32 | 131.048 GB | 122.048 |
| All FP16 or BF16 | 65.524 GB | 61.024 |
| Hypothetical uniform Q8_0 rate | 34.810 GB | 32.419 |
| Hypothetical uniform Q4_K rate | 18.429 GB | 17.163 |

The sixteen-bit result exactly matches the official index's total_size. Quantized rows use total parameters times the block-average rate only to illustrate scale: real files mix types, some small tensors cannot use those block layouts, and padding and metadata add bytes. Inspect the actual tensor inventory for a placement budget.

Even the Q4_K estimate exceeds 12 GB VRAM. Sixteen-bit weights exceed both 32 GB RAM and the nominal combined 44 GB, before other uses. Quantization plus CPU/GPU placement is therefore needed for this target. RAM and VRAM remain separate pools with separate allocations.

Layer offload places some whole layers on GPU and keeps others on CPU. CPU layers compute from host weights; GPU layers compute from uploaded weights. The runtime moves intermediate activations across device boundaries. This differs from streaming each layer's weights over PCIe for every generated token, which repeatedly pays a much larger transfer cost. The loader establishes placement and ownership; the forward pass executes that plan.

Leave room for the OS, runtime, activations, scratch buffers, allocation padding, and KV cache. KV cache stores previously computed keys and values and grows with sequence length and concurrent sequences. Loading also has a peak: source pages, converted destinations, and staging buffers may coexist. Convert or upload bounded chunks and release temporary storage only after its consumers finish. A final model that fits can still fail during loading.

## Pinned memory and asynchronous copies

Pinned host memory is RAM kept available at stable physical locations for device transfers. It allows the GPU's transfer machinery to read a staging buffer without the OS paging it out. Ordinary mapped pages are not automatically registered as pinned CUDA transfer memory. Pinning consumes host resources, so a small reusable staging pool is preferable to pinning all weights.

An asynchronous copy queues work and lets the CPU continue before it finishes. That enables reading the next chunk while a previous chunk uploads, when the hardware and backend support overlap. An event records when queued work has completed. The source buffer must remain alive and unchanged until completion; a destination tensor is usable only after its upload completes.

The checked [llama-model-loader.cpp](https://github.com/ggml-org/llama.cpp/blob/36cbf415f1c72c199e956c00fed0418f22ca53f2/src/llama-model-loader.cpp) uses pinned staging and events in its non-mmap asynchronous upload path, checking backend support first. It waits before reusing buffers and synchronizes pending events before cleanup. These lifetime rules apply on errors too. Synchronous copying remains the starting point; overlap is worthwhile only if measured startup improves within the memory budget.

## Glossary

| Term | Meaning |
|---|---|
| Activation | Temporary values produced while running the model |
| Backend | Execution and memory support for a device such as CPU or CUDA GPU |
| Block | Group of weights sharing quantization information |
| Checkpoint | Saved model weights, often accompanied by config and tokenizer files |
| Dtype | Representation of stored or computed numbers |
| Element / parameter | One logical tensor value; a learned weight is a parameter |
| Kernel | Routine that performs computation on a particular representation/device |
| KV cache | Runtime storage of previous tokens' attention keys and values |
| Mapping | File-backed virtual address range |
| Metadata | Descriptions of values, shapes, types, or model settings |
| Offset | Byte distance from a stated starting point |
| Owner / view | Storage that controls lifetime / a borrowed description of part of it |
| Page fault | Event requiring the OS to resolve access to a virtual-memory page |
| Payload | Stored tensor bytes, excluding container descriptions and padding |
| Projection | Learned matrix transformation from one vector width to another |
| Quantization / dequantization | Approximation with compact values / reconstruction of approximate values |
| Resident | Currently present in physical memory |
| Shard | One file containing part of a checkpoint |
| Staging buffer | Temporary host storage used before a device upload |
| Tensor | Array with a shape and a numeric representation |

## Sources

Checked on 2026-10-29 against the official Qwen config and index linked above, the safetensors format description, and local /workspace/llama.cpp at revision 36cbf415f1c72c199e956c00fed0418f22ca53f2. The linked gguf.cpp, llama-model-loader.cpp, and ggml-common.h are pinned to that revision. The Qwen and safetensors links track main; record their exact revisions when implementing and measuring against a downloaded checkpoint. The chapter overview also linked the model implementations used for tensor roles.
