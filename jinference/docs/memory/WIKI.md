# Memory background wiki

> **Background, written 2026-11-09 for the old Qwen3-32B plan.** The engine now runs Qwen3-14B fully on the GPU (see [DESIGN.md](../DESIGN.md)). Code names and limits on this page describe the engine as it was then, and some (`kernels.cu`, `CONTEXT_LEN`, `MAX_PER_LANE`) no longer exist.

Read this before implementing [Component 5](../components/component-5-memory.md). It explains what the KV cache costs on Jaden's PC, why shrinking it matters now that Component 4 places layers between VRAM and the CPU, and how the four Component 5 techniques work. It is background teaching, not an implementation plan: it does not choose a KV format, a page size, an eviction policy or a cache store. Those are what Component 5 measures.

The only target here is dense Qwen3-32B as a Q4_K_M GGUF, on Windows 11 with an RTX 5070 (`sm_120`, 12,227 MiB reported), 32 GB of RAM and a Ryzen 7 9700X. The [weight loader wiki](../weight-loader/WIKI.md) covers file containers and memory mapping; the [GPU forward pass wiki](../gpu-forward/WIKI.md) covers the layer math, attention and the [append-and-attend model of the KV cache](../gpu-forward/WIKI.md#what-the-kv-cache-saves). This page builds on both and does not repeat them.

## How to read the numbers on this page

Every number below carries one of four labels.

- **Published:** stated by an authoritative source (Qwen's config, llama.cpp source at a pinned commit, a paper or official docs). The source is linked next to it or listed in [Sources](#sources).
- **Measured:** recorded on Jaden's PC in [`results/`](../../results/). Today that means Component 3 and Component 4 runs on Qwen3-0.6B and the environment in [`results/env-2026-11-06.md`](../../results/env-2026-11-06.md). Nothing about 32B has been measured on this PC.
- **Derived:** exact arithmetic from published or measured inputs, such as the bytes of a cache computed from its shape and element size. Derived numbers are as good as their inputs, but they are not observations.
- **Estimate:** a derived number that also depends on an assumption nobody has measured, such as how much VRAM is left for layers once the desktop and the CUDA context have taken theirs. Every estimate is a planning figure; Component 5 replaces it with a measurement.

Units follow the [weight loader wiki](../weight-loader/WIKI.md): capacities in MiB and GiB (2^20 and 2^30 bytes), because that is what `nvidia-smi`, the engine's budget line and Task Manager report.

## Table of contents

- [What the KV cache holds and why decode rereads it](#what-the-kv-cache-holds-and-why-decode-rereads-it)
- [Why its size matters now](#why-its-size-matters-now)
- [KV size for Qwen3-32B](#kv-size-for-qwen3-32b)
- [Where the cache lives: GPU layers and CPU layers](#where-the-cache-lives-gpu-layers-and-cpu-layers)
- [The engine today: F32 at full length](#the-engine-today-f32-at-full-length)
- [What a smaller cache buys: more GPU layers](#what-a-smaller-cache-buys-more-gpu-layers)
- [What a smaller cache buys: less memory traffic](#what-a-smaller-cache-buys-less-memory-traffic)
- [KV is not the only VRAM consumer](#kv-is-not-the-only-vram-consumer)
- [The four techniques and why this order](#the-four-techniques-and-why-this-order)
- [Muse research for Component 5](#muse-research-for-component-5)
- [KV cache quantization](#kv-cache-quantization)
- [Paged KV cache](#paged-kv-cache)
- [Eviction and compression: StreamingLLM and H2O](#eviction-and-compression-streamingllm-and-h2o)
- [Prompt caching](#prompt-caching)
- [Measuring quality: KLD, PPL and the missing logits dump](#measuring-quality-kld-ppl-and-the-missing-logits-dump)
- [What Component 5 is, and what it leaves to 6 and 7](#what-component-5-is-and-what-it-leaves-to-6-and-7)
- [Glossary](#glossary)
- [Sources](#sources)
- [Source limitations](#source-limitations)

## What the KV cache holds and why decode rereads it

Each layer's attention compares the newest token's query against the keys of every earlier token, then mixes their values. Old keys and values never change, so the engine keeps them: that store is the KV cache. The [GPU forward pass wiki](../gpu-forward/WIKI.md#what-the-kv-cache-saves) explains the append step.

The cost hides in the read side. To produce one token at position `p`, every layer reads all `p` cached keys and all `p` cached values once. Weights are also read once per token, so decode is a bandwidth problem with two parts: the weights (fixed size) and the KV cache (grows with every token). Early in a sequence the cache is noise next to the weights; near 8K it is not.

In Jinference the cache is laid out `[position, KV head, coordinate]` per layer, and keys are stored after Q/K norm and RoPE have been applied (code reading of `src/model/on_gpu.rs`, `src/model/on_cpu.rs` and `src/cpu/mod.rs`). Both facts matter later: the layout decides what a "block" is for quantization and paging, and stored-after-RoPE keys are tied to their absolute positions, which matters for eviction.

## Why its size matters now

Before Component 4, the whole model was on the GPU and the cache was a fixed tax. Component 4 changed the question. The engine now places layers: `--gpu-layers N` (llama.cpp `-ngl` units) puts the last N units in VRAM, the output head first, and `--vram-cap MiB` lets auto placement pick N under a budget. A placement that does not fit is refused before allocating ([`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md), measured on 0.6B).

Each GPU layer carries its own KV cache into VRAM. So every MiB of cache on a GPU layer is a MiB that a layer's weights could have used. Layers left on the CPU run on AVX2 kernels against DDR5, which is much slower per token than the GPU against GDDR7. Shrinking the cache is therefore the most direct way Component 5 can move layers from the CPU to the GPU, and moving layers is how decode on 32B gets faster.

## KV size for Qwen3-32B

Qwen3-32B has 64 layers, 8 KV heads and head width 128 (published, [Qwen3-32B `config.json`](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)). Per layer per token the cache holds K and V for every KV head:

- Elements per layer per token: 2 × 8 × 128 = **2,048** (derived).

Multiply by bytes per element. F32 and F16 are plain. For 8-bit and 4-bit the table uses llama.cpp's `q8_0` and `q4_0` block formats at the pinned commit as concrete examples, because their layouts are fixed: `block_q8_0` is one F16 scale plus 32 int8 values, 34 bytes per 32 elements (8.5 bits each); `block_q4_0` is one F16 scale plus 16 bytes of nibbles, 18 bytes per 32 elements (4.5 bits each) (published, [`ggml-common.h` at `6c01da627`](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-common.h)). The 2,048 elements split into 64 such blocks. Other 8-bit or 4-bit formats (FP8 with per-tensor scales, KIVI's grouped 2-bit, `q4_1`, `q5_0` and so on) carry different scale overhead, so their sizes are close to these rows but not equal to them.

| KV type | Per layer per token | Per layer at 8,192 tokens | All 64 layers at 8,192 | All 64 layers, per token |
|---|---:|---:|---:|---:|
| F32 (the engine today) | 8,192 B = 8 KiB | 64 MiB | 4,096 MiB = 4 GiB | 512 KiB |
| F16 (llama.cpp default) | 4,096 B = 4 KiB | 32 MiB | 2,048 MiB = 2 GiB | 256 KiB |
| `q8_0` | 2,176 B = 2.125 KiB | 17 MiB | 1,088 MiB ≈ 1.06 GiB | 136 KiB |
| `q4_0` | 1,152 B = 1.125 KiB | 9 MiB | 576 MiB = 0.5625 GiB | 72 KiB |

All rows are derived from the shapes above and, for the block rows, the pinned layouts. They are payload only: no allocator rounding, no padding.

[DESIGN.md](../DESIGN.md)'s "256 KB per token at 16-bit, ~2 GB at 8K" is the F16 row. It describes a 16-bit cache, not the F32 cache the engine allocates today, which is twice that.

Savings across all 64 layers at 8K (derived from the table):

| Change | Saves |
|---|---:|
| F32 → F16 | 2,048 MiB (2 GiB) |
| F16 → `q8_0` | 960 MiB (about 1 GiB) |
| F32 → `q8_0` | 3,008 MiB (about 3 GiB) |
| F16 → `q4_0` | 1,472 MiB |
| F32 → `q4_0` | 3,520 MiB |

The first step down, F32 to F16, is the largest single saving on the table, and it is not quantization at all.

## Where the cache lives: GPU layers and CPU layers

A layer's attention and its cache sit on the same device; otherwise every token would pay to move the cache. In the engine, GPU units carry their KV into VRAM, and CPU-resident layers keep theirs in RAM as plain `Vec<f32>` (code reading, `src/model/mod.rs`). The budget line Component 4 prints lists weights, KV and workspace for each device separately.

So a format change has two effects, one per device:

- **On GPU layers** it frees VRAM, which is what lets more layers move to the GPU.
- **On CPU layers** it frees RAM inside the engine's fixed 26 GiB planning budget ([`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md)), and it cuts the bytes the CPU attention reads from DDR5 per token.

The "about 1 GiB" and "about 3 GiB" savings above are for all 64 layers. Only the GPU layers' share lands in VRAM; the rest lands in RAM. If, say, 26 of 64 layers are on the GPU, F32 → F16 frees 26 × 32 = 832 MiB of VRAM and 38 × 32 = 1,216 MiB of RAM (derived from an assumed split). A format can be applied on both devices, but the CPU and GPU attention paths each need their own dequantizing read, and both must be checked.

## The engine today: F32 at full length

On origin/main after Component 4 ([PR #13](https://github.com/waspflannel/inference-lab/pull/13)):

- Every placed layer gets an F32 K buffer and an F32 V buffer sized for the full `CONTEXT_LEN` of 8,192 positions, allocated up front, whether the prompt is 5 tokens or 8,000 (code reading, `kv_len` and `kv_cache_bytes` in `src/model/mod.rs`; `CONTEXT_LEN` is also hard-coded in `src/gpu/kernels.cu`).
- That is 64 MiB per GPU layer at 8K; llama.cpp's default F16 cache is 32 MiB per layer (stated in [`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md); derived from the shapes). At the same VRAM, Jinference therefore fits fewer GPU layers than llama.cpp before anyone talks about 8-bit or 4-bit.
- The same gap shows on 0.6B: Jinference's F32 cache for 8,192 positions is 1,792 MiB against llama.cpp's 896 MiB F16 cache (derived, recorded in [`comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md)), and peak VRAM was 4,468 MiB against 3,263 MiB (measured, same file).
- The GPU attention kernel and the CPU `attention` function both read F32 keys and values directly.

Choosing and shrinking the cache type is Component 5's job; Component 4 only places whatever cache exists. The placement code already sums KV bytes into each device's budget through `kv_cache_bytes`, so a smaller format shows up in placement as soon as that function reports it.

## What a smaller cache buys: more GPU layers

To turn MiB into layers you need the size of a layer. From the Qwen3-32B shapes and llama.cpp's Q4_K_M rule (most matrices Q4_K at 144 bytes per 256 weights; `attn_v` and `ffn_down` in Q6_K at 210 bytes per 256 in 32 of the 64 layers), a layer's packed weights are 261.6 MiB (Q4_K variant) or 295.1 MiB (Q6_K variant), 278.4 MiB on average (derived; the derivation is spelled out in the Component 4 wiki, see [Source limitations](#source-limitations)). The 32B tensor type mix has not been read from the real file on this PC.

Cost of one GPU layer at 8K, average weights plus its KV (derived):

| KV type | Weights + KV per GPU layer |
|---|---:|
| F32 | 278.4 + 64 = 342.4 MiB |
| F16 | 278.4 + 32 = 310.4 MiB |
| `q8_0` | 278.4 + 17 = 295.4 MiB |
| `q4_0` | 278.4 + 9 = 287.4 MiB |

How many layers fit then depends on how much VRAM is left for layers after the desktop, the CUDA context, the 512 MiB headroom the engine keeps, the output head (608.6 MiB in Q6_K, derived) and the work buffers. None of that is measured for 32B. Two illustrative budgets, both **estimates**: about 9,000 MiB for layers with a short prompt, and about 6,500 MiB with an 8K prompt (whose work buffers take about 2.5 GiB, next section).

| KV type | Layers in ~9,000 MiB | Layers in ~6,500 MiB |
|---|---:|---:|
| F32 | 26 | 18 |
| F16 | 28 | 20 |
| `q8_0` | 30 | 22 |
| `q4_0` | 31 | 22 |

Every cell is an estimate: average layer size, an assumed budget, rounded down. Real placements can differ by a layer either way depending on which layers carry Q6_K. The shape of the result is the useful part: F32 → F16 is worth about two GPU layers here, F16 → 8-bit about two more, and 8-bit → 4-bit at most one, because once the cache is small the weights dominate each layer's cost. Put another way, each GiB freed is worth about three GPU layers at F16-sized layers (1,024 ÷ 310.4 ≈ 3.3, derived).

Whether those layers turn into tok/s is a measurement. On 0.6B, moving from `--gpu-layers 15` to all-GPU raised short decode from 81.1 to 233.4 tok/s (measured, single runs, [`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md)), but 0.6B's tiny matrices make CPU overhead weigh more than it will on 32B. The 32B curve is unmeasured.

## What a smaller cache buys: less memory traffic

At position `p`, each layer reads `p` × (bytes per layer per token) of cache. Compare that with the layer's own weights, which decode reads in full every token (derived from the tables above, average layer):

| KV type | Cache read per layer at p = 8,192 | As a share of that layer's 278.4 MiB of weights | At p = 318 |
|---|---:|---:|---:|
| F32 | 64 MiB | 23% | 2.5 MiB (0.9%) |
| F16 | 32 MiB | 11.5% | 1.2 MiB |
| `q8_0` | 17 MiB | 6.1% | 0.7 MiB |

So the traffic benefit of a smaller cache is real only late in long sequences, while the capacity benefit is paid on every run, because the engine allocates the full 8K up front. That asymmetry is why capacity, not speed, is the headline reason for KV quantization on this PC, and why the tok/s gain from a smaller format alone may be small on short prompts. On CPU layers the same reads come from DDR5, so the traffic share matters more there than on the GPU.

Smaller formats are not free on the read side: the attention kernel must dequantize. Whether that extra arithmetic costs more than the bytes it saves depends on the kernel, which is why tok/s is measured, not assumed.

## KV is not the only VRAM consumer

Component 4 sizes work buffers to the prompt length on both devices. For 32B that is about 312 KiB per token per side, so an 8K prompt costs about 2.5 GiB of VRAM that could otherwise hold about 7 layers (stated in [`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md); derived from the activation shapes, not measured on 32B). That is larger than the entire F16 cache for 64 layers.

Fixing it is chunked prefill, which is [Component 6](../components/component-6-kernel-speed.md), not Component 5. It belongs on this page only as context: when Component 5 measures "extra layers fit", the prompt length used must be recorded, because the workspace can swamp the KV saving on long prompts.

## The four techniques and why this order

[Component 5](../components/component-5-memory.md) lists four techniques, and says to add each to the previous best:

1. **KV cache quantization.** Lossy (small). Report KLD/PPL.
2. **Paged KV cache.** Must preserve output: identical tokens.
3. **KV eviction / compression** (StreamingLLM, H2O). Lossy. Report PPL on long text.
4. **Prompt caching.** Lossless: identical tokens to a cold run.

Keep that order. The reasons:

- **Quantization comes first because it pays on this PC immediately.** It shrinks every allocated cache byte, on both devices, at batch 1 with one sequence, which is exactly the engine's workload. Its saving converts straight into GPU layers, as above. It is also the format decision every later step builds on: pages hold quantized blocks, eviction drops them, the prompt cache stores them.
- **Paging comes second because it is plumbing.** At batch 1 with one sequence its direct win is small: it stops reserving the full 8K up front, but a placement that must survive an 8K run still has to budget for 8K. Its value is that it makes the next two techniques simple: evicting a block, or sharing a prefix's blocks, is a table edit instead of a buffer copy.
- **Eviction comes third** because it needs block-level bookkeeping to be cheap, and because it changes output, so it should be measured against a settled, lossless baseline.
- **Prompt caching comes last** because it reuses whatever format and block structure the first three settled on. Doing it earlier means rewriting the cache store each time the format changes.

The lossy/lossless split also decides the checks. Lossy steps are judged by KLD and PPL against a reference. Lossless steps are judged by identical tokens; if tokens change, it is a bug, not a tradeoff.

## Muse research for Component 5

### What Muse is

[gauravjain14/muse-okc-submissions](https://github.com/gauravjain14/muse-okc-submissions) at commit `30a2bcf` is a set of five H200 Open Kernel Challenge workloads for Muse Spark: attention decode, BF16 projection, MoE W4A16, a prefill layer and a decode layer. Those kernels were already tuned; the submissions are experiments that improved them further. The project read it on 2026-11-09 and compared it with the Jinference engine.

It is not a Qwen3 engine and not a design for 12 GB offload. Its challenge speedups are H200 kernel timings, not Jinference tok/s, and none of them should be quoted as an expected gain here.

### How to use it

Treat every idea as a candidate to reimplement and measure on this RTX 5070 (`sm_120`), against the current Jinference kernels and against llama.cpp on this PC. Anything that could realistically speed up or improve the engine should be considered, even if the source targeted Hopper. Do not set an idea aside only because it was demonstrated on H200.

Do not port Hopper-only ISA (`sm_90a`, WGMMA) as-is; reimplement the idea with what this GPU has. The root repository is Apache-2.0, but some third-party blocks and challenge starter tools carry separate terms, so prefer reimplementing ideas over copying code. A/B one technique at a time on an already-tuned path, and record results even when slower.

### The Component 5 takeaway

**Consider and measure a lower-precision KV cache before building elaborate paging.**

Component 5 already lists quantization first; keep that order. Lower precision helps twice: capacity (more GPU layers, from the tables above) and memory traffic (fewer bytes per attention read, which matters late in long sequences and on CPU layers). Measure both sides on this PC: quality as KLD/PPL against a 16-bit cache and against llama.cpp at the same KV type, and cost as VRAM, layers that fit and decode tok/s. In this engine the first rung is F16, which already halves the cache without any block scales.

### Other Muse ideas, for Component 6

These are listed so the picture is complete. They are not Component 5 work.

- **Tensor-core prefill GEMM kept separate from packed decode matvec.** Prefill is a matrix-matrix multiply; decode is a packed quantized matvec. Component 3's 318-token prefill ran at 0.07× llama.cpp (measured, [`comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md)).
- **Bounded tile unpack.** Already done in Component 4 for correctness: the GPU matvec walks a row one super-block at a time, so 5,120, 8,192 and 25,600-wide rows are handled in full.
- **Tiled GQA and split-KV attention.** Tile the attention work and split a long cache across the GPU. Relevant to Component 5 only in that the attention kernel will have to read whatever KV format Component 5 picks.
- **CUDA graph replay** for the decode step, to cut launch overhead at batch 1.
- **More fusion** where it removes launches and memory round-trips without changing results beyond rounding.
- **Shape-specific dispatch:** kernels chosen for Qwen3-32B's known shapes and for prefill versus decode.

### What does not transfer as-is

- Hopper-only assembly and `sm_90a` / WGMMA code.
- NVFP4 and BF16 compression formats. This GGUF path stores weights as Q4_K and Q6_K, and the RTX 5070 path here does not use those formats.
- MoE expert scheduling. Qwen3-32B is dense.
- Multi-GPU tensor and expert parallel plumbing (TP8, EP8). This engine is single-user on one 5070.
- Challenge leaderboard speedups as a promise of Jinference tok/s.

### What Muse does not answer

Muse does not explain Component 3's long-prompt divergence (identical to llama.cpp for 49 tokens, then different; cause unresolved). It also does not make 32B fit: Component 4 already did the placement, full-width packed math and memory budget work. Muse informs how to spend the VRAM, not whether the model loads.

## KV cache quantization

**What it is.** Store K and V in fewer bits than the engine computes them in. For this engine the ladder is F32 (today) → F16 → 8-bit → 4-bit. F16 is a plain element type; 8-bit and 4-bit formats group values into blocks that share a scale.

**Why it matters here.** It is the capacity lever from [the tables above](#what-a-smaller-cache-buys-more-gpu-layers): more GPU layers at the same VRAM, more RAM headroom for CPU layers, fewer bytes per attention read at long context.

**How it works, in plain words.** When a new token's K and V are written (in the engine, right after Q/K norm and RoPE), split each into blocks, compute a scale per block, round each value to the small integer that scale implies, and store integers plus scale. When attention reads the cache, rebuild approximate values from integers and scale, in registers, and do the dot products and softmax in F32 as today. Nothing else in the layer changes. The block is usually a run of consecutive values along the head dimension (llama.cpp's `q8_0` and `q4_0` use 32), so one 128-wide head row is four blocks.

**K and V are not the same problem.** KIVI (Liu et al. 2024) observed that keys have a few channels with consistently large magnitude, while values do not. It quantizes keys per channel (scale shared down a coordinate across tokens) and values per token (scale shared across a token's coordinates), and keeps the most recent tokens in full precision until a group fills (published, [KIVI paper](https://arxiv.org/abs/2402.02750), [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI)). The lesson for this engine is that K and V may deserve different types or groupings. llama.cpp exposes that directly: `-ctk` and `-ctv` take separate types from `f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`, default `f16` (published, [completion README at `6c01da627`](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/tools/completion/README.md)). vLLM's FP8 KV cache stores 8-bit floats with scales and is the serving-engine reference for an 8-bit float format ([vLLM quantized KV cache docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)).

**Comparing against llama.cpp.** At the pinned commit, llama.cpp requires flash attention for a quantized V cache and turns it on when flash attention is `auto` (published, [`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-context.cpp)). Component 3's llama.cpp runs already resolved `auto` to enabled (measured). So a speed comparison at `-ctv q8_0` is against llama.cpp's fused attention, which Jinference will not have until Component 6; quality comparisons are unaffected.

**What "done" looks like.** The component doc's "KV format chosen", backed by a table: for each candidate type, KLD and PPL against the 16-bit cache and against llama.cpp at the same type, VRAM saved, GPU layers that fit, decode tok/s, all at a recorded prompt length. The engine's current F32 cache is the starting row, so the F32 → F16 step is measured too.

**Pitfalls.**

- Calling 8-bit sizes exact when the format has not been pinned. Scales and grouping set the real overhead.
- Judging speed only on short prompts, where the cache is a tiny share of traffic.
- Forgetting the CPU path. CPU layers have their own attention and need their own dequantizing read, checked against the same reference.
- Changing quantization and the attention kernel in one step. One technique at a time, A/B on an already-tuned path.
- Assuming F16 KV is lossless relative to F32. It is a rounding change; Component 3 listed F32 versus F16 KV as one unmeasured possible contributor to the 49-token divergence, so the F16 step should be checked against llama.cpp agreement too, without assuming which way it moves.

## Paged KV cache

**What it is.** Instead of one buffer of 8,192 positions per layer, the cache is a pool of fixed-size blocks (say, some tens of tokens each), and each sequence has a block table that maps its logical positions to physical blocks, the way a page table maps virtual addresses to physical memory. Blocks are taken from the pool as the sequence grows.

**Why it matters here.** At batch 1 with one sequence, the direct win is small: VRAM in use tracks the real length instead of the reserved 8K, but a placement that must not fail at 8K still budgets for 8K. The real value is structural. Eviction becomes "free a block and patch the table", and prompt caching becomes "point the new sequence's table at the stored prefix's blocks". That is why the component doc calls it the base for the last two techniques.

**How it works, in plain words.** A block allocator hands out and takes back blocks; a block table per sequence lists them in order; the attention kernel, instead of indexing `position × row size`, looks up the block for each run of positions and reads inside it. In this engine there would be one pool per device, since GPU layers' blocks are in VRAM and CPU layers' blocks in RAM, and the CPU and GPU attention paths would both follow the table.

**Reference.** vLLM's PagedAttention is the reference design (published, Kwon et al. 2023, [paper](https://arxiv.org/abs/2309.06180), [vllm-project/vllm](https://github.com/vllm-project/vllm)). It was built for many concurrent sequences, where fragmentation and sharing dominate; this engine has one.

**What "done" looks like.** Tokens identical to the contiguous cache, plus VRAM at several sequence lengths and decode tok/s.

**Pitfalls.**

- Changing the order of the attention sums. If the paged kernel reduces scores in a different order than the contiguous one, rounding changes and greedy tokens can flip. "Identical tokens" is the bar, so keep the order or prove it does not matter on the recorded prompts.
- Block size. Too small and the table lookups and partial blocks cost time; too large and the memory saving shrinks. It interacts with the quantization block (a page should hold whole quantization blocks).
- Building it before the format is chosen, then rebuilding it when the format changes.

## Eviction and compression: StreamingLLM and H2O

**What it is.** Keep only part of the cache. StreamingLLM keeps a handful of the very first tokens, which models use as "attention sinks", plus a sliding window of recent tokens (published, Xiao et al. 2023, [paper](https://arxiv.org/abs/2309.17453), [mit-han-lab/streaming-llm](https://github.com/mit-han-lab/streaming-llm)). H2O keeps the "heavy hitters", tokens that have received the most attention so far, plus recent tokens (published, Zhang et al. 2023, [paper](https://arxiv.org/abs/2306.14048), [FMInference/H2O](https://github.com/FMInference/H2O)).

**Why it matters here.** It caps cache memory regardless of length, so context could go past 8K without the cache growing. Today the engine cannot go past 8,192 positions at all: `CONTEXT_LEN` is a constant in both Rust and CUDA. Qwen3-32B's config lists 40,960 positions (published, `config.json`), so the model itself is not the 8K limit.

**How it works, in plain words.** On top of the paged cache, a policy decides which blocks or tokens to drop when the budget is reached. StreamingLLM's policy needs only positions. H2O's needs accumulated attention scores per cached token, so the attention kernel must export something it otherwise throws away.

**What "done" looks like.** A tradeoff table: cache memory, PPL on long text against the full cache, and quality on long prompts, compared with the trends the papers report.

**Pitfalls.**

- **RoPE and stored keys.** Jinference stores keys after RoPE, rotated for their absolute positions. StreamingLLM assigns positions by place in the cache rather than in the original text, so it needs keys stored before rotation (rotate when read) or re-rotated when the window shifts. This is a format decision to make knowingly.
- **H2O versus fused attention.** Fused or flash attention (Component 6) never materializes the score matrix, which is what H2O needs. Exporting per-token score sums from a fused kernel is possible but is extra work in a kernel that does not exist yet.
- It is lossy by design. A long-text PPL increase is the expected result to quantify, not a bug.

## Prompt caching

**What it is.** Save the KV cache of prompt prefixes already processed, such as a system prompt or the earlier turns of a chat, and reuse it the next time the same prefix appears, processing only the new suffix.

**Why it matters here.** Prefill with offloaded layers is slow: CPU layers do their own prefill, and that is expected to be slow for 32B at 8K ([`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md), limitations). For one user chatting, each turn repeats everything before it. Reusing that prefix cuts time to first token on every turn after the first.

**How it works, in plain words.** Hash the prompt in token-ID space, usually per block so a partial match still helps; look up the longest stored prefix; restore its K and V into the layers' caches on the right devices; run prefill on the suffix only, starting at the next position. Because a restored prefix always starts at position 0, its keys are already rotated for the right positions. Stored caches can live in RAM or on disk.

**Size of what is stored** (derived from the size table, all 64 layers): a 2,000-token prefix is 1,000 MiB at F32, 500 MiB at F16 and about 266 MiB at `q8_0`. Kept in RAM, that competes with the weights and CPU-layer caches inside the 26 GiB planning budget; on disk, restore speed depends on the drive, which nobody has measured on this PC. This is another reason prompt caching comes after the format is chosen.

**References.** vLLM automatic prefix caching ([design doc](https://docs.vllm.ai/en/latest/design/prefix_caching.html)); SGLang RadixAttention, which keeps prefixes in a radix tree (published, Zheng et al. 2023, [paper](https://arxiv.org/abs/2312.07104), [sgl-project/sglang](https://github.com/sgl-project/sglang)); llama.cpp server's prompt cache for single-user behavior. At the pinned commit the server has `--cache-prompt` (default on), `--cache-reuse N`, `--cache-ram N` (default 8,192 MiB) and `--slot-save-path` (published, [server README at `6c01da627`](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/tools/server/README.md)).

**What "done" looks like.** Tokens identical to a cold run, and a table of cold versus warm time to first token, compared with llama.cpp server with its cache on.

**Pitfalls.**

- **Batch shape and rounding.** llama.cpp's own README warns that, depending on the backend, logits are not guaranteed bit-for-bit identical across batch sizes, so prompt caching can change results (published, same README). Jinference's bar is identical tokens: prefill of a suffix is a different batch shape from prefill of the whole prompt, so this must be measured, not assumed.
- **Stale caches.** A stored prefix is only valid for the same model file, KV format and tokenizer. Key the store on all three.
- **TTFT boundaries.** Record what the warm number includes (lookup, restore copy, suffix prefill) so it compares fairly with llama.cpp's.

## Measuring quality: KLD, PPL and the missing logits dump

Two of the four techniques are lossy and must report KLD and PPL. Both need more than greedy tokens:

- **KLD** compares two engines' full next-token distributions at every position, so it needs the logits (or log-probabilities) for all 151,936 vocabulary entries per position.
- **PPL** needs the log-probability the engine gives to each actual next token of a reference text.

Jinference has no logits dump yet, so neither can be measured today ([`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md) leaves its KLD/PPL columns empty for that reason). The llama.cpp side already has a recipe in that file (`llama-perplexity` with `--kl-divergence-base`). Component 5's quality checks will need a Jinference dump in a form that recipe can compare against. This page records the gap; it does not design the dump.

Until then, greedy token match is the only Jinference-versus-llama.cpp check, and it is weak: Component 3's long 0.6B prompt matched llama.cpp for 49 tokens and then diverged, cause unresolved, and every Component 4 placement reproduced that same Jinference text (measured). A KV format change that moves the divergence point earlier or later says little without the logit margins behind it.

## What Component 5 is, and what it leaves to 6 and 7

Component 5 is the KV cache: its format, its storage, what is kept, and what is reused. It owns the four techniques above and the numbers that go with them.

It leaves:

- **[Component 6, kernel speed](../components/component-6-kernel-speed.md):** fused / flash attention, kernel fusion, CUDA graphs, tensor-core GEMM for prefill, chunked prefill (the fix for the 2.5 GiB prompt workspace) and CPU/GPU overlap. Flash attention will have to read Component 5's chosen KV format, which is one reason to pick a format that dequantizes cheaply in a tiled kernel.
- **[Component 7, speculative decoding](../components/component-7-speculative-decoding.md):** a draft model, n-gram lookup, tree drafts and lookahead. The draft model needs its own KV cache, and rejected draft tokens must be rolled back out of the target's cache: a length reset in a contiguous cache, freeing tail blocks in a paged one.
- **[Component 4, scale to 32B](../components/component-4-scale-to-32b.md)** is done for placement; Component 5 only changes what each placed layer's cache costs. The 1.7B placement curve and the 32B 8K row from Component 4 are still unmeasured, and Component 5's "extra layers fit" numbers will only mean something once that 32B row exists.

## Glossary

- **KV cache:** each layer's stored keys and values for every earlier token.
- **Per layer per token:** 2,048 cached elements for Qwen3-32B (2 × 8 KV heads × 128).
- **GPU layer / CPU layer:** a layer whose weights, attention and cache are in VRAM / in RAM.
- **`-ngl` unit:** llama.cpp's placement unit: layers in order, then the output head; the last N go to the GPU. `--gpu-layers N` in Jinference.
- **F32 / F16:** 32-bit and 16-bit floats; 4 and 2 bytes per element.
- **Block quantization:** storing groups of values as small integers plus a shared scale per group.
- **`q8_0`, `q4_0`:** llama.cpp block formats: 32 values plus one F16 scale, 34 and 18 bytes.
- **`-ctk`, `-ctv`:** llama.cpp's options for the K and V cache types.
- **Per-channel / per-token quantization:** a scale shared down one coordinate across tokens / across one token's coordinates.
- **Block table:** a sequence's list of physical cache blocks, in logical order.
- **Attention sink:** an early token that attention keeps weighting heavily regardless of content; StreamingLLM keeps these.
- **Heavy hitter:** a token that has received a lot of attention so far; H2O keeps these.
- **Prefix cache:** stored KV for a prompt prefix, reused when a later prompt starts the same way.
- **TTFT:** time to first token: prefill plus the first sampled token.
- **KLD:** Kullback-Leibler divergence between two engines' next-token distributions.
- **PPL:** perplexity, the exponential of average negative log-likelihood on a reference text.
- **Workspace:** temporary activation buffers, sized to tokens per pass.

## Sources

Model:

- Qwen3-32B `config.json`: https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json

llama.cpp, pinned to commit `6c01da6278ab6c69ed67d9124806b50d2b299ba7` (release b12177, the build in [`results/env-2026-11-06.md`](../../results/env-2026-11-06.md)):

- `q8_0` and `q4_0` block layouts: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-common.h
- `-ctk` / `-ctv` and their allowed types: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/tools/completion/README.md
- Quantized V cache requires flash attention: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-context.cpp
- Server prompt cache options and the batch-size determinism note: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/tools/server/README.md
- Q4_K_M type rules (for the per-layer sizes): https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-quant.cpp

Research and reference implementations named by the Component 5 doc:

- Liu et al. 2024, KIVI: https://arxiv.org/abs/2402.02750, code: https://github.com/jy-yuan/KIVI
- vLLM quantized KV cache: https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html
- Kwon et al. 2023, PagedAttention: https://arxiv.org/abs/2309.06180, code: https://github.com/vllm-project/vllm
- Xiao et al. 2023, StreamingLLM: https://arxiv.org/abs/2309.17453, code: https://github.com/mit-han-lab/streaming-llm
- Zhang et al. 2023, H2O: https://arxiv.org/abs/2306.14048, code: https://github.com/FMInference/H2O
- vLLM automatic prefix caching: https://docs.vllm.ai/en/latest/design/prefix_caching.html
- Zheng et al. 2023, SGLang / RadixAttention: https://arxiv.org/abs/2312.07104, code: https://github.com/sgl-project/sglang

Muse kernel experiments:

- gauravjain14/muse-okc-submissions at commit `30a2bcf`: https://github.com/gauravjain14/muse-okc-submissions

Project:

- Component 5 doc: [`docs/components/component-5-memory.md`](../components/component-5-memory.md)
- Design: [`docs/DESIGN.md`](../DESIGN.md)
- Component 3 results: [`results/comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md)
- Component 4 results: [`results/comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md)
- Benchmark environment: [`results/env-2026-11-06.md`](../../results/env-2026-11-06.md)
- Component 4 implementation: https://github.com/waspflannel/inference-lab/pull/13

## Source limitations

- **Nothing about 32B has been measured on this PC.** The Qwen3-32B GGUF was not on disk for Component 4. Every 32B VRAM, layer-count and traffic figure here is derived or an estimate; the 32B 8K row and the 1.7B placement curve in [`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md) are still empty.
- **The per-layer weight sizes come from the Component 4 wiki**, which, with the project's shared Muse page (`docs/muse-okc-ref.md`), lives on [PR #12](https://github.com/waspflannel/inference-lab/pull/12), still open and unmerged. This page restates the Muse memory takeaways itself instead of linking there. The 32B tensor type mix behind those sizes is derived from llama.cpp's quantizer rule, not read from the real file.
- **No logits dump exists.** Jinference cannot report KLD or PPL yet, so every quality statement on this page is about what to measure, not a measurement.
- **The 0.6B speeds quoted are single runs**, no warmup, with desktop apps open ([`comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md)). Treat them as signs, not results.
- **The 8-bit and 4-bit sizes use llama.cpp's `q8_0` and `q4_0` layouts** as examples. Component 5 may choose another format, whose overhead will differ.
- **Engine facts are a code reading** of origin/main at merge commit `855e611`. Nothing was compiled or run for this page.
- **The Muse takeaways come from a read-only comparison** of that repository at `30a2bcf` with the engine; no Muse kernel was ported or timed on this PC.
- **Paper descriptions are summaries.** Quoted behaviors (KIVI's per-channel keys and per-token values, StreamingLLM's sinks, H2O's heavy hitters) are from the papers; their reported speedups and memory ratios are not repeated here because none were measured on this PC.
