# Scale to Qwen3-32B background wiki

> **Background, written 2026-11-08 for the old Qwen3-32B plan.** The engine now runs Qwen3-14B fully on the GPU (see [DESIGN.md](../DESIGN.md)). Code names and limits on this page describe the engine as it was then, and some (`kernels.cu`, `CONTEXT_LEN`, `MAX_PER_LANE`) no longer exist.

Read this before implementing [Component 4](../components/component-4-scale-to-32b.md). It explains why the engine that runs Qwen3-0.6B cannot simply open the Qwen3-32B file, where every byte has to live on Jaden's PC, and how CPU work, GPU work and transfers over PCIe trade off. It is background teaching, not an implementation plan: it does not choose a placement, a kernel design or a schedule. Those are what Component 4 measures.

The only target here is dense Qwen3-32B as a Q4_K_M GGUF, on Windows 11 with an RTX 5070 (12 GB VRAM) and 32 GB of system RAM. The [weight loader wiki](../weight-loader/WIKI.md) covers file containers and memory mapping; the [GPU forward pass wiki](../gpu-forward/WIKI.md) covers the layer math and the Q4_K/Q6_K formats. This page builds on both.

## How to read the numbers on this page

Every number below carries one of four labels. Mixing them up is the most common way capacity planning goes wrong.

- **Published:** stated by an authoritative source (Qwen's config, Hugging Face file metadata, NVIDIA or AMD spec pages, llama.cpp source at a pinned commit). The source is linked next to it.
- **Measured:** recorded on Jaden's PC in [`results/`](../../results/). Today that means the Component 3 run on Qwen3-0.6B and the environment in [`results/env-2026-11-06.md`](../../results/env-2026-11-06.md). Nothing about 32B has been measured on this PC yet.
- **Derived:** exact arithmetic from published or measured inputs, such as the byte size of a tensor computed from its shape and block format. Derived numbers are as good as their inputs, but they are not observations.
- **Estimate:** a derived number that also depends on an assumption nobody has measured, such as how much VRAM the CUDA context takes. Every estimate here is a planning figure, not a result. Component 4 replaces them with measurements.

A **theoretical ceiling** is a special kind of derived number: the best case a spec allows, such as peak memory bandwidth. Real code reaches some fraction of it. A ceiling tells you what cannot happen (decode cannot be faster than this), not what will happen.

## Table of contents

- [Bytes, GB and GiB](#bytes-gb-and-gib)
- [The model: verified Qwen3-32B dimensions](#the-model-verified-qwen3-32b-dimensions)
- [Where 32.8 billion parameters sit](#where-328-billion-parameters-sit)
- [The Q4_K_M file: which tensors are Q4_K and which are Q6_K](#the-q4_k_m-file-which-tensors-are-q4_k-and-which-are-q6_k)
- [Bytes per layer and for the whole file](#bytes-per-layer-and-for-the-whole-file)
- [The hardware and what is actually known about it](#the-hardware-and-what-is-actually-known-about-it)
- [Why the Component 3 engine cannot just load 32B](#why-the-component-3-engine-cannot-just-load-32b)
- [The VRAM budget, category by category](#the-vram-budget-category-by-category)
- [A worked VRAM estimate](#a-worked-vram-estimate)
- [The RAM budget, category by category](#the-ram-budget-category-by-category)
- [Three ways to run a layer that is not in VRAM](#three-ways-to-run-a-layer-that-is-not-in-vram)
- [Decode: why bandwidth decides](#decode-why-bandwidth-decides)
- [Prefill: why the answer can flip](#prefill-why-the-answer-can-flip)
- [The hybrid idea is a tradeoff, not a decision](#the-hybrid-idea-is-a-tradeoff-not-a-decision)
- [Handing the hidden state between devices](#handing-the-hidden-state-between-devices)
- [Memory mapping, the page cache and the working set](#memory-mapping-the-page-cache-and-the-working-set)
- [Pinned staging memory](#pinned-staging-memory)
- [Ownership and lifetimes of weight bytes](#ownership-and-lifetimes-of-weight-bytes)
- [Bounded conversions: never expand the whole model](#bounded-conversions-never-expand-the-whole-model)
- [CPU quantized matvec in brief](#cpu-quantized-matvec-in-brief)
- [Scheduling, asynchrony and prefetch as background](#scheduling-asynchrony-and-prefetch-as-background)
- [The current correctness baseline](#the-current-correctness-baseline)
- [What Component 4 is, and what it leaves to 5, 6 and 7](#what-component-4-is-and-what-it-leaves-to-5-6-and-7)
- [Techniques from the Muse kernel experiments](#techniques-from-the-muse-kernel-experiments)
- [Glossary](#glossary)
- [Sources](#sources)
- [Source limitations](#source-limitations)

## Bytes, GB and GiB

Two unit systems are in play, and they differ by about 7% at this scale.

- A **GB** (gigabyte) is 1,000,000,000 bytes. Bandwidth figures use it: "672 GB/s" means 672 × 10^9 bytes per second. Hugging Face file sizes are exact byte counts, usually shown in GB.
- A **GiB** (gibibyte) is 2^30 = 1,073,741,824 bytes; a **MiB** is 2^20 = 1,048,576 bytes. Allocators, `nvidia-smi` and the Windows memory tools report in these binary units, even when they print "GB" or "MB".

So the Qwen3-32B Q4_K_M file is 19,762,149,024 bytes: 19.76 GB, but 18.40 GiB. The RTX 5070's "12 GB" is reported by `nvidia-smi` on this PC as 12,227 MiB (measured, [`env-2026-11-06.md`](../../results/env-2026-11-06.md)), which is about 11.94 GiB. Windows reports the "32 GB" of RAM as 31 GB (measured, same file).

Rule of thumb on this page: capacities are in MiB or GiB, because that is what the tools show; time calculations divide bytes by bandwidth, so they use decimal GB on both sides.

## The model: verified Qwen3-32B dimensions

These values come from the official [Qwen3-32B `config.json`](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) (published). The Hugging Face connector was not available in this session, so they were read from the public file directly; see [Source limitations](#source-limitations).

| Setting | Symbol | Qwen3-32B | Qwen3-0.6B, for contrast |
|---|---|---:|---:|
| Decoder layers | L | 64 | 28 |
| Hidden width | H | 5120 | 1024 |
| Feed-forward (MLP) width | I | 25600 | 3072 |
| Query heads | Nq | 64 | 16 |
| Key/value heads | Nkv | 8 | 8 |
| Head width | D | 128 | 128 |
| Query width, Nq × D (derived) | | 8192 | 2048 |
| Key/value width, Nkv × D (derived) | | 1024 | 1024 |
| Query heads per KV head (derived) | | 8 | 2 |
| Vocabulary | V | 151936 | 151936 |
| Tied embedding and output | | No | Yes |
| RoPE theta | | 1,000,000 | 1,000,000 |
| RMSNorm epsilon | | 0.000001 | 0.000001 |
| Configured maximum positions | | 40960 | 40960 |

Two things stay the same between the sizes and matter a lot: head width is still 128, and there are still 8 key/value heads. That means per-head kernels (Q/K norm, RoPE, the attention dot products) see the same shapes, and the size of the KV cache per layer per token is the same as 0.6B's. Everything else grows: the hidden vector is 5 times wider, the MLP is more than 8 times wider, and there are more than twice as many layers.

The Hugging Face metadata for the official [Qwen/Qwen3-32B-GGUF](https://huggingface.co/Qwen/Qwen3-32B-GGUF) repository reports a GGUF parameter total of 32,762,123,264, architecture `qwen3` and context length 40960 (published, read from the Hub's model API). The next section reproduces that total from the shapes above.

## Where 32.8 billion parameters sit

Multiply each matrix's rows by columns (derived from the config):

| Tensor (GGUF name) | Shape, outputs × inputs | Parameters |
|---|---|---:|
| `attn_q` | 8192 × 5120 | 41,943,040 |
| `attn_k` | 1024 × 5120 | 5,242,880 |
| `attn_v` | 1024 × 5120 | 5,242,880 |
| `attn_output` | 5120 × 8192 | 41,943,040 |
| `ffn_gate` | 25600 × 5120 | 131,072,000 |
| `ffn_up` | 25600 × 5120 | 131,072,000 |
| `ffn_down` | 5120 × 25600 | 131,072,000 |
| Four norm vectors | 5120 + 5120 + 128 + 128 | 10,496 |
| **One layer** | | **487,598,336** |
| All 64 layers | | 31,206,293,504 |
| `token_embd` | 151936 × 5120 | 777,912,320 |
| `output` | 151936 × 5120 | 777,912,320 |
| `output_norm` | 5120 | 5,120 |
| **Model total** | | **32,762,123,264** |

The total matches the Hub's GGUF parameter count exactly, which is a good check that the shapes are right.

Two lessons sit in this table. First, the MLP dominates: gate, up and down are 81% of every layer. Second, because embeddings are untied, the output head is a separate 778-million-parameter matrix that every generated token must read in full, while the embedding table is only looked up one row per token. The two tables have the same shape but completely different access patterns, and that affects where each one belongs.

## The Q4_K_M file: which tensors are Q4_K and which are Q6_K

"Q4_K_M" is a mix, not a single format. llama.cpp's quantizer decides each tensor's type by rule. At the pinned reference commit (`6c01da627`, the llama.cpp build in [`env-2026-11-06.md`](../../results/env-2026-11-06.md)), the rules in [`src/llama-quant.cpp`](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-quant.cpp#L506-L508) for a dense model like Qwen3 are:

- Most matrices default to **Q4_K**: 256 weights per 144-byte super-block, which is 4.5 bits per weight. Block layout and the size check are in [`ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-common.h#L338).
- `attn_v` and `ffn_down` are bumped to **Q6_K** (256 weights per 210 bytes, 6.5625 bits per weight) in the layers selected by a "use more bits" rule: the first eighth of the layers, the last eighth, and every third layer in between ([lines 652-653 and 708-713](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-quant.cpp#L708-L713)).
- The untied `output` matrix becomes **Q6_K** ([lines 555-577](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-quant.cpp#L555-L577)).
- Norm vectors stay **F32**.

For 64 layers the rule selects layers 0 to 7, 56 to 63, and 10, 13, 16, … 55 in between: **32 of the 64 layers** carry Q6_K `attn_v` and `ffn_down` (derived).

The same rule applied to 0.6B's 28 layers predicts 14 bumped layers, so 28 Q6_K layer tensors plus the tied embedding: 29 Q6_K tensors. The Component 3 results record exactly 29 Q6_K, 169 Q4_K and 113 F32 tensors in the 0.6B file (measured, [`comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md)). So the rule describes real files, not just the current source.

What has *not* been checked: the 32B tensor table itself. This page did not download any part of the 32B file. The type mix for 32B is therefore derived from the quantizer rule, and it is supported by the file-size check in the next section, but it is not read from the file. Component 4's first step on the real file (listing its tensor types) settles it. The engine's GGUF loader already rejects any type other than F32, Q4_K and Q6_K, so a surprise would show up as a load error rather than as silent wrong math.

## Bytes per layer and for the whole file

From the type mix above (derived):

| Piece | Bytes | MiB |
|---|---:|---:|
| A layer with Q4_K `attn_v` and `ffn_down` | 274,310,144 | 261.6 |
| A layer with Q6_K `attn_v` and `ffn_down` | 309,453,824 | 295.1 |
| Average layer | 291,881,984 | 278.4 |
| All 64 layers | 18,680,446,976 | 17,815 |
| `token_embd`, Q4_K | 437,575,680 | 417.3 |
| `output`, Q6_K | 638,131,200 | 608.6 |
| Largest single matrix: `ffn_down` in Q6_K | 107,520,000 | 102.5 |
| Q4_K `ffn_gate`, `ffn_up` or `ffn_down` | 73,728,000 | 70.3 |

Adding layers, both tables and `output_norm` predicts 19,756,174,336 bytes of tensor data. The published file sizes are 19,762,149,024 bytes for the official [Qwen3-32B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-32B-GGUF/tree/main) and 19,762,149,696 bytes for [bartowski's Qwen_Qwen3-32B-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-32B-GGUF/tree/main) (published). The gap of about 6 MB is consistent with the GGUF header, which stores the full tokenizer vocabulary and merges as metadata, plus alignment padding. That is a plausible explanation, not a measured one.

Component 3 used bartowski's 0.6B file; which 32B file Component 4 uses is a Component 4 choice. The two are within 700 bytes of each other, but they are different files and their hashes differ, so results must record which one ran.

## The hardware and what is actually known about it

| Fact | Value | Label and source |
|---|---|---|
| GPU | RTX 5070, 12,227 MiB reported | Measured, [`env-2026-11-06.md`](../../results/env-2026-11-06.md) |
| GPU memory | 12 GB GDDR7 on a 192-bit bus | Published, [NVIDIA RTX 5070 family page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/) |
| GPU memory bandwidth | 672 GB/s (28 Gbps × 192 bits ÷ 8) | Theoretical ceiling. The NVIDIA page fetched here lists bus width but not the bandwidth figure; 672 GB/s is from the [Wikipedia RTX 50 series table](https://en.wikipedia.org/wiki/GeForce_RTX_50_series), a secondary source, and from the project's DESIGN doc |
| GPU's PCIe generation | PCI Express Gen 5 supported | Published, NVIDIA page. This says what the card supports, not what link this PC negotiates |
| CPU | Ryzen 7 9700X | Measured, [`env-2026-11-06.md`](../../results/env-2026-11-06.md) |
| CPU memory support | DDR5, 2 channels, up to DDR5-5600; PCIe 5.0 | Published, [AMD Ryzen 7 9700X page](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9700x.html) |
| RAM | 31 GB visible to Windows | Measured, [`env-2026-11-06.md`](../../results/env-2026-11-06.md) |
| Desktop VRAM use before runs | 1,546 MiB | Measured once, [`comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md) |

What is **not** known about this exact PC:

- **The PCIe link.** The card and CPU both support PCIe 5.0, but the negotiated link depends on the motherboard slot, its wiring and BIOS settings. Nobody has recorded whether this PC runs the card at Gen 5 x16, Gen 4 x16 or something narrower. Do not assume Gen 5 x16.
- **The RAM speed.** DDR5-5600 is the CPU's rated maximum. The installed modules could run slower or, with an overclocking profile, faster. It has not been recorded.
- **Achieved bandwidth of anything.** No copy or memory benchmark has been run.

For reference, the theoretical per-direction ceilings are about 63.0 GB/s for PCIe 5.0 x16 and 31.5 GB/s for PCIe 4.0 x16 (32 or 16 GT/s per lane with 128b/130b encoding; the [PCI Express Wikipedia table](https://en.wikipedia.org/wiki/PCI_Express), a secondary source, because PCI-SIG's own pages refused automated access). Dual-channel DDR5-5600 has a theoretical ceiling of 5600 × 10^6 transfers × 8 bytes × 2 channels = 89.6 GB/s (derived). Real copies and real memory reads land below these, often well below. Component 4 should measure host-to-device copy bandwidth (from pageable and from pinned memory) and CPU memory read bandwidth before reasoning about placement with them.

## Why the Component 3 engine cannot just load 32B

Component 3's engine is correct in shape for any dense Qwen3: it reads every dimension from GGUF metadata, takes `head_dim` from `qwen3.attention.key_length` instead of computing it, and handles an untied `output` matrix. But several decisions that were fine for 0.6B do not survive the jump. Each item below is read from the merged source, not observed by running 32B.

**Everything goes to VRAM.** [`Model::new`](../../src/model/mod.rs) uploads every layer, the embedding table and the output head to the GPU. The file's tensor data is about 18.4 GiB; the card has under 12 GiB. There is no CPU path at all: no CPU kernels, no notion of a layer living anywhere but VRAM. This is the core reason Component 4 exists.

**The matvec kernel has a fixed maximum row width.** In `kernels.cu` each of the 32 lanes in a warp holds its share of one weight row in registers, sized by `MAX_PER_LANE = 3072 / 32`. That fits 0.6B, whose widest input is `ffn_down`'s 3072. For 32B the inputs are 5120 (Q, K, V, gate, up), 8192 (attention output) and 25600 (`ffn_down`). Reading the loop, a row wider than 3072 would only have its first 3072 columns used, with no error, because blocks past the fixed count are skipped. Simply raising the constant does not work either: a 25600-wide row would need 800 floats per lane, far more than a thread's registers (CUDA allows at most 255 per thread). The 0.6B kernel design of "dequantize the whole row once, reuse it for every token" is tied to narrow rows. This is stated as a code reading; it has not been run against 32B.

**The KV cache is F32 and full length for every layer.** [`alloc_cache`](../../src/model/mod.rs) allocates 8192 positions × 8 KV heads × 128 × 4 bytes for both K and V in every layer. For 32B that is 64 MiB per layer and 4 GiB in total (derived), all in VRAM. An F16 cache would halve that to 2 GiB, which matches the DESIGN doc's figure. Choosing the cache type is Component 5's job; Component 4 only has to place whatever cache exists.

**Work buffers are sized for a whole 8K prompt at once.** Every activation buffer holds 8192 tokens of F32 so that a full prompt can be prefilled in one call. For 32B the eight token-sized buffers (residual, normed, Q, K, V, attention output, gate, up) total 319,488 bytes per token, or **2,496 MiB** at 8192 tokens (derived). On 0.6B this was small. On 32B it is more VRAM than nine layers of weights.

**Context length is a compile-time constant in two places.** `CONTEXT_LEN = 8192` is in both [`model/mod.rs`](../../src/model/mod.rs) and `kernels.cu`, where the attention kernel keeps all 8192 scores of one query in a 32 KiB shared-memory array. 8K is the project target, so this is not wrong, but it means the cache and buffers are always sized for the worst case, never for the prompt actually given.

**Head assumptions still hold.** `HEAD_DIM = 128` and the RoPE pairing of element i with i + 64 are hard-coded in the kernels and in [`forward.rs`](../../src/model/forward.rs). They match 32B's head width of 128. The attention kernel derives the query-to-KV-head grouping from the head counts, so 8 query heads per KV head needs no change in principle. These are the parts that carry over.

**The file mapping does not outlive loading.** In [`main.rs`](../../src/main.rs) the `Qwen3` value that owns the memory-mapped file is a temporary passed to `Model::new`; it is dropped once the upload finishes, because every byte has been copied into VRAM. A layer that stays on the CPU needs its bytes for the whole run, so the mapping (or whatever holds those bytes) must live as long as the model. See [Ownership and lifetimes](#ownership-and-lifetimes-of-weight-bytes).

**The embedding table sits in VRAM.** The whole table is uploaded even though decode reads only one row per token. llama.cpp keeps `token_embd` in host memory even with all layers offloaded (measured in the Component 3 run: `CPU_Mapped 83.46 MiB` for 0.6B). For 32B the table is 417 MiB, about one and a half layers' worth of VRAM.

## The VRAM budget, category by category

VRAM is not "12 GB for weights". It is shared among several consumers, and only some are under the engine's control.

1. **Display and other processes.** Windows' desktop compositor and any open apps hold VRAM on the same card that drives the monitors. Before the Component 3 runs this was 1,546 MiB (measured once). It changes with monitors, resolution, browsers and games. It is not reserved by the engine but it is not available to it either.
2. **CUDA context.** Creating a context and loading the compiled module costs VRAM for the driver's own structures, the module's code and per-context reserves. Not measured separately on this PC. Estimate: a few hundred MiB.
3. **Resident weights.** The packed bytes of every tensor placed on the GPU. About 278 MiB per average layer, 417 MiB for the embedding table and 609 MiB for the output head (derived). This is the category placement controls.
4. **KV cache for GPU layers.** For each layer whose attention runs on the GPU, its cache lives there too. Per layer per token: 2 (K and V) × 1024 × bytes per element. At F16 that is 4 KiB per token, 32 MiB per layer at 8K; at F32, 64 MiB (derived). Across all 64 layers: 2 GiB at F16, 4 GiB at F32.
5. **Activation workspace.** Buffers for the hidden state, Q/K/V, attention output, gate and up, plus logits. For decode (one token) this is about 312 KiB plus 0.6 MiB of logits: negligible. For prefill it scales with how many tokens are processed per call: about 156 MiB for a 512-token chunk, 2,496 MiB for all 8192 tokens at once (derived, F32).
6. **Staging and transfer buffers.** If weights are streamed to the GPU at run time, VRAM must hold the landing buffers for them (at least one layer's worth, or two to overlap a copy with compute). Zero if nothing is streamed.
7. **Headroom.** Allocations come in rounded chunks, fragmentation exists, and the desktop can grow while the engine runs. A margin of a few hundred MiB keeps the run from failing or spilling.

A Windows-specific hazard sits next to item 7. Recent NVIDIA drivers on Windows include a **CUDA system-memory fallback policy**: when VRAM runs out, allocations can silently land in shared system memory instead of failing ([NVIDIA support article 5490](https://nvidia.custhelp.com/app/answers/detail/a_id/5490); the page refused automated access in this session, so its wording was not re-checked). If that happens, a run "fits" but becomes much slower, and a placement curve becomes meaningless. Component 4 measurements should confirm that VRAM use stays under the card's dedicated memory, using `nvidia-smi` and Task Manager's "dedicated" versus "shared" GPU memory.

## A worked VRAM estimate

**This is an estimate, not a measurement.** It shows how the categories combine, so that a measured run can be compared against it.

Assumptions: total 12,227 MiB (measured); desktop 1,546 MiB (measured once); CUDA context 300 to 600 MiB (assumed); F16 KV cache that travels with each GPU layer (32 MiB per layer at 8K); a 512-token prefill chunk (156 MiB workspace); 512 MiB headroom (assumed); no streaming buffers.

- Available after desktop: 12,227 − 1,546 = 10,681 MiB.
- After context, workspace and headroom: 10,681 − (300 to 600) − 156 − 512 = about 9,400 to 9,700 MiB.
- If the output head goes on the GPU too: subtract 609 MiB, leaving about 8,800 to 9,100 MiB.
- Each GPU layer costs about 278 MiB of weights plus 32 MiB of KV: about 310 MiB.
- Layers that fit: roughly **28 to 31 of 64**.

The [DESIGN doc](../DESIGN.md) gives "about 10 GB usable for weights". This estimate lands lower, around 8 to 9 GiB of weights, because it charges the measured 1.5 GiB desktop and a full 8K F16 cache for the GPU layers. Neither figure is measured; the point is that the answer is sensitive to the desktop, the cache type and the prefill chunk. Change the cache to F32 and each GPU layer costs 342 MiB; prefill all 8K tokens at once and the workspace alone eats 2.4 GiB. Component 4's placement curve is how the real number gets found.

## The RAM budget, category by category

System RAM has its own consumers. The 31 GB Windows reports is the ceiling, and the operating system needs a share of it.

1. **Windows, drivers and other programs.** Not measured. Easily several GiB with a browser open.
2. **Weights of CPU-resident layers.** With about 29 layers on the GPU, the other 35 are about 35 × 278 MiB ≈ 9.5 GiB (estimate from the placement estimate). These bytes are read on every token, so they must stay in physical RAM, not just be reachable.
3. **The embedding table.** 417 MiB if it stays on the host. Only the rows for tokens actually seen are touched, so only those pages need to be resident.
4. **The output head, if on the CPU.** 609 MiB, read in full for every token.
5. **KV cache for CPU layers.** 32 MiB per layer at 8K F16, about 1.1 GiB for 35 layers (estimate).
6. **Pinned staging buffers.** Only if streaming is used. A pair of buffers each holding the largest layer is about 590 MiB (estimate).
7. **CPU activation workspace.** Small for decode; for prefill it scales with the chunk exactly as on the GPU.
8. **Page cache for the file.** Windows keeps recently read file pages in RAM as a cache that it can reclaim. See the [memory mapping section](#memory-mapping-the-page-cache-and-the-working-set).

A sensible design keeps items 2 to 7 comfortably within RAM: about 11 to 12 GiB on this estimate. The trap is the **whole file**: 18.4 GiB of weights plus Windows plus anything else leaves little room for error. If the engine ever holds a private copy of the whole file (by reading it into a heap buffer instead of mapping it) on top of the OS's cached copy of the same pages, it can push the machine into paging, after which nothing measured means anything.

## Three ways to run a layer that is not in VRAM

When a layer's weights do not live permanently in VRAM, there are three basic options. Real engines mix them.

1. **GPU-resident layer.** Weights live in VRAM for the whole run. Its matvecs read VRAM at up to 672 GB/s (ceiling). This is the fast path, but only about half the layers fit.
2. **CPU compute.** Weights stay in system RAM; the CPU does the matvecs, attention and norms for that layer. The weights never cross PCIe. Only the hidden state goes back and forth. Speed is limited by how fast the CPU can read RAM and do the multiply-adds. This is what the Component 4 doc describes: SIMD CPU kernels for the same quantized types.
3. **PCIe weight streaming.** Weights stay in RAM but are copied into VRAM just before the GPU uses them, then overwritten by the next layer's. The GPU does the math. Every pass pays for moving the layer's bytes over the bus.

llama.cpp exposes these as user controls: `-ngl` sets how many layers are stored in VRAM, `-ot` overrides the buffer type of matching tensors (for example keeping the big MLP matrices of some layers on the host), and `-kvo`/`--kv-offload` controls whether the KV cache goes to the GPU ([llama-completion README at the pinned commit](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/tools/completion/README.md)). These are the references the Component 4 doc names for the placement curve.

## Decode: why bandwidth decides

During decode the model processes one token. Each weight is read once and used for one multiply-add. That is about 2 floating-point operations per weight read, far too little arithmetic to keep a GPU or CPU busy: the time is set by how fast the bytes arrive. This is "batch 1 is bandwidth-bound" from the [DESIGN doc](../DESIGN.md).

So the decode time per token is at least:

time ≥ (bytes read from VRAM ÷ VRAM bandwidth) + (bytes read from RAM ÷ RAM bandwidth) + (bytes moved over PCIe ÷ PCIe bandwidth) + fixed overheads

where the fixed overheads are kernel launches, CPU-thread synchronization and the hidden-state handoffs.

**Theoretical ceiling example, not a measurement.** Take 29 layers plus the output head on the GPU (about 9.1 GB) and 35 layers on the CPU (about 10.2 GB):

- GPU part: 9.1 GB ÷ 672 GB/s ≈ 14 ms.
- CPU compute part: 10.2 GB ÷ 89.6 GB/s ≈ 114 ms, *if* the RAM runs at DDR5-5600 and the CPU kernels could reach peak bandwidth (they cannot fully).
- Best case: about 128 ms per token, under 8 tokens per second. Real speed will be lower.

The CPU part is about eight times the GPU part even though it holds only slightly more bytes. That is why each extra layer moved to the GPU helps decode speed, and why the placement curve has a steep slope.

Now try **streaming** those same 35 layers instead. Every token would copy 10.2 GB from RAM over PCIe: about 162 ms at the PCIe 5.0 x16 ceiling, or about 324 ms at PCIe 4.0 x16, and that copy still has to read the bytes out of RAM first. Since PCIe's ceiling (63 GB/s at best) sits below dual-channel DDR5's (89.6 GB/s), streaming can never beat computing on the CPU for decode on this hardware, in theory. The bytes have to cross a slower link and then be read again on the GPU. This is a comparison of ceilings, not of measured speeds.

## Prefill: why the answer can flip

During prefill the model processes T prompt tokens at once. Each weight is still read once per pass, but now it is used T times. The arithmetic per byte grows with T, so for long prompts the work becomes compute-bound instead of bandwidth-bound.

That changes the comparison:

- **CPU compute** has to do 2 × (parameters on the CPU) × T floating-point operations. For 35 layers (about 17 billion parameters) and an 8192-token prompt, that is about 2.8 × 10^14 operations (derived). An 8-core desktop CPU is much slower at this than the GPU, whose throughput for this kind of work is many times larger.
- **Streaming** pays the PCIe cost once per pass, no matter how large T is: about 0.16 to 0.32 seconds for 10.2 GB at the ceilings above, then the GPU does the arithmetic.

So for decode (T = 1) the CPU wins, and for a long prefill streaming can win. Somewhere between lies a crossover that depends on the real PCIe speed, the real CPU kernel speed and the real GPU kernel speed. llama.cpp's CUDA backend encodes one guess at this: when an operation's batch is at least 32 tokens, it runs it on the GPU even if the weights live in host memory, copying them over (`GGML_OP_OFFLOAD_MIN_BATCH`, default 32, [ggml-cuda.cu at the pinned commit](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-cuda/ggml-cuda.cu#L183)). That number is a tuned default for llama.cpp, not a law, and it says nothing about Jinference's kernels.

Chunking a prefill (processing the prompt in pieces of, say, 512 tokens) reduces workspace memory but means streamed weights cross the bus once per chunk instead of once per prompt. Bounded memory and transfer cost pull in opposite directions.

## The hybrid idea is a tradeoff, not a decision

The prefill and decode analysis suggests a hybrid: compute CPU-resident layers on the CPU during decode, and stream them to the GPU during long prefills. Earlier advice in this project mentioned exactly that shape. **The current docs do not establish it.** The [Component 4 doc](../components/component-4-scale-to-32b.md) calls for CPU quantized kernels, explicit layer and tensor placement, hidden-state handoff and synchronous uploads, and asks for the best placement to be found by measurement. Streaming during prefill would need extra VRAM for landing buffers, pinned host buffers and a second execution path for the same layer. Whether that pays for itself on this PC depends on numbers nobody has measured: the real PCIe link, the real CPU kernel speed and how long the fixed prompt set's prompts actually are.

Treat the hybrid as one point in the design space that Component 4's measurements can evaluate, not as the architecture.

## Handing the hidden state between devices

When consecutive layers run on different devices, the residual stream (the hidden state) must move. For one token it is 5120 values: 20 KiB in F32 (derived). For a 512-token prefill chunk it is 10 MiB. Compared with a layer's 278 MiB of weights, this is tiny in bytes.

What it costs is **latency and synchronization**, not bandwidth. A copy from the GPU back to pageable host memory waits until the GPU has finished the work before it, and the CPU cannot start its layer until the copy has landed. Then the GPU waits for the CPU. If placement alternates between devices many times per token, each crossing adds a round trip. Grouping GPU layers together and CPU layers together keeps crossings to two per token. Component 3's engine already does one such round trip per token (downloading the sampled token ID), which is why its timings "wait for the GPU" at the end of each phase.

The CUDA runtime documents these rules in [API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html): a host-to-device copy from pageable memory synchronizes the stream before starting and returns once the data is in a driver staging buffer; a device-to-host copy returns only once the copy has completed.

## Memory mapping, the page cache and the working set

The engine already memory-maps the GGUF file. It is worth being precise about what that means on Windows, because three different things get called "memory".

- **Mapping** reserves a range of virtual addresses that refer to the file. No bytes are read yet. Windows calls this a file mapping or section ([Microsoft: File Mapping](https://learn.microsoft.com/en-us/windows/win32/memory/file-mapping)).
- **The page cache** is the operating system's pool of file pages held in physical RAM. When the engine touches a mapped address whose page is not in RAM, the CPU takes a page fault, Windows reads that page (and usually some following pages) from disk, and keeps it. If the same file is mapped twice or read twice, both uses share the cached pages.
- **The working set** is the set of pages currently mapped into this process's address space and resident in RAM ([Microsoft: Working Set](https://learn.microsoft.com/en-us/windows/win32/memory/working-set)). Windows trims working sets when memory is short; trimmed file pages move to a standby list and can come back without a disk read if nothing else claimed them.

Consequences for 32B:

- **Uploading GPU layers from the mapping touches their pages once.** After the upload they are not needed. They sit in the cache until Windows reclaims them, so a fresh load can briefly look like it uses much more RAM than the engine needs.
- **CPU layers must stay resident.** Their pages are read on every token. If Windows trims them, the next token takes page faults and reads from disk, and decode becomes disk-bound. With enough free RAM this does not happen, but it is not guaranteed.
- **The first token after loading can be slow** because CPU-layer pages are still coming in from disk. Speed should be measured after warmup, as Component 3 already does.
- Windows offers [`VirtualLock`](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtuallock) to keep pages resident and [`PrefetchVirtualMemory`](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory) to request pages ahead of use. `VirtualLock` is limited by the process's minimum working-set size, which defaults to small values. llama.cpp's loader has mapping, prefetch and locking modes for the same reasons ([llama-model-loader.cpp at the pinned commit](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-model-loader.cpp#L1423-L1450)). These are background facts; whether Jinference needs either is something a measured page-fault problem would show.

## Pinned staging memory

Ordinary allocations, including mapped file pages, are **pageable**: the OS may move or evict them. The GPU's copy engine can only read memory that stays put, so a copy from pageable memory goes through a hidden driver buffer: the driver copies the bytes into its own pinned buffer, then DMA moves them to the GPU. That extra pass costs time and makes the call effectively synchronous.

**Pinned** (page-locked) memory is host memory the OS promises not to move. The GPU can DMA straight from it, which gives the highest host-to-device bandwidth and allows truly asynchronous copies that overlap with GPU work. NVIDIA's [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) also warns: "Pinned memory should not be overused", because it is taken away from the OS's ability to manage memory, and how much is too much is hard to know in advance.

So the model file itself should **not** be pinned whole: 18.4 GiB of locked RAM on a 31 GB machine would starve Windows. When streaming is used, the usual arrangement is a small fixed set of pinned **staging buffers** (one or two layers in size) that bytes pass through: the CPU copies a layer from the mapping into a pinned buffer, the GPU copies from that buffer into VRAM, and the buffer is reused. Pinning in place (`cudaHostRegister`) is another option the guide mentions.

For Component 4's first version, which the doc says starts with synchronous uploads, staging only matters for the one-time upload of GPU layers. Uploading from the mapping (as Component 3 does) is simple and correct; it is just not the fastest way to move bytes. Pinned staging is a Component 6 tool (CPU/GPU overlap).

## Ownership and lifetimes of weight bytes

With a single device, ownership was simple: the mapping lived just long enough to upload, then VRAM held everything. With two devices, each tensor has one home, and something must own the bytes there for as long as any kernel can read them.

- **GPU-resident tensors** are owned by device allocations that live as long as the model, exactly as now.
- **CPU-resident tensors** are byte ranges inside the mapping. The mapping must live as long as the model. In Rust terms, CPU weights either borrow from a mapping the model owns or hold a shared owner of it; they cannot outlive it.
- **Streamed tensors** have two homes: the RAM bytes (owned by the mapping) and a transient VRAM buffer that holds a different layer every few milliseconds. The danger is overwriting a landing buffer while a kernel still reads it. Ordering on one stream, or events between streams, is what makes reuse safe.
- **Staging buffers** are owned by the engine, allocated once and reused. Allocating pinned memory per copy is slow.
- **KV caches** belong to the layer's device. A layer's attention and its cache must be on the same device, or every token pays to move the cache.

The GGUF file is read-only and the engine is the only reader, which is why mapping it is sound; that assumption already appears as a comment in the loader.

## Bounded conversions: never expand the whole model

Quantized weights are compact only while they stay packed. Converting them to floats is where memory explodes:

| What is converted | F32 size | F16 / BF16 size |
|---|---:|---:|
| Whole model, 32.76 billion parameters | 131 GB (122 GiB) | 65.5 GB (61 GiB) |
| One layer, 487.6 million parameters | 1.95 GB (1.82 GiB) | 0.98 GB |
| One MLP matrix, 131 million parameters | 524 MB (500 MiB) | 262 MB |
| One Q4_K super-block, 256 weights | 1 KiB | 512 bytes |

(Derived.) The whole model in F32 is four times the PC's RAM. Even one layer in F32 is 1.8 GiB, as much as six or seven packed layers. That is why Component 3's GPU kernels dequantize inside registers, and why the CPU path should do the same: unpack a block or a small group of blocks into SIMD registers or a small stack buffer, multiply, accumulate, and move on. The packed bytes are the only full copy that exists.

The rule generalizes: any conversion should be **bounded by a tile, a block or a row**, never by a tensor, a layer or the model. The norm vectors are the harmless exception; they are F32 already and tiny (20 KiB each).

## CPU quantized matvec in brief

The CPU path has to compute the same thing as the GPU matvec: for each output row, a dot product between the packed weight row and the input vector. Background ideas:

- **SIMD.** Modern x86 CPUs operate on 256-bit (AVX2) or 512-bit vectors: 8 or 16 floats at once. The Component 4 doc names AVX2.
- **Threads.** One core cannot pull anywhere near full memory bandwidth on its own; several cores reading different rows can. The [AGENTS.md](../../AGENTS.md) guidance points at the standard library's scoped threads before reaching for a thread-pool crate.
- **Quantized activations.** llama.cpp's CPU kernels quantize the input vector to an 8-bit block format (Q8_K, the `vec_dot_type` for Q4_K in [ggml-cpu.c at the pinned commit](https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-cpu/ggml-cpu.c#L320-L323)) once per matvec so the inner loop can use integer multiply-adds. That changes rounding relative to an F32 input, and it is one of the "explain rounding differences" items in the Component 4 check.
- **Same results, different order.** CPU and GPU sum in different orders, so their outputs differ in the last bits even when both are correct. Token match and KLD (Kullback-Leibler divergence of output distributions) against llama.cpp are how the project judges whether a difference matters.

## Scheduling, asynchrony and prefetch as background

These mechanisms explain why llama.cpp and research systems are faster than a simple synchronous design. They are background for reading those references, not things Component 4 must build.

- **CUDA streams and events.** A stream is a queue of GPU work executed in order. Work on different streams can overlap, such as a copy on one stream while a kernel runs on another. An event marks a point in a stream that another stream or the CPU can wait on. Component 3 uses one stream for everything, which makes every operation ordered and easy to reason about.
- **Asynchronous copies.** A copy from pinned memory can be queued and return immediately, letting the CPU keep working. From pageable memory it cannot (see [API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)).
- **Double buffering.** With two landing buffers, layer n + 1's weights can be copied while layer n computes. The best case hides the transfer entirely, if compute is slower than the copy. For decode it rarely is.
- **Overlapping CPU and GPU layers.** At batch 1 with a sequential model, layer n + 1 needs layer n's output, so CPU and GPU layers within one token cannot run at the same time. Overlap appears only across chunks of a prefill or across independent work. This is a key limit, and why speculative decoding helps (it gives each pass several tokens).
- **OS prefetch.** Read-ahead in the page cache, or explicit prefetch calls, brings file pages into RAM before they are needed.
- **Research placement.** [FlexGen](https://arxiv.org/abs/2303.06865) searches over placements of weights, cache and activations across GPU, CPU and disk for throughput-oriented batch work. [PowerInfer](https://arxiv.org/abs/2312.12456) exploits activation sparsity to keep frequently active neurons on the GPU. Both are named in the Component 4 doc as reading. Both target different conditions than single-user batch-1 dense Qwen3 (FlexGen targets large batches; PowerInfer's gains depend on activation sparsity), so take their ideas, not their numbers.

The [Component 6 doc](../components/component-6-kernel-speed.md) owns CPU/GPU overlap, pinned buffers and async streams as measured techniques.

## The current correctness baseline

Before anything about 32B, the measured state of the engine on 0.6B ([`comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md), measured 2026-11-06 against llama.cpp b12177 on the same GGUF):

- **Short prompt** ("The capital of France is", 5 tokens): Jinference and llama.cpp produced identical text for all 128 generated greedy tokens.
- **Long prompt** (a 318-token story with a summary request): the two agreed for the first **49** generated tokens. At token 50 Jinference chose " story" and llama.cpp chose " lighthouse"; after that the texts differ, and both remain coherent summaries.
- **The cause of that divergence is unresolved.** Neither tool dumped logits, so the margin between the top two candidates at token 50 is unknown. The results file lists possible contributors (F32 versus F16 KV cache, flash attention, accumulation order) without measuring any of them. This page does not assert a cause either.
- Not yet recorded: per-position logit differences, KLD, PPL and achieved bandwidth.

Why this matters for Component 4: on 32B every run is slower, there are more layers for differences to accumulate through, and a new CPU path adds its own rounding. If 32B output diverges from llama.cpp, it will be impossible to tell whether the cause is offload, the CPU kernels or something already present on 0.6B, unless the 0.6B divergence is understood first. The Component 4 doc already asks for KLD against llama.cpp and against Q8_0 logits; having the same measurement on 0.6B first gives a known starting point. This is a recommendation about ordering checks, not a fix.

## What Component 4 is, and what it leaves to 5, 6 and 7

A simple first version of Component 4, as the [component doc](../components/component-4-scale-to-32b.md) describes it:

- Load the 32B Q4_K_M file, keep the mapping alive, and place each layer on the GPU or CPU.
- CPU quantized kernels for Q4_K and Q6_K matvec, plus the rest of a layer, multithreaded.
- GPU kernels that handle 32B's row widths.
- Hidden-state handoff between devices; synchronous uploads.
- Find the best placement by measurement: first on 1.7B with an artificial VRAM cap (where a full curve takes minutes), then on 32B at 8K.
- Record token match and KLD against llama.cpp on the same file, and KLD against llama.cpp Q8_0 to separate quantization loss from engine differences.

Explicitly later:

- **[Component 5, memory](../components/component-5-memory.md):** 8-bit and 4-bit KV cache, paged KV, eviction and prompt caching (the [Muse takeaways](../muse-okc-ref.md) suggest trying lower-precision KV before elaborate paging). A smaller cache frees VRAM for more GPU layers; at 8K, going from F16 to 8-bit saves roughly 1 GiB across 64 layers, worth about three GPU layers (derived from the per-layer sizes above).
- **[Component 6, kernel speed](../components/component-6-kernel-speed.md):** flash attention, fusion, CUDA graphs, tensor-core prefill, chunked prefill, and CPU/GPU overlap with pinned buffers and async streams. The [Muse takeaways](../muse-okc-ref.md) add more candidate kernel techniques here.
- **[Component 7, speculative decoding](../components/component-7-speculative-decoding.md):** a small draft model proposes several tokens and 32B checks them in one pass. Each pass reads the CPU-resident weights once for several tokens, which attacks exactly the decode bottleneck shown above.

The honest expectation, from the DESIGN doc: the first 32B version will be slower than llama.cpp. Its job is to be correct at 8K with a recorded placement curve.

## Techniques from the Muse kernel experiments

[Muse](https://github.com/gauravjain14/muse-okc-submissions) (commit `30a2bcf`; the project's notes are in [`docs/muse-okc-ref.md`](../muse-okc-ref.md)) is an experiment that improved already-tuned kernels. Anything from it that could speed up or improve this engine should be considered and measured on the RTX 5070, and not set aside because the source targeted Hopper.

Component 4 still does not implement those speed techniques. It still has to fix full-width packed math (the matvec that silently stops at 3072 columns), keep the mapped CPU weights alive, and add an explicit placement and memory budget.

The ideas that belong later, mainly in [Component 6](../components/component-6-kernel-speed.md) (and KV precision in [Component 5](../components/component-5-memory.md)), are:

- A tensor-core prefill GEMM kept separate from the packed decode matvec.
- Unpacking only a bounded tile of the packed weights, which fits the bounded-conversions rule above.
- Tiled grouped-query attention and split-KV.
- CUDA graph replay for the decode step.
- More kernel fusion.
- Lower-precision KV before elaborate paging.
- Shape-specific dispatch.

What does not transfer as-is: Hopper-only assembly, NVFP4 and BF16 compression formats this path is not using, MoE expert scheduling (Qwen3-32B is dense), and multi-GPU plumbing.

Muse does not explain the unresolved 0.6B long-prompt divergence, and it does not by itself make 32B fit.

## Glossary

- **Placement:** which device holds each tensor (and its KV cache) and runs its math.
- **GPU-resident layer:** a layer whose weights stay in VRAM for the whole run.
- **CPU layer:** a layer whose weights stay in RAM and whose math runs on the CPU.
- **Streaming:** copying a layer's weights into VRAM just before the GPU uses them.
- **`-ngl`, `-ot`:** llama.cpp's controls for how many layers live in VRAM and for overriding where specific tensors live.
- **Prefill / decode:** processing the prompt (many tokens per pass) versus generating one token per pass.
- **Bandwidth-bound / compute-bound:** time set by bytes moved versus by arithmetic done.
- **Theoretical ceiling:** the best case a spec allows; real code reaches a fraction of it.
- **GB / GiB:** 10^9 bytes versus 2^30 bytes.
- **Super-block:** 256 quantized weights with shared scales: 144 bytes in Q4_K, 210 in Q6_K.
- **Q4_K_M:** llama.cpp's mixed recipe: Q4_K by default, Q6_K for some `attn_v`/`ffn_down` and the output head, F32 norms.
- **KV cache:** stored keys and values of past tokens, 4 KiB per token per layer at F16 for Qwen3.
- **Workspace:** temporary activation buffers; tiny for decode, proportional to tokens per pass for prefill.
- **Memory mapping:** addressing a file as memory; pages load on first touch.
- **Page cache:** the OS's RAM cache of file pages, shared by all users of the file.
- **Working set:** a process's currently resident pages; Windows can trim it.
- **Pageable / pinned memory:** host memory the OS may move, versus memory locked in place for direct GPU copies.
- **Staging buffer:** a reused pinned buffer that bytes pass through on their way to the GPU.
- **Stream / event:** an ordered GPU work queue / a marker in one that others can wait on.
- **Sysmem fallback:** the Windows driver policy that can put CUDA allocations in system memory when VRAM is full.
- **KLD:** Kullback-Leibler divergence between two engines' next-token distributions.

## Sources

Model and file metadata:

- Qwen3-32B `config.json`: https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json
- Qwen/Qwen3-32B-GGUF file list and sizes: https://huggingface.co/Qwen/Qwen3-32B-GGUF/tree/main (GGUF parameter total and architecture read from the Hub model API, `https://huggingface.co/api/models/Qwen/Qwen3-32B-GGUF?expand[]=gguf`, repository revision `938a7432affaec9157f883a87164e2646ae17555`)
- bartowski/Qwen_Qwen3-32B-GGUF file list and sizes: https://huggingface.co/bartowski/Qwen_Qwen3-32B-GGUF/tree/main
- GGUF format specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

llama.cpp, pinned to commit `6c01da6278ab6c69ed67d9124806b50d2b299ba7` (the b12177 build in `results/env-2026-11-06.md`):

- Q4_K_M type rules: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-quant.cpp
- Q4_K and Q6_K block layouts: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-common.h
- CUDA backend, operation offload minimum batch: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/ggml/src/ggml-cuda/ggml-cuda.cu
- Model loader mapping, prefetch and locking: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/src/llama-model-loader.cpp
- `-ngl`, `-ot`, `-kvo` options: https://github.com/ggml-org/llama.cpp/blob/6c01da6278ab6c69ed67d9124806b50d2b299ba7/tools/completion/README.md

Hardware:

- NVIDIA RTX 5070 family specifications: https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/
- AMD Ryzen 7 9700X specifications: https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9700x.html
- RTX 50 series memory bandwidth table (secondary): https://en.wikipedia.org/wiki/GeForce_RTX_50_series
- PCI Express per-lane rates (secondary): https://en.wikipedia.org/wiki/PCI_Express

CUDA and Windows:

- CUDA Runtime API, synchronization behavior of memcpy: https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html
- CUDA C++ Best Practices Guide, pinned memory: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
- NVIDIA CUDA sysmem fallback policy: https://nvidia.custhelp.com/app/answers/detail/a_id/5490
- Windows file mapping: https://learn.microsoft.com/en-us/windows/win32/memory/file-mapping
- Windows working set: https://learn.microsoft.com/en-us/windows/win32/memory/working-set
- `VirtualLock`: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtuallock
- `PrefetchVirtualMemory`: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory

Research references named by the Component 4 doc:

- Sheng et al. 2023, FlexGen: https://arxiv.org/abs/2303.06865
- Song et al. 2023, PowerInfer: https://arxiv.org/abs/2312.12456

Muse kernel experiments:

- gauravjain14/muse-okc-submissions at commit `30a2bcf`: https://github.com/gauravjain14/muse-okc-submissions
- Project takeaways: [`docs/muse-okc-ref.md`](../muse-okc-ref.md)

Project measurements:

- Component 3 results: [`results/comp-03-gpu-forward-2026-11-06.md`](../../results/comp-03-gpu-forward-2026-11-06.md)
- Benchmark environment: [`results/env-2026-11-06.md`](../../results/env-2026-11-06.md)

## Source limitations

- **No Hugging Face connector was available** in the session that wrote this page, so model metadata comes from Hugging Face's public pages and API, read without credentials. No model weights were downloaded.
- **The 32B tensor type mix is derived, not read.** It follows llama.cpp's quantizer rule at the pinned commit, which matches the measured 0.6B file and predicts the 32B file size within about 6 MB. The 32B files may have been produced by an older llama.cpp; the rule has to be confirmed by listing the real file's tensor types.
- **The 672 GB/s bandwidth and PCIe rates come from secondary sources.** NVIDIA's page as fetched gives the memory type and bus width but not the bandwidth number; PCI-SIG's pages refused automated access.
- **The PCIe link and RAM speed of this PC are unknown.** Every PCIe and RAM time on this page is a theoretical ceiling under a stated assumption.
- **NVIDIA's sysmem fallback article refused automated access**, so its current wording was not re-checked.
- **Every VRAM and RAM budget on this page is an estimate.** The only measured inputs are the card's total memory, the desktop's VRAM use during one session, the visible RAM, and the Component 3 run on 0.6B.
- **The Component 3 engine's behavior on 32B shapes is a code reading.** Nothing was compiled or run for this page.
- **The Muse takeaways come from a read-only comparison** of that repository at `30a2bcf` with the Component 3 engine; those kernels were not ported or timed on this PC.
