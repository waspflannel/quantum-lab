# Muse Open Kernel Challenge takeaways

Read this when planning kernel and memory work, especially Components 5 and 6. It is a technique source, not a library to vendor and not a reason to delay Component 4.

## What Muse is

[gauravjain14/muse-okc-submissions](https://github.com/gauravjain14/muse-okc-submissions) at commit `30a2bcf` (read-only investigation, 2026-11-09) is a set of five H200 Open Kernel Challenge workloads for Muse Spark: attention decode, BF16 projection, MoE W4A16, a prefill layer, and a decode layer. Those kernels were already tuned; the submissions are experiments that improved them further.

It is not a Qwen3 engine, and it is not a design for 12 GB offload on an RTX 5070. Challenge speedups on H200 are not Jinference tok/s.

## How to use it

Treat the ideas as candidates to reimplement and measure on Jaden's RTX 5070 (`sm_120`), against the current Jinference kernels and against llama.cpp on this PC. Anything that could realistically speed up or improve the engine should be considered, even if the source code targeted Hopper. Do not set an idea aside only because it was demonstrated on H200.

Do not port Hopper-only ISA, including `sm_90a` / WGMMA assembly, as-is. Reimplement the idea with the instructions this GPU actually has.

The root repository is Apache-2.0, but some third-party blocks and challenge starter tools have separate terms. Prefer reimplementing ideas over copying code.

Each change should be A/B tested on an already-tuned kernel, one technique at a time, the same way Component 6 already requires. Record results even when slower.

## Ideas to consider and measure

These are the takeaways that could help this engine. They belong mainly in Component 6, with KV precision in Component 5. Component 4 still has to make 32B fit first.

- **Separate prefill GEMM from decode matvec.** Prefill is a matrix-matrix multiply and should use tensor cores. Decode is a packed quantized matvec. The 318-token Component 3 prefill was about 14× slower than llama.cpp; this split is the most likely close of that gap.
- **Keep decode weights packed, and unpack only a bounded tile.** Do not expand a whole weight tensor, or a whole row that does not fit in registers, into a wide unpacked buffer. This matches the Component 4 wiki's "bounded conversions" rule and is how 32B rows can be correct without a huge register footprint.
- **Tiled grouped-query attention and split-KV.** Tile the attention work, and split long KV across the GPU, instead of one unfused kernel that assumes the 0.6B shapes.
- **CUDA graph replay** for the decode step, to cut CPU launch overhead at batch 1.
- **More kernel fusion** where it removes launches and memory round-trips without changing results beyond rounding.
- **Lower-precision KV** (Component 5) for both capacity and traffic, considered before elaborate paging. Component 5 already lists KV quantization first; keep that order and measure quality (KLD/PPL).
- **Shape-specific dispatch.** Choose kernels for this model's known shapes and for prefill versus decode, rather than one generic path.

## What does not transfer as-is

- Hopper-only assembly and `sm_90a` / WGMMA code.
- NVFP4 / BF16 compression formats that this GGUF path and this GPU are not using.
- MoE expert scheduling. Qwen3-32B is dense.
- Multi-GPU tensor/expert parallel plumbing (TP8 / EP8). This engine is single-user on one 5070.
- Treating challenge leaderboard speedups as a promise of Jinference tok/s.

Muse does not explain the unresolved Component 3 long-prompt divergence (identical for 49 tokens, then different). It also does not solve fitting 32B: Component 4 still has to fix full-width packed math (the current matvec silently stops at 3072 columns), keep the mapped CPU weights alive, and add an explicit placement and memory budget.

## Source

Investigation: 2026-11-09, Astra high, read-only, compared that repository at `30a2bcf` with the merged Component 3 engine. Findings were confirmed in the project as techniques to reimplement and measure, not as Hopper code to port and not as work to defer.
