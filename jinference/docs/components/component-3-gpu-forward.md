# Component 3: Run Qwen3-0.6B GGUF on the GPU

**Status:** Done. Q4_K_M GGUF runs on the GPU, tokens in, text out; since 2026-11-10 the model is Qwen3-14B (`results/comp-03-gpu-forward-2026-11-06.md`, `results/fast-decode-2026-11-10.md`). The sections below are the original plan.
**Depends on:** Components 1, 2.

**Background reading:** [GPU forward pass wiki](../gpu-forward/WIKI.md).

## What it is
Tokens in, text out on the GPU, using Qwen3-0.6B Q4_K_M GGUF. No CPU path: 0.6B fits in VRAM.

## Why it matters
This is the model and generation loop together. Quantized weights stay packed until the kernel reads them, keeping memory traffic low on the RTX 5070 (~672 GB/s peak).

## How it works
Parse the GGUF header, metadata and tensor list with memory mapping. Derive byte sizes from Q4_K, Q6_K and F32 block rules; map `blk.N.*` names to the Qwen3 fields. Upload weights to VRAM and delete the safetensors loader.

Look up token embeddings. Per layer: RMSNorm, Q/K/V projections, Q/K RMSNorm, RoPE on Q and K (theta 1e6; element i pairs with i+64), grouped-query attention (16 Q heads share 8 KV heads in 0.6B) with causal mask, output projection, residual add, RMSNorm, SwiGLU FFN, residual add. Finish with final norm and LM head (tied to embeddings in 0.6B).

Write CUDA kernels for quantized matvec, norms, RoPE, attention, SwiGLU, LM head and sampling; compile for `sm_120`. Use coalesced packed-block loads, unpack and scale in registers, and warp reductions. Write sensible kernels now; the separate optimizations stay in Component 6. There is no temporary FP32 CPU forward pass or 16-bit CUDA path.

Append K/V per layer at each step and attend over the cache instead of recomputing the prefix. Implement greedy, temperature, top-k, top-p and min-p sampling with a seed. Component 4 establishes 8K on 32B.

## Running
```
cargo run --release -- --model models/Qwen3-0.6B-Q4_K_M.gguf --prompt "Write a haiku about Rust."
```
Needs the NVIDIA driver (`nvcuda.dll`) and NVRTC (`nvrtc64_*.dll` from CUDA 12.8 or a later 12.x) on `PATH`; kernels compile at startup for `compute_120`, once per process, and the PTX is cached in `%LOCALAPPDATA%\jinference\kernels` (delete it any time; a changed source, option, NVRTC or GPU uses a new file). `--temperature 0` (default) is greedy; `--top-k`, `--top-p`, `--min-p`, `--seed`, `--max-tokens` and `--raw` (no chat template) are the other flags.

## Reference (learn from and check against)
llama.cpp on the same GGUF is the numerical and speed reference. Use `llama-eval-callback` per-layer tensor dumps to find the first mismatch. GGUF spec (`docs/gguf.md` in ggml-org/ggml), GGML type definitions and `ggml-cuda` quantized matvec (mmvq) kernels define the format and block layouts.

Hugging Face transformers `models/qwen3/modeling_qwen3.py` explains the math; `generate()` and llama.cpp's sampler chain explain caching and sampling. For learning a minimal engine: karpathy/llama2.c. CUDA references: NVIDIA's CUDA C++ Programming Guide and Best Practices Guide; Simon Boehm's *How to Optimize a CUDA Matmul Kernel for Maximum Performance* (siboehm.com). Marlin (IST-DASLab/marlin) shows near-peak 4-bit kernel design.

**Reading:** Vaswani et al. 2017 (Transformer); Zhang & Sennrich 2019 (RMSNorm); Su et al. 2021, RoFormer (RoPE); Ainslie et al. 2023 (GQA); Shazeer 2020, *GLU Variants Improve Transformer* (SwiGLU); Qwen3 technical report; Holtzman et al. 2019 (nucleus/top-p); Nguyen et al. 2024 (min-p); Frantar et al. 2024, *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. Read the CUDA guides on memory coalescing, shared memory and warps.

## Check against reference
Compare per-layer tensors and final logits with llama.cpp on the same GGUF: record max/mean logit difference and top-1 match at each position. Compare the first 128 greedy tokens, PPL on the fixed text and KLD; explain rounding divergences. Check loaded tensor names, shapes, types and spot values against llama.cpp's GGUF reader.

## Measure
Load time, RAM, VRAM, prompt/gen tok/s, first 128 greedy tokens, PPL, KLD and logit differences. Report achieved GB/s against the 672 GB/s peak and llama.cpp on the same quant and model.

## Done when
0.6B generates text fully on GPU. Tokens match or rounding divergences are explained, KLD is small, and correctness, speed and bandwidth numbers are recorded against llama.cpp.
