# Component 4: Scale to Qwen3-32B: CPU layers, offload, 8K

**Status:** Done, now a fallback. The project moved to Qwen3-14B, which fits on the GPU, so the CPU layer path only runs when VRAM is short. 32B was never run. Results: [`results/comp-04-scale-to-32b-2026-11-09.md`](../../results/comp-04-scale-to-32b-2026-11-09.md). The sections below are the original plan.
**Depends on:** Component 3.

**Background reading:** [Scale to Qwen3-32B wiki](../scale-to-32b/WIKI.md).

Muse kernel ideas ([takeaways](../muse-okc-ref.md)) may also help speed, but they are measured in Components 5 and 6. This component's job stays placement, full-width packed math, keeping mapped CPU weights alive, and a memory budget.

## What it is
Run Qwen3-32B Q4_K_M GGUF at 8K by splitting quantized layers between CPU and GPU.

## Why it matters
The weights take ~19 GB; only ~10 GB of the 12 GB VRAM is usable for weights after runtime buffers and KV. The rest must run from system RAM. Placement is the biggest speed lever here.

## How it works
Add SIMD (AVX2) CPU matvec kernels for the same GGUF quant types, with multithreaded CPU computation. Control layer and tensor placement in VRAM; hand hidden states between devices. Start with synchronous uploads. Test on 1.7B with an artificial VRAM cap, then load 32B, choose the best placement at 8K and run the fixed prompt set.

## Running
```
jinference --model <file.gguf> --prompt "<text>" [--gpu-layers N] [--vram-cap MiB]
```
`--gpu-layers N` counts like llama.cpp's `-ngl`: over layers 0..L-1 then the output head, the last N live in VRAM with their KV caches; the rest run on the CPU from the mapped file. Without it, as many as fit go to VRAM. `--vram-cap` limits what the engine may allocate, for the capped mid-size curve. The startup log prints the placement and the VRAM/RAM budget (weights, KV, workspace; no staging, uploads are synchronous from the mapping). The embedding lookup always runs on the CPU. `RAYON_NUM_THREADS` sets the CPU thread count (default: all 16 logical cores).

## Reference (learn from and check against)
llama.cpp for CPU quantized kernels and single-user layer/tensor offload (`-ngl`, `-ot`), using the same GGUF. FlexGen (FMInference/FlexGen) and PowerInfer (SJTU-IPADS/PowerInfer) are research references for smarter placement. Component 0 supplies the speed baseline; llama.cpp Q8_0 supplies the higher-precision quality reference when 32B at 16-bit does not fit locally. Component 3 covers GGUF layouts and GPU math.

**Reading:** Sheng et al. 2023, FlexGen; Song et al. 2023, PowerInfer; GGUF spec and the quantized kernel references in Component 3.

## Check against reference
Compare tokens and KLD across placements and with llama.cpp on the same GGUF; explain rounding differences. Record the tok/s-vs-GPU-layers curve against llama.cpp `-ngl`/`-ot` on capped 1.7B. Then record a full 32B results row against Component 0 at 8K, including greedy token match and KLD. Also report KLD against llama.cpp Q8_0 logits to separate quantization loss from implementation differences.

## Measure
Prompt/gen tok/s per placement, VRAM, RAM, PPL, KLD and token match. Record the best 32B placement and all standard metrics against the baseline.

## Done when
The placement curve and best placement are recorded. 32B runs correctly at 8K with a full results row, even if still slower than llama.cpp.
