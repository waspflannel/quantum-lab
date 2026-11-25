# Component 0: Model choice and llama.cpp baseline

**Status:** Done. llama.cpp b12177 measured on 0.6B, then on Qwen3-14B, the model the project runs now (`results/env-2026-11-06.md`, `results/fast-decode-2026-11-10.md`, `results/eagle-serving-2026-11-16.md`). The 32B baseline was never run (see `docs/DESIGN.md`). The sections below are the original plan.
**Depends on:** None.

## What it is
Pick the models we build for and measure stock llama.cpp on them so we have a reference to check against and a number to beat.

## Why it matters
Without a fixed model and a measured baseline, "faster" and "correct" mean nothing. llama.cpp is mature and well tuned, which makes it an honest yardstick.

## How it works
Develop on Qwen3-0.6B (small, quick to iterate, same tokenizer as 32B), use Qwen3-1.7B as a mid-size test and spare draft, target Qwen3-32B. Download the original HF safetensors for 0.6B and 1.7B, and Qwen's official Qwen3-32B Q4_K_M GGUF for 32B. Build stock llama.cpp with CUDA 12.8+, use its tools only to make reference GGUFs (16-bit for 0.6B, Q8_0 for 32B), and tune its offload for the same Q4_K_M file at 8K context. Create the fixed prompt set `bench/prompts/` and perplexity text.

## Reference (learn from and check against)
Stock llama.cpp (ggml-org/llama.cpp) for speed: best single-user CPU/GPU offload on Jaden's PC. Hugging Face transformers (16-bit, on the box or a bigger machine) as the numerical ground truth for 0.6B/1.7B.

**Reading:** llama.cpp docs for `llama-bench`, `llama-perplexity` (KL divergence); Qwen3 model cards on Hugging Face.

## Check against reference
Speed is always judged against the llama.cpp numbers recorded here. Correctness references are named per component below.

## Measure
Prompt tok/s, gen tok/s, VRAM, RAM, PPL for 0.6B, 1.7B and 32B. llama.cpp commit in `results/env-2026-11-06.md`.

## Done when
`results/comp-00-baseline.md` has the numbers to beat and the reference outputs are saved.
