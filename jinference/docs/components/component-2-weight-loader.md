# Component 2: Weight loader

**Status:** Done, then replaced: Component 3 swapped the safetensors loader for GGUF (`src/weightloader/gguf.rs`). A smaller BF16 safetensors reader (`src/weightloader/safetensors.rs`) came back for the DSpark head. The sections below are the original plan.
**Depends on:** Component 0.

## What it is
Reads the model's weights and config from disk into memory we can compute with.

## Why it matters
Every later component reads weights. Knowing exactly where each tensor is, its shape and dtype, avoids a whole class of silent bugs.

## How it works
Parse the safetensors header (JSON with name, dtype, shape, offsets), memory-map the file, read `config.json` (layers, heads, dims, RoPE theta). Convert BF16 to FP32 as needed. Handle multi-file shards.

GGUF parsing moves to Component 3 (weight-loader chapter 08). Delete the safetensors loader when the GGUF loader lands: replace, don't keep both.

## Reference (learn from and check against)
Hugging Face `safetensors` format spec and library (huggingface/safetensors) for the file format; transformers' Qwen3 `config.json` handling for hyperparameters.

**Reading:** safetensors README (header layout).

## Check against reference
Tensor names, shapes, dtypes and spot-checked values identical to what the `safetensors` Python library loads. Speed is judged against llama.cpp on Jaden's PC.

## Measure
Load time, memory used.

## Done when
All 0.6B tensors load with correct shapes and values; shard index works.
