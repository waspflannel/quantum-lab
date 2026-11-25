# Component 3: Qwen3-0.6B Q4_K_M on the GPU

Compares against: llama.cpp b12177 (commit 6c01da627), CUDA backend, same GGUF, same GPU, run on 2026-11-06. No `comp-00-baseline` row exists yet, so this file records the llama.cpp row itself. Environment details are in `env-2026-11-06.md`.

## Setup

- Model: `Qwen_Qwen3-0.6B-Q4_K_M.gguf` from `bartowski/Qwen_Qwen3-0.6B-GGUF`, 484,220,320 bytes, sha256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14` (matches the Hugging Face LFS oid). Tensor types: 113 F32, 169 Q4_K, 29 Q6_K.
- Hardware: RTX 5070 12 GB, driver 610.88, Ryzen 7 9700X, 31 GB RAM, Windows 11.
- Jinference: commit `32cf801`, `cargo build --release`, NVRTC from CUDA 12.8.
- llama.cpp: `llama-b12177-bin-win-cuda-13.5-x64.zip` prebuilt (CUDA archs include 1200), `llama-completion`, `-ngl 99`, log shows `offloaded 29/29 layers to GPU` on CUDA0. Flash attention `auto` resolved to enabled; KV cache F16. `token_embd` stays in host memory (`CPU_Mapped 83.46 MiB`), which is llama.cpp's normal placement for the embedding lookup.
- Both: raw text, no chat template, no BOS (`tokenizer.ggml.add_bos_token = false`), greedy, context 8192, 128 generated tokens.

```
jinference --model Qwen_Qwen3-0.6B-Q4_K_M.gguf --tokenizer tokenizer.json --raw --prompt "<prompt>" --max-tokens 128
llama-completion -m Qwen_Qwen3-0.6B-Q4_K_M.gguf -f <prompt file> -n 128 --temp 0 -s 0 -ngl 99 -c 8192 -no-cnv --no-display-prompt
```

## Prompts

- Short: `The capital of France is`, 5 tokens. llama.cpp IDs `[785, 6722, 315, 9625, 374]`; Jinference reports 5 tokens.
- Long: a 288-word ASCII story about a lighthouse ending in "Write a short summary of this story in three sentences.", 318 tokens on both sides (counts from `llama-tokenize` and Jinference's `prompt:` line).

Both engines generated 128 tokens on both prompts (1 from prefill, 127 decode steps); neither stopped on EOS.

## Speed

One warmup run, then three measured runs per engine per prompt. Tokens per second, median (range).

| Prompt | Phase | Jinference | llama.cpp | Jinference / llama.cpp |
|---|---|---:|---:|---:|
| short, 5 tok | prefill | 542.7 (536.3 to 574.2) | 515.0 (495.8 to 522.1) | 1.05 |
| short | decode, 127 tok | 179.4 (167.8 to 189.0) | 595.1 (594.2 to 601.1) | 0.30 |
| long, 318 tok | prefill | 732.3 (693.8 to 753.0) | 10369.5 (10282.0 to 13327.2) | 0.07 |
| long | decode, 127 tok | 110.0 (109.4 to 114.1) | 517.5 (514.5 to 563.6) | 0.21 |

Per run:

| Run | Jin prefill short | llama prefill short | Jin decode short | llama decode short | Jin prefill long | llama prefill long | Jin decode long | llama decode long |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 536.3 | 515.0 | 167.8 | 601.1 | 732.3 | 10369.5 | 110.0 | 514.5 |
| 2 | 542.7 | 522.1 | 179.4 | 594.2 | 753.0 | 10282.0 | 109.4 | 517.5 |
| 3 | 574.2 | 495.8 | 189.0 | 595.1 | 693.8 | 13327.2 | 114.1 | 563.6 |

Timing boundaries:

- Jinference `prompt:` covers prefill plus the first argmax and its one-token download. llama.cpp `prompt eval time` covers prefill compute. The 5-token prefill is a few milliseconds on both sides and dominated by launch overhead, so its 1.05 ratio is not a meaningful speed result.
- Jinference `decode:` covers 127 decode steps plus sampling, detokenizing and printing. llama.cpp `eval time` covers 127 decode runs.
- Load is excluded from all rows. Jinference startup (tokenizer load, GGUF map, NVRTC compile, weight upload) is about 0.97 s: `--max-tokens 1` runs took 0.979, 0.981 and 0.997 s wall, of which prefill was about 9 ms. NVRTC compile is not separated from the rest. llama.cpp reports `load time` 351 to 410 ms; its full process wall time was 1.14 to 1.32 s.

## VRAM

Sampled with `nvidia-smi --query-gpu=memory.used -lms 250` during the runs; desktop baseline before the runs 1546 MiB.

| Engine | Peak used | Above baseline |
|---|---:|---:|
| Jinference | 4468 MiB | about 2.9 GB |
| llama.cpp | 3263 MiB | about 1.7 GB |

Jinference's F32 KV cache for 8192 positions is 1792 MiB; llama.cpp's F16 cache is 896 MiB plus a 313 MiB compute buffer. Runs last 1 to 3 s, so a 250 ms sample can miss a short peak.

## Greedy agreement

- Short prompt: the 128 generated tokens are identical text on both engines (" Paris. The capital of France is also the capital of the Republic of France. ..." repeating).
- Long prompt: identical for the first 49 generated tokens, through "... The lighthouse is a symbol of the passage of time and the passage of life. The". Token 50 is " story" for Jinference and " lighthouse" for llama.cpp; the texts differ after that, and both stay coherent summaries of the passage.
- Each engine produced byte-identical output across its four runs on each prompt.
- The divergence position comes from retokenizing the shared text prefix with `llama-tokenize`. Neither CLI dumps logits, so the logit margin at token 50 and the cause (F32 vs F16 KV, flash attention, accumulation order) are not measured here.

## Limitations

- Text is coherent and agrees greedily with llama.cpp for 128 tokens on the short prompt and 49 on the long one, so the speed numbers compare the same model doing the same work.
- Not yet recorded from the Component 3 checklist: per-position logit differences, KLD, PPL, and achieved GB/s against the 672 GB/s peak.
- llama.cpp runs with flash attention and an F16 KV cache; Jinference uses its own F32 attention and F32 KV cache.
- Three measured runs per cell; llama.cpp long-prompt prefill varies by 30% across runs.
