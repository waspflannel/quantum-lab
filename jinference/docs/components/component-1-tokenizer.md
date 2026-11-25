# Component 1: Tokenizer

**Status:** Done. Byte-level BPE, special tokens and the Qwen3 chat template match Hugging Face `tokenizers` 0.23.3 ID-for-ID on the recorded corpus (`tests/verification/`). The sections below are the original plan.
**Depends on:** Component 0.

## What it is
Turns text into token IDs and back. Qwen3 uses byte-level BPE: text is split into bytes, then frequently seen byte pairs are merged into tokens using a learned merge list.

## Why it matters
The model only sees numbers. If our token IDs differ by even one, every output after that differs, so this is the first thing that must be exactly right.

## How it works
Load `tokenizer.json` (vocab, merges, pre-tokenizer regex, special tokens). Pre-split text with the regex, map bytes to tokens, apply merges by rank, add special tokens and the Qwen3 chat template. Decode by reversing the map.

## Reference (learn from and check against)
Hugging Face `tokenizers` (huggingface/tokenizers) is the ground truth: it's what `tokenizer.json` was written for. llama.cpp `llama-tokenize` is secondary. For learning BPE: karpathy/minbpe and OpenAI's GPT-2 `encoder.py` (openai/gpt-2).

**Reading:** Sennrich et al. 2016, *Neural Machine Translation of Rare Words with Subword Units* (BPE); Radford et al. 2019, GPT-2 paper (byte-level BPE).

## Check against reference
Token IDs identical to HF `tokenizers` (`Tokenizer.from_file(...).encode(text).ids`) on every prompt; also identical to `llama-tokenize`. If the two references disagree, HF wins and the difference is noted. Speed is judged against llama.cpp on Jaden's PC.

## Measure
Exact-match count, encode speed.

## Done when
Identical IDs on all prompts; decode(encode(x)) == x.
