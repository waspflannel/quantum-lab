# EAGLE-3 serving check: is the AngelSlim head served correctly?

Measured Nov 16, 2026 on the RTX 5070 (12 GB), Qwen3-14B Q4_K_M target, greedy. The check was stopped early once the
question was answered, so several planned measurements were not taken; they are marked "not measured" below.

**Answer: our serving matches llama.cpp. The AngelSlim head itself is weak.** With the same head, the same prompt and the
same draft settings, llama.cpp b12177 and Jinference both accept 14.7% of guesses, at 1.59 tokens per pass. AngelSlim
publishes 1.74-1.87 for this head. The audit found no serving bug, so this branch changes no engine code.

## What was compared

- **Reference engine:** llama.cpp b12177 (`6c01da6`), the CUDA 13.5 prebuilt binaries already on this PC.
  `llama-server` ran with `-c 8192 -fa on -ngl 99 -ngld 99 --spec-type draft-eagle3 --spec-draft-n-max 4
  --spec-draft-p-min 0 --temp 0 --top-k 1`. Each prompt was sent to `/completion` as the same ChatML text Jinference builds
  (`<|im_start|>user\n{file}<|im_end|>\n<|im_start|>assistant\n`, thinking on), with `n_predict -1` and
  `cache_prompt false`. Flag names were checked against `llama-server --help` and the b12177 source.
- **Same head in llama.cpp:** llama.cpp has no ready GGUF of `AngelSlim/Qwen3-14B_eagle3`, and its own converter needs
  torch, which is not installed here. A throwaway numpy-only script wrote one instead:
  `C:\inference-engine\.notes\eagle-serve\angelslim-eagle3-f16.gguf`, made by `angelslim_to_gguf.py` in the same folder.
  It keeps the head's F16 weights and copies the RedHat GGUF's metadata, with these changes:
  - `extract_layers [2, 20, 37]` and `norm_before_residual = false`;
  - no `token_embd`, so the head uses the target's embedding table;
  - `d2t` stored as absolute ids;
  - q/k rows permuted as llama.cpp's `LlamaModel.permute` does, because llama.cpp's eagle3 architecture uses NORM RoPE.

  The script is kept out of the repo: it is a one-off that imports llama.cpp's `gguf-py` from a local checkout.
- **Ours:** main `dc39557` release build with `--ctx-size 8192 -ctk q8_0 -ctv q8_0 --temperature 0 --draft-kind eagle3
  --draft-max 4 --draft-min 1 --draft-p-min 0 --lookup-ngram 0 --verbose`. Lookup was off and early stop disabled, so
  both engines draft a fixed chain of 4 guesses per pass. `--verbose` reported 40/40 target layers on the GPU.
- llama.cpp's "mean len" (1 + accepted / verify passes) and our "tokens/pass" (emitted / passes) are the same quantity
  when every pass drafts, which is the case here.

## Results

### Same head, same settings: chat-essay (`scripts/prompts/chat-essay.txt`), 4 guesses, no cutoff, lookup off

| Engine, head | Accepted / proposed | Acceptance | Tokens per pass | Decode tok/s | Tokens generated |
|---|---:|---:|---:|---:|---:|
| llama.cpp b12177, AngelSlim F16 (GGUF above) | 564 / 3824 | 14.7% | 1.59 | 54.8, rerun 56.3 | 1521 |
| Jinference dc39557, AngelSlim Q8_0 (`model.safetensors`) | 609 / 4148 | 14.7% | 1.59 | 72.1 | 1645 |
| llama.cpp b12177, RedHat speculator Q4_K_M (`Qwen3-14B-speculator.eagle3-Q4_K_M.gguf`) | 862 / 2636 | 32.7% | 2.31 | 100.6, rerun 99.8 | 1521 |

The two replies differ in length because llama.cpp ran an f16 KV cache and we ran q8_0. Kernel numerics also differ.
Acceptance and tokens per pass still agree to three digits. Both runs are single repetitions.

### Published reference

AngelSlim's model card and benchmark doc report, for Qwen3-14B Eagle3 in vLLM v0.11.2 on one H20:
- `num_speculative_tokens=2`, chain, temperature 0, batch 1, output length 1024;
- accept length 1.87 on GSM8K, 1.78 on Alpaca, 1.76 on HumanEval and 1.74 on MT-bench (mean 1.79);
- throughput 145.3 vs 93.3 tok/s vanilla (mean).

That is the same low range as our 1.59. Their target is BF16 (ours is Q4_K_M), and the prompt sets differ, so the
numbers are not directly comparable.

### llama.cpp only, all four prompts

These are single runs from the stopped matrix. Prompts: chat-essay, `C:\inference-engine\.notes\slow-html\prompt.txt`
(thinking on), document-copy and code-rewrite. Each cell is accepted share / mean len / decode tok/s. **Jinference was
not measured on these settings or prompts.**

| llama.cpp setup | chat-essay | HTML | document-copy | code-rewrite |
|---|---|---|---|---|
| No speculation (tok/s) | 64.9 | 64.6 | 60.6 | 66.0 |
| AngelSlim F16, 1 guess, p-min 0 | 41.3% / 1.41 / 71.4 | 68.4% / 1.68 / 84.4 | 90.0% / 1.90 / 90.9 | 83.7% / 1.84 / 93.8 |
| AngelSlim F16, 4 guesses, p-min 0 | 14.7% / 1.59 / 56.3 | 31.8% / 2.27 / 79.9 | 54.8% / 3.19 / 108.4 | 48.1% / 2.93 / 104.3 |
| AngelSlim F16, 16 guesses, p-min 0.5 (2 runs, identical counts) | 38.4% / 1.74 / 60.8 | 40.9% / 2.48 / 74.3 | 71.9% / 3.30 / 103.5 | 41.4% / 3.62 / 94.3 |
| RedHat Q4_K_M, 4 guesses, p-min 0 | 32.7% / 2.31 / 99.8 | 46.6% / 2.86 / 122.7 | 68.2% / 3.73 / 153.6 | 73.8% / 3.95 / 173.3 |
| RedHat Q4_K_M, 16 guesses, p-min 0.5 | 51.7% / 2.45 / 95.7 | 47.1% / 3.49 / 119.5 | 77.7% / 4.17 / 152.4 | 37.1% / 4.65 / 146.3 |

- With 1 guess, the AngelSlim head's top-1 matches the target's next token 41% of the time on the essay. The match rate
  rises on more predictable text: 68% on the HTML reply, 84% on code and 90% on the copied document.
- In llama.cpp, the RedHat head beats the AngelSlim head on every prompt.
- Speeds come from `llama-server` timings, so they are not directly comparable with Jinference's `decode:` line.

### Not measured

- Jinference on the HTML, document-copy and code-rewrite prompts at matched settings.
- Jinference at 1 and 16 guesses.
- `run.ps1 eagle` and `run.ps1 chat` under the efficiency protocol (two repetitions).
- The RedHat head in Jinference, which can't load it (see below).
- The `Say OK. /no_think` smoke case (1/9 accepted in results/org-pass-2026-11-14.md): not re-run. That reply is 5
  tokens long, so its acceptance says little either way.
- vLLM with a BF16 or AWQ target was not run, so how much the Q4_K_M target costs the head (it was trained on BF16
  features) is not measured.

## Serving audit

Every item matched llama.cpp b12177 (`src/models/eagle3.cpp`, `common/speculative.cpp`) and AngelSlim's training code
(`angelslim/compressor/speculative/train/`). No bug was found.

| Item | Jinference | Reference |
|---|---|---|
| Target layers captured | Residual stream *entering* layers 2, 20, 37: pre-norm layer inputs (`src/model/eagle3.rs:34`, captured in `src/model/forward.rs:257`) | llama.cpp captures `inpL` of layers [2, 20, 37] (`t_layer_inp`). AngelSlim's default `[1, L/2-1, L-4]` reads `hidden_states[id + 1]` = outputs of 1, 19, 36 = inputs of 2, 20, 37. |
| `fc` input order | Slots low, mid, high, in `feature_layers` order (`src/gpu/eagle.cu:7`) | Same order in both |
| Attention input | Normed embedding first, then normed hidden; `input_layernorm` on the embedding, `hidden_norm` on the hidden (`src/gpu/eagle.cu:25`) | `cat((input_emb, hidden_states))`, same norms |
| Residual | Raw `fc` output (`work.x`), then MLP residual | AngelSlim: pre-norm hidden. llama.cpp: `norm_before_residual = false` for this head. |
| Token / feature alignment | Entry j pairs target features at j with the embedding of token j+1 at position j. After prefill, the last entry waits for the first sampled token (`src/model/speculative/mod.rs:338`, `:263`). | llama.cpp: "(t_{P+1}, g_P) at pos P", deferred boundary. AngelSlim: input_ids shifted left by one. |
| Head positions, RoPE, KV truncation | Entry j at position j, RoPE base 1e6 from the target (the head's config also says 1e6, no scaling), NEOX RoPE on unpermuted HF weights. Rejected entries are overwritten at the same positions next round; attention only reads up to the current position. | llama.cpp: same positions, NORM RoPE on permuted weights (equivalent); `seq_rm` from the first unaccepted position. |
| Draft vocabulary | Row r scores token r + d2t[r] (`src/weightloader/eagle3.rs:92`); `t2d` unused | Same (`t2d` is training-only) |
| Final norm and lm_head | Head's `norm`, then its 32000-row `lm_head` (`src/model/eagle3.rs:304`) | Same |
| Embedding table | Target's table, read in VRAM (`src/model/eagle3.rs:270`, `:337`) | llama.cpp uses the target's `tok_embd` when the head has none |
| Q8_0 vs F16 | Head weights Q8_0 | Ruled out: llama.cpp with F16 weights gives the same 14.7% / 1.59 |
| Next-round input | Accepted path's target feature rows (`src/model/speculative/mod.rs:220`); draft steps feed back the head's pre-norm output (`src/model/eagle3.rs:242`, step graph) | Same: llama.cpp reuses the accepted rows' `g` and feeds back the pre-norm state |
| Tree mode | Same entries from the accepted path's node rows; the tree adds alternatives along the top-1 chain | Not compared (llama.cpp's EAGLE-3 drafts a chain) |

## Why Jinference can't load the RedHat head yet

The RedHat speculator head (`models/Qwen3-14B-speculator.eagle3-Q4_K_M.gguf`) differs from what our loader and kernels
expect:

- **File format.** It is a GGUF. Our EAGLE3 loader reads only the AngelSlim layout as safetensors
  (`src/weightloader/eagle3.rs`). The original RedHat safetensors checkpoint is not on this PC.
- **Residual.** It sets `norm_before_residual = true`: the attention residual is the `hidden_norm`-normed `fc` output,
  not the raw one. `eagle_input` and the residual add in `Eagle3::layer` assume the raw one.
- **Embedding table.** It carries its own `token_embd`; we always lend the head the target's table.
- **Weight types.** Its weights are Q4_K/Q6_K. The EAGLE kernel module compiles only Q8_0 projections for the head.

Supporting it is new work: a GGUF head loader, a residual switch, an own-embedding path, and either Q4_K/Q6_K head
projections or requantizing to Q8_0. It was out of scope for this check. In llama.cpp it reached 2.31 tokens per pass vs
1.59 for AngelSlim on the essay at 4 guesses, the only head-quality gain measured here.

## Files

- `C:\inference-engine\.notes\eagle-serve\`:
  - `llama/`: server logs, replies, `llama-rows.jsonl`;
  - `jin/`: our stdout/stderr and `jin-rows.jsonl`;
  - `matrix.log`;
  - `jinference-dc39557.exe`: the binary measured;
  - the converted GGUF;
  - the throwaway scripts: `angelslim_to_gguf.py`, `llama_bench.py`, `jin_bench.py`, `matrix.ps1`, `dump_gguf.py`.
- No engine code changed, so no build, fmt or clippy checks were needed. No automated tests were added or run.
