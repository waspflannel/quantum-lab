# next-speed

RTX 5070 12 GB (sm_120), Windows, Qwen3-14B Q4_K_M target; Qwen3-0.6B / 1.7B Q4_K_M drafts and the
AngelSlim EAGLE3 head. One branch, eight items. The code was written on a Linux box without a GPU:
`cargo fmt`, `cargo check`, `cargo build --release` and `cargo clippy` pass, and every kernel was
compiled for sm_120 with NVRTC 12.9 and ptxas (register counts below), but nothing has run on a GPU yet.
Every number marked TODO comes from `scripts/test-next-speed.ps1` on Jaden's PC, which writes its
tables to `results/next-speed-run.md`; copy the medians into the tables here.

Starting point (origin/main `30f73c6`, median tok/s, ours vs llama.cpp b12177; short / essay / long):

| Mode | Ours | llama.cpp |
|---|---:|---:|
| Plain decode | 62.9 / 61.4 / 57.5 | 60.6 / 60.0 / 56.8 |
| 0.6B draft | 110.7 / 99.4 / 78.6 | draft-simple best 66.6 / 72.8 / 65.5 |
| 1.7B draft | 95.8 / 93.2 / 66.5 | |
| Lookup n=3 | 73.0 / 68.8 / 59.1 | |
| Prefill, 3,063 tokens | 1885 (TTFT 1.63 s) | 2539 (TTFT 1.21 s); pp512 about 2712 |

## Item status

| Item | Status | Evidence |
|---:|---|---|
| 1 | Implemented, unmeasured | EAGLE3 head loads, quantizes to Q8_0 and drafts on its own stream; loader checked against the real file. Acceptance and tok/s TODO. |
| 2 | Implemented, unmeasured | Best-first trees from the drafter's top-4 per step merged with the lookup chain; GPU path commit. Budget sweep 8/12/16 TODO. |
| 3 | Implemented, unmeasured | Lookup rounds on a confident chain covering the round (`--lookup-rounds`). Copy-heavy and chat TODO. |
| 4 | Implemented behind switches, unmeasured | Overlap, fused SwiGLU quantize, mask-free tiles; the other four pieces were already in place. TODO. |
| 5 | Implemented, unmeasured | `--batch-prompts`: N lanes, one forward pass per step, per-lane caches; lanes finish independently. N = 1/2/4/8/16 and llama-batched-bench TODO. |
| 6 | Implemented, unmeasured | Q6_K GEMM out of local memory; fused gate/up + SwiGLU + int8 GEMM. pp512 and the 3k prompt TODO. |
| 7 | Implemented, unmeasured | `--interactive` with /no_think, /think, /reset, /exit; host-side turn encoding checked. Smoke test TODO. |
| 8 | Implemented | `--ctx-size`, default as many tokens as fit; `--max-tokens` optional; generation stops at EOS or a full context. |

## Measurement switches

Each switch is an environment variable set to `1`. The test script runs both sides in alternating
reps; keep the faster side and delete the other.

| Switch | Default (unset) | Set to 1 |
|---|---|---|
| `JINFERENCE_SERIAL_COMMIT` | The drafter drafts on its own stream while the target commits the accepted path | Wait for the commit first |
| `JINFERENCE_FUSED_SWIGLU_QUANT` | Separate `quantize_q8` launch after gate/up | gate/up's last block per 32 rows writes the int8 input of down |
| `JINFERENCE_MASKED_TILES` | Key tiles cached before the pass skip the attention mask | Mask every key, as before |
| `JINFERENCE_GEMM_SPLIT_SWIGLU` | Prefill gate/up as one fused GEMM writing the down input in int8 | Gate GEMM, up GEMM with SwiGLU, then `quantize_q8`, as before |

## 1. EAGLE3 draft head

**Checkpoint.** `AngelSlim/Qwen3-14B_eagle3` (revision `3d13517`) ships only `pytorch_model.bin`
(1,219,459,838 bytes) and `config.json`. The safetensors EAGLE3 heads for Qwen3-14B on the Hub are
other trainings, not conversions: `thoughtworks/Qwen3-14B-Eagle3` has the same names and shapes but
different bytes (checked tensor by tensor with range reads), `RedHatAI/Qwen3-14B-speculator.eagle3`
adds the embedding table, and `deepseek-ai/eagle3_qwen3_14b_ttt7` reads five target layers (`fc`
25600 wide) and has Q/K norms. So `scripts/eagle3-to-safetensors.py` rewrites the AngelSlim file as
safetensors with the standard library only (stand-ins for torch's pickle classes, bytes copied
unchanged; 3.3 s), and the test script runs it once after the download. DFlash was not needed.

Tensors (from the converted header; the weights are F16 although `config.json` says `bfloat16`):

| Tensor | Shape |
|---|---|
| `fc.weight` | 5120 x 15360 (three target hidden states) |
| `midlayer.self_attn.q_proj` / `k_proj` / `v_proj` | 5120 / 1024 / 1024 x 10240 (embedding and hidden side by side) |
| `midlayer.self_attn.o_proj` | 5120 x 5120 |
| `midlayer.mlp.gate_proj` / `up_proj` / `down_proj` | 17408 x 5120 / 17408 x 5120 / 5120 x 17408 |
| `midlayer.hidden_norm`, `input_layernorm`, `post_attention_layernorm`, `norm` | 5120 |
| `lm_head.weight` | 32000 x 5120 (reduced vocabulary) |
| `d2t` | 32000 x I64: draft row r is target token r + d2t[r] (largest 148738) |
| `t2d` | 151936 x BOOL (unused) |

No embedding table: the head reads the target's (Q4_K, through the registered mapping).

**Layout, as SafeAILab EAGLE `cnets.py` and vLLM `llama_eagle3.py`.** Entry j pairs the target's
residual stream entering layers 2, 20 and 37 at position j (`fc` of the three, concatenated low, mid,
high) with the embedding of token j + 1, at RoPE position j, and predicts token j + 2. The layer:
`residual = h; x = [input_layernorm(embedding), hidden_norm(h)]; h = residual + o(attention(x));
h += mlp(post_attention_layernorm(h))`. Logits are `lm_head(norm(h))`; the next step feeds `h` back
instead of `fc` of the features. Llama attention: no Q/K norm, theta 1e6, 40/8 heads of 128.

**Engine.** `Eagle3` owns its own `Gpu` (stream, kernels, scratch) and its one-layer KV cache.
- Weights are quantized at load to Q8_0 (GGML's rounding, f16 scales), laid out per row (codes, then
  scales) so the prefill GEMM can slice the `[q; k]` and `[gate; up]` parents by rows: 647 MB of VRAM
  instead of 1.22 GB at 16 bits. 16-bit weights were not built: every projection here multiplies
  int8 activations, so a BF16 matvec would read twice the bytes for no change in the activation
  error, and would need its own matvec and GEMM pair.
- Q8_0 got its own `matvec_q8_N`, `qkv_q8_N`, `gate_up_q8_N` and `gemm_q8` instantiations. A runtime
  type branch inside the shared kernels raised the target's `gate_up_1` from 40 to 58 registers and
  `gate_up_8` from 80 to 128 (ptxas), so the target kernels stay as they were.
- The target captures the three hidden states inside every pass (prefill chunks, decode and verify
  graphs) into `[rows][3][5120]`. The head adds a prompt chunk's entries before the next chunk
  overwrites them (stream events both ways), and after each verify adds the accepted path's entries
  (one pass of up to 33 rows), whose last row predicts the first guess.
- Draft steps chain on the GPU: one captured step graph embeds the previous best token, runs the
  layer, scores the 32000 rows, writes the step's top candidates and advances token, position and
  slot. A round is one entry pass, `K - 1` graph launches and one download. `--draft-p-min` and
  `--draft-cumulative-min` then truncate the chain.

TODO on Jaden's PC (`test-next-speed.ps1` modes `eagle3`, `eagle3-tree`):

| Prompt | 0.6B draft tok/s (acceptance, tokens/pass) | EAGLE3 tok/s (acceptance, tokens/pass) | llama.cpp |
|---|---:|---:|---:|
| short | TODO | TODO | TODO |
| essay | TODO | TODO | TODO |
| long | TODO | TODO | TODO |

If EAGLE3 accepts clearly fewer tokens per pass than the paper (about 1.5 to 2x the 0.6B draft on
14B), check in this order: the captured layers (inputs of 2, 20, 37; vLLM's `aux_hidden_state_layers`),
the `fc` concatenation order, the embedding/hidden order in the attention input, and the d2t offsets.

## 2. Verify trees merged with prompt lookup

After Cinference's DFlash2 verify trees (`satellitedown/cinference`, Apache-2.0), adapted to an
autoregressive drafter: each draft step reports its top 4 tokens (`top_candidates`, one 1024-thread
block). The draft chain's nodes carry the cumulative log-probability; each step's other candidates are
leaf siblings under the previous chain node. The lookup chain scores depth times its estimated
per-token log-probability and takes the better score where it meets a drafted node. Scores never rise
along a path, so the best `--tree-budget - 1` candidates form a tree. One target pass verifies it
with ancestor masks and tree depths, and the accepted path's KV rows move into place on the GPU
(`commit_rows`; a chain path moves nothing). Greedy acceptance follows the target's argmax down the
tree, so output equals plain decode.

Every verification now runs as a tree (a chain's parents are 0, 1, 2, ...): the masks and positions
match the causal ones exactly, and one graph per width serves chains and every tree shape.

TODO: tokens/pass and tok/s for chain vs tree, budgets 8, 12 and 16, with EAGLE3 and with the 0.6B
draft (`--draft-max 6 --draft-p-min 0.1 --lookup-ngram 3`).

## 3. Lookup-only rounds

Prompt lookup now keeps Cinference's estimate: a hit/miss count decayed by 0.9 per round with prior
1/3, plus one prior hit per matched token beyond 8 (up to 128) when the context before the n-gram
matches the earlier occurrence verbatim, clamped to 0.01..0.97. With `--lookup-rounds`, a round whose
lookup chain covers the whole draft length and whose estimate is at least 0.96 verifies the chain
alone, without drafting. An EAGLE3 head still adds the last round's entries in such a round.

TODO: the copy-heavy prompt (a source file, then "print the whole file with one change"), trees with
and without `--lookup-rounds`, and the essay prompt to confirm chat does not regress.

## 4. Overlap and fused verify-path kernels

| Piece | State | Evidence |
|---|---|---|
| Draft while the target commits | Default; `JINFERENCE_SERIAL_COMMIT=1` restores waiting | The path commit is now a GPU kernel queued without a wait, and both drafters run on their own streams, so the next round's catch-up and drafting overlap it. TODO |
| Fused Q/K RMSNorm + RoPE | Already in place | `qk_norm_rope_store` (ninfer-all items 19, 24) does norm, RoPE and the KV store at every width |
| Fused RMSNorm + int8 activation quantization | Already in place | `rmsnorm` writes the int8 copy and group scales the dp4a matvec reads (ninfer-all item 23) |
| SwiGLU handoff with a pre-quantized down input | `JINFERENCE_FUSED_SWIGLU_QUANT=1` | The last gate/up block of each 32-row group quantizes that group into a second int8 buffer, so the `quantize_q8` launch goes. Bit-identical int8 values. Registers: `gate_up_fused_1` 40 (same as `gate_up_1`), `_8` 122 against 80. TODO |
| Evict-first L2 hints | Already in place | Every matvec weight load is `ld.global.cs` (ninfer-all item 8), the verify path included; the EAGLE3 Q8 matvecs use the same loads. The prefill GEMM re-reads weights across token tiles from L2, so it keeps cached loads. |
| Mask-free softmax for unmasked key tiles | Default; `JINFERENCE_MASKED_TILES=1` restores masks | Tiles whose keys are all cached before the pass skip the per-key mask; scores of valid rows are bit-identical. TODO |
| Graph reuse across widths and tree shapes | Done (item 2) | Trees and chains of one width share a graph; tree parents and depths are pinned inputs copied ahead of the launch. |

## 5. Batched lanes

`--batch-prompts file` (one prompt per line, or a JSON list of strings) decodes every prompt
together, one lane each, and prints each lane's text, per-lane decode tok/s and the total.

- A `Batch` owns each lane's per-layer caches (every page allocated up front) and a device array of
  row positions. A step is one forward pass of N rows: embedding, RMSNorm and every projection run on
  all rows (the dp4a matvec below 12 rows, so each lane's arithmetic is exactly its single-sequence
  decode, and greedy lane output equals plain decode; the GEMM from 12 rows), and each lane's RoPE/KV
  store and attention run on its own rows and cache. The head scores all rows and the argmax runs per
  row. One CUDA graph per set of active lanes; a finishing lane triggers one more capture.
- Prompts prefill one lane at a time through the same layers with that lane's cache.
- Lanes stop at EOS, `--max-tokens`, or when the lane context is full.
- Sizing: with `--ctx-size` each lane gets that many tokens; by default the lanes split what fits.
  At startup the run prints how many lanes fit at 2K/4K/8K/16K/32K tokens, from the VRAM left after
  the weights: F16 KV is 160 KiB per token for 14B (40 layers x 8 KV heads x 128 x 2 x 2 bytes), so
  each GiB holds about 6,500 tokens; `-ctk q8_0 -ctv q8_0` halves that cost. TODO: record the table.

TODO on Jaden's PC (median tok/s over alternating reps, essay prompt per lane, 128 tokens each):

| Lanes | Total tok/s | Per lane tok/s | llama-batched-bench (same N, -npp 128 -ntg 128) |
|---:|---:|---:|---:|
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
| 16 | TODO | TODO | TODO |

Speculation inside batching is not implemented (optional in the brief).

## 6. Prefill GEMM

Starting point: pp512 2086 tok/s, 3,063 tokens 1885 tok/s (TTFT 1.63 s); llama.cpp pp512 about
2712, 3,063 tokens 2539. Per-op times at T=512 from ninfer-all: Q 426 us, K 143, gate 1269, down Q6_K
2122, down Q4_K 1424. No profiler was available here, so the changes follow what ptxas reports and
what the per-op numbers single out:

1. **Q6_K GEMM in registers.** `gemm_q6` had a 128-byte local-memory frame: `store_tile`'s epilogue
   loop was not unrolled, so `acc` was counter-indexed, and the compiler kept it in local memory and
   stored all 32 accumulators to it after every 256-input block. Unrolling the epilogue (and the
   Q6_K inner loops) removes the frame at 128 registers, still two blocks per SM. Down Q6_K is the
   slowest projection per byte (2122 us against 1424 for Q4_K at the same shape) and runs in half the
   layers. Bit-identical: the per-element operations and their order are unchanged.
2. **Fused gate/up with SwiGLU and the int8 copy** (`gemm_q4_swiglu`, default; the old route stays
   behind `JINFERENCE_GEMM_SPLIT_SWIGLU=1`). Each block computes 64 gate rows (warps 0-3) and the same
   64 up rows (warps 4-7) for 64 tokens, puts both through shared memory and writes
   `silu(gate) * up` straight into the down projection's int8 input (a second buffer, since other
   blocks still read the gate/up input). This drops the float gate write (T x 17408 x 4 bytes), the
   SwiGLU read-modify-write of the up GEMM, and the separate quantize pass with its read. Same
   values: the same expression on the same accumulators, quantized by the same `store_q8`.
3. The `q4_rows` loop is now shared by `gemm_q4` and the fused kernel (124 -> 126 registers for
   `gemm_q4`, still two blocks per SM).

| Kernel (ptxas, sm_120) | Registers | Shared memory | Local memory |
|---|---:|---:|---:|
| gemm_q4 | 126 | 21,504 B | 0 |
| gemm_q4_swiglu | 128 | 33,280 B | 0 |
| gemm_q6 | 128 | 43,008 B | 0 (was 128 B) |
| gemm_q8 | 126 | 21,504 B | 0 |

TODO on Jaden's PC: pp512 and the 3,063-token prompt with and without
`JINFERENCE_GEMM_SPLIT_SWIGLU=1`, against `llama-bench -p 512` and llama.cpp on the same 3k prompt.
If pp512 is still short of llama.cpp, the next candidates in order: a profile per kernel (the
`profile` binary, CUPTI, or nsys) to split GEMM from attention time at 3k; Q4_K weights staged
through shared memory with cp.async so warps stop waiting on L2 at each block (needs 1 block/SM or a
smaller activation tile); 128-token tiles with 4 warps (the register-lean shape the negative-results
table asks for).

## 7. Interactive mode

`jinference --model ... --interactive [--draft-model ...]` loads everything once and reads turns from
stdin. The first turn goes through the chat template; each later turn appends
`<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n` to the cached conversation
(the reply's stop token is never cached), so only the new turn is prefilled. Earlier replies stay in
context verbatim, thinking included, unlike the template's re-rendering. `/no_think` and `/think`
switch thinking (an empty think block, as `enable_thinking=false`), `/reset` clears the
conversation, `/exit`, `/quit` or the end of input quits. After each reply: TTFT, prompt tok/s,
decode tok/s, the speculation line and `overall: N tokens in S s, R tok/s; context used of total`.
When a reply stops inside a speculative round, accepted guesses after the stop are dropped from the
cache (`Speculation::truncate`), so the next turn starts from exactly the shown conversation; an
EAGLE3 head adds the entries the stopped round left pending when the next turn's first token is
known. Text reaches stdout only as whole UTF-8 characters, which a Windows console requires; the test
script sets the console to UTF-8 before reading it.

Checked here: argument handling, and that a continuation turn encodes to the special tokens it should
(`151645, 198, 151644, 872, 198, ...`). TODO: the interactive smoke test in the script.

## 8. Context and max-tokens limits

- `--ctx-size N` sets the KV per sequence. By default the context is as many tokens as fit: free
  VRAM is read before anything is allocated, less the 512 MiB headroom, the target's weights and
  workspace with every layer on the GPU, and the drafter's weights and workspace (a model drafter's
  from its GGUF, an EAGLE3 head's Q8_0 size plus the captured features); what is left is divided by
  the KV per token of the target plus the drafter (or of every lane), rounded down to a page and
  capped at the model's trained context (`qwen3.context_length`, 40,960). If that is less than the run
  needs, the run takes what it needs and placement offloads layers as before.
- `--max-tokens` is optional. Generation stops at `<|im_end|>`/`<|endoftext|>`, at `--max-tokens`, or
  when the next pass would write past the context (33 scratch rows for speculative modes).
- Pages are reserved up front only for a capped run (prompt + max-tokens + scratch); otherwise they
  are allocated as the cache grows. Interactive mode and batching use the same sizing.
- `CONTEXT_LEN` is gone; tools that do not size their context (numerics, profile) keep 8K.
- The decode-attention split depends on the context (keys per split = context / 32, at least 64), so
  outputs are byte-identical across modes only at the same `--ctx-size`; the test script pins it.

## Self-review

Two review passes over the whole diff (kernels and GPU launches; host logic and the coding
standards), fixed in `f2f4103`: the EAGLE3 head could still be reading a pass's features in a round
without drafting while the next target pass overwrote them (the target now waits on the head's
stream); `eagle_advance` ran its read-modify-write on 32 threads; `Speculation::truncate` underflowed
when a reply ended on a limit; a lagging model drafter could catch up with more tokens than its
input buffers hold; a budget-cut tree could leave the draft's candidates one token stale; sampled
model drafts with trees and `--lookahead` with a drafter are now rejected; an uncapped run reserves
the draft's whole context before the target is placed; lane sizing subtracted the headroom twice.
