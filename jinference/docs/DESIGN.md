# Jinference Engine: Design

**Status:** All eight components built; the engine runs Qwen3-14B with DSpark as the chat default · **Date:** 2026-11-18 · **Owner:** Jaden

## 1. What this is

Jinference is our own inference engine for Qwen3, written from scratch in **Rust** (edition 2021, toolchain pinned in `rust-toolchain.toml`), with CUDA kernels in `.cu` files that NVRTC compiles at startup for `sm_120`. It runs on one Windows PC: an **RTX 5070 (12 GB VRAM)**, 32 GB RAM and a Ryzen 7 9700X. It serves one user. A single prompt decodes at batch 1; `--batch-prompts` can decode several prompts together as lanes.

**The model is Qwen3-14B Q4_K_M** (`C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf`), with all 40 layers and the output head on the GPU at the default 8192-token context with Q8_0 K/V.

**Stock llama.cpp is the reference.** Model math and speed are checked against it (b12177 on this PC). Hugging Face `tokenizers` 0.23.3 is the reference for token IDs.

**Where it stands (2026-11-17 measurements, greedy, 40/40 layers on GPU):**

| Mode | Decode tok/s | Source |
| --- | --- | --- |
| Plain decode, essay | about 64 | `results/kernel-fix-kfix-attention-2026-11-17.md` |
| llama.cpp b12177, no speculation | 60.6–66.0 by prompt | `results/eagle-serving-2026-11-16.md` |
| DSpark chat, essay | about 146–150 | `results/rfix-lookup-preempt-2026-11-17.md`, `results/rfix-repo-hygiene-2026-11-17.md` |
| DSpark chat, slow HTML | about 185 | same |
| Copy, document | about 330 | `results/rfix-lookup-preempt-2026-11-17.md` |

Plain decode runs at about 92% of the byte floor (every token reads every weight once). The rest of the DSpark speed is set by how many of the head's guesses the target accepts. `docs/reviews/full-review-2026-11-17.md` section 3 has the kernel-by-kernel picture.

## 2. Memory

- **Qwen3-14B:** 40 layers, hidden 5120, 40 Q heads / 8 KV heads, head dim 128, FFN 17,408. The Q4_K_M file is about 9 GB, so the whole model fits in 12 GB.
- **KV cache:** 160 KiB per token at F16, half that at Q8_0. `scripts/run.ps1` uses F16 up to 6144 tokens and Q8_0 above, so 8192 tokens keep every layer on the GPU.
- **DSpark head:** five Qwen3 layers quantized to Q4_K at load, plus Q8_0 Markov matrices. With it loaded, a long prompt at 8192 leaves about 30 MiB of VRAM spare. If other apps take more, a layer moves to the CPU and decode slows sharply; `-Verbose` prints the placement line, and anything short of "40 of 40 layers on GPU" means rerun with `-CtxSize 4096`.
- **Batch 1 is bandwidth-bound:** the GPU reads about 672 GB/s, and every decoded token reads every weight. Checking several guessed tokens in one pass costs little more than one token, which is why speculative decoding pays.

## 3. How a run works

`scripts/run.ps1` is the way to run the engine. It has three modes:

- **`chat`** (default; `dspark` is the same): the DeepSeek DSpark head drafts a block of up to 7 tokens in one pass, from the 32,768 most frequent tokens, and the block is cut where its confidence head drops below 0.5. The target verifies the block in one pass and keeps the accepted prefix plus one token of its own. N-gram lookup (5-grams over the context) runs inside each round: when a lookup chain's hit estimate is at least 0.9 it replaces the DSpark block for that round. See `results/dspark-2026-11-17.md` and `results/rfix-lookup-preempt-2026-11-17.md`.
- **`copy`**: no drafter. Lookup alone guesses up to 31 tokens per pass, for reproducing, quoting or lightly editing text from the prompt.
- **`plain`**: no drafting. This is the correctness baseline: greedy output from every other mode is compared with it.

Greedy output from DSpark chat equals plain decode byte for byte. Copy mode and batches of 9 or more lanes run their verify passes through the mmq kernels and may differ from plain decode (see the decision in section 6).

Other features from the earlier components still in the code: the CPU layer path (the fallback when VRAM runs short), selectable F32/F16/Q8_0 K/V, paged KV, the StreamingLLM window (`--streaming-window`), the prompt cache (`--prompt-cache`) and batch lanes (`--batch-prompts`). `run.ps1` uses none of the last three.

### Kernel families

Each family is a `.cu` file in `src/gpu` with a launcher `.rs` of the same name. `kernel_cache.rs` compiles the families a mode needs into one module each, once per process, and caches their PTX on disk:

- **forward:** `common`, `matvec` (dp4a Q4_K/Q6_K projections for 1–8 tokens), `prefill` (tensor-core prompt GEMM), `attention`, `norm`, `kv`, `sampling`.
- **mmq:** int8 tensor-core projections for exact passes of 9 or more tokens (copy verify, wide batches). A block holds 1, 2 or 8 groups of 16 rows, and each group splits K over its own warps, so the groups share activation loads while each row streams in adjacent K pieces. `mmq.rs` picks the group count from the matrix shape: long-K down keeps 1, a matrix whose 128-row grid fits in one wave of SMs (o_proj) takes 8 from 10 tokens and 1 below that, everything else 2 (`results/mmq-redesign-2026-11-24.md`, `results/mmq-token-groups-2026-11-24.md`).
- **draft:** picks the head's candidate tokens and advances the draft on the GPU (`top_candidates`, `draft_advance`).
- **EAGLE:** DSpark's hidden-state capture, feature gather and Markov head (`capture_hidden`, `gather_features`, `markov_bias`, `markov_step`). The name is left from the EAGLE3 head that first used them.

`docs/kernel-speed/` records how kernels are measured and every rejected experiment (`negative-results.md`).

## 4. How we work

- **One change = one branch = one PR.** Components used `comp-NN-<name>`; review fixes use `rfix-<name>`. Normal merge commits, never squash. Jaden lets agents merge when the gates pass.
- **No automated tests.** Verification is the cargo gates plus manual checks:
  1. `cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings`, with no warnings.
  2. Greedy output byte-identical to plain decode and to the `origin/main` binary on the fixed prompts (`scripts/prompts/`: chat-essay, document-copy; plus the slow-HTML prompt), with 40/40 layers on the GPU.
  3. For hot-path changes, an interleaved A/B of base and candidate, at least 3 pairs per workload, comparing medians.

  The tokenizer's `tests/flow.rs` and `tests/verification/` are the one exception. They were written with Component 1 and check token IDs against recorded Hugging Face output. They stay as they are; no new test cases or test files are added.
- **Cargo does not compile the kernels.** The `.cu` files are embedded as strings and compiled at startup, so a broken kernel passes all four cargo gates. A model run, or a CPU-only NVRTC probe, catches it.
- **Results** go in `results/<topic>-<YYYY-MM-DD>.md`. Each file says what it compares against, how many runs, and whether the GPU was quiet. Record slower results too.

## 5. Components

Each component doc in `docs/components/` keeps its original plan; its status line says what happened.

| # | Component | Status |
| --- | --- | --- |
| 0 | Model and baseline | Done. llama.cpp b12177 (`results/env-2026-11-06.md`) measured on 0.6B, then on 14B (`results/fast-decode-2026-11-10.md`, `results/eagle-serving-2026-11-16.md`). The 32B baseline was never run. |
| 1 | Tokenizer | Done. Byte-level BPE, special tokens and the Qwen3 chat template, ID-for-ID with Hugging Face on the recorded corpus. |
| 2 | Weight loader | Done. The safetensors loader was replaced by GGUF in Component 3; a smaller BF16 safetensors reader came back for the DSpark head. |
| 3 | GPU forward pass | Done. Q4_K_M GGUF on the GPU, tokens in, text out. |
| 4 | Scale up: CPU layers and placement | Done, but now a fallback. The target became 14B, which fits on the GPU; the CPU path only runs when VRAM is short. 32B was never run. |
| 5 | Memory | Done. KV formats and paged KV are in use; the streaming window and prompt cache exist but no script uses them. |
| 6 | Kernel speed | Done and ongoing. Plain decode beats llama.cpp; later kernel work is in `docs/kernel-speed/` and the `kernel-fix-*` and `rfix-*` results. |
| 7 | Speculative decoding | Replaced by DSpark. Of this component only n-gram lookup is left, inside DSpark rounds and as copy mode. |

## 6. Decisions

- **Outside libraries are allowed when they do real work** (e.g. JSON parsing, the chat template). We write the inference parts ourselves: tokenizer logic, forward pass, kernels. (Jaden, 2026-10-22)
- **No quantizer.** Models run from downloaded quantized GGUFs. The only quantizing is the DSpark head's BF16 weights to Q4_K/Q8_0 at load. (Jaden, 2026-10-30)
- **Eight components, each adding to the last.** Layer-skip self-speculation and Medusa were dropped because they need training. (Jaden, 2026-10-30)
- **Muse ideas are measured on the 5070**, reimplemented, never copied ([takeaways](muse-okc-ref.md)). (Jaden, 2026-11-09)
- **Target Qwen3-14B Q4_K_M, all on the GPU.** It fits in 12 GB with its KV cache, while 32B would need CPU offload and run far slower. The first 14B results are `results/fast-decode-2026-11-10.md`; every measurement since is on 14B. (Jaden, 2026-11-10)
- **Pretrained draft heads are allowed.** This lifted the old "no trained heads" rule: first the EAGLE3 head and batch lanes (`results/deepseek-eagle-2026-11-16.md`), then the DSpark head. (Jaden, 2026-11-16)
- **DSpark is the chat default**, with n-gram lookup inside its rounds. It beat EAGLE3 on all four prompts (`results/dspark-2026-11-17.md`). (Jaden, 2026-11-17)
- **Every speculative mode except DSpark is retired**, along with everything but plain decode and the lookup that DSpark and copy mode use: lookahead, tree drafts, adaptive length, lookup rounds, the EAGLE3 head and the draft-model path. Each measured slower than DSpark or plain lookup (review item D14). Removed in PR #75 (`results/rfix-retire-modes-2026-11-17.md`). (Jaden, 2026-11-17)
- **Keep the mmq route for copy mode and 9+ lanes.** It is about 2x the matvec there, but its output is no longer promised to be byte-identical to plain decode: copy on the essay diverges about 218 tokens in, and 16 lanes diverge in 4–10 of 16 lanes. DSpark chat never reaches it. The threshold moved from 12 to 9 lanes in PR #88 (`results/batch-attn-mmq-2026-11-24.md`). (PR #68, `results/rfix-mmq-evidence-2026-11-17.md`; Jaden, 2026-11-17)
- **No automated tests.** Verification is the cargo gates and manual byte-identity checks (section 4). The tokenizer's existing tests stay. (Jaden, 2026-10-24; restated 2026-11-17)

## 7. Open questions

1. Whether the streaming window, prompt cache and batch lanes stay, now that no script uses them (review "Needs Jaden's decision").
