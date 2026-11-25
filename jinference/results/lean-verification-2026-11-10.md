# Lean verification

Measured 2026-11-10 on Windows / RTX 5070 12 GB. Base: `origin/main` at `7c26d5f`; comparison is that commit versus this branch. Qwen3-14B Q4_K_M, raw prompt `The capital of France is`, 128 greedy output tokens, F16 KV. Single cold requests, no medians. Prompt timing includes draft prefill; decode measures 127 post-prefill tokens, including streaming output. Compilation/loading are outside these timings.

| Run | Phase | Prompt tok/s | Decode tok/s | Accepted | Tokens/pass | Output matches plain greedy |
| --- | --- | ---: | ---: | --- | ---: | --- |
| baseline | before | 32.7 | 22.7 | ? | 1 | yes |
| baseline | after | 32.8 | 22.7 | ? | 1 | yes |
| draft06 | before | 32.3 | 9.1 | 85/336 (25.3%) | 3.02 | yes |
| draft06 | after | 32.2 | 19.4 | 69/118 (58.5%) | 2.19 | yes |
| draft17 | before | 27.0 | 8.8 | 89/289 (30.8%) | 3.34 | yes |
| draft17 | after | 27.4 | 16.5 | 76/133 (57.1%) | 2.49 | yes |
| lookup3 | before | 32.9 | 18.7 | 7/43 (16.3%) | 1.06 | yes |
| lookup3 | after | 33.2 | 22.0 | 7/18 (38.9%) | 1.06 | yes |

These are the exact auto-placement commands from the requested bench script. Baseline/draft06/lookup3 place all 40 target layers and the head on GPU. **Draft17 auto-placement uses 39 target layers on GPU, one on CPU, before and after.** Its full-8K KV estimate exceeds the VRAM headroom budget. Additional after run with `--gpu-layers 99`: all 40 target layers on GPU, prompt 30.5 tok/s, decode 16.9 tok/s, 76/133 accepted, 2.49 tokens/pass, identical text. No matching before all-40 measurement is claimed.

## Findings and changes

- No redundant shape assertions, NaN/inf scans, tensor checksums, per-layer logging, or duplicated metadata validation existed in `src/`. Tokenizer and GGUF parsing already follow the fixed-input policy; no checks were invented to delete.
- Removed repeated explicit synchronization after ordinary host transfers in logits, argmax, norm upload, KV page-table upload, prompt snapshots and tree rollback. cudarc 0.19.10's ordinary `Vec`/slice host copies already synchronize via `SyncOnDrop::Sync(None)`; this was checked in the installed dependency source and Context7 docs. Removed draft-stream barriers and per-token draft-prefix barriers: those operations are ordered within the draft stream and the target consumes host token IDs, not draft device memory. Kept graph-capture, pinned-buffer reuse and destructor lifetime synchronization.
- Removed hard-coded RAM-budget rejection and the second VRAM-budget rejection after placement selection. Automatic placement still budgets weights, workspace, KV and desktop headroom; explicit placement can proceed and CUDA allocation/launch errors still propagate. Kept context/draft scratch limits, kernel tail guards, incompatible streaming/tree options, file/parse errors and Rust slice bounds checks.
- Greedy acceptance directly compares each proposal to its target argmax and stops at the first mismatch, then emits the correction (or bonus). It no longer builds vocabulary-sized one-hot distributions, scans them to draw deterministic samples, or consumes random draws for greedy decisions.
- One batched target layer pass now feeds one batched final norm/LM head and a grid of row argmax reductions. Only the IDs are downloaded, once. Non-greedy/tree verification also batches the LM head and downloads all logits once. Empty greedy lookup proposals use ordinary graph decode. No accepted token is recomputed on the target.
- Default maximum draft length is 3, with existing `--draft-p-min` defaulting to 0.5. Confidence stopping includes the current draw, then stops extending the draft, preserving non-greedy proposal semantics. Greedy drafting skips probability-distribution allocations; it still computes raw softmax confidence for the cutoff.

The acceptance issue was over-drafting, not an observed position/row/KV bug. Row zero predicts the first guess after the pending token; row i predicts guess i; the final row predicts the bonus. Both positions rewind to `start + 1 + accepted`; the emitted correction is pending until the next step, when both models insert it. Rejected KV rows are overwritten and causally hidden. Drafting has to precede target verification; confidence can stop an extension, but the target's first mismatch cannot be known in advance. The original eight-token default counted every unused suffix token after a rejection against acceptance. With explicit old settings (`--draft-max 8 --draft-p-min 0`), the new path still accepts exactly 85/336 in 42 passes and runs at 9.2 tok/s. This isolates the gain: mostly less wasted drafting/target work, rather than a hidden correctness repair. Same-target/draft 0.6B with those settings accepts 112/112 (100%), 15 passes, 8.47 tokens/pass, and matches plain text.

**Remaining performance limit:** batching is real, but packed F32 matvec still performs arithmetic per token; a batch does not cost one ordinary decode step. The old nine-row batch crosses its eight-token weight-reuse tile, rereading weights. Packed arithmetic is retained to match plain decode; tensor-core prefill introduces F16 rounding. Speculation still loses to baseline and llama.cpp. A throwaway warp-per-token packed-kernel probe reduced draft06 to 17.4 tok/s and draft17 to 14.7 tok/s (baseline 24.3, lookup 22.9); it was discarded. No unmeasured one-step-cost or 32B improvement is claimed.

## Correctness and checks

All eight before/after stdout files match the original plain output byte-for-byte, as does explicit all-40 draft17. Same-model 0.6B drafting matches plain. Manual 0.6B tree and lookahead 32-token outputs match the plain prefix; temperature-0.7 lookup completed, but no statistical sampling certification is claimed.

Sequential llama.cpp b12177-cuda13.5 completion on the same model produces the same text through 439 continuation characters (after trimming leading whitespace), then `and it was established` where both before/after Jinference say `and was established`. This is an existing late divergence; its logit margin was not measured here, so it is not independently certified as a near-tie. llama.cpp measured 61.03 decode tok/s / 161.17 prompt tok/s in this completion run; the supplied llama-bench tg128 reference is 59.8 tok/s. An earlier overlapping llama/engine attempt was stopped and its contention-affected timings discarded.

`cargo fmt`, `cargo check`, `cargo build --release`, `cargo clippy`, and `git diff --check` completed. Clippy has two existing `new_without_default` warnings in tokenizer PieceCache and ChatTemplate. No automated tests were added or run. No 32B, full-8K, or comprehensive sampling/tree quality measurement was done. Evidence is limited to these manual workloads.

## Commands

Run from this worktree. Before uses `7c26d5f` and its defaults (max 8, p-min 0); after uses branch defaults (max 3, p-min 0.5). Models and PATH follow `C:\inference-engine\.notes\bench-14b.ps1`.

```powershell
$env:PATH = 'C:\Users\jaden\AppData\Local\uv\cache\archive-v0\hlTrU5PclE-TRZ6X\torch\lib;' + $env:PATH
$jin = '.\target\release\jinference.exe'
$m14 = 'C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf'
$d06 = 'C:\inference-engine\models\Qwen_Qwen3-0.6B-Q4_K_M.gguf'
$d17 = 'C:\inference-engine\models\Qwen3-1.7B-Q4_K_M.gguf'
$tok = 'C:\inference-engine\models\tokenizer.json'
$c = @('--model', $m14, '--tokenizer', $tok, '--raw', '--prompt', 'The capital of France is', '--max-tokens', '128')
& $jin @c
& $jin @c --draft-model $d06
& $jin @c --draft-model $d17
& $jin @c --lookup-ngram 3
# Additional runs, sequentially:
& $jin @c --draft-model $d17 --gpu-layers 99
& $jin @c --draft-model $d06 --draft-max 8 --draft-p-min 0
$s = @('--model', $d06, '--tokenizer', $tok, '--raw', '--prompt', 'The capital of France is', '--max-tokens', '128')
& $jin @s
& $jin @s --draft-model $d06 --draft-max 8 --draft-p-min 0
$t = @('--model', $d06, '--tokenizer', $tok, '--raw', '--prompt', 'The capital of France is', '--max-tokens', '32')
& $jin @t --draft-model $d06 --tree-draft
& $jin @t --lookahead
& $jin @t --temperature 0.7 --lookup-ngram 3
$llama = 'C:\Users\jaden\.t3\worktrees\inference-engine\comp-03-gpu-forward\.notes\tools\llama.cpp\b12177-cuda13.5\llama-completion.exe'
& $llama -m $m14 -ngl 99 -c 4096 --temp 0 -n 128 -p 'The capital of France is' -no-cnv
cargo fmt
cargo check
cargo build --release
cargo clippy
git diff --check
```
