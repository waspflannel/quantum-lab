# Component 7: Speculative decoding

Implemented on Windows from `b0e2d78` (Components 5 and 6). [Background wiki](../docs/speculative-decoding/WIKI.md). All seven requested techniques have a working opt-in path. This completes the planned component implementations, not the outstanding 32B speed/quality measurement program.

## Environment and scope

RTX 5070 12,227 MiB, driver 610.88; Ryzen 7 9700X, 32 GB RAM. NVRTC 12.8, compute_120. GPU initially idle (0% utilization, 1,149 MiB desktop use). Only Qwen3-0.6B Q4_K_M was present at `C:\inference-engine\models\Qwen_Qwen3-0.6B-Q4_K_M.gguf`; no models downloaded. Draft-model rows use a second copy of that same file, not a 32B target. They check mechanics and overhead, not realistic cross-model acceptance.

Raw greedy prompts, 128 output tokens, F16 KV, full GPU placement. Short: `The capital of France is` (5 tokens). Summary: ten repetitions of `A lighthouse keeper watched the sea each morning. He recorded the weather, repaired the lamp, and helped ships find the harbor safely. ` followed by `Summarize the story in one sentence:` (279 tokens). Single runs, no warmup/median; small speed differences are noise candidates. Engine generation timing includes streaming, host sampling, transfers and cache compaction. Initialization, compilation and weight upload are excluded. Prompt timing includes draft prefill when enabled.

## Measurements

Generation tok/s; acceptance counts are accepted draft tokens / proposed nodes, and tokens/pass includes the correction or bonus. Tree denominators include unused siblings; lookahead denominators include discovery nodes. These are not interchangeable estimates of model agreement.

| Method | Short tok/s | Short accepted | Short tokens/pass | Summary tok/s | Summary accepted | Summary tokens/pass |
|---|---:|---:|---:|---:|---:|---:|
| No speculation | 226.1 | — | 1.00 | 79.4 | — | 1.00 |
| Linear K=8 | 142.9 | 112/112 | 8.47 | 66.3 | 112/112 | 8.47 |
| Lookup n=3 | 400.7 | 98/104 | 4.38 | 92.9 | 25/76 | 1.25 |
| Lookup + draft fallback | 153.2 | 112/112 | 8.47 | 61.4 | 110/133 | 7.47 |
| Adaptive K=1..8 | 107.4 | 112/112 | 8.47 | 63.6 | 112/112 | 8.47 |
| Adaptive + cumulative 0.1 | 134.0 | 109/109 | 7.06 | 69.9 | 110/110 | 7.47 |
| Top-two, two-depth tree | 63.9 | 84/252 | 2.95 | 32.4 | 84/252 | 2.95 |
| Jacobi window 8 + 4-gram pool | 35.3 | 16/1176 | 1.14 | 33.5 | 14/1212 | 1.12 |

Saved Component 6 executable from `b0e2d78`: 237.2 short / 95.6 summary decode tok/s. Existing llama.cpp b12177 CUDA 13.5 (`6c01da6278ab6c69ed67d9124806b50d2b299ba7`), same GGUF and prompts, 8K context, full GPU, F16 KV and flash attention: **595.71 short / 574.60 summary** decode tok/s; prompt 641.03 / 11,769.67 tok/s. llama.cpp's eval timing excludes different overheads than engine timing. No llama.cpp speculative executable was present, so no matched draft/ngram/tree/lookahead comparison is claimed.

All successful greedy technique completions above matched the saved Component 6 stdout byte-for-byte. SHA256 of PowerShell's UTF-16 redirected stdout: short `26f774dfcecd3609306703fc924c5c0f149b4f8b6c346e2b667d45dfd37485ea`, summary `183797de05357d1255cc59a88deade1e30d8293a960fb0f7a73ebd6c5a738b2b`. This is a decoded-text check, not saved token-ID or logit evidence. No cross-engine identity claim; Component 3's known llama.cpp divergence remains unresolved.

The main table was measured after removing duplicate verifier head work and before the final draft-cache reservation change (allocation moved to startup). The final reservation build was manually rerun for short tree and summary hybrid; it measured 63.2 tok/s (84/252 accepted, 2.95 tokens/pass) for short tree and 59.6 tok/s (110/133, 7.47) for summary hybrid. Both hashes still matched. Lookahead rows were also rerun on that final build. Other earlier rows are not relabeled as new measurements.

## Tuning sweep

Short prompt, same-model draft, greedy. Each setting accepted every proposed token; these do not select settings for 32B.

| Max K | Per-token cutoff | Decode tok/s | Accepted / proposed | Tokens/pass |
|---:|---:|---:|---:|---:|
| 4 | 0.5 | 137.1 | 99/99 | 4.54 |
| 4 | 0.75 | 139.2 | 94/94 | 3.85 |
| 4 | 0.9 | 140.3 | 92/92 | 3.63 |
| 8 | 0.5 | 145.5 | 110/110 | 7.47 |
| 8 | 0.75 | 143.5 | 101/101 | 4.88 |
| 8 | 0.9 | 143.2 | 99/99 | 4.54 |
| 16 | 0.5 | 146.4 | 115/115 | 10.58 |
| 16 | 0.75 | 142.0 | 108/108 | 6.68 |
| 16 | 0.9 | 143.8 | 105/105 | 5.77 |

Cumulative stopping with adaptive K=1..8:

| Cumulative cutoff | Decode tok/s | Accepted / proposed | Tokens/pass |
|---:|---:|---:|---:|
| 0.1 | 146.2 | 109/109 | 7.06 |
| 0.01 | 141.9 | 112/112 | 8.47 |
| 0.001 | 146.7 | 112/112 | 8.47 |

Keep speculation off by default. On these prompts lookup is the useful option; a same-size draft doubles model work. There is no justified best 32B setting without 32B. Keep K=8 as the initial experiment, not a tuned recommendation. Trees accept more than one token per target pass but the host compaction and draft replay cost outweigh that here. Lookahead also loses: its extra target rows and host KV compaction are much more expensive than the small number of accepted guesses. Both remain opt-in so their 32B behavior can be measured; no technique was silently omitted.

## Implementation decisions and limits

- Linear: GPU draft weights and forward math, host sampling; one batched target layer pass for pending token plus candidates. Every candidate row receives a packed F32 LM-head projection and is downloaded. No full-vocabulary multi-row GPU buffer or new dependency. Verification bypasses F16 tensor-core prefill and decode graph replay; otherwise candidate batching could introduce extra half rounding. Attention's reduction partition can still differ from single-token decode at long context; universal bitwise-logit equivalence is not claimed.
- Sampling: use the actual filtered distributions in the existing top-k, top-p, min-p, temperature order; accept with min(1,p/q), reject using normalized positive p-q, and sample the bonus from the target. Confidence decisions happen after including a draw, avoiding bias from conditioning its proposal on a cutoff. Seeded sampling now walks token-id order, so seed-for-seed text may change from Component 6 even without speculation.
- Tuning: `--draft-min`, `--draft-max` (up to 32), `--draft-p-min`. Confidence is the selected token's unfiltered temperature-1 softmax probability. Cumulative cutoff sums its log probabilities. Adaptive length uses 0.75 old + 0.25 accepted tokens, then round(EMA)+1 clamped to min/max. These policies alter drafting work only.
- Lookup: incrementally indexes the latest continuation of each context n-gram; standalone deterministic point-mass proposals use rejection sampling too. In hybrid mode lookup takes precedence, with the GPU draft used when no match exists.
- Tree: fixed top-two alternatives at two depths, no trained heads. Parent arrays mask siblings on CPU and GPU; RoPE uses logical depth rather than flattened slot. Samples target categoricals along the matching path. This is the deterministic-candidate-set form of verification: an out-of-set draw rejects the entire set, and its conditional distribution is the target restricted to the complement. It does not apply the single-stochastic-proposal p/q rule separately to correlated siblings.
- Lookahead: a single causal Jacobi window (up to 15), seeded from context, refines guesses in parallel; its latest 4-grams populate a context-keyed pool. The pool verification chain and refinement chain share a root but cannot attend across branches. Both run in one target layer pass; verified window guesses may also be accepted. This is a small Jacobi/pool variant, not a reproduction of the official multi-level Lookahead implementation or its optimized kernels.
- Rollback: linear rejection rewinds logical positions, retaining pages for reuse; stale suffix rows are invisible and overwritten. Trees compact selected already-rotated KV rows through host scratch, safely handling overlapping source/destination and page boundaries. Replayed draft tokens explicitly wait before pinned buffers are reused. Target cache remains demand-paged; draft request-length pages are reserved before target placement to avoid oversubscribing VRAM as draft KV grows.
- Existing prompt snapshots work at completion boundaries; speculative rollback does not overwrite committed prefix rows. StreamingLLM speculation is rejected because its circular page reuse can evict committed history; snapshotting those pages would add overhead and was not built. Tree/lookahead reserve 32 context slots for scratch. Confidence and lookup policies apply to linear mode; tree/lookahead select their own candidates. With a draft supplied to lookahead, it is synchronized but does not generate lookahead guesses.
- The host sampler, per-row head downloads, host KV compaction and request-sized draft reservation are deliberate simple limits. Device sampling, batched head GEMM and device path compaction need measurements on the real offloaded target before adding them.

## Other manual evidence and failures

- Non-greedy same-model draft (temperature 0.6, 64 outputs): 56/56 accepted, 9.00 tokens/pass, 160.5 tok/s on the earlier build. It exercises distributions but does not exercise different-model rejection or establish distribution equality statistically.
- Lookup sampling (temperature 0.8, 128 outputs): 65/91 accepted, 2.05 tokens/pass, 262.9 tok/s; rejected deterministic proposals use residual sampling. No automated/statistical test was added.
- CPU target + GPU tree draft, 32 outputs: 20/60 accepted, 2.82 tokens/pass, 25.3 tok/s. Text hash matched the CPU nonspeculative run. This checks CPU tree mask and KV movement, not a 32B placement.
- Q8_0 K/V lookup, prompt cache, two successive identical requests: both 98/104 accepted, 4.38 tokens/pass, 311.5 / 398.5 tok/s. This is a cache-format/reuse smoke run, not a controlled speed claim.
- Early tree/hybrid runs hit CUDA illegal-address errors. Launch-blocking isolated missing synchronization between draft replay steps; fixed explicit waits on that path and reran successfully. A timing-command typo expanded a single PowerShell flag as characters; corrected and reran lookahead. A release build attempted while the benchmark executable was live failed with Windows access denied; repeated after the process exited and passed.
- No 1.7B draft, 32B target, peak-VRAM trace, full-8K quality run, per-layer logit/KLD/PPL, token-ID trace, or statistically verified non-greedy distribution. Live KV counters describe allocated cache bytes, not total peak VRAM. No trained heads, model download or automated tests.

## Checks and standards

`cargo fmt`, `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`, and `git diff --check`. Clippy has no new warnings: the existing `PieceCache` and `ChatTemplate` new_without_default warnings remain. An additional `cargo clippy -- -D warnings` failed on those same pre-existing warnings; strict warning-free lint is not claimed.

Standards pass covered the entire Component 7 diff against `origin/main` at `b0e2d78`, including staged/untracked implementation files, CUDA/Rust callers, cache ownership and doc claims. Kept model math, proposal policies and KV movement in their respective modules. Removed redundant verifier head execution; reserved draft KV before target placement; kept sync at actual asynchronous replay boundaries. No dependency, validation framework, tests or permanent benchmark harness added.

## Exact Windows commands

Run from this checkout. The 32B/1.7B paths are filenames to use when those files are available, not claims they exist. Use the same actual model file and placement throughout a comparison. `--gpu-layers` includes the output head. Leaving it unset budgets after loading and reserving the draft; use a fixed placement that fits both runs for a controlled comparison.

```powershell
$env:PATH = 'C:\Users\jaden\AppData\Local\uv\cache\archive-v0\hlTrU5PclE-TRZ6X\torch\lib;' + $env:PATH
cargo fmt --check
cargo check
cargo build --release
cargo clippy
$jin = '.\target\release\jinference.exe'
$tok = 'C:\inference-engine\models\tokenizer.json'
$small = 'C:\inference-engine\models\Qwen_Qwen3-0.6B-Q4_K_M.gguf'
$model32 = 'C:\inference-engine\models\Qwen3-32B-Q4_K_M.gguf'
$draft17 = 'C:\inference-engine\models\Qwen3-1.7B-Q4_K_M.gguf'
$llama = 'C:\Users\jaden\.t3\worktrees\inference-engine\comp-03-gpu-forward\.notes\tools\llama.cpp\b12177-cuda13.5\llama-completion.exe'
$short = 'The capital of France is'
$summary = ('A lighthouse keeper watched the sea each morning. He recorded the weather, repaired the lamp, and helped ships find the harbor safely. ' * 10) + 'Summarize the story in one sentence:'
nvidia-smi
# Use $model = $small to reproduce the available-model runs.
$model = $model32
foreach ($promptText in $short, $summary) {
  $common = @('--model', $model, '--tokenizer', $tok, '--raw', '--prompt', $promptText, '--max-tokens', '128')
  & $jin @common
  & $jin @common --draft-model $small
  & $jin @common --lookup-ngram 3
  & $jin @common --lookup-ngram 3 --draft-model $small
  & $jin @common --draft-model $small --adaptive-draft
  & $jin @common --draft-model $small --adaptive-draft --draft-cumulative-min 0.1
  & $jin @common --draft-model $small --tree-draft
  & $jin @common --lookahead
  & $llama -m $model -p $promptText -n 128 --temp 0 -s 0 -ngl 99 -c 8192 -no-cnv --no-display-prompt -ctk f16 -ctv f16 -fa on
}
# Tune each available draft; no model is downloaded by these commands.
foreach ($draft in $small, $draft17) {
  foreach ($length in 4, 8, 16) {
    foreach ($cutoff in '0.5', '0.75', '0.9') {
      & $jin --model $model32 --draft-model $draft --tokenizer $tok --raw --prompt $short --max-tokens 128 --draft-max $length --draft-min 1 --draft-p-min $cutoff
    }
  }
}
foreach ($cutoff in '0.1', '0.01', '0.001') {
  & $jin --model $model32 --draft-model $small --tokenizer $tok --raw --prompt $short --max-tokens 128 --adaptive-draft --draft-cumulative-min $cutoff
}
& $jin --model $model32 --draft-model $small --tokenizer $tok --raw --prompt $short --max-tokens 128 --temperature 0.6 --seed 0
& $jin --model $model32 --tokenizer $tok --raw --prompt $short --max-tokens 128 --lookup-ngram 3 --temperature 0.8 --seed 0
```

Repeat the selected 32B settings on the fixed `bench/prompts/` corpus and report each category; only the two prompts above were measured here. A fresh llama.cpp speculative build and its current parameter help are needed for the requested matched speculative comparison; no unsupported CLI syntax is prescribed for the installed completion binary.

