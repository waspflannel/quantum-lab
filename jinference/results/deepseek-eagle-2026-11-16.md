# DeepSeek EAGLE3 replacement — 2026-11-16

## Status

Replaces AngelSlim with `deepseek-ai/eagle3_qwen3_14b_ttt7` on branch `deepseek-eagle`, based on `origin/main` `4b8b7ac556beb836f7e181e099a22eb9b2b27249`. One PR; the excluded open PRs were untouched. The initial replacement was blocked by tree byte equality. The follow-up Tree fix section below records the historical repair and merge gate, subsequently reverted as recorded under Reverted and Run-2 revert verification; the earlier measurements remain the pre-fix record.

## Implementation and reference audit

Reference: [DeepSpec](https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2), MIT. Checkpoint revision `d7ea05d0b0009badfff0df2dcaedf82cce0f74f8`, downloaded without authentication to `C:/inference-engine/models/deepseek-eagle3-qwen3-14b/`. Its 4,107,839,656-byte safetensors SHA-256 matches Hugging Face's published LFS hash: `cafe80c090b5ceb203c7d2629cd61b1ff9e3531cf5f8ad118a7ffef5b25c67a4`.

- Direct BF16 safetensors loading and Q8_0 matrix upload; deleted the AngelSlim converter, F16 path and draft-vocabulary mapping. No engine dependency added.
- `modeling/eagle3/common.py:38-41` concatenates HF `hidden_states[layer_id + 1]`, in config order. `scripts/data/prepare_target_cache.py:85-130` independently hooks decoder **outputs**, then concatenates them in the same order. For `[1,10,19,28,37]`, our pre-layer capture points are `[2,11,20,29,38]`. These are raw residual states before the next layer's RMSNorm, with no final target norm. Capture storage and the fc input now have five slots; fc scratch is widened to 25,600 values per row.
- `modeling/eagle3/qwen3/modeling.py:178-201`: preserve raw fc output as the residual; hidden_norm(hidden), input_layernorm(embedding), concatenate **embedding then hidden**, Q/K/V, per-head Q/K RMSNorm, unscaled NEOX RoPE (theta 1e6), causal GQA, output projection plus residual, post-attention RMSNorm, SwiGLU MLP plus residual. Final head norm precedes lm_head. Each operation matches the existing named GPU operation; Q/K norm is newly enabled for this head.
- `eval/eagle3/evaluator.py:64-94,106-135,149-173`: target feature j pairs with token j+1 at RoPE position j and predicts j+2. Prompt KV is caught up with the shifted prompt and first sampled token. Subsequent draft steps consume the previous raw head output (not final-norm output) and the predicted token. After verification, accepted target feature rows replace speculative feedback. Existing pending_rows, head KV overwrite, tree commit_rows and lookup combination are retained.
- `initialize_embeddings_and_head` copies target embeddings and output weights and freezes both. Compared **nine sampled full rows per matrix**, IDs `0,1,42,1000,50000,100000,151643,151645,151935`, against official `Qwen/Qwen3-14B` BF16 safetensors fetched with HTTP ranges: all 92,160 BF16 elements are byte-identical. This is a sampled comparison, not a whole-tensor hash. Reuse the target's Q4_K embedding and Q6_K full-vocabulary output matrix; Arc owns the shared output buffer. The checkpoint's duplicate tables are not uploaded. Top-k covers all 151,936 rows.
- `run.ps1 eagle` now selects the new folder and seven guesses; its existing 0.5 confidence cutoff and lookup remain. `chat` stays on the 0.6B draft. Historical result files remain historical.

## Manual correctness checks

No automated tests were added or run. Ran `cargo fmt --check`, `cargo check`, `cargo build --release`, and `cargo clippy -- -D warnings`: all passed, zero warnings. Self-review corrected safetensors metadata parsing, widened the fc scratch and placement budget, and removed the unused F16 import. The diagnostic dump was made in a throwaway build and is absent from the diff.

Built main `4b8b7ac` in separate detached worktree `C:/inference-engine/.notes/deepseek-baseline`. New chat/essay, copy/document-copy and plain/essay stdout are byte-identical to those main-mode baselines, including 1,645 essay tokens and 3,157 copy tokens. All place 40/40 target layers on GPU.

Teacher-forced essay check: one guess, p-min 0, lookup off, no own-hidden chained steps. Every scored prediction uses real target features and real preceding tokens; accepted guesses can skip the next scoring position. **620/1,026 sampled generation positions match (60.4%)**. The complete reply is byte-identical to plain decode. This is not an all-position corpus accuracy. Old AngelSlim's matched four-guess result was 14.7% accepted / 1.59 tokens per pass; its llama.cpp one-guess essay result was 41.3%, with different target numerics.

CPU cross-check: PyTorch 2.11.0+cu128, Transformers 5.10.2, original DeepSpec Qwen3Eagle3Model in fp32 on CPU, CUDA hidden. Replayed dumped five-layer features and dequantized target embeddings, starting with 67 prompt entries and then committed entries, using causal SDPA and DynamicCache. Compared nine predictions through target position 80: **9/9 top-1 agree**, logit cosine 0.9974767–0.9998697, RMSE 0.07873–0.26980. Reference matrices remain BF16 converted to fp32, while engine matrices/activations are Q8_0 and the shared output is Q6_K; logits are not claimed bit-identical. Files: `probe-*.bin`, `crosscheck.py`, `cpu-crosscheck.json` in the artifact directory below.

Four- and seven-guess fixed chains on the essay are byte-identical to plain. Trees failed equality in the exploratory sweep; their throughput is recorded but cannot establish a lossless speedup. The exact cause remains unproven; sparse tree attention changes numerical summation layout, unlike a contiguous chain. No broad target-kernel rewrite is included in this head replacement.

## Measurement protocol

Windows RTX 5070 12 GiB, one GPU serving process at a time. The separate PyTorch cross-check used CPU only. Before each run, checked process names for jinference, llama and vLLM; no user process was killed. Held `C:/inference-engine/.notes/gpu.lock` during each measurement batch and removed it afterwards. Context 8192, automatic run.ps1 KV choice is q8_0 at this size (passed explicitly), temperature 0, verbose placement, uncapped replies, two repetitions. Peak VRAM samples use nvidia-smi every 0.5 s and include Windows/other apps. Plain references are one uncapped run per prompt. Raw stdout, stderr, exact argv and parsed rows: `C:/inference-engine/.notes/deepseek-eagle/` (`measure.py`, `matrix.py`, `rows.jsonl`). Loading/CPU quantization is outside decode tok/s.

All prompts use the Qwen3 chat template with its enable_thinking=true default. Essay, document-copy and code-rewrite contain `/no_think` and return an empty think block; HTML has no suffix and thinking is on. DeepSpec's README says this checkpoint was trained on target-regenerated open-perfectblend in **non-thinking** mode.

Fixed chains: p-min 0, lookup 0. Tree: seven draft steps, p-min 0, lookup 0, four full-vocabulary candidates per step; best-first tree budget selected by a short one-run essay sweep. Lookup row: `run.ps1 eagle` equivalent, seven guesses, p-min 0.5, lookup width 5. Chat row: `run.ps1 chat` equivalent, 0.6B, four guesses, p-min 0.5, lookup width 5. Acceptance includes any lookup proposals. Different replies invalidate direct lossless timing comparisons.

### Exploratory tree sweep (essay, one run each)

| Verify budget (root included) | Accepted | Tokens/pass | tok/s | Peak total MiB | Equals plain |
|---|---:|---:|---:|---:|---|
| 8 | 22.0% | 2.54 | 71.7 | 10737 | False |
| 12 | 15.9% | 2.75 | 76.8 | 10743 | False |
| 16 | 12.2% | 2.83 | 74.0 | 10746 | False |
| 24 | 8.1% | 2.87 | 52.6 | 10758 | False |

Selected budget 12 by observed sweep tok/s; this is not a correctness endorsement.

### Chat essay

Each pair is repetition 1 / repetition 2; old rows are copied from `eagle-serving-2026-11-16.md`, never rerun. Old llama.cpp rows use f16 KV and a different engine, so are head-quality context only; old VRAM and equality were not recorded.

| Setting | Accepted | Tokens/pass | Decode tok/s | Peak total VRAM MiB | Equals plain |
|---|---:|---:|---:|---:|---|
| AngelSlim, Jinference, 4 guesses | 14.7% | 1.59 | 72.1 | — | — |
| DeepSeek chain 4, lookup off | 29.6% / 29.6% | 2.18 / 2.18 | 85.1 / 85.2 | 10722 / 10710 | True / True |
| DeepSeek chain 7, lookup off | 18.1% / 18.1% | 2.27 / 2.27 | 65.5 / 65.5 | 10724 / 10712 | True / True |
| DeepSeek tree 12, lookup off | 15.9% / 15.9% | 2.75 / 2.75 | 77.0 / 76.9 | 10719 / 10718 | False / False |
| DeepSeek chain 7, lookup on | 44.1% / 44.1% | 2.12 / 2.12 | 93.1 / 93.2 | 10712 / 10712 | True / True |
| 0.6B chat | 46.2% / 46.2% | 2.25 / 2.25 | 96.2 / 96.2 | 10904 / 10904 | True / True |

### HTML (thinking on)

Each pair is repetition 1 / repetition 2; old rows are copied from `eagle-serving-2026-11-16.md`, never rerun. Old llama.cpp rows use f16 KV and a different engine, so are head-quality context only; old VRAM and equality were not recorded.

| Setting | Accepted | Tokens/pass | Decode tok/s | Peak total VRAM MiB | Equals plain |
|---|---:|---:|---:|---:|---|
| AngelSlim, llama.cpp F16, 4 guesses | 31.8% | 2.27 | 79.9 | — | — |
| DeepSeek chain 4, lookup off | 47.3% / 47.3% | 2.89 / 2.89 | 112.7 / 112.7 | 10710 / 10710 | True / True |
| DeepSeek chain 7, lookup off | 33.0% / 33.0% | 3.31 / 3.31 | 95.7 / 95.8 | 10712 / 10712 | True / True |
| DeepSeek tree 12, lookup off | 25.5% / 25.5% | 3.81 / 3.81 | 105.3 / 105.2 | 10718 / 10718 | False / False |
| DeepSeek chain 7, lookup on | 49.6% / 49.6% | 3.04 / 3.04 | 119.6 / 119.6 | 10712 / 10712 | True / True |
| 0.6B chat | 58.0% / 58.0% | 2.85 / 2.85 | 121.5 / 121.5 | 10872 / 10872 | True / True |

### Document copy

Each pair is repetition 1 / repetition 2; old rows are copied from `eagle-serving-2026-11-16.md`, never rerun. Old llama.cpp rows use f16 KV and a different engine, so are head-quality context only; old VRAM and equality were not recorded.

| Setting | Accepted | Tokens/pass | Decode tok/s | Peak total VRAM MiB | Equals plain |
|---|---:|---:|---:|---:|---|
| AngelSlim, llama.cpp F16, 4 guesses | 54.8% | 3.19 | 108.4 | — | — |
| DeepSeek chain 4, lookup off | 95.6% / 95.6% | 4.82 / 4.82 | 166.8 / 166.8 | 10998 / 10998 | True / True |
| DeepSeek chain 7, lookup off | 89.3% / 89.3% | 7.25 / 7.25 | 188.8 / 189.0 | 11000 / 11000 | True / True |
| DeepSeek tree 12, lookup off | 58.2% / 58.2% | 7.40 / 7.40 | 179.7 / 179.6 | 11006 / 11008 | True / True |
| DeepSeek chain 7, lookup on | 95.9% / 95.9% | 7.64 / 7.64 | 284.0 / 283.8 | 11000 / 11000 | True / True |
| 0.6B chat | 96.8% / 96.8% | 4.86 / 4.86 | 215.2 / 215.0 | 11128 / 11127 | True / True |

### Code rewrite

Each pair is repetition 1 / repetition 2; old rows are copied from `eagle-serving-2026-11-16.md`, never rerun. Old llama.cpp rows use f16 KV and a different engine, so are head-quality context only; old VRAM and equality were not recorded.

| Setting | Accepted | Tokens/pass | Decode tok/s | Peak total VRAM MiB | Equals plain |
|---|---:|---:|---:|---:|---|
| AngelSlim, llama.cpp F16, 4 guesses | 48.1% | 2.93 | 104.3 | — | — |
| DeepSeek chain 4, lookup off | 84.7% / 84.7% | 4.39 / 4.39 | 174.2 / 174.1 | 10742 / 10741 | True / True |
| DeepSeek chain 7, lookup off | 83.3% / 83.3% | 6.83 / 6.83 | 193.0 / 192.9 | 10744 / 10743 | True / True |
| DeepSeek tree 12, lookup off | 58.7% / 58.7% | 7.45 / 7.45 | 205.2 / 205.2 | 10750 / 10749 | True / True |
| DeepSeek chain 7, lookup on | 71.4% / 71.4% | 5.64 / 5.64 | 181.8 / 181.7 | 10744 / 10743 | True / True |
| 0.6B chat | 86.1% / 86.1% | 4.44 / 4.44 | 187.4 / 187.6 | 10904 / 10903 | True / True |

## Head VRAM

Allocation budget at q8_0 KV / 8192 context: 504.6875 MiB Q8_0 matrices, 76.1519 MiB work and quantization/split-attention buffers, 100 MiB target feature capture, 17 MiB head KV, 0.0791 MiB norms: **697.9185 MiB**, plus small page tables, token/candidate buffers and kernel/driver overhead. Shared embedding/output storage adds no duplicate weights. This is the maximum capture allocation budget, distinct from sampled total-device peaks in the tables. Actual capture storage is `min(max(prompt_tokens,33),1024) * 25,600 * 4` bytes: 6.6406 MiB for essay, 3.2227 MiB for HTML, and 100 MiB for document-copy. The head allocation excluding capture is 597.9185 MiB plus small buffers and driver overhead. As a separate observed check, the available-device-memory snapshot before target upload falls from 10,999 MiB (plain essay) to 10,391 MiB (head loaded), a 608 MiB difference before attaching the target capture buffer. Device-wide snapshots include external allocations and are not exact per-object accounting. Every completed verbose log is checked for 40/40 placement in the summary below.

## Cleanup

Deleted the repo's `scripts/eagle3-to-safetensors.py`. Deleted these obsolete local files only (and their now-empty head folder):

| Path | Bytes removed |
|---|---:|
| `C:\inference-engine\models\Qwen3-14B_eagle3\config.json` | 763 |
| `C:\inference-engine\models\Qwen3-14B_eagle3\model.safetensors` | 1,219,419,960 |
| `C:\inference-engine\models\Qwen3-14B_eagle3\pytorch_model.bin` | 1,219,459,838 |
| `C:\inference-engine\.notes\eagle-serve\angelslim-eagle3-f16.gguf` | 1,225,241,472 |
| `C:\inference-engine\.notes\eagle-serve\angelslim_to_gguf.py` | 3,147 |

Freed **3,664,125,180 bytes (3.412 GiB)** of old local artifacts. The new checkpoint separately occupies 4,107,839,656 bytes. The RedHat speculator, Qwen targets/drafts, tokenizer and historical logs were retained.

## Interpretation and remaining issues

Measured: DeepSeek improves head quality on the essay, but the fixed chains do not reach the reported 4–5-token accept lengths here. The trained-on-BF16 versus Q4_K_M target features, Q8_0 head math, prompt distribution and thinking mode are possible explanations, not measured causal conclusions. The CPU cross-check supports the implementation ordering but does not quantify each source of head-quality loss.

The pre-fix tree byte check initially blocked merge. The separate main `4b8b7ac` binary also fails with the 0.6B draft, seven guesses, p-min 0, lookup off, tree budget 12: 1,869 output tokens versus 1,645 plain tokens; `base-tree-essay-1.out` is not byte-identical to `base-plain-essay-1.out`. This reproduces tree divergence before the replacement, although it does not isolate its numerical source or excuse the failed gate. No switch of the chat default is made. Keep the 0.6B chat default: the default-equivalent DeepSeek lookup row does not beat chat on both chat prompts. Fixed four- and seven-guess DeepSeek chains are also slower on the essay. Code-rewrite is only a 78-token completion here, so its throughput is a short-run measurement.

Completed matrix rows: 40/40. Rows lacking 40/40 placement: [].

## Tree fix (follow-up)

### Reverted

The run-2 code in `cce8831` is reverted on `revert-tree-exact`; all run-1 DeepSeek head changes from `626960e` remain. Wide verification uses MMQ again, and tree attention stages physical slots with ancestor masking and physical-index splits. Tree mode may differ from plain only through near-tie rounding flips, as accepted for llama.cpp/vLLM; byte equality is no longer a tree gate. The diagnostic notes and original measurements below remain historical.

### Root cause and proof

The divergence is numerical, with two independent causes. The ancestor set and sibling RoPE depths were correct. The accepted-path walk follows the argmax at each visited node, and commit_rows moves that same path down in increasing order. The first differing forward prediction occurs before its KV commit, so compaction does not explain it.

1. **Wide verification selected MMQ at 12 nodes.** MMQ uses a different fp32 grouping/FMA accumulation from plain dp4a matvec. They implement the same quantized dot products, but these fp32 projections are not bit-identical. Successive activation/KV quantization can amplify those differences; stage-by-stage amplification was not separately measured. In the very first essay tree at position 68, even the root logits differ from sequential decode by up to 0.6488128, before a speculative branch or any tree commit exists.
2. **Masked physical tree slots change attention reduction order.** Masking sibling scores to zero is mathematically sufficient, but leaves ancestors in different MMA columns, softmax reduction lanes and split tiles from contiguous decode. The eight-node probe avoids MMQ entirely: sequential and tree logits are bit-identical through the first leftmost paths, then first differ at start 111, depth 1, non-leftmost node 4 (max absolute logit difference 0.30051613). Thus fixing MMQ alone would leave a second source of drift.

The throwaway probe downloads tree logits before commit, then uses the same target instance and unchanged cached prefix to decode the accepted path one token at a time. It reruns the tree to restore its speculative rows before continuing; it never launches a second target. It stops at the first disagreeing prediction. The original 12-node tree's first global essay divergence is prediction position **165** (zero-based). The emitted stdout before this round is an exact prefix of plain stdout; independently tokenizing the full pre-fix and plain replies locates the same first different IDs. At start 163 / depth 1 / node 1:

| Scored token | Tree logit | Sequential logit |
|---|---:|---:|
| 17113 | 21.331787109 | 21.283916473 |
| 33354 | 21.307630539 | 21.299646378 |

Tree chooses 17113; sequential and plain choose 33354. Maximum absolute vocabulary-logit difference is 0.216937542. This is a near-tie flipped by numerical drift, not a token acceptance rule change. Scalar evidence is in `first-difference-mmq.json`; the eight-node trace and its logit vectors are in `tree-probe8-essay-1.err` and `tree-fix/{tree,serial}-logits.bin`. Diagnostic panics intentionally stop the throwaway probe after recording the disagreement; they are not serving failures of the fixed build. No diagnostics or runtime A/B switches are committed.

### Fix and self-review

- Verification uses the same dp4a matvec projections as plain decode at every width. MMQ remains available for batch lanes; removed the now-unused verification MMQ loader and corrected its comments.
- Each tree query stages its ancestor K/V rows at **logical** positions in a compact shared tile, with zero padding exactly where plain decode pads. One warp/block per node allows each node its own ancestor layout without extra global buffers. Prefill, plain and batch retain their existing launch layout.
- Attention loop bounds, partial-output decisions, quantization and merge_attention use logical depth, not the flattened physical node index. Siblings still occupy distinct physical cache rows; their RoPE already uses logical depth. No change is needed in path walking or commit_rows.
- Self-review checked kernel/launcher argument order (including nullable merge depths), one-warp shared staging, topological ancestor traversal, split boundaries, unchanged prefill/batch paths, and buffer ownership. No new dependency, fallback, compatibility flag, or dead diagnostic code.

### Before versus after tree measurements

Same protocol as above: context 8192, q8_0 KV, temperature 0, verbose, uncapped, two repetitions. Seven guesses, p-min 0, lookup off, best-first budget 12 including root. Before/after replies that differ cannot establish a lossless speedup. Before DeepSeek rows reuse the recorded two runs above; before 0.6B rows use the saved pre-fix binary `626960e` on the same branch. Artifact directory: `C:/inference-engine/.notes/tree-fix/` (`gate.py`, `gate_measure.py`, `rows.jsonl`, stdout/stderr). The comparison clearly includes the cost of replacing MMQ and repeating prefix staging: correctness is restored at a throughput loss.

| Drafter / prompt | Before tok/s | After tok/s | Before tokens/pass | After tokens/pass | Before equals plain | After equals plain | After peak VRAM MiB |
|---|---:|---:|---:|---:|---|---|---:|
| 0.6B / essay | 76.0 / 76.0 | 44.6 / 44.5 | 2.80 / 2.80 | 2.81 / 2.81 | False / False | True / True | 11284 / 11284 |
| 0.6B / html | 103.7 / 103.7 | 60.7 / 60.7 | 3.96 / 3.96 | 3.91 / 3.91 | False / False | True / True | 11252 / 11252 |
| 0.6B / doc | 110.2 / 110.2 | 57.8 / 57.8 | 5.39 / 5.39 | 5.39 / 5.39 | True / True | True / True | 11508 / 11508 |
| 0.6B / code | 224.6 / 224.5 | 134.6 / 134.4 | 7.45 / 7.45 | 7.45 / 7.45 | True / True | True / True | 11284 / 11284 |
| DeepSeek / essay | 77.0 / 76.9 | 44.7 / 44.7 | 2.75 / 2.75 | 2.79 / 2.79 | False / False | True / True | 11090 / 11090 |
| DeepSeek / html | 105.3 / 105.2 | 61.4 / 61.4 | 3.81 / 3.81 | 3.85 / 3.85 | False / False | True / True | 11090 / 11090 |
| DeepSeek / doc | 179.7 / 179.6 | 86.3 / 86.3 | 7.40 / 7.40 | 7.39 / 7.39 | True / True | True / True | 11378 / 11378 |
| DeepSeek / code | 205.2 / 205.2 | 128.2 / 128.2 | 7.45 / 7.45 | 7.45 / 7.45 | True / True | True / True | 11122 / 11122 |

### Chain-mode throughput cost

The fix also applies to contiguous verification. One-warp per-node staging reduces prefix reuse, and wide chains no longer use differently rounded MMQ. Defaults are unchanged in configuration, but their speed regresses. These pairs are before / after mean tok/s from two runs, except the old copy row is one recorded run.

| Mode / prompt | Before mean tok/s | After mean tok/s |
|---|---:|---:|
| chat / essay | 96.20 | 83.10 |
| chat / html | 121.50 | 102.80 |
| chat / doc | 215.10 | 148.05 |
| chat / code | 187.50 | 171.70 |
| DeepSeek lookup / essay | 93.15 | 80.00 |
| DeepSeek lookup / html | 119.60 | 100.55 |
| DeepSeek lookup / doc | 283.90 | 174.65 |
| DeepSeek lookup / code | 181.75 | 169.45 |
| copy / doc | 418.30 (one run) | 141.70 |

### Final gate

Completed fixed-build runs: 58/58. Byte mismatches: []. Rows lacking 40/40 GPU placement: []. The 58 runs comprise 16 trees (two drafters x four prompts x two runs), 16 DeepSeek chains (four/seven guesses x four prompts x two runs), eight DeepSeek lookup runs, eight chat runs, eight plain runs, and two copy/document runs. Every stdout is compared as raw bytes to the pre-fix plain reference for its prompt. Chat/essay, copy/document and plain/essay are also compared transitively with the recorded main `4b8b7ac` references. No automated tests were added or run.

`cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy -- -D warnings`: passed with zero warnings after the fix. GPU process checks and the exclusive GPU lock apply to every measurement batch. No user's serving process was terminated.

Gate status: **passed**. Keep the 0.6B chat default. Tree mode is an explicit alternative, not the recommended default after paying for exact arithmetic.

## Run-2 revert verification

Run 1 is `626960e57dc1d01cd2b9ec13f1431ed6db9a32f5` (2026-11-16 23:15:11 UTC); run 2 is its sole successor `cce883165b408b6282ad28da40f3fe679ad1f6f4` (2026-11-17 00:21:22 UTC). PR #54 contains exactly these two commits and merged as `15c310b`. All nine source files changed by run 2 are restored byte-for-byte to run 1; `git diff 626960e -- src` is empty. No other source, dependency, script, or model change.

Checks: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy -- -D warnings` passed with zero warnings. Self-review checked the restored MMQ loader/caller, projection dispatch, attention kernel/launcher arguments and physical-slot ancestor mask/split merge. No dead run-2 staging path remains. No automated tests added or run.

Manual gate: same prompts, argv and protocol as above, two repetitions, uncapped replies, temperature 0, context 8192, q8_0 KV. Exclusive `C:/inference-engine/.notes/gpu.lock`, process-idle check before every model, one serving process at a time, no user process stopped. All 44 runs exited successfully with 40/40 target layers on GPU. All 42 non-tree replies match the recorded pre-run-2 plain stdout byte-for-byte; both tree essays differ, as permitted. Raw stdout/stderr, exact argv, VRAM, acceptance and rows: `C:/inference-engine/.notes/revert-tree-exact/` (`gate.py`, `rows.jsonl`, `summary.json`).

| Mode | Prompt | tok/s rep 1 / rep 2 | Mean tok/s | Equals plain |
|---|---|---:|---:|---|
| plain | essay | 61.2 / 56.6 | 58.90 | True |
| chat | essay | 96.5 / 90.2 | 93.35 | True |
| lookup7 | essay | 93.2 / 86.6 | 89.90 | True |
| chain4 | essay | 85.2 / 83.5 | 84.35 | True |
| chain7 | essay | 62.6 / 64.3 | 63.45 | True |
| plain | html | 56.8 / 59.8 | 58.30 | True |
| chat | html | 113.3 / 118.4 | 115.85 | True |
| lookup7 | html | 112.0 / 115.3 | 113.65 | True |
| chain4 | html | 107.1 / 109.4 | 108.25 | True |
| chain7 | html | 89.8 / 93.0 | 91.40 | True |
| plain | doc | 52.8 / 54.4 | 53.60 | True |
| chat | doc | 184.2 / 205.7 | 194.95 | True |
| lookup7 | doc | 269.0 / 276.7 | 272.85 | True |
| chain4 | doc | 156.1 / 161.7 | 158.90 | True |
| chain7 | doc | 176.1 / 182.7 | 179.40 | True |
| copy | doc | 394.1 / 405.8 | 399.95 | True |
| plain | code | 57.2 / 61.0 | 59.10 | True |
| chat | code | 174.5 / 183.8 | 179.15 | True |
| lookup7 | code | 165.4 / 178.3 | 171.85 | True |
| chain4 | code | 165.7 / 171.3 | 168.50 | True |
| chain7 | code | 176.4 / 187.3 | 181.85 | True |
| tree | essay | 71.2 / 73.4 | 72.30 | False |

The headline means recover to within 5% of pre-run-2: chat essay 93.35 vs 96.20 (-3.0%), chat HTML 115.85 vs 121.50 (-4.7%), default copy 399.95 vs 418.30 (-4.4%), DeepSeek lookup/document 272.85 vs 283.90 (-3.9%), plain essay 58.90 vs about 61 (-3.4%), tree essay 72.30 vs 76.00 (-4.9%).

**Gate: failed; leave unmerged.** The broader measured matrix does not fully recover within 5%: chat/document averages 194.95 vs 215.10 (-9.4%), and DeepSeek lookup/code averages 171.85 vs 181.75 (-5.4%). Code is only a 78-token completion, so short-run timing noise applies. Timings varied across repetitions; device-wide memory use was higher than in the historical run (e.g. chat HTML peak 11,701 MiB versus 10,872 MiB). This does not establish a cause. Source equality with run 1 is proven, but does not waive the requested measured speed gate. Main and `C:/inference-engine` release are not updated.
