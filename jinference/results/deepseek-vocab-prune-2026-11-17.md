# DeepSeek EAGLE3 head: pruned draft vocabulary — 2026-11-17

## Status

Branch `vocab-prune` off main `bc97574`. Written and measured by Grok Bot directly (no T3 build model). All gates pass: 52/52 runs exited cleanly with 40/40 target layers on the GPU, and every reply is byte-identical to plain decode. **Chosen K: 32,768**, passed by `run.ps1 eagle`. The CLI default `--draft-vocab` stays 16,384 for both drafter kinds. `chat` still uses the 0.6B. The pruned head now beats it on all four prompts (see below), but switching the chat default is left for a separate decision.

## What changed

- **Ranking.** `scripts/eagle3-vocab.py` writes `src/model/eagle3_vocab.txt`: 65,536 ordinary Qwen3 token IDs, most frequent first. The counts come from the assistant turns of `Rano23/qwen3-14b-perfectblend-regen`, which are Qwen3-14B's own regenerated replies to the data DeepSeek trained this head on.
  - The script samples 24 evenly spaced 16 MB HTTP ranges of the 5.7 GB file: 121,702 replies, 80.7M tokens and 90,530 distinct IDs. All downloads were free and unauthenticated.
  - Added tokens (`<think>`, `<|im_end|>`, ...) are excluded from the ranking because the engine always keeps them.
  - Coverage of the sampled tokens: top 8k 90.0%, 16k 95.0%, 32k 98.5%, 64k 99.9%.
- **Gathered head.** Once at load, `Eagle3::prune_vocab` copies the selected output rows, the first K ranked tokens and then every added token from 151,643 on, out of the target GGUF's `output.weight`.
  - Rows are copied in the file's own Q6_K block format and uploaded through `upload_matrix`, which does the same Q6_K plane split as the full head. The existing Q6_K matvec and `top_candidates` therefore score them unchanged.
  - A K-row table maps each row back to its token. A new one-warp kernel, `row_tokens` in eagle.cu, rewrites the step's candidate rows as full-vocabulary IDs right after `top_candidates`, inside the same captured step graph, before `draft_advance` feeds the best one back.
  - The target still verifies against its full 151,936-row head, so only acceptance can change. Candidate log-probabilities are normalised over the kept rows only, so they slightly overstate confidence for the 0.5 `--draft-p-min` cutoff.
- **CLI.** `--draft-vocab K` (greedy only, as for the draft model) now also prunes an `eagle3` head, and `--draft-vocab 0` keeps the full head.
  - The extra VRAM is counted in `Eagle3::footprint` before placement: Q6_K rows are 4,200 bytes each, so 8k = 34 MiB, 16k = 67 MiB, 32k = 132 MiB and 64k = 264 MiB.
  - The 0.6B shortlist path (`shortlist_head`, lowest IDs) is unchanged. Only its first-added-token lookup moved into a shared `added_start` helper.
- No automated tests. `cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` all pass with zero warnings.

## Method

- Setup: RTX 5070 12 GB, one model process at a time, holding `C:\inference-engine\.notes\gpu.lock`, with the process-idle check before every run. Settings: context 8192, q8_0 KV, temperature 0, uncapped replies, `--verbose`. The argv and harness are the same as `results/eagle-serving-2026-11-16.md` and `results/deepseek-eagle-2026-11-16.md` (`gate_measure.py`).
- EAGLE rows use the `run.ps1 eagle` setup: 7 guesses, p-min 0.5, lookup width 5, and `--draft-vocab` 0 (full) or K. The chat row is `run.ps1 chat`: the 0.6B, 4 guesses, lookup 5, and its own default 16k shortlist.
- There were two repetitions. Rep 1 ran configurations in the order full, 8k, 16k, 32k, 64k, chat; rep 2 reversed that order. Plain ran once per prompt.
- Equality was checked against the recorded plain stdout of `.notes/deepseek-eagle/plain-*-1.out`. Raw output is in `C:\inference-engine\.notes\vocab-prune\` (`bench.py`, `rows.jsonl`, `summary.json`).
- Peak VRAM is the device-wide `nvidia-smi` peak, which includes Windows and other apps, so it is noisy.
- Prompts: essay (`/no_think`), HTML (thinking on), document copy and code rewrite. Code is only a 78-token reply, so its timing is short-run.

## Results (decode tok/s, rep 1 / rep 2, mean)

| Prompt | Plain | EAGLE full | EAGLE 8k | EAGLE 16k | **EAGLE 32k** | EAGLE 64k | 0.6B chat |
|---|---:|---:|---:|---:|---:|---:|---:|
| Essay | 57.1 | 91.8 / 90.8 = **91.3** | 98.7 / 96.7 = 97.7 | 101.4 / 101.7 = 101.6 | 101.7 / 101.7 = **101.7** | 98.8 / 98.1 = 98.4 | 95.3 / 94.2 = 94.8 |
| HTML (thinking) | 57.7 | 118.3 / 113.6 = **115.9** | 121.5 / 117.3 = 119.4 | 128.6 / 121.1 = 124.8 | 128.2 / 125.2 = **126.7** | 124.9 / 125.0 = 125.0 | 117.2 / 117.7 = 117.5 |
| Document copy | 52.8 | 274.4 / 273.9 = **274.1** | 274.1 / 271.0 = 272.6 | 278.1 / 271.5 = 274.8 | 278.1 / 273.9 = **276.0** | 277.4 / 271.5 = 274.4 | 208.1 / 203.4 = 205.8 |
| Code rewrite | 61.5 | 175.8 / 177.3 = **176.6** | 224.3 / 218.9 = 221.6 | 221.2 / 215.9 = 218.6 | 210.6 / 211.0 = **210.8** | 204.9 / 199.5 = 202.2 | 187.4 / 182.6 = 185.0 |

Acceptance and tokens per pass (identical across reps):

| Prompt | Full | 8k | 16k | 32k | 64k | 0.6B chat |
|---|---|---|---|---|---|---|
| Essay | 44.1% / 2.12 | 38.0% / 2.03 | 41.3% / 2.09 | 43.8% / 2.11 | 43.9% / 2.12 | 46.2% / 2.25 |
| HTML | 49.6% / 3.04 | 42.2% / 2.76 | 46.1% / 2.92 | 48.5% / 2.98 | 49.4% / 3.03 | 58.0% / 2.85 |
| Document copy | 95.9% / 7.64 | 94.7% / 7.42 | 95.7% / 7.56 | 95.5% / 7.60 | 95.8% / 7.62 | 96.8% / 4.86 |
| Code | 71.4% / 5.64 | 71.4% / 5.64 | 71.4% / 5.64 | 71.4% / 5.64 | 71.4% / 5.64 | 86.1% / 4.44 |

Peak device VRAM, in MiB and as the max of 2 reps: full 10,909–11,321, 32k 11,095–11,638, 0.6B chat 11,098–11,577. The engine's placement line is identical in every run (weights 8,161 + KV 680 + workspace 53 MiB), with 40/40 layers on the GPU.

## Reading

- **Pruning pays.** At 32k, essay rises 91.3 → 101.7 (+11%), HTML 115.9 → 126.7 (+9%) and code 176.6 → 210.8 (+19%). Document copy is unchanged at 274 → 276, because lookup supplies most of its guesses. These gains are well beyond the rep-to-rep spread of 0–5%.
- **Why it helps.** Each draft step reads 22% of the 638 MB output matrix (33,061 of 151,936 rows) instead of all of it, and acceptance barely moves: at 32k it drops 0.3 points on essay and 1.1 on HTML.
- **Choosing K.** 8k loses too much acceptance on chat. 16k and 32k tie on essay, and 16k is ahead on the 78-token code reply. 32k keeps acceptance closest to the full head, wins HTML (thinking on) and copy, and costs 65 MiB more than 16k, so it is the default.
- **Against the 0.6B.** The pruned head at 32k now beats the 0.6B chat default on every prompt: essay +7% (101.7 vs 94.8), HTML +8% (126.7 vs 117.5), copy +34% and code +14%. **The chat default is not changed here**; that is for Jaden to decide.
