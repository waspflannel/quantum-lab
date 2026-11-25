# Review fix 1: the decode mmq route against plain decode

Item A1 of `docs/reviews/full-review-2026-11-17.md`. Qwen3-14B Q4_K_M, RTX 5070 12 GB, 40/40 layers and the output head on GPU in every run. Base `origin/main` at `7cdd905`. Every model run held `C:\inference-engine\.notes\gpu.lock`, one model at a time.

**Result: the mmq route is not equal to plain decode.** Copy mode on the essay diverges about 218 tokens in, and 16 lanes diverge in 4 of 16 lanes (essay) and 10 of 16 (matched), 18 to 126 tokens in. A throwaway build that sends every exact pass to the matvec (`MMQ_MIN_TOKENS = 34`, not committed) matched plain decode everywhere, so the mmq is the cause. The mmq is fast: 2.0x the matvec on document copy and 2.2x at 16 lanes, 94% and 90% of llama.cpp's 16-lane rate. Per the item, no kernel fix ships here; the PR stays a draft.

## Setup

- Single sequence: the exact `scripts/run.ps1` argv for `plain`, `chat` (DSpark) and `copy`, context 8192, Q8_0 K/V, temperature 0, uncapped replies. Essay is `scripts/prompts/chat-essay.txt`, HTML is `C:\inference-engine\.notes\slow-html\prompt.txt`, document is `scripts/prompts/document-copy.txt`.
- Lanes: the `test-batch-scale.ps1` protocol. Each lane gets the same sentence with a different place (Europe, Asia, ...), 128 new tokens, `--raw`. Essay: 26-token prompts, `--ctx-size 1024`. Matched: 64-token prompts, `--ctx-size 8192`. Each lane's text is compared with a plain decode of its own prompt at the same context. Three reps in alternating lane order; medians.
- llama.cpp b12177: `llama-batched-bench -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128 -npl 1,2,4,8,16 -fa on -ngl 99`, S_TG, three reps.
- The script could not run as written: PowerShell names are case-insensitive, so `foreach ($lanes in $order)` overwrote the `$Lanes` parameter, every batch JSON came out empty and the engine panicked on an empty prompt list (`src/cli/batch.rs:27`). A Python driver ran the same protocol, then the script was deleted.
- GPU: base DSpark essay ran 108–131 tok/s at first while other apps were active; the runs started after a 139.3 tok/s probe.

## Single sequence

Greedy output byte-equality. Every workload was identical across all six runs (3 baseline, 3 candidate), and baseline equal to candidate.

| Workload | Passes over 12 tokens | Equal to plain decode |
| --- | --- | --- |
| DSpark essay | none (up to 8 tokens) | yes |
| DSpark HTML | none | yes |
| Copy, document | most (21.05 tokens emitted per pass) | yes |
| Copy, essay | some (lookup proposes chains of up to 31 tokens; 1.11 tokens per pass) | **no**: about 218 tokens in, plain "most notably" against copy "particularly" |

With the matvec for every pass, copy essay and copy document both equal plain decode.

Speed of the mmq route (decode tok/s, medians of 3, interleaved):

| Workload | mmq (default) | matvec only | mmq / matvec |
| --- | ---: | ---: | ---: |
| Copy, document | 423.6 | 216.4 | 1.96 |
| Copy, essay | 48.3 | 31.9 (one run) | 1.51 |
| Plain essay, for scale | 60.1 | | |

Copy mode is slower than plain decode on text that is not in the prompt (48.3 against 60.1): lookup keeps proposing long chains that fail.

## Lanes

| Lanes | essay total | per lane | equal | matched total | per lane | llama S_TG | ours / llama | equal |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 67.6 | 67.6 | 1/1 | 66.0 | 66.0 | 66.2 | 1.00 | 1/1 |
| 2 | 134.0 | 67.0 | 2/2 | 130.6 | 65.3 | 128.4 | 1.02 | 2/2 |
| 4 | 246.5 | 61.6 | 4/4 | 241.7 | 60.4 | 221.2 | 1.09 | 4/4 |
| 8 | 419.3 | 52.4 | 8/8 | 408.6 | 51.1 | 425.7 | 0.96 | 8/8 |
| 16 | 703.0 | 43.9 | **12/16** | 674.1 | 42.1 | 747.5 | 0.90 | **6/16** |

Plain decode of each lane's prompt: essay 63.1–63.3 tok/s, matched 66.0–66.1 (61.8–62.8 in two runs). 1–8 lanes take the matvec; 16 take the mmq. The same lanes diverged with the same text in all three reps.

16 lanes with the matvec only (two runs each): essay 317.7 / 317.6 tok/s, matched 314.5 / 314.4, **16/16 equal on both**. The mmq is 2.2x faster and not equal.

Where the 16-lane mmq diverges (tokens of reply text before the first difference, counted by re-encoding the common prefix):

| Protocol | Lane | Tokens in | Plain continues | Batch continues |
| --- | ---: | ---: | --- | --- |
| essay | 8 | 45 | `its own printing t` | `movable type print` |
| essay | 11 | 47 | `to Russia much lat` | `later than in West` |
| essay | 13 | 124 | `f the printing pre` | `n education and li` |
| essay | 14 | 24 | `Hmm, first, I shou` | `Let me start by re` |
| matched | 0 | 46 | `communication. Let` | `idea sharing. Let ` |
| matched | 5 | 104 | `there to other par` | `Mainz to other cit` |
| matched | 7 | 55 | `breaking down each` | `recalling what I k` |
| matched | 8 | 18 | `, but the user als` | `. Wait, the user m` |
| matched | 9 | 53 | `ly idea sharing. W` | `s sharing ideas. W` |
| matched | 10 | 71 | `be careful here. T` | `make sure I don't ` |
| matched | 11 | 126 | `So maybe the` | `Maybe the spread` |
| matched | 12 | 66 | `mid-15th century. ` | `15th century. He d` |
| matched | 14 | 97 | `re's a historical ` | `y want to explore ` |
| matched | 15 | 105 | `use of movable typ` | `invention used mov` |

Every divergence is a near tie between two plausible words, as expected from sums that differ in the last bits.

## Change and gates

`Gpu::is_exact` is now `Gpu::takes_decode_route`: it says which route a pass takes (matvec, or mmq from 12 tokens, instead of the prefill GEMM), and its doc line says only the matvec is bit-identical. `scripts/test-batch-scale.ps1` is deleted. The TODO tables in `results/decode-mmq-2026-11-12.md` and `results/batch-scale-2026-11-12.md` are filled from the tables above.

- Gate 1: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy -- -D warnings`: pass, no warnings.
- Gate 2: baseline and candidate byte-identical on all seven workloads. DSpark essay and HTML equal plain; copy document equals plain; **copy essay does not** (above).
- Gate 3: the rename changes no generated code. Medians, baseline → candidate (3 interleaved pairs): DSpark essay 137.8 → 137.3, DSpark HTML 168.7 → 167.8, plain essay 60.1 → 59.8, copy document 422.2 → 423.4, copy essay 48.3 → 48.5, plain document 51.9 → 51.5, plain HTML 59.3 → 58.1 (−2.0%, the candidate's first run at 58.1 against 59.4; its other two were 57.5 and 59.2 against 59.3 and 59.2).

## What this leaves to decide

- Keep the mmq and drop the "equal to plain decode" promise for copy mode and 12+ lanes, or
- route them back to the matvec (copy document 423.6 → 216.4 tok/s, 16 lanes ~703 → ~318), or
- bring the mmq's sums closer to the matvec's (the review suggests shorter fp32 partial sums) and measure again. PR #25's full replay of the matvec order was 16/16 equal but ran at 388 tok/s (`decode-mmq-2026-11-12.md`).
