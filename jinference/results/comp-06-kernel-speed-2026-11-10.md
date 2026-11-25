# Component 6: Kernel speed

Implemented on 2026-11-10 from `1394efa` (Component 5). Only Qwen3-0.6B was available; no models were downloaded. Background: [wiki](../docs/kernel-speed/WIKI.md). Decisions for every requested technique: [component](../docs/components/component-6-kernel-speed.md#implementation-decisions-2026-11-10).

## Environment and method

Windows, Ryzen 7 9700X, 32 GB RAM, RTX 5070 (12,227 MiB), driver 610.88, NVRTC 12.8. At the initial check GPU utilization was 2%, with 1,134 MiB occupied by desktop apps. Release builds, raw prompts, greedy sampling, F16 KV unless stated. Same 484,220,320-byte GGUF as Component 5. No other inference job was launched concurrently. These are single runs without warmup or medians; differences of a few percent are noise candidates. Initialization, weight loading and NVRTC compilation are outside engine timings.

Prompts, passed directly as Windows process arguments without a prompt-file newline:

- Short: `The capital of France is` (5 tokens), 128 generated tokens.
- Lighthouse: ten repetitions of `A lighthouse keeper watched the sea each morning. He recorded the weather, repaired the lamp, and helped ships find the harbor safely. ` followed by `Summarize the story in one sentence:` (279 tokens), 128 generated tokens.
- Long context: ` a` repeated 1,100 or 2,100 times, followed by ` The capital of France is` (1,105 or 2,105 tokens), 32 generated tokens. Artificial repeated text measures context cost, not language quality.

Engine prompt timing includes prefill and the first sample/download; decode timing includes subsequent samples and streamed text. llama.cpp reports separate GPU eval times and sampling, so boundaries differ. llama.cpp b12177 is the existing CUDA 13.5 build from Component 3, pinned in `env-2026-11-06.md`. Both engines processed the same prompt token counts and generated lengths, with full GPU placement, F16 KV and llama flash attention enabled. llama.cpp seed 0 was requested; its log reports 4294967295, immaterial to greedy sampling. No cross-engine token-identity claim is made; Component 3's existing divergence remains unresolved.

## Final measurements

Prompt / decode tok/s. Old engine is the saved release binary of `1394efa`; final is the post-standards-pass binary. The two long-context final rows include removal of the unused GPU up buffer; an earlier split-KV A/B is below.

| Input tokens | Old prompt | Final prompt | Old decode | Final decode | llama prompt | llama decode |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 588.0 | 613.6 | 172.5 | 240.2 | 386.10 | 590.96 |
| 279 | 734.2 | 2,306.2 | 83.6 | 97.6 | 12,085.77 | 575.85 |
| 1,105 | 488.8 | 1,503.0 | 35.2 | 239.2 | 20,265.56 | 458.80 |
| 2,105 | 343.5 | 1,071.0 | 19.8 | 180.5 | 25,188.16 | 450.63 |

Final TTFT was 8.149 / 120.980 / 735.194 / 1,965.369 ms respectively. Final generated text matched the saved old engine byte-for-byte for all four prompts. This checks decoded text, not recorded token-ID arrays or logits. llama.cpp remains faster overall.

## Technique experiments and choices

**Flash / online attention.** Initial isolated replacement: short prompt 662.6 prompt / 191.0 decode tok/s; lighthouse 856.2 / 85.5, versus old 588.0 / 172.5 and 734.2 / 83.6. Both 128-token completions matched the old engine. Replaced the full-context shared score buffer with 32 scores plus 128 query coordinates (640 bytes of explicit shared arrays). K/V are fetched through existing page tables; Q/K cache conversion and sink/window repositioning remain in the read path. This is online scalar tiled attention, not tensor-core FlashAttention-2. Attention-output max error and full-model KLD were not measured.

**Fusion.** Residual adds and Q/K RMSNorm/RoPE/cache stores were already fused. SwiGLU now runs in the up-projection output store for both matvec and prefill GEMM. Removed the standalone GPU SwiGLU kernel and GPU up allocation; CPU retains its separate up scratch. The early short-prompt graph run changed from 228.4 to 231.1 decode tok/s with fusion, identical text; this small difference does not establish a speedup. Static launch counting gives 11 rather than 12 kernels per layer at short context, plus two head kernels and a separate sampler launch. That is a derived count, not an Nsight observation. Split attention adds one merge per layer. A 512-token 32B up intermediate would cost 50 MiB (derived), now absent on GPU. RMSNorm-to-projection fusion was not attempted: repeating the input reduction across tiles is extra work, and no persistent cooperative kernel was built.

**Graphs.** Single-token GPU suffix plus head capture; stable device position, activations and page tables. Host input copies, embedding, CPU layers and sampler remain outside. The graph is keyed by KV split count, and page allocation/table uploads happen before capture/replay. A clean temporary graph-disabled build, otherwise the same implementation before GPU scratch cleanup, measured 196.0 short / 87.3 lighthouse decode tok/s, versus 222.1 / 91.4 with graphs. Both completions were identical. Capture failure ends capture before propagating the error. Teardown synchronizes before graph-referenced buffers are freed. No CPU-per-token profiler measurement.

**Tensor-core prefill.** A separate 16-output-row by 16-token warp GEMM expands only 256 columns into aligned shared half tiles, then uses `wmma.mma` with float accumulators. Q4_K/Q6_K/F32 weights use the existing decoders. No cuBLAS, CUTLASS dependency, full-row expansion, full model conversion or Hopper-only instructions. An isolated early prefill run rose from 856.2 to 2,164.4 lighthouse prompt tok/s after MMA; the 128-token text stayed identical. Inputs and decoded weights round to F16: this is not bitwise-equivalent arithmetic, and no max-logit-error/KLD certification is claimed.

**Chunking.** Fixed 512-token maximum before allocation and placement. A clean 128-token temporary build measured lighthouse TTFT 160.589 ms / 1,737.4 prompt tok/s, against 130.419 ms / 2,139.3 at 512; text was identical. Keep 512. Before GPU up removal, 128 used 8 MiB reported GPU workspace versus 16 MiB at 512 on this prompt. Final 2,105-token workspace is 23 MiB versus old 115 MiB (budget counters, not measured peak VRAM); RAM workspace 36 versus 140 MiB. Live KV after generation was unchanged at 246,120,448 GPU bytes. Streaming mode still chunks at page boundaries. No peak-VRAM trace or full-8K run.

**CPU/GPU overlap.** Separate pinned one-token and prompt staging buffers, plus a pinned position buffer, nonblocking stream submission and host-buffer completion events allow next-chunk CPU work to proceed while prior GPU work is queued/running. Temporary norm/table uploads and result downloads explicitly synchronize. No worker threads, second residual buffer or copy stream: sequential layers and one device residual stream serialize transfers; decode also depends on the previous sample. Mixed placement (`--gpu-layers 15`, 14 GPU + 14 CPU layers, GPU output), prompt cache enabled twice:

| Prompt | Old cold / warm TTFT ms | Final cold / warm TTFT ms | Old cold / warm decode | Final cold / warm decode |
|---|---:|---:|---:|---:|
| 5 tokens | 34.871 / 13.647 | 34.219 / 13.329 | 68.0 / 65.5 | 73.8 / 75.3 |
| 279 tokens | 1,103.486 / 44.925 | 912.364 / 39.572 | 52.8 / 52.6 | 52.9 / 53.6 |

Old/final and cold/warm text matched. These prompts fit one chosen chunk; this measures mixed-placement integration, not an isolated pipeline speedup. No Nsight overlap/utilization proof; do not attribute this table to overlap alone. Multi-stream/double-buffer scheduling is skipped because its extra buffers and dependencies have no demonstrated benefit here.

**Bounded packed decode.** Kept the Component 4 warp's eight decoded weights per lane per 256-weight block, walking all `cols / 256` blocks. No 3,072-column cap or full-width register array. Final decode timings above exercise this path; no real 32B-width performance/accuracy run was available.

**Tiled GQA / split-KV.** A shared-KV experiment grouped up to four query warps on a 16-key/value shared tile. Correct text on both prompts, but 217.4 short / 84.5 lighthouse decode tok/s versus per-head 224.3 / 91.6 in the corresponding 128-chunk prototype. Removed it. Those Qwen3-0.6B heads share KV in pairs; no 32B eight-query-per-KV result exists, so no claim that shared GQA is intrinsically slower on 32B.

Keep per-head tiling and 16 KV partitions above 1,024 retained positions, merging maxima, sums and weighted values. Small streaming windows stay unsplit. A temporary otherwise-identical split-disabled build measured 34.7 / 19.3 decode tok/s at 1,105 / 2,105 inputs; split-enabled measured 213.4 / 162.9. All texts matched old and unsplit. Final post-cleanup numbers are in the first table. Threshold crossing recaptures the decode graph; page addresses remain indirect.

**Shape dispatch.** At least 16 tokens selects MMA tiles, fewer selects packed matvec; the last-token head is always matvec. Head width is Qwen3's 128. Grid sizes follow actual rows/tokens and packed loops follow full widths (including 32B's 5,120, 8,192 and 25,600). Decode chooses one or sixteen KV partitions from retained context, shared by capture and launch code. No unmeasured 32B-specific row-block tuning or alternate dead kernel is retained.

## Other manual runs and failures

- Q8_0 K/V, 5 / 279 inputs: 582.2 / 2,209.5 prompt tok/s, 227.7 / 92.2 decode tok/s. Each completion matched the corresponding old Q8_0 run.
- Final F32 K/V: 598.4 / 2,217.0 prompt tok/s, 233.9 / 97.0 decode. Both completed; no separate old F32 run was made here.
- Final all-CPU: 78.7 / 170.8 prompt, 37.7 / 31.9 decode. Both texts matched the final all-GPU F16 runs.
- Streaming recent 64, cold/warm twice: short 237.2 / 239.7 decode, lighthouse 209.3 / 210.1. Within each new run cold/warm text matched. Lighthouse wording changed from old streaming output (ships ?find their way? became ?find the harbor?); this lossy-window case is not an old-output identity claim. The short streaming completion matched old output. No distribution/quality score was measured.
- Initial asynchronous-copy prototypes produced repeated lighthouse text, and a pinned-position-only attempt hit an illegal address. Isolated the stream change and fixed temporary norm/page-table upload lifetime, pinned position lifetime, and host-read completion. Those failed long-prompt timings are excluded from accepted comparisons; the flawed paths were replaced. A synchronous-chunk diagnostic and clean final reruns confirmed the repair.
- A throwaway measurement launcher initially failed to locate a slash-form relative Windows executable; it was corrected and the long-context runs rerun. No numbers were taken from that failure.

Temporary binaries, source variants and stdout/stderr live under ignored `.notes/kernel-speed/`; none is committed. No permanent diagnostic API, benchmark harness or automated tests were added.

## Exact Windows commands

Run from this checkout. The 32B filename is a target path, not a claim that the file exists. `--gpu-layers` counts output as one unit. Keep the same actual file and placement in each comparison.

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
$llama = 'C:\Users\jaden\.t3\worktrees\inference-engine\comp-03-gpu-forward\.notes\tools\llama.cpp\b12177-cuda13.5\llama-completion.exe'
$short = 'The capital of France is'
$long = ('A lighthouse keeper watched the sea each morning. He recorded the weather, repaired the lamp, and helped ships find the harbor safely. ' * 10) + 'Summarize the story in one sentence:'
nvidia-smi
foreach ($promptText in $short, $long) {
  & $jin --model $small --tokenizer $tok --raw --prompt $promptText --max-tokens 128
  & $llama -m $small -p $promptText -n 128 --temp 0 -s 0 -ngl 99 -c 8192 -no-cnv --no-display-prompt -ctk f16 -ctv f16 -fa on
}
foreach ($count in 1100, 2100) {
  $promptText = (' a' * $count) + ' The capital of France is'
  & $jin --model $small --tokenizer $tok --raw --prompt $promptText --max-tokens 32
  & $llama -m $small -p $promptText -n 32 --temp 0 -s 0 -ngl 99 -c 8192 -no-cnv --no-display-prompt -ctk f16 -ctv f16 -fa on
}
& $jin --model $small --tokenizer $tok --raw --prompt $long --max-tokens 128 --gpu-layers 15 --prompt-cache --repeat 2
& $jin --model $small --tokenizer $tok --raw --prompt $long --max-tokens 128 --streaming-window 64 --prompt-cache --repeat 2

# 32B once the file is supplied: equal placement, then independently selected placement.
foreach ($promptText in $short, $long, ((' a' * 2100) + ' The capital of France is')) {
  & $jin --model $model32 --tokenizer $tok --raw --prompt $promptText --max-tokens 128 --gpu-layers 25
  & $llama -m $model32 -p $promptText -n 128 --temp 0 -s 0 -ngl 25 -c 8192 -no-cnv --no-display-prompt -ctk f16 -ctv f16 -fa on
  & $jin --model $model32 --tokenizer $tok --raw --prompt $promptText --max-tokens 128
  & $llama -m $model32 -p $promptText -n 128 --temp 0 -s 0 -ngl auto -c 8192 -no-cnv --no-display-prompt -ctk f16 -ctv f16 -fa on
}
& $jin --model $model32 --tokenizer $tok --raw --prompt $long --max-tokens 128 --prompt-cache --repeat 2
foreach ($type in 'f32', 'f16', 'q8_0') {
  & $jin --model $model32 --tokenizer $tok --raw --prompt $long --max-tokens 128 -ctk $type -ctv $type --gpu-layers 25
}
```

There are no permanent graph/chunk/kernel toggles. The isolated A/B builds above changed source temporarily and were restored before final verification.

## Verification and review

`cargo fmt`, `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`, and `git diff --check` completed. Clippy reports only the existing `new_without_default` warnings for tokenizer `PieceCache` and `ChatTemplate`; no new warnings. No tests were added or run.

Self-review and the supplied enforce-jaden-standards pass cover the complete branch diff against `1394efa` / `origin/main`, including new CUDA files, graph lifetime, page growth, host copy lifetimes, CPU callers and allocation budgets. Removed the redundant GPU page-growth call, generic device-transfer arguments, standalone SwiGLU, obsolete attention/block reduction, rejected GQA variant and unused GPU up buffer. Attention, prefill and graph capture have separate files. A final transfer review separated one-token staging from prompt staging so decode copies only one residual row. No dependencies, validation framework or speculative configuration were added.

Not measured: 32B, 1.7B, full 8K, true peak VRAM, Nsight kernel counts/CPU launch time/overlap/utilization, attention/logit max error, KLD or PPL. Full logits dumping remains absent. Half-operand arithmetic and streaming output differences make these material quality limits, not completed numerical validation. 32B-specific tuning remains pending hardware runs with the real model.
