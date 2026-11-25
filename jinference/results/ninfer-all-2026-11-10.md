# ninfer-all

RTX 5070 12 GB (sm_120), Windows, driver 610.88; Qwen3-14B Q4_K_M with Qwen3-0.6B/1.7B Q4_K_M drafts. Run 2 of the campaign: every remaining item from the ninfer list implemented or retried, measured on this PC. Group-by-group logs follow below, newest first; run 1's report is kept at the end.

## Final numbers

Alternating A/B with `benchmarks/ab.ps1`, three pairs (ABBA order), frozen run-1 binary `c88a14d` (SHA256 D7163951...97BA) against the final binary `6f3794e` (SHA256 F836ECCD...1382). The `bench-14b.ps1` column is the supplied script run unchanged except that `$jin` points at the final binary; its llama.cpp rows come from the same script run, medians of the three runs. Short prompt `The capital of France is`, 128 tokens, greedy; pp512 is 512 x ` hello`. llama.cpp b12177 `llama-bench -p 512 -n 128 -r 3` was rerun right after, on the same desktop.

| Workload | Run 1 binary (median) | Final (median) | `bench-14b.ps1`, final binary | llama.cpp b12177 |
|---|---:|---:|---:|---:|
| Plain decode, tok/s | 28.9 | **63.4** | 66.2 | tg128 62.87 / 60.58 (two runs); completion 62.57 |
| 0.6B draft, tok/s | 38.3 | **100.7** | 110.7 (64.7% accepted) | |
| 1.7B draft, tok/s | 32.0 | **99.9** | 106.0 (71.6% accepted) | |
| Lookup n=3, tok/s | 30.6 | **68.4** | 68.8 | |
| pp512 prompt, tok/s | 163.6 | **2085.8** | | 2798.77 / 2723.88 |
| Decode after 512-token prompt, tok/s | 19.9 | 65.3 | | |

**Matvec bandwidth (Nsight Systems, in-graph, final binary, 64 decode tokens):** the three T=1 projection kernels take 979.6 ms in total (gate_up_1 452.7, matvec_1 420.8, qkv_1 106.1), 15.31 ms per token for the 8.56 GB of Q4_K/Q6_K weights each token reads: **559 GB/s** for the matvec alone, above llama.cpp mmvq's ~514 GB/s. Per kernel: gate+up pair median 163.4 us for 100.3 MB = 614 GB/s; O/down/head launches 562 GB/s together; fused QKV 537 GB/s.

**Same measurement on llama.cpp (Nsight Systems graph-node trace of `llama-bench -n 64 -p 0`, b12177):** its `mul_mat_vec_q` kernels (Q4_K and Q6_K, fused and plain) total 1009.8 ms over 65 decoded tokens (1365 launches of the plain Q6_K kernel at 21 per token), 15.54 ms per token for the same 8.56 GB: **551 GB/s**. Jinference's projection kernels measured identically: 15.31 ms per token, **559 GB/s**. A second pair of traces gave llama.cpp 14.92 ms (574 GB/s) and jinference 14.73 ms (581 GB/s); jinference's projections are faster in both pairs.

**Matvec bandwidth, standalone (kernel-bench, cold L2, one launch at a time, final kernels):** per layer QKV 41.7 us + O 31.8 + gate+up 166.5 + down 106.5 (mean of the Q4 and Q6 layers' 89.1 and 123.9), times 40 layers, plus the head 1010.8 us = 14.87 ms per token for 8.56 GB: **576 GB/s**, above mmvq's ~514 GB/s. Per kernel: gate+up 603-607 GB/s, down Q6 591, down Q4 563, head 632, QKV 491-495, Q 465.

Effective weight bandwidth of plain decode: 8.56 GB per token x 63.4-66.2 tok/s = 543-567 GB/s, against llama.cpp's ~514-538 GB/s at 60-63 tok/s and the 603-607 GB/s read probe. Per kernel (cold L2): gate+up 600 GB/s, down Q6 588, head 602, Q 465 (the 5120-row shapes are latency-limited and fused into the 42 us QKV launch).

Checks: `cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy` succeed. Clippy reports exactly two warnings, both pre-existing `new_without_default` in `src/tokenizer/cache.rs` and `src/tokenizer/chat.rs` (its third "warning" line is the "generated 2 warnings" summary).

All four short-prompt completions are identical to plain decode in the final binary (draft06, draft17 and lookup3 match plain byte for byte). Plain's text differs from run 1's binary after about 70 tokens because decode now multiplies int8 activations (as llama.cpp does); both texts are coherent.

Numerics (item 40): fixed 35-token corpus decode PPL 2.592227, prefill PPL 2.595831, max |prefill - decode| NLL 0.069 with no token above 0.1 (run 1: 2.589376 / 2.589382). Windowed perplexity on `docs/DESIGN.md` (3099 tokens, 512-token windows): jinference 21.0617, llama.cpp `llama-perplexity` 20.7385 +/- 1.6906.

### `bench-14b.ps1` run unchanged

The supplied script was also run unmodified: the final binary (SHA256 F836ECCD...1382) was copied to `C:\inference-engine\target\release\jinference.exe` for the run and that checkout's own binary restored afterwards (checksum verified). Results: plain 64.9 tok/s, draft06 101.1 (64.7% accepted), draft17 103.7 (71.6%), lookup3 65.9; llama.cpp in the same run: tg128 62.50 +/- 1.90, pp512 2556.49 +/- 216.54, llama-completion 63.01 tok/s. All four jinference completions are identical.

Prefill remains behind llama.cpp (2086 vs 2556-2799 tok/s at 512 tokens); decode and speculative decode are ahead. A last GEMM attempt with 128-token Q4_K tiles was slower (Q 426 -> 495 us at T=512, register-capped) and is logged in the negative results.

## Item-by-item status

| Item | Status | Evidence |
|---:|---|---|
| 1 | Measured no gain (5 layouts) | Run 1: planar Q4 + 20-byte records with two consumer kernels, all slower. Run 2: (3) MMA fragment order for dp4a and GEMM: T=3 Q 36.0 -> 58.4 us, GEMM Q 426 -> 481; (4) fragment order inside the small-T MMA kernel (item 10); (5) the brief's L0 layout, a code plane then a header plane per (sub-)matrix: equal everywhere (T=1 Q 31.8/31.7, T=3 gate+up 187.3/187.4, T=512 gate 1266/1264 us, two runs). Q4_K stays in GGUF layout; its 144-byte blocks are already 16-byte aligned for the dp4a and GEMM loads. |
| 2 | Done, faster | Q6_K planar planes at zero extra bytes: T=3 down 150.6 -> 128.1 us versus GGUF layout, T=1 equal; the GEMM's aligned loads need them. |
| 3 | Done | [Q;K] and [gate;up] parent matrices uploaded at load. |
| 4 | Done, faster | dp4a int8 matvec with factored per-group scale/min: Q 60.5 -> 31.8 us, gate+up pair 372 -> 165 us, down Q6 199.7 -> 123.9, head 1496 -> 1009 (93-103% of the read probe). |
| 5 | Done, faster | Two-stage cp.async ring in the Q6_K GEMM: down at T=512 2448 -> 2103 us. Q4_K register staging measured faster than cp.async (428 vs 462/467 us). |
| 6 | Done | Matvec blocks sized per shape (8 threads per 256 inputs, 160 for K=5120, cap 256): Q 34.5 -> 31.8, gate+up 171 -> 165 us; K=17408 flat. |
| 7 | Done in prefill; measured no gain in decode (4 variants) | The prefill GEMM stages each 64-token activation tile once per block in shared memory, shared by its eight warps (item 14). For the single-token matvec, staging the activation per block lost every time: 2 rows per block Q 31.6 -> 37.9 us, 4 rows 46.1 us, down Q4 89 -> 122-124; 8 rows with one warp each Q 31.6 -> 33.8, down Q4 89.1 -> 91.2; 16 rows with one warp each Q 31.8 -> 31.8/32.8, down Q4 89.1 -> 91.2/91.6 (two runs each). One row's Q4 weights are 0.56 bytes per input, less than the activation copy. |
| 8 | Done, faster | `ld.global.cs` weight loads: in-graph decode 17.3/17.8 -> 16.7/17.0 ms per token. |
| 9 | Kept rule | Every grid fills the 48 SMs. |
| 10 | Measured no gain (7 variants) | Small-T int8 MMA kernel: 2x faster than dp4a at T=8 but 12-18% slower at T=1; adopting it only for T>1 would break verify == decode. |
| 11 | Kept dp4a multi-token path | Count-specialized dp4a reuses each decoded block across tokens; T=3 costs 1.1x T=1. The MMA alternative is item 10. |
| 12 | Done | Verification repeats decode arithmetic exactly: dp4a per-token reductions and per-token attention tiles with fixed key splits; all modes match plain. |
| 13 | Done | Measured crossovers: GEMM wins from ~12 tokens (T=12 Q 100 vs 116 us; T=33 head 2745 vs 11753); passes of 12+ tokens use it, verification keeps the matvec. |
| 14 | Done, faster | int8 tensor-core GEMM, pipelined for Q6_K: pp512 160 -> 2100 tok/s. |
| 15 | Done | Tensor-core flash attention for prefill (Br64 x Bc32, exp2 online softmax). |
| 16 | Done, faster | Prefill chunk 1024: 1689-1794 -> 1837-1853 prompt tok/s on a 2000-token prompt. |
| 17 | Done, faster | GQA tensor-core decode attention: 70 -> 12.5 us per layer at ~100 keys; decode after pp512 28.6 -> 57+ tok/s. |
| 18 | Done | Device-chosen active splits inside a fixed grid; graphs no longer depend on context length. |
| 19 | Kept | Q/K norm, RoPE and KV append fused. |
| 20 | Done | gate+up pair with SwiGLU for every matvec width; prefill uses the two halves of the parent. |
| 21 | Done, faster | One QKV launch with split outputs, mixed Q4/Q6: 61 -> 42 us per layer. |
| 22 | Kept | Residual-add epilogues. |
| 23 | Done | RMSNorm, attention and the SwiGLU quantize write the int8 input plus (scale, scaled sum) per group. |
| 24 | Kept | Q/K norm pair inside `qk_norm_rope_store`. |
| 25 | Done (run 1) | Final norm, head and greedy selection in the decode graph. |
| 26 | Done | Decode and every chain verification width captured, uploaded and run once at load. |
| 27 | Done (measured variant) | Whole-step graph covering GPU embedding through greedy selection, prepared and uploaded at load. Four variants of moving the pinned I/O copies inside it, four alternating pairs each against the final binary: inputs+result inside with one buffer, draft06 101.4 -> 96.5; result inside only, 99.4-104.8 vs 102.1-106.4; inputs inside with double-buffered slots (one graph per slot), plain 65.35 -> 62.65, drafts flat; inputs and result inside with double buffering, plain 66.4 -> 65.45, draft06 111.7 -> 107.25, draft17 105.6 -> 102.95. The two input copies and the result copy stay eager. |
| 28 | Done | PDL on every forward kernel: draft06 93.9 -> 95.7 tok/s, plain flat, pp512 within noise. |
| 29 | Done | All device memory reserved before generation; no per-token allocations in plain decode. |
| 30 | Done | Producers write the int8 copy every MMA consumer reads (the int8 analogue of the 16-bit copy). |
| 31 | Done | GPU embedding gather from the mapped GGUF table registered for device reads; no VRAM cost. |
| 32 | Done, faster | Greedy draft head shortlisted to 16384 rows + added tokens: 0.6B 105.4 -> 110.9, 1.7B 95.8 -> 105.3 tok/s. |
| 33 | Done (run 1) | GPU draft selection of (id, confidence). |
| 34 | Done | Throughput-based adaptive draft length (opt-in): tracks the best fixed length within noise, avoids bad lengths (1.7B fixed 4: 76 tok/s). |
| 35 | Kept | Chain default. |
| 36 | Kept | Prompt lookup. |
| 37 | Done | `floor_us` byte floor beside every kernel-bench timing, plus the iteration card. |
| 38 | Done | Cold-L2 microbench of projections, RMSNorm, attention (128/1024/4096 keys), argmax and confidence. |
| 39 | Done | One PTX helper section in kernels.cu: MMA (f16, int8 k32/k16), cp.async, streaming loads, dp4a, packing. |
| 40 | Done | FP64 oracle per op, teacher-forced NLL corpus, and windowed perplexity against `llama-perplexity`. |
| 41 | Done | Nsight Compute 2026.4 installed with winget; its bundled Nsight Systems ran `nsys profile --trace=cuda --cuda-graph-trace=node` on the final binary, giving per-kernel times inside the decode graphs (above). `ncu` itself stops at ERR_NVGPUCTRPERM: GPU performance counters need the admin-only "allow all users" driver setting on this PC, so its one question (are the projections DRAM-bound?) is answered from the nsys trace and the cold-L2 byte floors: gate+up runs at 614 GB/s in-graph, at the read probe. The CUPTI `profile` binary adds per-stream and per-phase attribution. |
| 42 | Done | `benchmarks/ab.ps1` alternating pairs with busy-GPU exclusion; do-not-repeat log updated. |


## Run 2 progress log (newest first)

### Group 7: draft head shortlist, adaptive draft length, tooling (items 32, 34, 37, 38, 40, 42)

- **Shortlisted draft head (32):** with greedy chain drafting, the draft model's GPU head keeps token rows 0..N-1 plus the added tokens (`--draft-vocab`, default 16384; 0 keeps the full head). Byte-level BPE ids follow merge order, so low ids are the tokenizer corpus's most frequent tokens; the recorded verification corpus (253 distinct ids) was too small to rank frequencies. `argmax` and the confidence merge map head rows back to token ids. The target always verifies with its full head, so outputs cannot change. Three alternating rounds, short prompt, 128 tokens, median decode tok/s (acceptance):

  | Draft | Full head | 32768 | 16384 |
  |---|---:|---:|---:|
  | 0.6B | 105.4 (62.7%) | 107.4 (62.7%) | 110.9 (64.7%) |
  | 1.7B | 95.8 (74.7%) | 98.7 (72.3%) | 105.3 (71.6%) |

- **Adaptive draft length (34):** `--adaptive-draft` now picks each chain round's length from expected tokens per round (discounted per-hop acceptance, 1/32 forgetting, uniform prior) over measured round time per length (line fit for unmeasured lengths), after two warm-up rounds per length, with a 2% switch margin and 4-round dwell. 256 tokens, two runs each, decode tok/s:

  | Draft | fixed 2 (default) | adaptive, max 5 | fixed 3 | fixed 4 |
  |---|---|---|---|---|
  | 0.6B | 107.6 / 109.7 | 110.0 / 104.8 | 103.9 / 108.6 | 96.4 / 101.1 |
  | 1.7B | 94.2 / 101.2 | 96.0 / 100.3 | 98.0 / 98.0 | 76.0 / 76.9 |

  The controller tracks the best fixed length within run-to-run noise and avoids bad choices; it stays opt-in because the measured best fixed length (2) is the default. Verification beyond T=4 still pays the 8-token matvec (items 10-12).
- **Byte floor (37):** `kernel-bench` prints `floor_us`, each op's bytes at the measured sustained read rate, next to its median.
- **Other op benches (38):** `kernel-bench` now also times RMSNorm, attention at 128/1024/4096 cached keys (F16 cache, 8K split rule) and both greedy selections. T=1, cold L2: RMSNorm 9.2 us; attention 27.7 / 38.0 / 48.2 us (floor 0.9 / 6.9 / 27.6); argmax 56.4 us; tiled confidence selection 11.3 us. The single-block target argmax is ~0.05 ms of a ~15 ms step, so it was not rewritten.
- **Perplexity against llama.cpp (40):** `numerics model.gguf tokenizer.json text.txt` scores the second half of each 512-token window like `llama-perplexity -c 512`. On `docs/DESIGN.md` (3099 tokens, 1536 scored): jinference PPL 21.0617, llama.cpp b12177 20.7385 +/- 1.6906, per-window values tracking (28.36/20.16/16.85/20.56/20.15/21.06 vs 26.58/18.91/16.27/20.14/19.79/20.74).
- **A/B tool (42):** `benchmarks/ab.ps1` runs alternating pairs of two frozen binaries over the standard workloads, waits for the GPU to be idle before each run (skips and reports runs it could not), and prints per-run rates plus medians. `docs/kernel-speed/negative-results.md` keeps the do-not-repeat log.

### Group 6: GPU embedding, graphs prepared at load, pinned step I/O (items 31, 27, 26, 29)

- **Embedding (31):** when layer 0 is on the GPU, the memory-mapped GGUF embedding table is registered read-only for device access (`MappedHost`, `cuMemHostRegister` with `DEVICEMAP | READ_ONLY`) and an `embed` kernel dequantizes the selected rows over PCIe (2880 bytes per token for 14B). No copy of the table is made and it costs no VRAM. CPU-first placements keep the CPU gather and upload.
- **Step graph (27):** token ids and the position go through pinned buffers; the decode graph now contains embedding, layers, final norm, head and greedy selection, and the host does two small input copies, one graph launch, one 4-8 byte result copy into pinned memory and one wait. Measured alternatives:
  - Input and result copies captured inside the graph: draft06 median 101.4 -> 96.5 tok/s over four alternating pairs (the input event can't be waited on when recorded inside a capture, so the host could not prepare the next draft step early).
  - Inputs eager, result copy inside the graph: draft06 99.4-104.8 against 102.1-106.4 for the frozen previous commit.
  - Both copies eager (kept): draft06 102.3-106.3 against 102.1-106.4; plain unchanged (median 65.1 vs 64.5).
  - ninfer's 5090 results already showed no gain from hiding the host seam further (item 27 caveat), so device tail-launch was not attempted.
- **Graphs at load (26):** `prepare_graphs` captures, uploads (`cuGraphUpload`) and runs once the plain decode graph and every chain verification width (1..max_draft+1) for the target, and the draft's decode graph, before the prompt. Tree and lookahead topologies still capture on first use. This also moved the table's first-use PCIe mapping cost out of the first prompt: the 5-token TTFT had risen to 89 ms with lazy setup and is back to ~30 ms (170 prompt tok/s).
- **Preallocation (29):** all device memory (weights, KV pages for the run's context, activations, int8 inputs, attention partials, verification logits, pinned I/O) is allocated before generation; the decode step makes no device allocations and plain decode no host allocations (the old per-token `clone_dtoh` allocated a Vec).

Single serial run after the group (desktop quieter than for earlier groups): plain 66.2 tok/s, draft06 105.1, draft17 103.0, lookup3 66.7, pp512 2046 prompt / 60.0 decode. All completions match plain, and plain matches the previous groups' text.

### Group 5: programmatic dependent launch (item 28)

cudarc's launch builder cannot pass launch attributes, so `Launch` in `src/gpu/mod.rs` builds argument slots and calls `cuLaunchKernelEx` with `PROGRAMMATIC_STREAM_SERIALIZATION` for every forward kernel. Each kernel starts with `griddepcontrol.wait` (its inputs are visible) followed by `griddepcontrol.launch_dependents`, so the next kernel's blocks can occupy SMs the current one leaves idle in its last wave. Captured graphs keep the programmatic edges.

Three alternating pairs (frozen 38005a7 without PDL vs with), short prompt, 128 tokens, medians: plain decode 59.2 -> 59.3 tok/s (flat), draft06 93.9 -> 95.7 (+1.9%), pp512 prompt 1890 -> 1860 (-1.6%, inside run-to-run spread). A variant where the GEMM omitted the early dependent trigger gave pp512 1857 against 1890 for uniform PDL in another three pairs, so the spread is noise; uniform PDL is kept. All completions match.

### Items 10, 11, 12: small-T tensor-core projections (measured, not adopted)

Goal: one int8 MMA kernel for 1-8 tokens whose integer group dots are exact, so verification at any width would equal decode bit for bit and extra draft tokens would cost almost nothing. A block owns 16 rows, four warps split the 256-input blocks and fold their partials in a fixed order; tokens are the MMA's 8 columns; the epilogue pins its FMAs. Cold-L2 microbench, median us (dp4a matvec at T=1: Q 31.8, K 13.3, down Q6 124.5, down Q4 89.3, head 1008; at T=8: Q 74.8, down Q6 326.7, head 2134):

| Attempt | T=1 Q / K / down Q6 / down Q4 / head | T=8 Q / down Q6 / head |
|---|---|---|
| GGUF layout, 4-byte fragment loads | 47.0 / 17.4 / 291.9 / 175.3 / 1803 | 48.2 / 300.1 / 2227 |
| Fragment-order repack (each lane's 32 Q4 code bytes and 32 + 16 Q6 ql/qh bytes contiguous) | 35.7 / 14.3 / 153.6 / 104.4 / 1123 | 38.0 / 160.4 / 1168 |
| + scale pairs in 16-byte batches | 35.9 / 13.3 / 177.1 / 105.5 / 1199 | 38.1 / 186.8 / 1262 |
| + occupancy caps (8/10/12 blocks per SM) | Q 35.9 / 44.0 / 60.4 (spills) | |
| Q6 sub-scales combined in integer math | 35.8 / 14.8 / 146.5 / 105.4 / 1084 | 37.9 / 155.1 / 1137 |
| Word-wide Q4 scale/min unpack | 35.9 / 13.5 / 146.3 / 112.2 / 1081 | 38.0 / 154.7 / 1129 |
| Register prefetch of the next block | 38.5 / 17.4 / 146.5 / 113.7 / 1085 | 44.1 / 154.9 / 1133 |

All variants matched the FP64 oracle within the int8 tolerance. The kernel is nearly flat in T (2x faster than dp4a at T=8) but stays 12-18% slower at T=1, and using it only for T>1 would make verification differ from decode. Plain decode matters more, so decode and verification keep the dp4a matvec, whose per-token arithmetic is already identical at every width (T=3 costs 1.1x T=1). Retry only if a fragment-order kernel reaches dp4a speed at T=1; the code is not kept.

### Group 4: int8 tensor-core prefill GEMM (items 14, 30, 16, 13)

- **GEMM (14):** `gemm_q4`/`gemm_q6` multiply Q4_K/Q6_K codes against the same int8 activations as decode with `mma.sync m16n8k32/k16 s8`, exact integer dots per 32-input group, then one float step per group (llama.cpp's mmq idea). A block owns 128 rows x 64 tokens (eight warps of 16 rows); the grid runs token tiles fastest so each weight row is read from DRAM once and from L2 for the other token tiles. Q6_K streams its activation tiles through a two-stage cp.async ring (item 5's pipeline); Q4_K stages through registers.
- **Producer copies (30, 23):** RMSNorm, attention and the SwiGLU quantize write the int8 copy plus each group's (scale, scale x sum) pair, which every projection consumer reads; nothing converts F32 per tile any more.
- **Chunk (16):** 1024-token prefill chunks: 1837/1853 prompt tok/s on a 2000-token prompt against 1689/1794 at 512; 2048 gave 1827/1895 for 150 MiB more.
- **Route crossovers (13):** GEMM beats the matvec from T~12 for every large shape (T=12: Q 99.8 vs 115.9 us; T=33: Q 105 vs 368, head 2745 vs 11753). Packed verification still uses the matvec at any width because only it reproduces decode's arithmetic; T<16 non-verification passes (short prompts) use the matvec too.

GEMM tuning (T=512, median us; errors 0.014-0.024 against FP64 throughout):

| Version | Q | K | gate | down Q6 | down Q4 |
|---|---:|---:|---:|---:|---:|
| Old f16 WMMA prefill (frozen c88a14d) | 6190 | 1448 | 20566 | 23314 | 22968 |
| First int8 GEMM, 64x64 tiles, 4 warps | 520 | 153 | 1977 | 3086 | 2146 |
| + grid runs token tiles fastest | 534 | 153 | 1591 | 2296 | 1785 |
| 128-row tiles, 2-stage cp.async, [token][group] scales | 792 | 221 | 2705 | 4571 | 2827 |
| 64-row tiles, 2 stages | 675 | 200 | 2306 | 3028 | 2439 |
| 8 warps, 2 stages | 624 | 200 | 2005 | 2591 | 2263 |
| Scales stored [group][token] (bank-conflict free), 4 warps, register staging | 448 | 133 | 1341 | 2568 | 1487 |
| Separate Q4/Q6 kernels (own register allocation) | 434 | 128 | 1306 | 2381 | 1436 |
| 8 warps, register staging | 428 | 143 | 1271 | 2448 | 1424 |
| 8 warps, 2-stage cp.async ring | 462 | 152 | 1361 | 2103 | 1522 |
| 8 warps, one cp.async stage | 467 | 150 | 1368 | 2101 | 1820 |
| **Kept: Q4 register staging, Q6 2-stage ring** | **426** | **143** | **1269** | **2122** | **1424** |

(A measurement mid-way used a quantize launch accidentally reduced to 128 threads; those runs gave wrong outputs and are excluded.)

End to end: pp512 prompt 158 -> 1354 (first GEMM) -> 1752 tok/s (tuned), decode unchanged, all short-prompt completions still match. Numerics (item 40 corpus): decode PPL 2.592227, prefill PPL 2.596146, max |delta| NLL 0.069, none above 0.1 (was 0.166 with one above while prefill used f16).

### Group 3: tensor-core GQA attention, device-chosen splits, schedules, evict-first, CUPTI profile (items 6, 8, 15, 17, 18, 39, 41)

- **Attention (17, 15, 18):** one kernel runs QK and PV on `mma.sync m16n8k16` f16 with exp2 online softmax. The query rows of one KV head are (token, head) pairs, so each 32-key K/V tile is staged once for all five query heads. Decode and verification give each token its own 16-row tile and split keys at fixed multiples of `split_keys` (64 on short runs, at most 32 splits over the run's context); every block derives its active splits from the device position and exits when past every row's keys, and a merge combines multi-split rows. The graph no longer depends on context length (the split count left `GraphKey`). Prefill packs rows densely, 64 per block (Br64, Bc32). StreamingLLM windows keep the old scalar kernel, which re-positions keys per token.
  - A first version packed verification tokens densely into one tile; draft06/draft17 then diverged from plain at a near-tie. Giving each token its own tile makes a token's MMA inputs identical in decode and verification; all four modes match again.
  - Per layer: 70 -> 12.5 us at ~100 keys. Decode after the 512-token prompt: 28.6 -> 57.2 tok/s.
- **PTX helpers (39):** `half_bits`, `pack_half2` and `mma_f16` in kernels.cu, used by attention.
- **Schedules (6):** matvec blocks are sized to the row, 8 threads per 256 weights (160 for K=5120, 256 cap): Q 34.5 -> 31.8 us, gate+up 171 -> 165 us; K=17408 unchanged (128/160/256 all within 2 us).
- **Evict-first weights (8):** `ld.global.L1::no_allocate.L2::evict_first` is not valid PTX. `ld.global.cs`, `L1::no_allocate` and a `createpolicy` evict-first hint all equal plain loads in the cold-L2 bench (no reuse to protect). In-graph decode (CUPTI, 96 tokens, two runs each): plain 17.3/17.8 ms per token, `createpolicy` 16.8/17.0, `.cs` 16.7/17.0. Kept `.cs`.
- **RMSNorm:** 1024 threads per row instead of 256: 14.1 -> 4.6 us per launch.
- **CUPTI profile (41):** `profile` (manual binary) records every kernel inside captured graphs through CUPTI's activity API and prints per-kernel time per token. `nsys`/`ncu` are still not installed; CUPTI 2025.1 from the torch wheel, copied as `cupti64_12.dll`, is enough for in-graph attribution.

Decode profile now (CUPTI, 64 tokens after a 35-token prompt): 17.9 ms wall, 17.3 ms kernels; gate+up 7.2 ms, other projections 6.8, QKV 1.6, RMSNorm 0.37, attention 0.50, merge/quantize/rope/argmax 0.25. Weight byte floor at the 607 GB/s probe: 14.1 ms.

End to end (single serial runs on a busy desktop): plain 57.4 tok/s, draft06 91.5, draft17 80.0, lookup3 61.2, pp512 157.9 prompt / 57.2 decode. All four short-prompt completions match. Plain's text changed versus group 2 at token ~70 because the new block sizes change float reduction order; it remains a coherent completion and every speculative mode reproduces it.

Numerics (item 40 corpus): decode PPL 2.588185, prefill PPL 2.602185, max |delta| 0.166 (one token above 0.1). Prefill still uses fp16 GEMM operands while decode uses int8 activations.

### Group 2: fused projections and producer-side quantization (items 3, 20, 21, 23)

- **Parents (3):** Q and K are uploaded as one `[Q; K]` matrix and gate and up as one `[gate; up]` matrix (all Q4_K in every Qwen3 Q4_K_M file). Prefill slices row ranges of the parents.
- **QKV (21):** one launch computes Q, K and V into separate buffers; V may be Q6_K. 3 launches + 3 quantizes (61 us) -> 1 launch (42 us) per layer.
- **Gate+up (20):** the paired SwiGLU kernel now covers 1-15 tokens and packed verification, not only T=1.
- **Producer quantization (23):** RMSNorm and attention write the int8 copy (and per-32 scales) of their output; only the SwiGLU output still has a separate quantize launch. Per-group activation sums come from `dp4a` against ones inside the matvec.
- Measured: under the same desktop load, alternating A/B against group 1 was neutral end to end (46.0/46.8 vs 46.8/46.5 plain); the gain is visible per kernel.

### Group 1: dp4a matvec with int8 activations (items 1, 2, 4, 5 redone)

Single-token and small-batch projections now quantize the activation to int8 per 32 values (one f32 scale per group) and multiply packed codes with `dp4a`, after llama.cpp's mmvq. One block of 128 threads owns a row; each thread loads 16 code bytes of a 256-weight block with one aligned 16-byte load, applies the group scale/min once per 16 codes, and partials meet in a fixed order. Q6_K is repacked at load into whole-matrix ql/qh/scale/d planes (item 2, zero extra bytes) so every Q6 load is aligned. Q4_K stays in GGUF layout: its 144-byte blocks are already 16-byte aligned.

Cold-L2 kernel bench, T=1 (probe 607 GB/s; old -> new median us, new % of probe):

| Op | N x K | Before | After | % probe |
|---|---|---:|---:|---:|
| Q (Q4) | 5120 x 5120 | 60.5 | 31.8 | 76.5 |
| K (Q4) | 1024 x 5120 | 17.5 | 13.3 | 36.7 |
| gate+up pair (Q4) | 2 x 17408 x 5120 | 2 x 186.3 | 166.9 | 99.5 |
| down (Q6) | 5120 x 17408 | 199.7 | 123.9 | 97.3 |
| down (Q4) | 5120 x 17408 | 197.5 | 89.0 | 92.9 |
| head (Q6) | 151936 x 5120 | 1496.3 | 1018.8 | 103.2 |

T=3 verification now costs about 1.1x T=1 (Q 35.9 us, gate 97.3, head 1023). Times include the quantize launch.

End to end (single serial run, short prompt, 128 tokens): plain 30.0 -> 54.5 tok/s, draft06 82.3, draft17 70.5, lookup3 57.2, pp512 163.7 prompt tok/s. All four short-prompt completions are identical to each other.

Two consequences, both handled:
- Rounding activations to int8 turns tiny CPU/GPU float differences into occasional one-step rounding flips, so a target with one layer on the CPU (draft17's old placement) drifted from plain. The CPU matvec now rounds its input through the same int8 grid, and the CLI budgets KV for the run's context (`prompt + max_tokens + 33`) instead of a full 8K, so draft17's target fits entirely in VRAM again (KV budget 1280 -> 27 MiB on the short prompt).
- Numerics (item 40, fixed 35-token corpus): decode PPL 2.589376 -> 2.593052 (+0.14%), prefill PPL 2.599402, max |prefill - decode| NLL 0.097, no token above 0.1. The int8 activation grid is the same one llama.cpp uses for its matvec.

---

# Run 1 (previous campaign)


Base: `origin/main` at `1f9b9cb`. RTX 5070 12 GB, sm_120, Windows WDDM, driver 610.88. Models and NVRTC PATH are from `C:\inference-engine\.notes\bench-14b.ps1`. That script changes to a different checkout; this campaign preserved its workloads but explicitly selected frozen binaries built in this worktree.

**This does not implement all requested techniques and does not meet the >60 tok/s target.** Missing work is listed individually below. No unmeasured idea is labeled a measured rejection. The retained work is an incremental improvement, not completion of Jaden's requested run.

## Measurement protocol

The short raw prompt is `The capital of France is`, five tokens, greedy, 128 emitted tokens (127 timed decode steps). Modes are plain, default 0.6B draft, default 1.7B draft, lookup n-gram 3, and a prompt made of 512 repetitions of ` hello` (confirmed as 512 tokens). Draft length is two with confidence cutoff 0.5. Draft17 leaves one target layer on the CPU, as before. Desktop applications remained open.

The frozen baseline comes from unchanged `1f9b9cb`. Development candidates were measured serially. The final campaign uses three full alternating pairs: baseline/candidate, candidate/baseline, baseline/candidate. Tables use the median of three aggregate generation/prompt rates. These are not per-token timing medians; no thermal/clock lock or Nsight interference classification was available. No GPU workloads were run concurrently during final A/B. The first development baseline was 27.3 plain / 34.4 draft06 / 30.1 draft17 / 28.5 lookup / 82.0 pp512; the paired baseline is authoritative.

Binary SHA256:

- Baseline: `E1D48C880CB5D930933BD4D120182B7BAF576B296D19404D965B76467BC88B48`.
- Paired candidate before the late T=16 routing correction: `EB9C1D2F4CC262B70E51441EEF08C5356F3D8C98EB4A9CD5FBBDF5F55B88D1B7`.

VRAM figures reported by placement are budgets, including the full 8K KV allowance, **not measured peak board residency**. The supplied benchmark script's post-process nvidia-smi query is also not a peak measurement. The retained target weights remain 8161 MiB. Planned plain allocations are 9443 -> 9446 MiB, speculative target allocations 9448 -> 9467 MiB, and pp512 allocations 9521 -> 9540 MiB; draft17 target placement remains 39 GPU layers. Actual live target KV at the end is 23,920,640 -> 29,163,520 bytes on the short prompt and 105,185,280 -> 113,049,600 for pp512, because request pages including scratch are now reserved up front.

## Final alternating A/B results

| Workload | Prompt tok/s before -> after | Decode tok/s before -> after | Acceptance before -> after | Tokens/pass before -> after | Output matches |
|---|---:|---:|---:|---:|---|
| baseline | 53.0 -> 59.1 | 28.0 -> 29.6 | n/a | n/a | yes |
| draft06 | 58.7 -> 59.5 | 37.4 -> 37.5 | 66.3% -> 66.3% | 2.12 -> 2.12 | yes |
| draft17 | 44.6 -> 41.9 | 31.9 -> 31.2 | 71.3% -> 71.3% | 2.31 -> 2.31 | yes |
| lookup3 | 59.8 -> 60.0 | 30.0 -> 30.5 | 58.3% -> 58.3% | 1.06 -> 1.06 | yes |
| pp512 | 86.6 -> 160.4 | 20.1 -> 20.2 | n/a | n/a | yes |
| llama.cpp reference (supplied) | pp512: 2715 | tg128: 60.0 | n/a | n/a | Not rerun |

All 30 completions match the frozen baseline, including the 512-token workload. The rows above supersede development runs. Raw aggregate rates are in [ninfer-all-2026-11-10-runs.csv](ninfer-all-2026-11-10-runs.csv). The llama.cpp numbers are the supplied historical reference, not a new run under this campaign's desktop conditions.

## Retained implementation

- Single-token Q4 gate/up computes paired rows and writes SwiGLU directly. Original F32 dequantization and reduction order are retained. It reads separate gate/up allocations; there is no concatenated parent or new multi-token fused kernel.
- Each encountered verification width gets a cached graph keyed by width, split count, tree size and packed mode. Layers, final norm, head and argmax are captured. Captures remain lazy; embedding, position upload and result downloads remain outside.
- Verification logits have fixed storage. CLI request KV pages are reserved before generation, and tree parent scratch uses a stack array. This is not a workspace arena or contiguous KV pool, and library callers still explicitly reserve pages.
- Greedy draft selection computes tiled max/log-sum-exp on the GPU and downloads eight bytes. It is included in draft decode graphs. Stochastic drafting still uses full logits. Development acceptance stayed exactly 67/101 for draft06 and 72/101 for draft17.
- Four prefill warps reuse a single decoded 16-row weight tile across 64 tokens, rather than decoding the same rows once per 16-token tile. FP16 operands, F32 accumulation and existing WMMA reduction order are retained. This is synchronous tiling, not the requested pipelined MMA implementation or flash attention. A one-warp specialization retains the measured T=16 gate/head route for (N,K)=(17408,5120) and (151936,5120); other prefill widths still need crossover tuning. This small-width correction was made after the paired suite and is qualified separately below.

## Per-op profile and rejected candidates

The initial 256 MiB sustained-read probe measured median **444.5 us = 603.8 GB/s**, 89.8% of nominal 672 GB/s. Later development probes ranged roughly 583-605 GB/s. Each sample flushes 256 MiB outside the timing events, with five warmups and 30 samples. These are effective byte-floor rates, not DRAM counters.

| Original op | N | K | Median us | Effective GB/s | % probe |
|---|---:|---:|---:|---:|---:|
| Q Q4 | 5120 | 5120 | 61.6 | 240.2 | 39.8 |
| K Q4 | 1024 | 5120 | 18.1 | 164.6 | 27.3 |
| V Q4 (middle layer) | 1024 | 5120 | 17.5 | 170.0 | 28.2 |
| Gate Q4 | 17408 | 5120 | 187.4 | 268.0 | 44.4 |
| Down Q6 (first layer) | 5120 | 17408 | 196.6 | 372.3 | 61.7 |
| Down Q4 (middle layer) | 5120 | 17408 | 197.7 | 254.1 | 42.1 |
| Head Q6 | 151936 | 5120 | 1497.4 | 426.6 | 70.6 |

Q4 repacking into a contiguous code plane plus a 20-byte record added 169 MiB (176.9 decimal MB). Q6 separated low, high and scale planes at no extra byte cost. Sampled original-GGUF FP64 comparisons were below 8e-7 absolute error; all five complete outputs matched the frozen binary. Layout-only consumers lost badly. Two-stage 16-byte async consumers also lost. The direct planar kernel gave 28.4 plain but only 23.3 draft06 and 21.3 draft17; all layout/kernel code was removed together. See [negative results](../docs/kernel-speed/negative-results.md) for exact shape timings and retry conditions. This rejects these implementations, not lossless repacking in principle.

The byte floor at 603.8 GB/s is about 14.2 ms for 8.56 GB of weights, before attention, norms and launches. Remaining scalar projection instruction work is the main obstacle to the desired decode speed. Prefill still repeatedly dequantizes weights across column tiles and uses small synchronous WMMA tiles; scalar attention is also unchanged. No profiler counters were collected to further attribute the new bottleneck.

## Item-by-item status at the end of run 1 (superseded by the table at the top of this file)

“Partial” and “not implemented” are deliberate admissions of unfinished work, not claims of measured rejection.

| Item | Status | Evidence / remaining work |
|---:|---|---|
| 1 | Dropped candidate | Lossless Q4 planar repack plus adapted consumers regressed; removed with consumers. |
| 2 | Dropped candidate | Lossless Q6 planar reorder was qualified but its consumers regressed, particularly the head. |
| 3 | Not implemented | Gate/up fusion uses separate pointers; no concatenated gate/up or QKV parents. |
| 4 | Dropped candidate | Raw-code factored FP32 implementation did not produce an overall win; no retained magic-number path. |
| 5 | Dropped candidate | Two-stage 16-byte cp.async block streaming was slower; larger tiles remain untried. |
| 6 | Partial | One/two warps per row were measured on the planar candidate; no static-K per-shape schedule table. |
| 7 | Not implemented | No full-CTA activation staging experiment. |
| 8 | Not implemented | No cache-hint A/B on this PC. |
| 9 | Kept rule | Existing grids and the paired gate/up grid exceed one wave of 48 CTAs; no new split-K needed. |
| 10 | Not implemented | No small-T tensor-core verify kernel. |
| 11 | Kept existing fallback | Existing count-specialized FP32 SIMT reuse retained; no pipelined multi-column replacement. |
| 12 | Kept existing invariant | FP32 decode/verify arithmetic and short-prompt outputs agree; no MMA path was qualified. |
| 13 | Partial | Existing phase routing updated for 64-token prefill tile; no measured closed route catalog. |
| 14 | Partial, retained | 64-token shared-weight WMMA tile improves pp512; no async multi-stage GEMM. |
| 15 | Not implemented | Prefill attention remains scalar online softmax. |
| 16 | Not implemented | Prefill chunk stays 512; no chunk-size sweep after the tile change. |
| 17 | Not implemented | Decode still reads KV per query head; no grouped tensor-core kernel. |
| 18 | Not implemented | Split count still comes from the host, with distinct cached graphs. |
| 19 | Kept existing | Q/K norm, RoPE and KV append remain fused. |
| 20 | Partial, retained | Single-token Q4 paired gate/up + SwiGLU; no fused multi-token GEMM. |
| 21 | Not implemented | QKV remains three projections. |
| 22 | Kept existing | Residual projection epilogues remain in every retained route. |
| 23 | Not implemented | No norm-produced per-group activation sums. |
| 24 | Kept existing | Q/K norm pair remains inside qk_norm_rope_store. |
| 25 | Done, retained | Final norm, full head and argmax are in decode and verify graphs; no new tiled target argmax. |
| 26 | Partial, retained | Graph per encountered verify width; not instantiated up front at load. |
| 27 | Partial | Output stage captured; ingress, embedding, D2H, graph upload/warmup/update remain unimplemented. |
| 28 | Not implemented | No PDL experiment or measurement. |
| 29 | Partial, retained | Fixed verify logits, request KV reservation and stack parent copy; no arena/contiguous pool or allocation-free entire host loop. |
| 30 | Not implemented | No producer-written 16-bit activation copy. |
| 31 | Not implemented | Embedding remains CPU gather + upload. |
| 32 | Not implemented | No external frequency ranking or shortlisted draft head. |
| 33 | Done, retained | GPU greedy ID/confidence selection inside draft graphs; eight-byte download. |
| 34 | Not implemented | Existing accepted-token EWMA remains; no E[tokens]/time controller. |
| 35 | Kept existing | Chain default retained; trees are opt-in. |
| 36 | Kept existing | Prompt lookup remains available; output and acceptance unchanged. |
| 37 | Partial | Manual iteration card and byte-floor benchmark data; no standalone bound calculator. |
| 38 | Done for projection tooling | Manual cold-L2 exact-shape benchmark plus sustained read probe; attention/norm/output-stage benches remain absent. |
| 39 | Not retained | cp.async helpers were used by the rejected candidate and removed; no new shared MMA/ldmatrix module. |
| 40 | Partial | Independent sampled FP64 op oracle and manual teacher-forced NLL/PPL tool; no broad corpus or llama.cpp logit comparison. |
| 41 | Notes only | Nsight CLI notes added. Tools unavailable; no NVTX instrumentation, graph-node trace, ncu or sanitizer execution. |
| 42 | Partial | Three alternating frozen-binary pairs and negative-results log; no automated interference exclusion. |

## Reproduce and limits

Run `cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy`, then the four short workloads from the supplied script using this worktree's binary. The 512-token prompt is `(' hello' * 512)` in PowerShell. Manual kernel and numerical commands are in [iteration notes](../docs/kernel-speed/iteration.md). No automated tests were added or run. Clippy has the existing `new_without_default` warnings in tokenizer cache/chat; strict `-D warnings` fails on those pre-existing warnings.

The recorded 35-token numerical corpus comes directly from the Hugging Face tokenizers 0.23.3 output in `tests/verification/golden.jsonl` for the JavaScript `function sum(xs)` example; IDs were extracted into `benchmarks/kernels/corpus-ids.json`, not handwritten. A frozen-base numerical binary is built from `git archive 1f9b9cb` with the same manual tool and only logits visibility changed. No reference math was modified.

## Numerical qualification

On the fixed 35-token JavaScript corpus (34 predicted tokens), both the frozen base and candidate report decode PPL **2.589376**, prefill PPL **2.589382**, mean signed prefill-minus-decode NLL **0.00000222**, maximum absolute delta **0.00121752**, and zero tokens above 0.1 absolute NLL. Every recorded decode and prefill NLL agrees between old/new to the tool's eight decimal places. These short-corpus results do not establish broad perplexity equivalence.

Final sampled FP64 oracle errors are at most 7.3e-7 for T=1, 9.4e-7 for T=4 verification, and 0.001384 for T=512 FP16-operand prefill. The prefill operand conversion already existed in the baseline. Exact production-shape microbenchmarks also found that the wide tile regressed the T=16 gate from 1483.8 to 1908.6 us, so that point now uses the one-warp specialization. The T=16 head regressed from 10877.6 to 15232.0 us in the microbench, although real prefill scores only its last token and packed verification keeps the SIMT route. No universal small-width improvement is claimed.

The paired suite shows **no meaningful draft06 improvement and a draft17 regression**. The 0.6B throughput differs by only 0.1 tok/s across medians, and individual paired runs vary appreciably. Graph/selection changes need isolated follow-up A/B before treating them as accepted performance wins; they remain under review in this incomplete branch. Plain decode improves about 5.7%, pp512 about 85.2%, and neither approaches llama.cpp. No >60 tok/s or completed-campaign claim is made.

## Final small-width correction

The clean recheck after routing T=16 gate/head through the one-warp specialization measured gate **1485.2 us** (base 1483.8), head **10850.9 us** (base 10877.6), and retained the wider-tile improvements on K/V. The initially regressing wide-tile T=16 route is not retained for those measured shapes. An intermediate recheck overlapped a manual completion and was discarded. The 30-run paired table above is from the frozen candidate before this correction; it must not be presented as a fresh three-pair measurement of the final executable.

`cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy` and `git diff --check` were run. Normal clippy succeeds with only the two pre-existing tokenizer warnings. No automated tests were run. Nsight and compute-sanitizer checks remain unperformed.

Final executable after the T=16 correction: SHA256 `D7163951BD81C73EF13085DCD1B6C599C77D4708DFB4FAB15BDAD18DB3AD97BA`. One clean serial qualification suite measured plain **30.6**, draft06 **38.1**, draft17 **32.5**, lookup3 **30.5** decode tok/s, and pp512 **161.8** prompt tok/s (19.9 decode). These single runs are not replacements for the paired campaign's medians. All five complete outputs match the frozen baseline byte for byte; numerical-tool exit status is zero and all NLL rows match the frozen base at eight decimals. A forced 32-token draft exercises T=33 verification; its 64-token completion matches the frozen plain completion prefix.
