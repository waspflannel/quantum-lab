# Batched attention fold and MMQ at 9 lanes, 2026-11-24

Ranked fixes 1 and 2 from `results/batch-kernel-investigation-2026-11-24.md` (in the main checkout), measured on Jaden's PC (RTX 5070 12 GB, Windows WDDM, driver 610.88), Qwen3-14B Q4_K_M, 40 of 40 layers on the GPU, NVRTC 12.8.

- Base: `origin/main` at `b9bedd8`, built from a detached worktree into its own target directory.
- Branch: `batch-attn-mmq` at `1bc0134` (two commits on `b9bedd8`).
- llama.cpp: official `b12177` CUDA 13.5 x64 release (zip sha256 `a985ee38…b744` and cudart `c2bf4cc2…9cba`, both matching `results/env-2026-11-06.md`). The copy the investigation used was no longer on the machine, so the same release was downloaded again into the scratchpad and checked against those hashes.

## What changed

1. **Batched attention (`src/gpu/attention.cu`, `src/gpu/attention.rs`).**
   - A block that holds one token (every batch lane, and plain decode) now launches 2 warps instead of 8. Only warp 0 ever had rows, so the other 6 warps did nothing but load tiles. At 174 registers a thread, an SM now holds 5 such blocks (10 warps) instead of 1 block (8 warps, 1 active).
   - Batch lanes launch `ceil(max_splits / lanes)` split blocks per head instead of `max_splits`, and each block loops over the splits `y, y + gridDim.y, …`. At ctx 8192 the grid goes from `(8, 32, 16)` = 4,096 blocks to `(8, 2, 16)` = 256 at 16 lanes, and from `(8, 32, 8)` to `(8, 4, 8)` at 8 lanes. A block still stops at its first empty split.
   - The math for each split is unchanged: same tiles, same online-softmax order, same `parts` layout, same merge. Registers go from 175 to 174 with no spills (NVRTC `--ptxas-options=-v`, sm_120).
   - `merge_attention` is still launched. The batch step is one CUDA graph captured per lane set and replayed at every position, so the host cannot drop the launch when only one split is in use. The kernel already returns at once for rows with one split, and its exclusive time is 0.024–0.037 ms/step (table below), so folding it into the attention kernel was left out.
   - Prefill (the unpacked path) and packed passes of 2 or more tokens (DSpark verify) keep 8 warps and the full split grid.
2. **`MMQ_MIN_TOKENS` 12 → 9 (`src/gpu/mod.rs`).** Exact passes of 9–11 tokens (9–11 batch lanes, copy-mode verify widths 9–11) now take the existing `mmq.cu` route instead of the generic `*_16` matvec. Non-exact passes of 9–11 tokens (short prefill chunks) now take the prefill GEMM, which already handles any token count. No J=8 specialization. `docs/DESIGN.md` and `AGENTS.md` now say 9 instead of 12.

## Gates

`cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` all pass with no warnings. The `.cu` files were compiled separately with NVRTC 12.8 for sm_120, and every model run below also compiled them.

## Identity

Greedy text compared byte for byte.

| Check | Result |
|---|---|
| `run.ps1 chat` chat-essay (DSpark head, default settings) | identical to main (8,894 chars); also identical to `plain` |
| `run.ps1 chat` slow-html | identical to main (8,487 chars) |
| `run.ps1 plain` chat-essay | identical to main |
| `run.ps1 copy` document-copy | identical to main (14,560 chars) |
| Plain single-sequence decode, all 16 essay and 16 matched lane prompts | 32 of 32 identical to main |
| Batch 1, 2, 4, 8 lanes, essay and matched, 3 reps | every lane identical to main and to plain decode |
| Batch 9 lanes | essay 8/9, matched 5/9 equal to plain (main: 9/9 and 9/9) |
| Batch 11 lanes | essay 10/11, matched 5/11 equal to plain (main: 11/11 and 11/11) |
| Batch 12, 16 lanes | every lane identical to main; vs plain unchanged from main (essay 10/12 and 12/16, matched 5/12 and 6/16) |

Lanes 9–11 now diverge from plain decode the same way 12–16 already do (mmq fp32 reduction order vs the matvec). Every rep gave the same counts. The divergence was not fixed here.

## Throughput, 3 reps (main vs branch interleaved, alternating order)

Protocol from `git show 6e2693b^:scripts/test-batch-scale.ps1`: greedy, 128 new tokens per lane, essay is a 26-token ChatML prompt at `--ctx-size 1024`, matched is a 64-token ChatML prompt at `--ctx-size 8192`. Lane counts ran forward, reversed, then forward again, and the order of main and branch alternated within each count. llama.cpp: `llama-batched-bench -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128 -npl 1,2,4,8,9,11,12,16 -fa on -ngl 99`, S_TG, run 3 times after the Jinference runs. Medians, with reps in order.

Desktop apps (Chrome, launchers, Discord) were open and held 738–2,173 MiB of VRAM during the runs, so the GPU was not quiet. Both engines run under the same conditions, so the ratios hold up better than the absolute numbers.

Plain single sequence (lane 0, `--raw`): essay main 65.6 (62.1/66.0/65.6) vs branch 65.1 (65.1/65.1/65.6); matched main 64.6 (64.9/64.6/64.6) vs branch 63.3 (60.8/63.3/63.4).

### Essay (ctx 1024), total tok/s

| Lanes | main | branch | Δ |
|---:|---:|---:|---:|
| 1 | 61.9 (65.8/61.3/61.9) | 61.5 (65.2/61.5/61.0) | −0.6% |
| 2 | 120.5 (127.9/120.5/117.8) | 119.9 (126.6/119.9/118.6) | −0.5% |
| 4 | 238.0 (251.0/238.0/233.3) | 238.2 (251.9/238.2/221.3) | +0.1% |
| 8 | 390.1 (408.3/390.1/389.9) | 408.0 (412.7/408.0/394.4) | +4.6% |
| 9 | 230.8 (242.8/230.8/230.5) | 435.3 (457.3/435.3/431.6) | +88.6% |
| 11 | 267.6 (268.2/267.6/256.0) | 514.8 (529.8/514.8/501.9) | +92.4% |
| 12 | 547.2 (549.6/547.2/421.9) | 557.3 (562.4/557.3/487.3) | +1.8% |
| 16 | 672.8 (682.0/672.8/654.1) | 685.8 (685.8/700.6/621.7) | +1.9% |

### Matched (ctx 8192), total tok/s, against llama.cpp

| Lanes | main | branch | Δ | llama.cpp S_TG | branch / llama | main / llama |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60.5 (64.6/59.3/60.5) | 59.5 (63.3/59.2/59.5) | −1.7% | 57.64 (2.87†/57.64/58.53) | 1.03 | 1.05 |
| 2 | 118.5 (125.7/110.8/118.5) | 116.8 (123.2/116.8/116.6) | −1.4% | 103.87 (2.52†/109.87/103.87) | 1.12 | 1.14 |
| 4 | 239.2 (247.6/239.2/233.9) | 232.4 (246.8/232.4/231.7) | −2.8% | 185.69 (12.04†/185.73/185.69) | 1.25 | 1.29 |
| 8 | 379.8 (380.5/379.8/379.3) | 394.9 (408.6/394.9/389.1) | +4.0% | 361.18 (361.18/366.88/337.65) | 1.09 | 1.05 |
| 9 | 238.9 (240.3/238.9/229.5) | 426.9 (445.4/426.9/313.8) | +78.7% | 384.69 (386.06/384.69/359.26) | 1.11 | 0.62 |
| 11 | 256.8 (266.5/256.8/255.6) | 498.3 (526.2/497.7/498.3) | +94.0% | 467.11 (474.28/459.10/467.11) | 1.07 | 0.55 |
| 12 | 533.2 (536.0/533.2/510.1) | 565.7 (566.8/565.7/535.8) | +6.1% | 521.66 (527.91/521.66/514.95) | 1.08 | 1.02 |
| 16 | 644.1 (644.1/657.7/624.1) | 672.2 (672.2/702.0/670.5) | +4.4% | 660.40 (660.40/657.73/665.19) | 1.02 | 0.98 |

† In llama.cpp's first rep, the 1-, 2- and 4-lane rows stalled (T_TG 44.5 s, 101.4 s and 42.5 s for 128 tokens). This looks like the same WDDM stall seen in the A/B below. The median is the lower of the two clean reps.

Single runs move by ±3% from desktop noise, so the 1–4 lane differences are inside the noise. The new code at those widths is the 2-warp, folded-split attention, and plain decode at 1 lane runs it too. In the nsys runs below, 8L and 16L attention got faster and nothing else changed. The 9–11 lane cliff is gone: 9 lanes went from 0.62× to 1.11× llama, and 11 lanes from 0.55× to 1.07×. Across lanes 8 → 9 → 11 → 12 → 16 the matched totals now rise steadily (395 → 427 → 498 → 566 → 672).

## Attention, nsys, ms per decode step

`nsys profile --trace=cuda --cuda-graph-trace=node --sample=none`, matched prompts at ctx 8192, 128 tokens, 127 decode steps, same session, main and branch alternating. Traces stayed in the scratchpad. "Exclusive" is the time when attention or merge is the only kernel running, which is the disjoint credit the investigation used. "Union" also counts time that overlaps the previous kernel through PDL.

| Lanes | Run | Grid (attention) | Attention+merge exclusive | Attention+merge union | Merge exclusive | All-kernel union | Step wall |
|---:|---|---|---:|---:|---:|---:|---:|
| 8 | main, pair 0 | (8, 32, 8) × 256 thr | 2.093 | 2.165 | 0.024 | 19.89 | 20.24 |
| 8 | main, pair 1 | | 2.167 | 2.238 | 0.026 | 20.39 | 20.73 |
| 8 | branch, pair 0 | (8, 4, 8) × 64 thr | 1.635 | 1.711 | 0.026 | 20.48 | 20.86 |
| 8 | branch, pair 1 | | 1.564 | 1.634 | 0.026 | 19.53 | 19.81 |
| 16 | main, pair 0 | (8, 32, 16) × 256 thr | 3.865 | 3.930 | 0.034 | 25.55 | 25.97 |
| 16 | main, pair 1 | | 3.940 | 4.008 | 0.037 | 25.91 | 26.36 |
| 16 | branch, pair 0 | (8, 2, 16) × 64 thr | 1.899 | 1.958 | 0.031 | 22.46 | 22.78 |
| 16 | branch, pair 1 | | 1.905 | 1.964 | 0.031 | 22.38 | 22.70 |

- 16 lanes: attention+merge 3.90 → 1.90 ms/step (−2.0 ms, −51%). Step wall 26.2 → 22.7 ms (611 → 704 tok/s steady state). The investigation's llama.cpp figure is 1.305 ms, so the gap goes from +2.34 to about +0.6 ms.
- 8 lanes: attention+merge 2.13 → 1.60 ms/step (−0.53 ms, −25%), against llama's 0.773. Step wall moved within noise (20.5 → 20.3 ms).
- Main matches the investigation's quiet-GPU figures (2.119 and 3.645 ms).
- 8 lanes gained less than the projected −1.1 to −1.3 ms. At pos < 256 only split 0 holds keys, so 8 lanes have just 64 working blocks, each walking up to 192 keys one 32-key tile at a time. Making that faster without changing results needs more parallelism inside a split. Neither throwaway probe helped: 4-warp blocks performed about the same as 2-warp, and `#pragma unroll 4` on the tile load measured 1.64 vs 1.67 ms. 1-warp blocks were slower end to end (16L 673/695 vs 2-warp 710/692 tok/s, 8L 383/370 vs 399/412).

## Hot-path A/B (`benchmarks/ab.ps1`, dspark and copy, 512 tokens)

Two sessions of 3 pairs each. In both, the GPU stalled on random runs of either binary: decode dropped to 4.7–48 tok/s with prompt rates of 21–230 tok/s, against normal ~147 dspark and ~540 copy. The script's medians therefore mix in stalls and are not reported. Clean runs only (dspark ≥ 140 tok/s, copy ≥ 500 tok/s; every stalled run was far below these):

| Workload | main (clean runs) | branch (clean runs) |
|---|---|---|
| dspark chat-essay | 147.1, 146.1, 147.0 → median 147.0 | 146.5, 147.3, 146.3, 146.8 → median 146.65 |
| copy document-copy | 513.2, 543.4, 543.2 → median 543.2 | 539.8, 543.1, 540.1, 538.2, 538.5, 538.5 → median 539.0 |

DSpark is flat, as expected, since its verify passes have at most 8 tokens. Copy is flat to −0.8%. Its verify passes of 9–11 tokens now run on the mmq, and its output is still byte-identical to main on document-copy.

## Not done

- `merge_attention` is still launched every step (see above). It is not removed host-side, because the batch graph is reused across positions.
- 8-lane attention is still about 2× llama's. A bit-exact way to use more than one warp per split (for example, warps splitting PV output columns while all of them compute the same scores) is the next step if this matters.
- Ranked fixes 3–6 (mmq redesign, incremental mmq tweaks, greedy stability, `--timings` in batch mode) are out of scope.
