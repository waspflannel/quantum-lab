# mmq redesign with wider row tiles, 2026-11-24

Ranked fix 3 from `results/batch-kernel-investigation-2026-11-24.md` (in the main checkout): redesign the batched mmq around larger row tiles. Measured on Jaden's PC: RTX 5070 12 GB (48 SMs), Windows WDDM, Qwen3-14B Q4_K_M, 40 of 40 layers on the GPU, NVRTC 12.8.

- Base: `origin/main` at `e89b1d0` (PR #89 merged), built from a detached worktree into its own target directory.
- Branch: `mmq-redesign`, one code commit on `e89b1d0`, plus docs.
- llama.cpp: official `b12177` CUDA 13.5 release, the copy PR #88 checked against `results/env-2026-11-06.md`.

> **Final numbers come from the quiet-GPU bench run on 2026-11-24 from 21:02 to about 21:30** (section "Throughput, quiet GPU"). An earlier disturbed run and a stopped rerun are kept at the end as history. They are not final.

## What changed

Every mmq block on main covers 16 rows × 16 tokens and splits K over 10–20 warps. A warp computes a 16×16 tile over one stride of K units, and the warps are then summed in shared memory.

Now a block holds `groups` row groups of 16 rows each. Each group keeps its own K-split warps, so:
- the groups read the same activation bytes at about the same time and share them through L1;
- each row still streams as adjacent K pieces read by several warps at once, which is main's access pattern.

`src/gpu/mmq.rs` picks the group count from the matrix shape:

| Projection | Rows × K | Groups (rows per block, I) | K warps per group | Block | Grid at 16 tokens |
|---|---|---:|---:|---:|---|
| down | 5120 × 17408 | 1 (I=16) | 20 (main: 17) | 640 | (1, 320) |
| o_proj | 5120 × 5120 | 8 (I=128) | 2 | 512 | (1, 40) |
| qkv | 7168 × 5120 | 2 (I=32) | 10 | 640 | (1, 224) |
| gate_up | 17408 × 5120, gate and up | 2 (I=32, 64 weight rows) | 5 | 640 | (1, 544) |
| head | 151936 × 5120 | 2 (I=32) | 10 | 640 | (1, 4748) |

The rules:
- Long K (`cols > rows`) keeps one group, because down needs all 20 warps on K.
- A matrix whose 128-row grid fits in one wave of SMs (`rows / 128 <= SMs`, so o_proj) takes 8 groups.
- Everything else takes 2.
- The SM count comes from the device.
- The K-warp count no longer has to divide the superblock count. That rule alone held down at 17 warps.
- Registers, `__launch_bounds__(640)`, the Q4_K/Q6_K unit code and the epilogues are unchanged.
- 1–8 lanes never reach the mmq (`MMQ_MIN_TOKENS` stays 9), so they run main's kernels unchanged.

## Tried and rejected: llama.cpp-style I=128 tiles

The first version followed the investigation's plan for fix 3:
- 8 warps of 16 rows each (I=128), every warp walking all of K for its own rows;
- the activations for each 256-wide superblock staged into triple-buffered shared memory with `cp.async`, one barrier per superblock;
- deterministic split-K across blocks for grids that do not fill the GPU (down, o_proj, qkv): the last block to arrive sums the partials in split order.

The text was correct, but each kernel was much slower. nsys at 16 lanes, matched ctx 8192, ms per step:

| Kernel | main | I=128 staged | I=128, activations from global, no barriers | I=64 staged |
|---|---:|---:|---:|---:|
| gate_up | 8.54 | 14.31 | 11.44 | 13.55 |
| down + o_proj | 7.46 | 13.72 | 12.87 | 13.01 |
| head | 1.35 | 3.33 | 3.06 | 3.29 |
| tok/s | 742 | 441 | — | — |

The variant without shared memory or barriers is as slow, so the loss is not the staging. It also shows on the head, which has 1,187 blocks and no split, so it is not the split-K either. What changed is the weight access order. In main, 10–20 warps read adjacent K pieces of the same 16 rows at once. In the I=128 tile, 8–16 row groups each read a 72-byte piece of every row, one superblock at a time.

llama.cpp gets I=128 to work by loading each K tile's weights cooperatively, as whole superblocks of all 128 rows at once, and that would need a different weight path. The approach is recorded in `docs/kernel-speed/negative-results.md`.

## Group-count sweep (16 lanes, matched, nsys ms per step)

The sweep used a throwaway build that read the group counts from an environment variable (not committed).

| Config (gate, qkv, o_proj, down, head; divisor rule) | gate_up | down | qkv | o_proj | head |
|---|---:|---:|---:|---:|---:|
| 1,1,1,1,1; divisor (= main) | 8.75 | 5.95 | 2.20 | 1.62 | 1.31 |
| 1,1,1,1,1; no divisor | 8.76 | 5.60 | 2.22 | 1.62 | 1.33 |
| 2,2,4,2,2 | 8.19 | 6.70 | 2.22 | 1.47 | 1.28 |
| 2,4,4,4,2 | 8.18 | (down + o_proj 9.34) | 2.34 | — | 1.28 |
| 4,4,8,8,4 | 8.44 | (down + o_proj 9.72) | 2.34 | — | 1.85 |
| 2,2,4,1,2 | 8.22 | 5.58 | 2.24 | 1.47 | 1.30 |
| **2,2,8,1,2 (shipped rule)** | **8.23** | **5.59** | **2.24** | **1.42** | **1.31** |
| 2,1,2,1,2 | 8.22 | 5.59 | 2.22 | 1.65 | 1.31 |

Against main, the shipped rule takes about 1.1 ms off a 16-lane step: gate_up −0.5, down −0.35, o_proj −0.2. qkv and the head are flat.

## Gates

`cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` pass with no warnings.

NVRTC 12.8, `--ptxas-options=-v`, sm_120:

| Kernel | main `e89b1d0` | branch | rejected I=128 version |
|---|---|---|---|
| `mmq_matvec` | 96 regs, 12 B spill stores / 56 B loads | 96 regs, 12 / 24 B | 125 regs, no spills |
| `mmq_qkv` | 96 regs, 24 / 24 B | 96 regs, 24 / 48 B | 127 regs, no spills |
| `mmq_gate_up` | 96 regs, 20 / 28 B | 96 regs, 40 / 40 B | 128 regs, 60 / 108 B |

## Greedy identity

| Check | Result |
|---|---|
| `run.ps1 chat` chat-essay | identical to main (8,894 chars) |
| `run.ps1 chat` slow-html | identical to main (8,487 chars) |
| `run.ps1 plain` chat-essay | identical to main (8,894 chars) |
| `run.ps1 copy` document-copy | identical to main (14,560 chars) |
| Plain decode, all 16 essay and 16 matched lane prompts | 32 of 32 identical to main (quiet run; also in both earlier runs) |
| Batch 1, 2, 4, 8 lanes, essay and matched, 3 reps | every lane identical to main and to plain decode |
| Batch 9, 11, 12, 16 lanes | differ from main (table below) |

Lanes that matched plain decode at 9+. The quiet run's 3 reps gave the same counts as each other and as both earlier runs:

| Lanes | essay main | essay branch | matched main | matched branch |
|---:|---:|---:|---:|---:|
| 9 | 8/9 | 5/9 | 5/9 | 7/9 |
| 11 | 10/11 | 7/11 | 5/11 | 7/11 |
| 12 | 10/12 | 7/12 | 5/12 | 7/12 |
| 16 | 12/16 | 8/16 | 6/16 | 10/16 |

Lanes equal to main: essay 4/9, 6/11, 7/12, 9/16; matched 3/9, 4/11, 5/12, 6/16.

- The 9+ lane differences come from fp32 summation order. The integer dot products are unchanged. Each row's sum is split over a different number of K warps (o_proj 10 → 2, gate_up 10 → 5, down 17 → 20, qkv the same 10), so the per-warp partial sums and their order in `tile_total` change, and a near-tied greedy argmax can flip.
- The texts stay coherent. Where a lane differs from main, the two agree for the first 87–524 characters (matched probe, 9 and 16 lanes).
- Neither version matches plain decode better: the branch is closer on matched prompts and further on essay prompts.
- Copy mode on document-copy stayed identical. Its verify passes are mostly 8 tokens or fewer, and the 9+ passes did not flip a token on this prompt.

**Blank counts in the bench log.** In the first two runs the bench log often showed a blank count, such as `/9 equal main`. The script compares main and branch only after both have run for that width and rep, so whichever engine ran first printed a blank. That was a display bug, not missing identity data. For the quiet run the script (a scratch copy of the deleted `scripts/test-batch-scale.ps1`, not a repo file) prints "main comparison after the pair" on the first line of each pair instead. The counts above come from the second line of each pair.

## Throughput, quiet GPU (final)

### Method

- Main `e89b1d0` and the branch were built in release from their own worktrees. The branch binary is byte-identical to a fresh build of `ff80452`, whose only change since the code commit is docs.
- Protocol as in `results/mmq-quick-timings-2026-11-24.md`:
  - greedy, 128 new tokens per lane;
  - essay is a 26-token ChatML prompt at ctx 1024, matched a 64-token ChatML prompt at ctx 8192;
  - lane counts 1, 2, 4, 8, 9, 11, 12, 16 ran forward, reversed, then forward again, with main and branch alternating within each count;
  - plain single-sequence decode of all 16 lane prompts first, for the plain-decode identity check.
- llama.cpp: `llama-batched-bench -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128 -npl 1,2,4,8,9,11,12,16 -fa on -ngl 99`, S_TG, 3 runs after the Jinference runs.
- `C:\inference-engine\.notes\gpu.lock` was held for every block. Before each run the script waited for under 15% GPU utilization and at most 1,500 MiB used, rechecking every 3 minutes. It waited once, for 3 minutes, after a 1,536 MiB reading.
- A sampler logged utilization and memory every 10 s for the whole bench. Every sample with none of the bench's processes running showed at most 15% utilization and 1,414 MiB, so nothing else used the GPU between runs.
- Rep-to-rep spread was 2.0% or less for every Jinference cell, so no Jinference run was discarded.
- llama.cpp's first 8-lane run stalled to 327.01 tok/s against ~401 in the other two runs (the WDDM stall seen in PR #88). It was discarded and rerun alone on a quiet GPU (688 MiB used): 398.93. The median is 401.14 either way.
- Desktop apps held 680–1,400 MiB of VRAM, against about 390 MiB in PR #89's run. Absolute numbers on every engine are about 3–6% below that run (llama.cpp 16 lanes 715.7 vs 758.1, main 700.8 vs 720.1), so compare the ratios.

### Essay (ctx 1024), total tok/s, medians (reps in order)

| Lanes | main | branch | Δ | branch faster |
|---:|---:|---:|---:|---:|
| 1 | 63.1 (63.1/63.9/63.0) | 62.8 (63.1/62.8/62.8) | −0.5% | 0/3 |
| 2 | 124.7 (123.0/125.1/124.7) | 122.6 (122.6/124.8/122.4) | −1.7% | 0/3 |
| 4 | 243.2 (243.2/243.3/241.4) | 243.7 (243.9/243.1/243.7) | +0.2% | 2/3 |
| 8 | 401.1 (401.1/400.5/401.3) | 401.4 (401.6/401.4/400.3) | +0.1% | 2/3 |
| 9 | 464.0 (463.3/464.2/464.0) | 455.8 (455.8/456.7/454.8) | −1.8% | 0/3 |
| 11 | 531.9 (531.8/533.2/531.9) | 541.9 (541.3/544.8/541.9) | +1.9% | 3/3 |
| 12 | 567.3 (570.2/567.3/565.3) | 582.7 (582.7/586.6/581.7) | +2.7% | 3/3 |
| 16 | 698.8 (698.8/703.0/698.2) | 729.3 (729.3/732.8/727.0) | +4.4% | 3/3 |

### Matched (ctx 8192), total tok/s, against llama.cpp

| Lanes | main | branch | Δ | llama.cpp S_TG | branch / llama | main / llama |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.0 (61.0/61.4/61.0) | 61.0 (60.9/61.2/61.0) | 0.0% | 62.44 (62.55/62.44/62.17) | 0.98 | 0.98 |
| 2 | 119.6 (118.4/119.6/120.4) | 118.5 (118.5/119.0/117.8) | −0.9% | 121.22 (121.10/121.25/121.22) | 0.98 | 0.99 |
| 4 | 236.5 (236.5/236.8/234.1) | 235.4 (233.6/238.3/235.4) | −0.5% | 209.61 (209.31/210.67/209.61) | 1.12 | 1.13 |
| 8 | 396.2 (394.7/396.2/396.2) | 395.4 (395.4/395.9/395.4) | −0.2% | 401.14 (398.93†/401.21/401.14) | 0.99 | 0.99 |
| 9 | 451.4 (451.4/451.9/451.1) | 450.0 (451.7/449.6/450.0) | −0.3% | 421.19 (421.19/421.69/420.40) | 1.07 | 1.07 |
| 11 | 529.6 (530.1/529.6/529.4) | 535.8 (536.3/535.8/534.5) | +1.2% | 505.86 (505.86/506.40/502.39) | 1.06 | 1.05 |
| 12 | 568.1 (568.1/568.8/565.9) | 575.5 (575.5/579.0/573.8) | +1.3% | 556.91 (558.59/556.49/556.91) | 1.03 | 1.02 |
| 16 | 700.8 (699.2/702.1/700.8) | 728.1 (725.2/729.3/728.1) | +3.9% | 715.71 (715.71/713.64/716.24) | 1.02 | 0.98 |

† The rerun that replaced the stalled 327.01.

Plain single sequence (lane 0, `--raw`): essay main 62.6 (62.7/62.6/62.6) vs branch 62.2 (62.2/61.8/62.5); matched main 61.1 (60.7/61.1/61.3) vs branch 60.9 (60.9/61.0/60.9).

- 1–8 lanes and plain decode never reach the mmq. Both builds run identical kernels there, so the ±2% at those widths is noise.
- At 11, 12 and 16 lanes the branch was faster in every pair, in both protocols: +1.2 to +4.4%.
- 16 lanes moves from 0.98× llama.cpp to 1.02×.
- 9 lanes is flat on matched and −1.8% on essay, where the branch was slower in all 3 pairs. The nsys table below shows why.

### `--timings`, 16 matched lanes

`--batch-prompts <16 matched prompts> --max-tokens 128 --ctx-size 8192 --timings`, two runs each, alternating (main, branch, branch, main):

| Run | total tok/s | target verify forward, ms per step | accept / sampling, ms per step | GPU wait share |
|---|---:|---:|---:|---:|
| main | 698.2 / 701.3 | 22.851 / 22.754 | 0.056 / 0.053 | 99.7% |
| branch | 724.4 / 723.8 | 22.020 / 22.041 | 0.059 / 0.056 | 99.7% |

A 16-lane step drops by 0.77 ms, from 22.80 to 22.03 ms. All of it is in the GPU forward; the host side is unchanged.

### nsys, mmq kernels, ms per step

`nsys profile --trace=cuda --cuda-graph-trace=node`, matched prompts, 127 decode steps, run after the timings on the same quiet GPU. Kernel times include any PDL wait at their start.

| Kernel | 16L main | 16L branch | Δ | 9L main | 9L branch | Δ |
|---|---:|---:|---:|---:|---:|---:|
| gate_up | 8.995 | 8.627 | −0.37 | 7.618 | 7.876 | +0.26 |
| down | 6.073 | 5.822 | −0.25 | 5.521 | 5.304 | −0.22 |
| qkv | 2.279 | 2.352 | +0.07 | 1.985 | 2.079 | +0.09 |
| o_proj | 1.730 | 1.521 | −0.21 | 1.477 | 1.343 | −0.13 |
| head | 1.448 | 1.385 | −0.06 | 1.244 | 1.227 | −0.02 |
| sum | 20.53 | 19.71 | −0.82 | 17.85 | 17.83 | −0.02 |

- At 16 lanes every projection but qkv is faster, and the −0.82 ms matches the `--timings` step.
- At 9 lanes, down and o_proj gain but gate_up and qkv lose about as much.
  - Main's clamped duplicate tokens (lanes 9–15 reuse token 8's activations) already cut those kernels' activation traffic, so the 2-group tiles' shared activations save little.
  - Their K split halves (gate_up 10 → 5 warps per group) still costs.
- qkv at 2 groups is slightly slower at both widths. The sweep had it flat, so 1 group for qkv would probably be a small win. It is not changed in this PR.

### Copy-mode A/B (`benchmarks/ab.ps1 -Modes copy -Pairs 4`)

Main as A, branch as B, under the lock, on a quiet GPU, decode tok/s in run order:
- main: 525.6, 527.0, 528.4, 527.3 → median 527.15
- branch: 546.5, 543.5, 541.4, 545.0 → median 544.25

The branch is **+3.2%** and was faster in all 4 pairs. Prompt rates are equal (1,916–1,929). The earlier single copy gate reading of 402.6 vs 485.4 came from the disturbed run and was not a regression.

## Earlier runs (history, not final)


### Early probe (before the official bench, non-final)

These came from 2 alternating reps at matched ctx 8192, on a GPU that was quiet at the time:

| Lanes | main | branch |
|---:|---:|---:|
| 9 | 476.3 / 477.0 | 476.3 / 476.3 |
| 11 | 559.6 / 560.0 | 565.9 / 565.8 |
| 12 | 598.2 / 598.1 | 607.6 / 608.6 |
| 16 | 737.0 / 736.3 | 765.8 / 766.0 |

16 lanes reached 766 tok/s against llama.cpp's 758.05 from PR #89's quiet run. llama.cpp was not run alongside this probe.

### First 3-rep bench (disturbed, non-final)

Protocol as in `results/mmq-quick-timings-2026-11-24.md`:
- greedy, 128 new tokens per lane;
- essay is a 26-token ChatML prompt at ctx 1024, matched a 64-token prompt at ctx 8192;
- lane order forward, reversed, forward, with main and branch alternating.

While this ran, another program on the PC repeatedly held 4.6–5.7 GB of VRAM at up to 100% utilization. The script waited for the GPU to be idle before each run but could not see load that started mid-run. VRAM during the runs was 760–1,400 MiB, against about 390 MiB in PR #89's quiet run. Main's 16-lane matched median came out at 688, against 720–736 in the quiet runs, so all absolute numbers are depressed and noisier. One plain run (35.5 tok/s) was plainly disturbed. Medians:

| Lanes | essay main | essay branch | Δ | matched main | matched branch | Δ | llama.cpp S_TG | branch / llama | main / llama |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.8 | 62.7 | +1.5% | 57.3 | 60.4 | +5.4% | 62.11 | 0.97 | 0.92 |
| 2 | 121.3 | 119.1 | −1.8% | 117.0 | 118.1 | +0.9% | 120.59 | 0.98 | 0.97 |
| 4 | 239.9 | 240.6 | +0.3% | 234.2 | 233.7 | −0.2% | 209.78 | 1.11 | 1.12 |
| 8 | 395.4 | 390.2 | −1.3% | 394.9 | 395.1 | +0.1% | 401.83 | 0.98 | 0.98 |
| 9 | 456.8 | 455.0 | −0.4% | 446.0 | 446.1 | 0.0% | 418.81 | 1.07 | 1.06 |
| 11 | 531.0 | 539.4 | +1.6% | 529.8 | 536.0 | +1.2% | 503.87 | 1.06 | 1.05 |
| 12 | 553.2 | 575.5 | +4.0% | 561.3 | 570.9 | +1.7% | 556.23 | 1.03 | 1.01 |
| 16 | 694.7 | 724.3 | +4.3% | 688.0 | 717.0 | +4.2% | 715.08 | 1.00 | 0.96 |

- 1–8 lanes run identical kernels on both builds, so their ±2–5% is noise.
- At 16 lanes the branch was ahead in all 6 pairs (essay and matched). At 12 lanes it was ahead in all 6 as well.
- At 9 lanes the branch is flat, as in the probe.
- llama.cpp ran after the Jinference runs, under the same disturbed conditions. Its 16-lane figure (715) is below the 758 from PR #89's quiet run.

### Quiet rerun (stopped part way, non-final)

Rep 0 finished at 1–12 lanes before the run was stopped, so there are no 16-lane, llama.cpp, `--timings` or copy A/B numbers from it. VRAM was about 1,000 MiB, so this was not fully quiet either. Single-rep values, main / branch:
- essay: 9L 461.3 / 455.1, 11L 522.6 / 538.6, 12L 553.5 / 574.6;
- matched: 9L 444.0 / 450.9, 11L 530.6 / 528.1, 12L 558.4 / 534.1.

One rep at this noise level does not rank a few percent either way.

## What was learned

- On this GPU, with this weight path, the K-split-within-a-row layout beats llama.cpp's serial-K row tiles by a wide margin. To be faster, larger row tiles have to keep several warps on adjacent K of the same rows.
- Row groups sharing activations through L1 pay off where the grid has blocks to spare: gate_up, and o_proj at I=128. They don't help long-K down, which needs its warps on K.
- Dropping main's K-warp divisor rule is worth about 0.35 ms per step on down alone.
- The measured gain is −0.8 ms per 16-lane step: +3.9–4.4% at 16 lanes, +1.2–2.7% at 11–12, flat to −1.8% at 9, and +3.2% in copy mode. That is less than the investigation's −1.8 to −2.2 ms estimate for fix 3. Stream-K and a cooperative whole-superblock weight load are not done.
- At 9 lanes the 2-group gate_up and qkv tiles cost more than they save. Choosing the group count by token count as well (1 group below 12 tokens) is the next cheap thing to try.
