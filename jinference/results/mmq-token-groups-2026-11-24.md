# mmq row groups by token count, 2026-11-24

Follow-up to PR #90 (`results/mmq-redesign-2026-11-24.md`). PR #90 left 9 lanes on the essay prompt 1.8% below the pre-#90 main. This change makes the o_proj row-group count depend on the token count: 1 group below 10 tokens, 8 from 10 up.

Measured on Jaden's PC: RTX 5070 12 GB (48 SMs), Windows WDDM, Qwen3-14B Q4_K_M, 40 of 40 layers on the GPU, NVRTC 12.8.

- Base: `origin/main` at `1b88f20` (PR #90 merged), built in release from this worktree before the edit.
- Branch: `mmq-token-groups`, one code commit on `1b88f20`.
- llama.cpp: official `b12177` CUDA 13.5 release, the build used in PRs #88–#90.

## The rule

`src/gpu/mmq.rs` picks the groups per block from the matrix shape, and now from the token count too:

| Projection | Rows × K | Groups at 9 tokens | Groups at 10–16 tokens |
|---|---|---:|---:|
| down | 5120 × 17408 | 1 (20 K warps) | 1 (20 K warps) |
| o_proj | 5120 × 5120 | **1 (10 K warps)**, was 8 | 8 (2 K warps per group) |
| qkv | 7168 × 5120 | 2 | 2 |
| gate_up | 17408 × 5120, gate and up | 2 | 2 |
| head | 151936 × 5120 | 2 | 2 |

- Long K (`cols > rows`) keeps 1 group.
- A matrix whose 128-row grid fits in one wave of SMs (o_proj) takes 8 groups from `WIDE_GROUPS_MIN_TOKENS` = 10 tokens, and 1 group below that. At 1 group it runs the same launch as the pre-#90 main: 320 blocks of 10 warps.
- Everything else takes 2 groups, as in #90.
- 1–8 tokens never reach the mmq (`MMQ_MIN_TOKENS` = 9).

So the only launch that changes is o_proj at exactly 9 tokens. At 10–16 tokens every launch is the same as on main.

## How the rule was found

The #90 write-up blamed gate_up and qkv at 9 lanes, based on nsys kernel times. A throwaway build read the group counts for gate_up, qkv, head and o_proj from an environment variable (not committed). First it was swept with nsys, then end to end in tok/s.

### gate_up and qkv: not the cause

Sweep 1: 3 interleaved reps per config, quiet GPU, total tok/s medians. Configs are groups for (gate_up, qkv, head); o_proj stays at 8.

| Lanes | essay 2,2,2 (#90) | essay 1,1,2 | essay 2,1,2 | matched 2,2,2 (#90) | matched 1,1,2 | matched 2,1,2 |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 452.4 | 451.3 | 452.7 | 447.2 | 446.7 | 453.4 |
| 10 | 495.9 | 492.1 | 496.9 | 489.3 | 486.8 | 490.8 |
| 11 | 538.5 | 532.2 | 539.2 | 530.9 | 525.1 | 531.7 |
| 12 | 575.6 | 568.1 | 578.4 | 556.1 | 561.7 | 571.9 |

- 1 group for gate_up does not help at 9 lanes, and it is slower from 10 up. nsys, 4 interleaved reps, gate_up ms per step, 2 vs 1 group: 9L 7.99 vs 8.03, 10L 8.08 vs 8.20, 12L 8.28 vs 8.70, 16L 8.69 vs 9.31.
- 1 group for qkv was 0.02–0.06 ms faster per kernel at every width in nsys. But the end-to-end gain was small and mixed, and at 9 lanes the next sweep had it slower (479.6 vs 480.8). Not changed.

This sweep's 3rd rep was noisy. Sweeps 2 and 3 ran on a quieter GPU, so their absolute numbers are higher.

### o_proj: the cause

Sweep 3: 9 lanes, 5 interleaved reps, quiet GPU (at most 1,322 MiB VRAM), total tok/s medians. Configs are (gate_up, qkv, head, o_proj). `old` is the pre-#90 main `e89b1d0`.

| Config | essay | matched |
|---|---:|---:|
| old (`e89b1d0`) | 487.4 (488.1/487.3/487.4/487.2/487.5) | 476.0 |
| 2,2,2,8 (#90, main `1b88f20`) | 480.8 (481.2/481.0/480.7/480.1/480.8) | 475.2 |
| **2,2,2,1 (this branch)** | **485.9** (486.0/485.9/486.0/485.3/484.2) | 475.2 |
| 1,1,1,1 | 484.8 | 474.2 |
| 1,1,2,8 | 479.6 | 474.7 |

Sweep 4: where o_proj's 8 groups start to pay. 10–12 lanes, 3 interleaved reps, configs (gate_up, qkv, head, o_proj):

| Lanes | essay o_proj 8 | essay o_proj 1 | essay o_proj 2 | matched o_proj 8 | matched o_proj 1 | matched o_proj 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 526.7 | 526.3 | 521.2 | 520.6 | 521.3 | 516.1 |
| 11 | 571.9 | 565.5 | 560.2 | 564.3 | 565.0 | 559.2 |
| 12 | 614.5 | 603.1 | 598.9 | 606.9 | 608.0 | 600.2 |

- At 9 lanes, 1 o_proj group beats 8 on essay (+1.1%) and ties on matched.
- At 10 lanes they tie.
- At 11–12 lanes, 8 groups win on essay (+1.1%, +1.9%) and are within 0.2% on matched.
- So the threshold is 10. Wherever the data does not favour a change, #90's 8 groups stay.

A sweep run while League of Legends was open (about 1.5 GB of VRAM and 10% of the 3D engine) gave 9-lane runs between 389 and 460 tok/s. It was discarded and rerun after the game closed. The bench's idle check now also refuses to start while League or Unreal is running.

## Gates

`cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` pass with no warnings.

The kernel source is unchanged; the group count is a kernel argument. NVRTC 12.8, `--ptxas-options=-v`, sm_120, on `src/gpu/common.cu` + `mmq.cu`:

| Kernel | Registers | Spill stores / loads | Stack |
|---|---:|---|---:|
| `mmq_gate_up` | 96 | 12 / 24 B | 16 B |
| `mmq_qkv` | 96 | 24 / 48 B | 24 B |
| `mmq_matvec` | 96 | 40 / 40 B | 24 B |

These are the same on main and the branch. ptxas prints each kernel's numbers after its "Compiling entry function" line, and the numbers here follow that order. `results/mmq-redesign-2026-11-24.md` lists the gate_up and matvec spills the other way round, but the totals are the same.

## Throughput (final bench)

### Method

- Main `1b88f20` and the branch were built in release.
- The protocol is the one used in #90:
  - greedy, 128 new tokens per lane;
  - essay is a 26-token ChatML prompt at ctx 1024, matched a 64-token ChatML prompt at ctx 8192;
  - lane counts 1, 4, 8, 9, 10, 11, 12, 14, 16 ran forward, reversed, then forward again, with main and branch alternating within each count;
  - plain single-sequence decode of all 16 lane prompts first, for the identity check.
- llama.cpp: `llama-batched-bench -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128 -npl 1,4,8,9,10,11,12,14,16 -fa on -ngl 99`, S_TG, 3 runs after the Jinference runs.
- GPU conditions:
  - `C:\inference-engine\.notes\gpu.lock` was held for every block.
  - Before each run the script waited for under 15% GPU utilization, at most 2,000 MiB used and no game running.
  - A sampler logged utilization, VRAM and game processes every 10 s for the whole bench, 00:13–00:37. No game ran, and with none of the bench's processes running the GPU showed no load.
  - Rep-to-rep spread was 0.4% or less in every cell except one branch 14-lane matched rep (1.0%).
  - The GPU was faster than in #90's quiet run (desktop VRAM 1,000–1,300 MiB), so absolute numbers are higher on every engine, llama.cpp included.

### Essay (ctx 1024), total tok/s, medians (reps in order)

| Lanes | main `1b88f20` | branch | Δ | branch faster |
|---:|---:|---:|---:|---:|
| 1 | 66.6 (66.6/66.5/66.6) | 66.6 (66.6/66.5/66.6) | 0.0% | 0/3 |
| 4 | 257.8 (258.1/257.7/257.8) | 257.9 (257.9/257.8/258.1) | 0.0% | 2/3 |
| 8 | 420.2 (420.2/419.6/420.3) | 420.0 (420.9/419.7/420.0) | 0.0% | 2/3 |
| **9** | **481.4** (481.8/481.4/481.4) | **486.1** (486.6/486.1/486.1) | **+1.0%** | **3/3** |
| 10 | 527.1 (527.5/525.6/527.1) | 526.9 (527.0/526.9/526.8) | 0.0% | 1/3 |
| 11 | 572.0 (573.0/572.0/571.8) | 572.7 (572.7/571.6/573.0) | +0.1% | 1/3 |
| 12 | 614.8 (614.8/613.7/615.1) | 614.9 (615.5/614.0/614.9) | 0.0% | 2/3 |
| 14 | 691.5 (691.5/690.3/691.5) | 691.2 (691.2/690.8/691.4) | 0.0% | 1/3 |
| 16 | 768.2 (768.2/768.0/768.2) | 768.1 (767.7/768.2/768.1) | 0.0% | 1/3 |

### Matched (ctx 8192), total tok/s, against llama.cpp

| Lanes | main `1b88f20` | branch | Δ | llama.cpp S_TG | branch / llama | main / llama |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64.7 (64.7/64.7/64.7) | 64.7 (64.7/64.7/64.7) | 0.0% | 66.17 (66.24/66.17/66.16) | 0.98 | 0.98 |
| 4 | 251.0 (251.1/250.6/251.0) | 251.0 (251.0/250.8/251.0) | 0.0% | 223.30 (223.31/223.30/223.13) | 1.12 | 1.12 |
| 8 | 415.0 (415.7/414.8/415.0) | 415.3 (415.8/415.3/415.2) | +0.1% | 425.82 (425.89/425.76/425.82) | 0.98 | 0.97 |
| 9 | 475.5 (475.3/476.1/475.5) | 475.5 (475.7/475.5/475.2) | 0.0% | 445.48 (445.61/445.41/445.48) | 1.07 | 1.07 |
| 10 | 521.2 (521.4/520.7/521.2) | 521.1 (521.5/520.7/521.1) | 0.0% | 489.16 (489.51/489.16/488.67) | 1.07 | 1.07 |
| 11 | 564.8 (563.8/564.8/564.9) | 564.7 (564.7/564.8/564.7) | 0.0% | 533.68 (533.68/534.88/533.68) | 1.06 | 1.06 |
| 12 | 606.8 (606.7/607.1/606.8) | 607.0 (607.0/607.2/606.9) | 0.0% | 589.74 (590.12/589.74/588.87) | 1.03 | 1.03 |
| 14 | 686.8 (686.8/686.8/686.4) | 686.5 (680.3/686.5/686.8) | 0.0% | 672.54 (672.54/673.23/671.44) | 1.02 | 1.02 |
| 16 | 763.8 (763.8/763.2/763.8) | 763.3 (763.8/762.4/763.3) | −0.1% | 745.94 (745.94/749.20/745.65) | 1.02 | 1.02 |

Plain single sequence (lane 0, `--raw`): essay main 66.6 (66.6/66.7/66.6) vs branch 66.6 (66.6/66.6/66.7); matched main 64.7 (64.7/64.7/64.6) vs branch 64.7 (64.7/64.7/64.7).

- **9 lanes, essay:** +1.0%, faster in all 3 pairs.
  - Against the pre-#90 main in sweep 3, this recovers 5.1 of #90's 6.6 tok/s regression: 480.8 → 485.9 against 487.4.
  - The rest (about 0.3%) is not in o_proj. 1 group for every projection (484.8) does not recover it either. The other difference from the pre-#90 main is down's 20 K warps (was 17); #90 measured that as a gain at 16 lanes, and it is not a group count.
- **9 lanes, matched:** flat. #90 did not regress it, so there was nothing to fix.
- **10–16 lanes:** both builds launch the same kernels, so the gains from #90 stand: 16 lanes stays at 1.02× llama.cpp.
- **1–8 lanes:** neither build reaches the mmq. Every difference is under 0.1%.

### `--timings`, 16 matched lanes

`--batch-prompts <16 matched prompts> --max-tokens 128 --ctx-size 8192 --timings`, two runs each, alternating (main, branch, branch, main):

| Run | total tok/s | target verify forward, ms per step | accept / sampling, ms per step | GPU wait share |
|---|---:|---:|---:|---:|
| main | 764.8 / 765.5 | 20.866 / 20.860 | 0.048 / 0.036 | 99.7% / 99.8% |
| branch | 765.8 / 764.2 | 20.857 / 20.880 | 0.033 / 0.046 | 99.8% / 99.7% |

At 16 lanes the step is the same, as expected: the launches don't change at 16 tokens.

### nsys, 9 lanes, ms per step

`nsys profile --trace=cuda --cuda-graph-trace=node`, 127 decode steps, run after the timings.

| Kernel | essay main | essay branch | matched main | matched branch |
|---|---:|---:|---:|---:|
| o_proj (`mmq_matvec`, grid main (1, 40) × 512, branch (1, 320) × 320) | 1.620 | 1.440 | 1.263 | 1.406 |
| `rmsnorm_5120` (all norms) | 2.506 | 1.206 | 2.172 | 1.207 |
| gate_up | 7.570 | 7.543 | 7.575 | 7.456 |
| down | 5.103 | 5.117 | 5.082 | 5.066 |
| qkv | 1.984 | 1.986 | 1.977 | 1.976 |
| head | 1.178 | 1.180 | 1.171 | 1.174 |

- Kernel times include PDL waits, and under PDL kernels overlap, so these do not add up to a step.
- The likely reading: the norm after o_proj launches early and waits for o_proj's last blocks. With 8 groups o_proj has only 40 blocks on 48 SMs, so its tail is long, and the norm's measured time grows by 1.0–1.3 ms. With 1 group it has 320 blocks.
- The end-to-end step change is what tok/s shows: −0.20 ms per 9-lane essay step (18.70 → 18.51 ms).
- #90's 9-lane nsys was read the same way and put the loss on gate_up and qkv. That was the misattribution.

### Copy-mode A/B (`benchmarks/ab.ps1 -Modes copy -Pairs 4`)

Main as A, branch as B, under the lock, on a quiet GPU, decode tok/s in run order:
- main: 575.4, 574.5, 575.4, 574.8 → median 575.1
- branch: 575.0, 574.1, 574.3, 575.0 → median 574.65

Copy mode is flat (−0.1%). Only verify passes of exactly 9 tokens change launches. Prompt rates are equal (2,022–2,024).

## Greedy identity

| Check | Result |
|---|---|
| `run.ps1 chat` chat-essay | identical to main (8,894 chars) |
| `run.ps1 chat` slow-html | identical to main (8,487 chars) |
| `run.ps1 plain` chat-essay | identical to main (8,894 chars) |
| `run.ps1 copy` document-copy | identical to main (14,560 chars) |
| Plain decode, all 16 essay and 16 matched lane prompts | 32 of 32 identical to main |
| Batch 1, 4, 8 lanes, essay and matched, 3 reps | every lane identical to main and to plain decode |
| Batch 10, 11, 12, 14, 16 lanes, 3 reps | every lane identical to main (same launches) |
| Batch 9 lanes | essay 5/9 and matched 7/9 lanes identical to main |

9 lanes, lanes that match plain decode (the same in all 3 reps):

| Prompt | main | branch |
|---|---:|---:|
| essay | 5/9 | 8/9 |
| matched | 7/9 | 8/9 |

- At 9 lanes, o_proj sums each row over 10 K warps again instead of 2, so its fp32 sums happen in a different order and near-tied greedy picks can flip.
  - This is the summation order of the pre-#90 main for o_proj.
  - Here the branch matches plain decode on more lanes than main does.
- The texts stay coherent. Where a lane differs from main, the two agree for the first 317–511 characters (essay lanes 1, 2, 5, 6) and 105–571 characters (matched lanes 1, 3), then continue with different but fluent sentences.
- At 10–16 lanes nothing is reordered.

## Conclusion

- **9 lanes is fixed on essay:** +1.0% against main, faster in all 3 pairs. That recovers about 78% of #90's regression against the pre-#90 main. 9 lanes matched stays flat.
- **The 11–16 lane gains from #90 are kept:** the launches at 10–16 tokens are unchanged, and both builds measure the same within 0.1%.
- **The cause was o_proj, not gate_up or qkv.** Its 8-group tile leaves only 40 blocks, which costs at 9 tokens. 1 group for gate_up or qkv did not help at 9 lanes.
- The remaining ~0.3% gap to the pre-#90 main at 9 lanes on essay is not a group count. It is probably down's 20 K warps, which #90 took because they win at 16 lanes, and it is not addressed here.
