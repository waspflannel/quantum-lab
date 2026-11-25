# mmq quick wins and batch `--timings`, 2026-11-24

Ranked fixes 4 (incremental mmq quick wins) and 6 (`--timings` in batch mode) from `results/batch-kernel-investigation-2026-11-24.md` (in the main checkout), measured on Jaden's PC: RTX 5070 12 GB, Windows WDDM, Qwen3-14B Q4_K_M, 40 of 40 layers on the GPU, NVRTC 12.8.

- Base: `origin/main` at `94a6a08` (PR #88 merged), built from a detached worktree into its own target directory.
- Branch: `mmq-quick-timings`, two commits on `94a6a08`.
- llama.cpp: official `b12177` CUDA 13.5 release, the copy PR #88 checked against `results/env-2026-11-06.md`.

## What changed

1. **mmq Q4_K activation scales two groups at a time (`src/gpu/mmq.cu`, fix 4a).** A Q4_K half block covers four 32-wide groups. Their `(scale, sum)` pairs sit next to each other for a given token, so each thread now loads them with one `float4` per token for every two groups. That replaces one `float2` per token for every group, which halves the scale loads. The products and the order of the adds into each sum are unchanged, so the output is bit-identical to main. The cost is registers: 88/90/88 → 104–110 with no cap. The 640-thread `mmq_gate_up` block cannot launch above 102, so all three mmq kernels now carry `__launch_bounds__(640)`. That holds them at 96 registers with 12–36 bytes of spills (NVRTC `--ptxas-options=-v`, sm_120). The 320-thread `qkv`/`o_proj` blocks still fit 2 per SM.
2. **Conflict-free warp tile writes (`src/gpu/mmq.cu`, fix 4c).** `finish_tile` stored each warp's 16×16 tile at `row * 16 + token`, which put lanes 0, 8, 16 and 24 in the same bank (4-way). The slot is now `index ^ (row bit 1) ^ (row bit 2 << 3)`. Each warp's writes land in 32 distinct banks, and the cross-warp reads in `tile_total` stay conflict-free. The investigation suggested a stride of 17, which would still leave 2-way conflicts.
3. **`--timings` in batch mode (`src/cli/batch.rs`, `src/timings.rs`, fix 6).** `--batch-prompts` used to print nothing under `--timings`. It now reports:
   - startup: tokenizer load, GGUF map, kernel loads, weight upload, KV reserve;
   - tokenize and prefill;
   - per-step decode stages: the batch forward counts as "target verify forward", the greedy argmax read or sampling as "accept / sampling";
   - a width table keyed by the active lane count.

   `timings::batch_step` counts a pass without touching the guess-acceptance table that DSpark rounds fill.

## Tried and dropped

**Fix 4b: whole 256-weight superblocks per warp, so a warp reloads the Q4_K header and the Q6_K scales from L1 rather than a different warp loading them.** Probe at matched ctx 8192, 3 reps, medians:

| Lanes | main | 4c only | 4b + 4c | 4a + 4c (this PR) |
|---:|---:|---:|---:|---:|
| 9 | 421.9 | 424.4 | 385.3 | 437.1 |
| 11 | 515.1 | 520.1 | 456.4 | 521.4 |
| 16 | 684.3 | 681.1 | 615.5 | 690.4 |

- 4b was 8–11% slower and changed the greedy text at 9, 11 and 16 lanes, because each warp's partial sum covers different groups.
- `mmq_matvec` went to 104 registers, which drops `o_proj` to one block per SM.
- Dropped. The I=64/128 redesign (fix 3) replaces the unit split anyway.
- 4c alone is flat. It is kept because it is in the measured configuration and costs nothing.

A second probe of main vs 4a + 4c, 5 reps at matched 9/12/16 lanes, gave the branch the higher number in 14 of 15 pairs. Medians: 441.6 → 449.0, 543.8 → 574.7, 685.9 → 695.6. The desktop was busier than in the final run below.

## Gates

`cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` pass with no warnings. The mmq family was compiled separately with NVRTC 12.8 for sm_120 (register counts above), and every run below also compiled it.

## Identity

Greedy text, compared byte for byte with main:

| Check | Result |
|---|---|
| `run.ps1 chat` chat-essay | identical (8,894 chars) |
| `run.ps1 chat` slow-html | identical (8,487 chars) |
| `run.ps1 plain` chat-essay | identical (8,894 chars) |
| `run.ps1 copy` document-copy | identical (14,560 chars) |
| Plain decode, all 16 essay and 16 matched lane prompts | 32 of 32 identical |
| Batch 1, 2, 4, 8 lanes, essay and matched, 3 reps | every lane identical to main and to plain decode |
| Batch 9, 11, 12, 16 lanes, essay and matched, 3 reps | every lane identical to main; vs plain unchanged from main (essay 8/9, 10/11, 10/12, 12/16; matched 5/9, 5/11, 5/12, 6/16) |

The mmq output is unchanged, so 9+ lanes and copy mode still match main exactly. No greedy-stability change was needed.

## Throughput, 3 reps (main vs branch interleaved, alternating order)

The protocol is the same as `results/batch-attn-mmq-2026-11-24.md`:
- greedy, 128 new tokens per lane;
- essay is a 26-token ChatML prompt at `--ctx-size 1024`;
- matched is a 64-token ChatML prompt at `--ctx-size 8192`;
- lane counts ran forward, reversed, then forward again, and main/branch alternated within each count.

llama.cpp: `llama-batched-bench -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128 -npl 1,2,4,8,9,11,12,16 -fa on -ngl 99`, S_TG, 3 runs after the Jinference runs. Values are medians, with reps in order.

The GPU was quiet: 384–390 MiB of VRAM before every run, and the bench waited for under 15% utilization and 3 GB used. A first attempt was thrown away because Unreal Editor started part way through and took ~5 GB, so `new_batch` found no free VRAM. Only that attempt's identity gates (run first, before Unreal) are used above. Spread between reps is under 0.5%.

Plain single sequence (lane 0, `--raw`): essay main 65.3 (65.1/65.4/65.3) vs branch 65.4 (65.4/65.4/65.4); matched main 64.7 (63.6/64.7/64.8) vs branch 64.7 (61.7/64.7/64.7).

### Essay (ctx 1024), total tok/s

| Lanes | main | branch | Δ |
|---:|---:|---:|---:|
| 1 | 66.6 (66.6/66.6/66.6) | 66.6 (66.7/66.6/66.6) | 0.0% |
| 2 | 129.7 (129.6/129.7/129.8) | 129.8 (129.8/129.7/129.8) | +0.1% |
| 4 | 258.0 (258.0/257.1/258.1) | 258.1 (258.3/258.0/258.1) | 0.0% |
| 8 | 420.5 (421.0/419.4/420.5) | 420.0 (420.6/420.0/419.8) | −0.1% |
| 9 | 463.7 (464.7/463.7/463.4) | 488.9 (489.2/488.3/488.9) | +5.4% |
| 11 | 539.5 (540.4/539.5/539.5) | 561.8 (562.5/560.8/561.8) | +4.1% |
| 12 | 574.2 (574.0/574.2/574.3) | 595.5 (595.8/595.5/595.5) | +3.7% |
| 16 | 714.6 (714.8/714.6/713.9) | 736.0 (736.4/735.9/736.0) | +3.0% |

### Matched (ctx 8192), total tok/s, against llama.cpp

| Lanes | main | branch | Δ | llama.cpp S_TG | branch / llama | main / llama |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64.7 (64.7/64.7/64.7) | 64.7 (64.7/64.7/64.7) | 0.0% | 66.16 (66.16/66.11/66.29) | 0.98 | 0.98 |
| 2 | 125.9 (125.9/126.0/125.9) | 125.8 (125.9/125.8/125.8) | −0.1% | 128.55 (127.96/128.55/128.56) | 0.98 | 0.98 |
| 4 | 251.0 (251.1/251.0/250.8) | 251.0 (251.0/251.0/250.9) | 0.0% | 221.38 (221.38/221.47/220.59) | 1.13 | 1.13 |
| 8 | 415.2 (416.4/414.8/415.2) | 415.3 (416.0/414.8/415.3) | 0.0% | 426.03 (426.03/425.63/426.44) | 0.97 | 0.97 |
| 9 | 455.5 (456.1/455.5/455.3) | 477.1 (477.1/476.3/477.2) | +4.7% | 445.56 (445.81/445.53/445.56) | 1.07 | 1.02 |
| 11 | 536.9 (537.4/536.4/536.9) | 558.9 (559.8/558.9/558.7) | +4.1% | 535.56 (535.56/535.70/534.58) | 1.04 | 1.00 |
| 12 | 576.3 (576.2/576.3/576.3) | 597.5 (598.3/596.9/597.5) | +3.7% | 590.24 (590.24/590.47/589.21) | 1.01 | 0.98 |
| 16 | 720.1 (719.9/720.1/720.2) | 735.5 (734.3/735.5/735.6) | +2.1% | 758.05 (758.05/759.24/757.50) | 0.97 | 0.95 |

1–8 lanes never reach the mmq and are flat. Every mmq width gains 2–5%, most at 9 lanes and least at 16. 16 lanes are still 3% behind llama.cpp. That gap is fix 3 (I=64/128 tiles with shared activation staging and Stream-K).

## Hot-path A/B, copy mode (`benchmarks/ab.ps1 -Modes copy -Pairs 4`)

Copy verify passes of 9+ tokens run through the mmq. Decode tok/s:
- main: 546.3, 545.6, 545.3, 545.5 → median 545.55
- branch: 557.0, 556.3, 556.7, 556.4 → median 556.55

Copy is +2.0%, and the branch was faster in every pair. DSpark verify passes have at most 8 tokens, never reach the mmq, and were not re-measured; the chat gates above show the same text.

## `--timings` in batch mode

The branch at 16 matched lanes, `--batch-prompts … --max-tokens 128 --ctx-size 8192 --timings` (per-lane lines omitted):

```
timings on: stages are synced, total tok/s is slightly lower
startup:
  tokenizer load                          99.4 ms
  target GGUF map                          6.6 ms
  kernel load: forward                    19.7 ms
  target weights upload + buffers       2904.9 ms
  kernel load: mmq                         1.1 ms
  KV cache reserve                       116.0 ms
  other                                    0.4 ms
  total to Ready                        3148.1 ms
batch: 16 lanes, prompt 1024 tokens, 1289.0 tok/s
batch: decode 2032 tokens, 738.9 tok/s total
timings (stages synced, tok/s slightly lower):
  chat template + tokenize           0.4 ms
  prefill target                   794.4 ms
  prefill draft                      0.0 ms
  decode: 2750.2 ms wall, 127 passes, 16.00 tokens/pass
    stage                         total ms  % wall  ms/pass  GPU wait
    draft context entries              0.0    0.0%    0.000       0.0
    drafting (DSpark block)            0.0    0.0%    0.000       0.0
    lookup proposal                    0.0    0.0%    0.000       0.0
    target verify forward           2744.9   99.8%   21.614    2739.8
    accept / sampling                  4.7    0.2%    0.037       0.1
    round bookkeeping                  0.0    0.0%    0.000       0.0
    detokenize + print                 0.0    0.0%    0.000       0.0
    other                              0.6    0.0%    0.005       0.0
  verify width  passes  mean verify ms
            16     127          21.614
```

Main with the same flags prints only the two `batch:` lines. Notes:
- A step is 21.6 ms of GPU forward at 16 lanes, and the host side is 0.04 ms.
- The per-step syncs cost nothing measurable: 738.9 tok/s with timings vs 735.5 median without.
- The first step of each lane set includes capturing its CUDA graph, so the first pass of each width runs a little long.
- When lanes finish at different times, the width table shows each lane count's own ms per step.
