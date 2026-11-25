# Batch scale

RTX 5070 12 GB (sm_120), Windows, Qwen3-14B Q4_K_M with every layer on the GPU, `--batch-prompts`.
The goal: total decode tok/s at 8 and 16 lanes in llama.cpp's range, each lane's greedy text still
byte-identical to a plain single-sequence decode at the same `--ctx-size`, and 1-lane decode unchanged.

The code was written without running on a GPU: `cargo fmt`, `cargo check`, `cargo build --release` and
`cargo clippy` pass, and every kernel compiles for sm_120 with NVRTC 12.8 and ptxas (register counts
below). The measurements were made on the PC on 2026-11-17 (`results/rfix-mmq-evidence-2026-11-17.md`),
on `origin/main` at `7cdd905`, where 12 or more lanes take the decode mmq (`results/decode-mmq-2026-11-12.md`).

## Starting point

Ours at 17e7572 (essay prompt in every lane, 128 tokens, `--ctx-size 1024`, 3 alternating reps, medians)
against llama.cpp b12177 `llama-batched-bench -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128 -fa on -ngl 99`:

| Lanes | ours total tok/s | per lane | llama.cpp S_TG |
|---:|---:|---:|---:|
| 1 | 63.4 | 63.4 | 62.58 |
| 2 | 123.7 | 61.9 | 121.17 |
| 4 | 186.3 | 46.6 | 205.67 |
| 8 | 181.1 | 22.6 | 394.80 |
| 16 | failed | | 657.29 |

## Why 8 lanes stalled and 16 failed

Read from the code at 17e7572:

1. **The 8-token matvec was one output row per block.** Every block re-read all 8 tokens' activations
   from L1/L2 and recomputed their per-16 sums with dp4a, once per weight row. At 8 tokens that is
   about 14x more activation traffic than weight traffic per row (cols x 8 bytes against 0.56 x cols),
   and half of all dp4a work went on activation sums that do not depend on the row. The step time went
   from 21.5 ms at 4 lanes to 44 ms at 8 (16.2 ms at 2), a cliff rather than the slow growth llama.cpp
   shows (16 ms at 1 lane, 20 ms at 8). llama.cpp's mmvq gives a block 2 rows from 2 tokens on, and
   switches to the int8 tensor-core mmq above 8.
2. **Attention ran per lane.** Each layer launched RoPE/key store, attention and the split merge once
   per lane: 24 launches per layer at 8 lanes (960 per step), each a tiny grid, serialized in the graph.
3. **16 lanes left the exact path and ran out of KV.** 16 is at least 12, so projections took the
   prefill GEMM, whose sums differ from decode's matvec, so lanes could not match plain decode. And each
   lane allocated the whole `--ctx-size` up front: 16 x 1024 tokens x 160 KiB = 2.5 GiB, more than the
   free VRAM ("7 lanes fit at 2048"), so `new_batch` refused 16 lanes before decoding. That is the empty
   tok/s in the 16-lane row. Neither was a crash.

## What changed

- **Row-tiled matvec (`matvec.cu`).** A block now owns a tile of output rows: 2 rows at 4 tokens, 4 at
  8 and 2 at 16 (gate/up 1, 2 and 1, since its tile also holds each row's up partner), keeping a thread
  at 32 accumulators or fewer. A thread keeps its 16-byte slot of every tile row in registers and loads
  each token's activations and their sums once for the whole tile (`SlotInput`), so activation traffic
  and activation-sum dp4a drop by the tile height. Each (row, token) still sums its blocks in the same
  thread order, the same warp tree and the same warp order, with the same float expression for every
  instantiation, so a lane's arithmetic stays exactly its single-sequence decode. 1-token decode keeps
  one row per block.
- **A 16-token instantiation.** Passes of 9 or more tokens (batch steps of 9-16 lanes, and verification)
  use it instead of repeating the 8-token kernel. Batch steps now always take the matvec route
  (`packed_verification` during capture), so 16 lanes stay exact.
- **One launch per step for RoPE/store, attention and merge.** A batch step passes `lane_tables`, the
  `[row][K, V]` page-table addresses of each row's lane (built once per captured graph), and per-row
  positions. Attention gives row z block z, rebases its query, output, partials and position to that
  row and runs exactly the one-token pass over that lane's cache, so its arithmetic is unchanged. The
  StreamingLLM window kernel takes the same tables. 24 launches per layer at 8 lanes become 3.
- **KV sized to each lane's need.** With `--max-tokens`, a lane allocates its prompt plus the new
  tokens (rounded to a 16-token page) instead of the full context; the page table and the attention
  split still follow `--ctx-size`, so output still matches plain decode at that context. An essay lane
  now takes 25 MiB instead of 160 MiB; 16 matched-protocol lanes (192 tokens each) take 480 MiB.
- `Rows` lost `first` (every pass is now one `Rows`), and `Launch::optional` passes a nullable buffer.

Not done: **batched prefill.** Prefilling all lanes in one pass would change which route short prompts
take (the GEMM at 12+ tokens in total) and so their arithmetic against plain prefill; prefill is not in
the decode metric, so lanes still prefill one at a time.

## Why it should scale

At 8 lanes the weight read (about 8.4 GB per step, 12.5 ms at 672 GB/s) is shared, and the work that
grew with lanes shrinks: activation loads drop 4x, activation-sum dp4a 4x (from half of all dp4a to a
fifth), and attention launches 8x. Estimate, not measured: the 8-lane step falls from 44 ms toward
18-21 ms, about 380-440 total tok/s. At 16 lanes the dp4a work doubles again and should sit near the
weight-read time, about 25 ms per step (about 600-650 tok/s) if it overlaps well.

## Registers (ptxas, sm_120, from NVRTC 12.8)

No Q4_K/Q6_K matvec spills. The Q8_0 (EAGLE3 head) 16-token matvec and QKV spill 20 and 8 bytes;
they run only for an EAGLE3 pass of 9 or more tokens, which lost in next-speed and is off this path.

| Kernel | before (rows/block, regs) | now (rows/block, regs) |
|---|---|---|
| matvec_1 / qkv_1 / gate_up_1 | 1, 48 / 48 / 40 | 1, 40 / 48 / 54 |
| matvec_4 / qkv_4 / gate_up_4 | 1, 64 / 64 / 64 | 2, 118 / 121 / 64 (gate/up 1 row) |
| matvec_8 / qkv_8 / gate_up_8 | 1, 122 / 128 / 80 | 4, 118 / 119 / 119 (gate/up 2 rows) |
| matvec_16 / qkv_16 / gate_up_16 | none | 2, 128 / 122 / 122 (gate/up 1 row) |
| attention | 186 | 188 |

gate_up_1 holds the gate and up slots at once now (54 registers instead of 40) and reads both rows in
one pass over the blocks; check the 1-lane row below for a regression.

## Measurements (2026-11-17)

GPU idle, three reps in alternating lane order, medians. Each lane gets the same sentence with a
different place (Europe, Asia, ...), one token each, so all lanes have the same prompt length but a
lane that read another lane's cache would not match plain. 1-8 lanes run the matvec; 16 lanes run
the decode mmq.

### Plain decode (1-lane regression check)

| Context | before | now |
|---|---:|---:|
| essay, `--ctx-size 1024` | 63-66 | 63.1-63.3 |
| matched, `--ctx-size 8192` | | 66.0-66.1 |

### Essay protocol (26-token prompt per lane, 128 new tokens, `--ctx-size 1024`)

| Lanes | total tok/s | per lane | before (total) | every lane equal to plain |
|---:|---:|---:|---:|---|
| 1 | 67.6 | 67.6 | 63.4 | yes |
| 2 | 134.0 | 67.0 | 123.7 | yes |
| 4 | 246.5 | 61.6 | 186.3 | yes |
| 8 | 419.3 | 52.4 | 181.1 | yes |
| 16 | 703.0 | 43.9 | failed | **NO (12/16)** |

### Matched protocol (64-token prompt per lane, 128 new tokens, `--ctx-size 8192`)

llama.cpp: `llama-batched-bench -m Qwen3-14B-Q4_K_M.gguf -c 8192 -b 2048 -ub 512 -npp 64 -ntg 128
-npl 1,2,4,8,16 -fa on -ngl 99`, S_TG. Ours gives each lane an 8192-token page table but allocates
only its 192 tokens; llama.cpp shares 8192 cells among all lanes.

| Lanes | ours total tok/s | llama.cpp S_TG | ours / llama.cpp | every lane equal to plain |
|---:|---:|---:|---:|---|
| 1 | 66.0 | 66.2 | 1.00 | yes |
| 2 | 130.6 | 128.4 | 1.02 | yes |
| 4 | 241.7 | 221.2 | 1.09 | yes |
| 8 | 408.6 | 425.7 | 0.96 | yes |
| 16 | 674.1 | 747.5 | 0.90 | **NO (6/16)** |

The 16-lane divergences come from the mmq: with every pass on the matvec (throwaway build), 16 lanes
are 16/16 equal on both protocols at 317.7 (essay) and 314.5 (matched) tok/s. Where each lane
diverges is in `results/rfix-mmq-evidence-2026-11-17.md`.

The `JINFERENCE_BATCH_GEMM=1` A/B planned here was not run: the switch is gone, and 12 or more lanes
now take the decode mmq instead of the prefill GEMM.
