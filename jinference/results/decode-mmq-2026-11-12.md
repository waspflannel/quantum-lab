# Decode mmq

RTX 5070 12 GB (sm_120), Windows, Qwen3-14B Q4_K_M with every layer on the GPU, `--batch-prompts`.
The goal: 16-lane batched decode near llama.cpp's ~744 matched tok/s, each lane's greedy text equal
to plain single-sequence decode at the same `--ctx-size`, 1- and 8-lane decode unchanged.

The fast-epilogue rewrite (branch `mmq-fast-epilogue`) was written without running on a GPU.
`cargo fmt`, `cargo check`, `cargo build --release` and `cargo clippy` pass, and every kernel compiles
for sm_120 with NVRTC 12.8 and ptxas (numbers below). Measured on the PC on 2026-11-17
(`results/rfix-mmq-evidence-2026-11-17.md`).

## History

- `origin/main` at 93eca25: 16 lanes 301 matched / 298.5 essay tok/s on the 16-token matvec, slower
  than 8 lanes (389 / 394); llama.cpp 745. PR #23 (L1 tiles) and PR #24 (shared-memory activations)
  reached at best 316.5 / 328.1.
- PR #25 (bc072e1) routed exact passes of 12+ tokens to an int8 tensor-core mmq whose float epilogue
  replayed the 1-token matvec's per-slot values, shuffle tree and warp order, so every lane was bit
  identical to plain decode. Measured 2026-11-12 (`-Reps 3 -SkipBuild -SkipGemm`): 16/16 equal, but
  16 lanes ran 388.1 matched / 386.2 essay, flat with the 8-lane matvec's 390.1 / 394.8, against
  llama's 744.4. Steps/s halved from 8 to 16 lanes (48.8 to 24.3; llama 53.2 to 46.5): about 219 GB/s
  of weights, against 439 GB/s at 8 lanes.

| Lanes | ours (matched) | per lane | llama S_TG | ours/llama |
|---:|---:|---:|---:|---:|
| 1 | 65.2 | 65.2 | 66.1 | 0.99 |
| 2 | 127.9 | 64.0 | 128.2 | 1.00 |
| 4 | 233.1 | 58.3 | 220.6 | 1.06 |
| 8 | 390.1 | 48.8 | 425.2 | 0.92 |
| 16 | 388.1 | 24.3 | 744.4 | 0.52 |

## Why #25's mmq stalled

The replay forced its shape. Each warp walked 16 "leaves" (one slot of one block each: 16 rows x 16
code bytes) in the matvec's tree order, `#pragma unroll 1`, with a local-memory stack between leaves.
Every leaf loaded its weights, MMA'd and ran the per-slot float expression before the next leaf's
loads could issue, so a warp had one 512-byte leaf of weights in flight at a time behind a long
dependent chain. It also decoded Q4_K's 6-bit scales per slot, ran a third MMA (against ones) for the
16-input activation sums, and converted every partial with two scales per 32 inputs.

## What changed (`mmq.cu`, `mmq_shape` in `on_gpu.rs`)

**Epilogue.** After llama.cpp's mmq (MIT): one integer MMA per scale group, then fp32 accumulation in
whatever order is fastest. Per (row, token, group of 32 inputs):

- Q4_K: `sum += (dx * d * scale) * dot - (dmin * min) * sx`, with `dx` and `sx` the token group's scale
  and scaled sum that RMSNorm/attention/`quantize` already store (`store_q8`'s `(scale, scale * sum)`
  pair, the same as llama's q8_1 `ds`). One k32 MMA per group; the ones-MMA for activation sums is
  gone. `dot` converts with `exact_float` (|dot| <= 32 x 15 x 127). The four 6-bit scales and mins of
  half a block unpack four at a time from the header words.
- Q6_K: codes become signed int8 (-32..31) in registers (`q6_signed`), so the `-32 * sum` correction is
  gone; each 16-input part is a k16 MMA, the two parts' dots combine with their int8 scales as one
  integer (|.| < 2^24, exact `__int2float_rn`), then `sum += (dx * d) * that`.

Each warp's 8 accumulators go straight into its 16 x 16 tile; at the end the block's warps on a tile
add their tiles in shared memory, in plain warp order. No `thread_partial`/`warp_tile` tree, no
`join_warps` order, no local stack, no token-scale staging (`dx`/`sx` come through L1, which every
block on the SM shares).

**Shape and prefetch.** A warp owns 16 rows x 16 tokens over an even share of the row's 256-weight
blocks; `mmq_shape` gives a row tile the most warps, at most 20 per block, that divide the blocks
evenly with at least two each (Qwen3-14B: 10 warps of 2 blocks at 5120 inputs, 17 of 4 at 17408;
gate/up 2 x 10). The unit of work is half a Q4_K block (64 code bytes and the header per row) or a
quarter of a Q6_K block (two 32-input groups); while one unit is multiplied the next one's weights
load into registers, so each warp keeps two units of weight reads in flight instead of one leaf.
Q4_K codes load as 8-byte pieces: lane c's bytes 8c..8c+7 of a 32-byte chunk feed k 4c..4c+3 and
16+4c..16+4c+3 of the k32 MMA, and the activations load with the same permutation, so a quad reads
whole 32-byte sectors. Header and Q6_K scale/d words load once per quad lane and are shared by
shuffle, which keeps the prefetch stage at 10 registers per unit.

**Memory.** Shared memory is only the warps' tiles: 1 KB per warp (10 KB at 5120 inputs, 17 KB at
down, 20 KB gate/up), under the default 48 KB, so the 99 KB opt-in attribute is gone.

**Routing is unchanged.** `route()` still sends exact passes of 12+ tokens with Q4_K/Q6_K weights to
the mmq, and batch steps still capture with `packed_verification` on, so default 16-lane decode and
the lane measurement below ran the new kernel. 1-11 lanes stay on the matvec (untouched;
registers below). CUDA graph capture is unchanged: same kernels, same arguments, dynamic shared size
still passed per launch.

## Registers (ptxas, sm_120, NVRTC 12.8)

| Kernel | #25 | now | Spills | Local stack | Resident at Qwen3-14B shapes |
|---|---:|---:|---|---|---|
| `mmq_qkv` | 94 | 90 | 0/0 | 0 (was 160 B) | 2 x 320 threads (20 warps) |
| `mmq_gate_up` | 90 | 88 | 0/0 | 0 | 1 x 640 threads (20 warps) |
| `mmq_matvec` | 90 | 88 | 0/0 | 0 | 2 x 320 (attn output, head); 1 x 544 at down (17 warps) |

The kernels have no register cap: ptxas picks 88-90 on its own, under the 102 that a 640-thread block
needs. With `__maxnreg__(96)` or `__launch_bounds__(640)` ptxas hoists more loads and spills 8-16
bytes, so the cap is dropped (the comment on `mmq_matvec` says so). Occupancy stays 17-20 of 48 warps
per SM; the gain is in flight per warp: two prefetched units (2 x 16 rows x 80 bytes for Q4_K) plus
the current unit's activation loads, instead of one 512-byte leaf behind a serial chain.

The 1-8 token matvec tiles did not change (matvec.cu only had a comment reworded): `matvec_1` 40,
`matvec_2` 48, `matvec_4` 118, `matvec_8` 114, `qkv_1` 48, `qkv_8` 119, `gate_up_1` 54, `gate_up_8`
119, no spills, the same as #25.

## Greedy equality without bit-identity

Plain decode (1 lane) still runs the matvec; a 16-lane step now sums each (row, token) as
`sum_g dx * d * scale * dot - dmin * min * sx` in fp32 in its own order, so a lane's logits may differ
from plain decode's in the last bits. Greedy tokens only change if the top two logits sit within
that rounding distance. The script's per-lane equal check is the bar: any divergence is a
failure, and the first fix would be accumulating each block in its own fp32 partial before adding it
(shorter sums), not going back to the replay. Verification passes of 12+ tokens also take this
kernel; their logits are likewise close to, not identical with, decode's.

## Expected speed (estimate, not measured)

At 16 lanes the step reads ~9 GB of weights once; at 85% of 672 GB/s that is ~15.7 ms, plus ~2-3 ms
of epilogue arithmetic per step spread across the SMs (overlapping the reads) and the non-projection
kernels the 8-lane step also pays. If the mmq streams weights as well as the 8-lane matvec does
(~440 GB/s effective), 16 lanes land near 45 steps/s, ~720 tok/s; llama's 744.4 is 46.5 steps/s.
Remaining gap, if any: the activation and token-scale loads go through L1 per warp rather than
being staged once per block (llama stages a 128-row tile's activations in shared memory), and
occupancy is 17-20 warps. The next levers would be a shared-memory activation stage shared by more
rows per block, then a deeper (cp.async) weight pipeline.

## Results (2026-11-17, `results/rfix-mmq-evidence-2026-11-17.md`)

Three reps in alternating lane order, medians; llama.cpp b12177 `llama-batched-bench`, S_TG.

| Lanes | matched ours | per lane | llama S_TG | ours/llama | essay ours | equal (matched/essay) |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 66.0 (was 65.2) | 66.0 | 66.2 (was 66.1) | 1.00 | 67.6 (was 67.2) | 1/1, 1/1 |
| 8 | 408.6 (was 390.1) | 51.1 | 425.7 (was 425.2) | 0.96 | 419.3 (was 394.8) | 8/8, 8/8 |
| 16 | 674.1 (was 388.1) | 42.1 | 747.5 (was 744.4) | 0.90 | 703.0 (was 386.2) | **6/16, 12/16** |

16 lanes are 1.7-1.8x faster than #25's replay and reach 90% of llama.cpp, but **fail the equality
check**: 10 of 16 matched lanes and 4 of 16 essay lanes diverge from plain decode 18-126 tokens in,
the same lanes in every rep. With every pass on the matvec instead (throwaway build), 16 lanes are
16/16 equal at 314.5 / 317.7 tok/s. Copy mode verifies through the same kernel: document copy equals
plain decode (423.6 tok/s, 216.4 on the matvec), but copy on the essay diverges about 218 tokens in.
