# Kernel fix 2/5: FFN down projection — 2026-11-17

Qwen3-14B Q4_K_M, RTX 5070 12 GB, base `0b54bee` (origin/main, with fix 1). Change: `src/gpu/matvec.cu` only.

## Cause

A down row has 68 weight blocks, and a 256-thread block has 32 thread groups. So groups 0–3 (warp 0) get a third pass while the other 7 warps wait at the reduction barrier. At 5–8 tokens the kernel runs at 114–124 registers, only 2 blocks per SM, so nothing hides that third DRAM round trip. A timing-only probe that dropped those 4 of 68 blocks (6% of the work) cut Q6 down time by 14% (T=5 152 → 130 µs).

## Change

As each tile of two or more rows starts, the threads without a last pass issue `prefetch.global.L2` for the exact weight lines the owners will load in that pass. That way warp 0's third pass hits L2. The loads, dp4a groups, scale arithmetic and F32 reduction order are unchanged, and the prefetch holds no registers.

Measured and rejected along the way:
- `__launch_bounds__(256, 3)`: spills, and slower almost everywhere.
- Spreading the last pass's dots over all warps through shared memory, with the owner still adding them in order: the static shared array shrinks L1, so O and head slowed. Q6 down gained only ~2 µs.
- One prefetch per weight block instead of per slot: spilled the tile array.
- Prefetch on 1-row tiles (1–2 tokens): no gain, and O at T=2 +4 µs.

## Kernel time (cold-L2 microbenchmark, median of 31 launches, layer-0 Q6 / layer-5 Q4 down)

Event-timed in isolation after a 128 MiB L2 flush. Each cell is µs, base → candidate; both runs repeated and stable to ±0.5 µs. Output checksums are bit-identical at every width.

| T | down Q6 | down Q4 | O | head |
| --- | --- | --- | --- | --- |
| 1 | 127.7 → 127.7 | 92.7 → 92.7 | 31.4 → 31.4 | 1040 → 1039 |
| 2 | 131.7 → 131.5 | 98.9 → 98.9 | 33.4 → 33.4 | 1051 → 1051 |
| 4 | 146.1 → 137.9 | 117.4 → 111.2 | 43.7 → 43.7 | 1074 → 1081 |
| 5 | 149.2 → 139.9 | 119.4 → 113.3 | 35.5 → 37.4 | 1053 → 1058 |
| 6 | 154.3 → 144.0 | 127.5 → 123.6 | 39.6 → 39.6 | 1070 → 1072 |
| 8 | 166.6 → 154.3 | 142.0 → 143.9 | 45.6 → 45.7 | 1091 → 1091 |

Per verify pass (20 Q6 + 20 Q4 down, 40 O, 1 head): about −280 µs at T=4, −220 at T=5, −280 at T=6 and −200 at T=8. No nsys run; the microbenchmark isolates the kernel.

## End to end (interleaved base/candidate, 3 pairs, alternating order)

| Workload | base tok/s | candidate tok/s | median |
| --- | --- | --- | --- |
| DSpark chat essay | 138.4, 138.5, 138.7 | 140.1, 140.3, 140.2 | 138.5 → 140.2 (+1.2%) |
| DSpark chat HTML | 167.3, 167.3, 167.3 | 169.3, 169.0, 169.4 | 167.3 → 169.3 (+1.2%) |
| plain essay | 64.1, 64.1, 64.1 | 64.0, 64.1, 64.1 | 64.1 → 64.1 |
| copy | 447.1, 446.9, 447.1 | 446.9, 447.3, 447.4 | 447.1 → 447.3 |

The candidate won every DSpark pair, and the two ranges do not overlap. The DSpark pairs ran on a quiet GPU (1.0–1.4 GB used by other apps). A first DSpark campaign overlapped desktop apps holding 2.5–3.8 GB of VRAM; both binaries fell to ~60/72 tok/s, so it was discarded. Its outputs were still byte-identical.

## Byte-identical

40/40 layers on GPU in every run. Every candidate and base output matched byte for byte within each workload (chat essay, chat HTML, plain essay, copy; 6 runs each). DSpark essay equals plain essay, and DSpark HTML equals plain HTML (candidate). Acceptance was unchanged: essay 1084/1968 in 564 passes, HTML 1680/3050 in 617, copy 3008/3617 in 150.
