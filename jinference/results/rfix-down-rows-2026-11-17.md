# Review fix 8: down projection rows-per-width table — 2026-11-17

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `06c8ce1`. Review item B7 (speed rank 2) of `docs/reviews/full-review-2026-11-17.md`. Changes: `src/gpu/matvec.cu` and `src/gpu/matvec.rs`.

## Change

The FFN down projection (5120 × 17408) gets its own kernels at 3–6 tokens: `down_4` with 2 rows per block, `down_5` and `down_6` with 3, all with `__launch_bounds__(256, 3)`. The table is `DOWN_TILE_ROWS` in `matvec.rs`. Widths 1, 2, 7 and 8 keep the generic `matvec` tile. Each (row, token) still sums its blocks through the same `tile_dots` and `block_total` order, so output is unchanged.

Q4_K and Q6_K were swept separately. Both picked the same rows at every width, so one table serves both.

## Microbenchmark sweep

A throwaway probe compiled `common.cu` + `matvec.cu` through NVRTC with each candidate table as `-D` defines. It used synthetic weights with the real down shape and layout (Q4_K 144-byte blocks, Q6_K planes) and finite scales. Each cell is the trimmed mean (middle half) of 61 CUDA-event-timed launches, each after a 128 MiB L2 flush. The event timer steps in about 2 µs. Every variant's output floats matched the base bit for bit at every width. All of the chosen kernels used zero local memory.

µs per launch, tokens 1–8 (widths 3 and 7 run the 4- and 8-token instantiations):

| Variant | Type | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | regs / blocks per SM at 4, 5, 6, 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base (rows 2/4/4/4) | Q4 | 91.6 | 96.9 | 105.4 | 111.2 | 111.2 | 119.4 | 132.6 | 138.8 | 116/2, 118/2, 118/2, 117/2 |
| | Q6 | 126.9 | 129.4 | 131.7 | 137.9 | 139.2 | 142.7 | 148.1 | 152.2 | |
| 1 row | Q4 | 90.8 | 96.9 | 107.2 | 117.1 | 139.9 | 264.9 | 223.9 | 252.6 | 64/4, 64/4, 120/2, 80/3 |
| | Q6 | 125.6 | 129.5 | 133.8 | 146.0 | 160.4 | 266.9 | 225.9 | 242.3 | |
| 2 rows | Q4 | 92.7 | 92.8 | 105.1 | 111.2 | 129.7 | 152.9 | 173.9 | 189.1 | 116/2, 118/2, 118/2, 126/2 |
| | Q6 | 125.6 | 127.6 | 131.7 | 137.9 | 150.2 | 164.5 | 182.9 | 195.2 | |
| 3 rows | Q4 | 91.3 | 102.9 | 98.9 | 107.1 | 113.3 | 125.6 | 139.9 | 148.1 | 124/2, 110/2, 115/2, 124/2 |
| | Q6 | 127.4 | 129.6 | 131.7 | 135.8 | 139.9 | 146.0 | 154.3 | 164.5 | |
| 4 rows | Q4 | 91.7 | 96.9 | 100.4 | 105.1 | 111.2 | 119.4 | 132.0 | 138.6 | 112/2, 118/2, 118/2, 117/2 |
| | Q6 | 127.2 | 129.3 | 132.0 | 135.7 | 139.2 | 142.0 | 148.1 | 152.2 | |
| 2 rows, 3 blocks/SM | Q4 | | | 95.7 | 101.0 | 114.1 | 125.6 | 138.4 | 150.2 | 72/3 at all |
| | Q6 | | | 131.7 | 133.8 | 137.9 | 144.0 | 152.4 | 162.4 | |
| 2 rows, 4 blocks/SM | Q4 | | | 97.7 | 103.8 | 111.2 | 117.4 | 132.1 | 144.0 | 56/4, 56/4, 56/4, 64/4 |
| | Q6 | | | 131.1 | 133.8 | 137.9 | 142.0 | 149.9 | 155.6 | |
| 3 rows, 3 blocks/SM | Q4 | | | 99.2 | 104.3 | 111.2 | 117.1 | 130.4 | 141.8 | 72/3, 72/3, 72/3, 80/3 |
| | Q6 | | | 131.7 | 133.8 | 137.9 | 141.8 | 149.4 | 157.9 | |
| 3 rows, 4 blocks/SM | Q4 | | | 104.2 | 111.2 | 117.9 | 126.3 | 132.2 | 139.9 | 64/4 at 4–6 |
| | Q6 | | | 134.7 | 138.9 | 144.1 | 151.0 | 148.2 | 152.2 | |
| 4 rows, 3 blocks/SM | Q4 | | | 104.7 | 110.5 | 117.9 | 128.7 | 153.5 | 166.1 | 80/3 at all |
| | Q6 | | | 135.1 | 137.8 | 143.9 | 149.6 | 158.3 | 165.6 | |

Rows alone do not lower registers in the generic kernel: its three-pass K loop holds it at 110–126 registers whatever the tile. That is why the 2-row tiles #65 measured for O (no K loop) did not carry over without a register cap. The cap wins at 3–4 tokens with 2 rows and slightly at 5–6 with 3 rows. At 7–8 tokens every capped tile lost to the base.

Chosen table against base, two repeats each (µs):

| Tokens | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| Q4 | 105.4 → 95.3 | 111.2 → 101.0 | 111.2 → 111.0 | 119.3 → 117.6 | unchanged | unchanged |
| Q6 | 131.7 → 131.5 | 137.9 → 133.8 | 139.3 → 137.8 | 142.5 → 141.1 | unchanged | unchanged |

## End to end (interleaved base/candidate, 3 pairs, alternating order)

`scripts/run.ps1` flags through the `.notes` harness: context 8192, Q8_0 K/V, greedy, uncapped replies. GPU quiet: 768–839 MiB used by other apps, 0% utilization. All 40 layers and the head were on GPU in every run.

| Workload | base tok/s | candidate tok/s | median |
|---|---|---|---|
| DSpark chat essay | 147.4, 146.8, 146.7 | 148.1, 147.7, 147.9 | 146.8 → 147.9 (+0.7%) |
| DSpark chat HTML (slow-html) | 186.4, 186.3, 186.1 | 187.2, 187.0, 186.8 | 186.3 → 187.0 (+0.4%) |
| plain essay | 64.5, 64.4, 64.4 | 64.5, 64.4, 64.4 | 64.4 → 64.4 |
| copy (document-copy) | 449.9, 449.7, 449.6 | 449.7, 450.0, 449.7 | 449.7 → 449.7 |

The candidate won all six DSpark pairs, and the ranges do not overlap. The review expected +1–1.5%. The kernel only changes 3–6-token passes, and on the essay those are 352 of 564 passes, most of the gain coming from widths 3–4 (218 passes).

`--timings` on DSpark essay, two runs per binary, target verify ms per pass by width:

| Width (passes) | 2 (102) | 3 (122) | 4 (96) | 5 (78) | 6 (56) | 7 (39) | 8 (71) | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 15.69 | 16.09 | 16.75 | 16.46 | 16.88 | 18.18 | 19.04 | 16.774 |
| candidate | 15.69 | 15.88 | 16.19 | 16.44 | 16.81 | 18.22 | 19.07 | 16.630 |

## Byte-identical

Every base and candidate output matched within each workload (6 runs each, plus 4 `--timings` runs on essay). DSpark essay matched plain essay, and DSpark HTML matched a candidate plain-decode HTML run. Acceptance was unchanged: essay 1084/1957 in 564 passes, HTML 1712/2798 in 585, copy 3008/3617 in 150.

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings.
