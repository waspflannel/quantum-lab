# Kernel fix 4/5: Attention output projection

Qwen3-14B Q4_K_M on RTX 5070 12 GB. Baseline was `origin/main` at `6644a68a4c112fa9a85aab1f91bf331b23b47d27`, including PRs #61, #62, and #64.

Each Q4_K O row has 20 weight blocks. The existing 160-thread launch already assigns one block to each eight-thread group, so there is no extra K pass. The specialization gives each block two complete output rows at widths 2, 3, and 8, and four at widths 4–7. It reuses the original dp4a groups and scaling, performs the same warp shuffles and ordered sum of five partials, then adds the result to the residual. Both tile sizes divide the 5120 output rows.

## End-to-end decode

Baseline/candidate, candidate/baseline, then baseline/candidate for each workload. Both release binaries used `scripts/run.ps1`, uncapped greedy replies, context 8192, and Q8_0 K/V. Every run held the GPU lock. `nvidia-smi` was checked before DSpark, and pairs were retried if either run fell below 137 tok/s for essay or 166 tok/s for HTML. With Jinference stopped, GPU utilization reached 41% before one plain run and 26% before one copy run.

| Workload | Baseline (tok/s) | Candidate (tok/s) | Median (tok/s) | Change |
| --- | --- | --- | ---: | ---: |
| DSpark chat essay | 140.5, 138.8, 138.3 | 140.6, 137.9, 138.2 | 138.8 → 138.2 | −0.43% |
| DSpark chat HTML | 171.5, 172.1, 172.1, 166.1 | 173.5, 173.5, 171.8, 172.1 | 171.8 → 172.8 | +0.58% |
| Plain essay | 61.1, 53.7, 54.3 | 51.9, 54.4, 57.2 | 54.3 → 54.4 | +0.18% |
| Document copy | 418.1, 322.7, 308.3 | 418.1, 318.0, 335.4 | 322.7 → 335.4 | +3.94% |

The first three qualifying HTML pairs gave 172.1 → 173.5 tok/s with overlapping ranges. The follow-up added one qualifying pair before throughput fell as low as 99.8 tok/s, despite full GPU placement. Eight initial HTML pairs and three follow-up pairs fell below the threshold and were excluded as pairs. The pooled HTML gain was smaller than the spread across qualifying pairs. These contended runs left the DSpark speed gate inconclusive. The PR was merged (0eed5a4) anyway; a later quiet-GPU A/B settled it in its favor: DSpark essay 145.3 → 146.8 tok/s (+1.0%) and HTML 184.7 → 186.1 (+0.8%), with every one of five pairs per workload faster (`results/rfix-settle-65-2026-11-17.md`).

Every timed run placed 40/40 layers and the output head on GPU. All candidate replies matched the pre-change replies, and DSpark matched plain decode on both essay and HTML on both builds. Only the launcher mode banner was stripped for the byte comparison. The checks ran without warnings (`cargo fmt --check`, `cargo check`, `cargo build --release`, and `cargo clippy -- -D warnings`).

## Kernel timing

The manual probe used real layer-0 O weights and identical synthetic activations and residuals for both kernels. CUDA events timed 41 launches per variant after a 128 MiB L2 flush before each launch. Every output float matched bit-for-bit. The 14.75 MB of packed weights alone take 24.4 µs at the profile's 604 GB/s sustained-read reference. Work per launch is 52.43 million dot-product operations per verify token.

| Verify width | Registers/thread, base → candidate | Cold-L2 min / median / p95 (µs), base → candidate |
| ---: | ---: | --- |
| 2 | 48 → 52 | 32.06 / 40.26 / 40.45 → 30.40 / 32.10 / 34.18 |
| 3 | 116 → 56 | 50.37 / 51.17 / 52.58 → 31.94 / 33.89 / 34.53 |
| 4 | 116 → 96 | 52.32 / 54.40 / 54.62 → 34.11 / 36.19 / 38.24 |
| 5 | 118 → 96 | 46.34 / 48.48 / 49.31 → 34.56 / 40.29 / 42.37 |
| 6 | 118 → 96 | 48.45 / 50.50 / 52.54 → 40.29 / 42.34 / 44.38 |
| 7 | 117 → 96 | 52.54 / 54.46 / 54.98 → 42.34 / 46.40 / 48.42 |
| 8 | 117 → 72 | 53.15 / 56.38 / 56.70 → 46.34 / 48.51 / 50.53 |

One, five, and eight rows per block were also probed. Five rows traded occupancy for reuse at wider widths and was close at width 8. Two rows at that width kept five resident blocks per SM instead of three with the five-row tile, with similar event time. The selected variants used zero local memory.

One Nsight Systems HTML pair captured all 24,680 target O launches per build. Inclusive O time was 458.42 → 537.08 µs per emitted token. After subtracting overlap with earlier kernels, the figures were 441.18 → 512.16 µs. At width 8, which accounted for 306 of 617 passes, mean inclusive O time was 45.51 → 56.49 µs per launch. The trace pair ran at 139.5 → 116.7 tok/s and unchanged gate/up, down, and QKV kernels also took 16–22% longer in the candidate trace. The pair could not isolate the in-graph effect of O.
