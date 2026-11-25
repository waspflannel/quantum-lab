# Review fix 12: QKV 5120, exact 7-token draft kernels, packed Markov W2 rows (2026-11-17)

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `89444a3`. Review item B9 (speed ranks 6, 7 and 8) of `docs/reviews/full-review-2026-11-17.md`. Each sub-change is its own commit and each measured a win, so all three are kept.

| Commit | Change |
|---|---|
| (a) `16b7092` | `qkv_5120_4`: QKV over 5120 columns at 3–4 tokens runs the generic `qkv_rows` tile under `__launch_bounds__(160, 5)`. |
| (b) `c1410d3` | `gate_up_5120_7` (2 pairs, 4 blocks/SM) and `down_7` (3 rows, 3 blocks/SM): exact instantiations for the 7-token DSpark block, which ran through the 8-token kernels. |
| (c) `0374fe2` | `markov_bias` in eagle.cu: the Markov bias W2 (33,061 × 256 Q8_0) runs 32 rows per 256-thread block, one eight-thread group per row, in place of one row per 32-thread block. Q8_0 served only W2, so the `_q8` matvec/QKV/gate-up instantiations and matvec.cu's `Q8` template path are deleted. |

Every (row, token) still sums in the same order, so outputs are unchanged by construction. The forward module's PTX is byte-identical before and after deleting the Q8 path, and W2's logits matched the old kernel bit for bit in the probe. Acceptance was the same on every run.

## Microbenchmark (cold L2)

A throwaway probe compiled `common.cu` + `matvec.cu` (+ `eagle.cu`) through NVRTC with candidate kernels appended. It used synthetic weights in the real layouts and shapes: QKV 6144 + 1024 rows × 5120 with Q4_K or Q6_K V, gate/up 2 × 17408 × 5120, down 5120 × 17408 in Q4_K and Q6_K, and W2 33,061 × 256 Q8_0. Each cell is the trimmed mean (middle half) of 61 event-timed launches, each after a 128 MiB L2 flush. Events step in about 2 µs. Each table shows the second of two runs (the first run's earliest baselines were taken before the clocks settled). All variants matched the base output bit for bit.

QKV, µs (regs / blocks per SM). `cap N` is the generic tile under `__launch_bounds__(160, N)`:

| Tokens | V | base | chosen (Count 4, 2 rows, cap 5) | other |
|---|---|---:|---:|---|
| 2 | Q4/Q6 | 41.6 / 44.3 (48r/8b) | — | 1 row cap 6/8, 2 rows cap 6: 41.6–43.9, no gain |
| 3 | Q4/Q6 | 51.9 / 53.9 (120r/3b) | 41.6 / 43.7 (70r/5b) | cap 6: 41.6 / 44.6 |
| 4 | Q4/Q6 | 55.9 / 56.4 | 41.8 / 45.1 | cap 6: 42.9 / 45.7 |
| 5 | Q4/Q6 | 43.9 / 47.6 | — | 4 rows cap 3/4, 2 rows cap 4/5, constant cols: 43.6–51.1, no gain |
| 6 | Q4/Q6 | 47.8 / 49.9 | — | same set: 45.7–55.9, no gain |
| 7 | Q4/Q6 | 53.9 / 55.2 (8-token tile) | — | exact 7, 4 rows cap 3: 51.9 / 53.9 (one event step) |
| 8 | Q4/Q6 | 55.9 / 57.2 | — | same set: 55.9–64.1, no gain |

A copy of `qkv_rows` with the column count a constant (the #64 `_5120` pattern without the hand-written reduction) measured the same as the capped generic tile. A hand-written kernel would only add a second reduction to keep in step.

Exact 7 tokens, µs:

| Projection | base (8-token kernel at 7) | chosen | other |
|---|---:|---:|---|
| gate/up 5120 | 193.7 (96r/4b) | 189.0 (2 pairs, cap 4, 96r/4b) | 1 pair cap 4/5/7: 205–211; 2 pairs cap 5: 221.8 (spills 56 B) |
| down Q4_K | 133.8 (117r/2b) | 129.7 (3 rows, cap 3, 80r/3b) | 2 rows cap 4: 128.0; 2 rows cap 3: 137.7; 4 rows cap 3: 147 (spills); uncapped exact 7: 187–308 (144–188r) |
| down Q6_K | 148.8 | 146.0 | 2 rows cap 4: 150.2 |

Down takes 3 rows/cap 3, which wins for both formats; 2 rows/cap 4 loses on Q6_K. Without a cap the exact 7-token generic kernel balloons to 144–188 registers.

Markov W2, µs: one row per 32-thread block 45.7 (40r) → 8 rows per 64 threads 23.2, 16 per 128 threads 23.2, 32 per 256 threads 23.2 (32r). It ships with 256 threads.

## End to end

The `.notes` harness ran `scripts/run.ps1`'s flags: context 8192, Q8_0 K/V, greedy, uncapped replies. The GPU was quiet: 813 MiB used by other apps, 0% utilization, before and between runs. All 40 layers were on GPU in every run.

Per step, DSpark chat, 3 interleaved pairs each (tok/s, median):

| Step | essay | slow-html | pairs won |
|---|---|---|---|
| base → (a) | 148.4 → 148.8 | 187.8 → 188.2 | 5 of 6, 1 tie |
| (a) → (b) | 148.8 → 149.6 | 188.3 → 188.8 | 6 of 6 |
| (b) → (c) | 149.5 → 150.4 | 188.8 → 189.9 | 6 of 6 |

`--timings` on DSpark essay, two runs per binary (ms per pass):

| Binary | drafting | verify | width 3 | width 4 | width 7 |
|---|---:|---:|---:|---:|---:|
| base | 2.766 / 2.779 | 16.506 / 16.547 | 15.81 | 16.11 | 18.01 |
| (a) | 2.767 / 2.782 | 16.436 / 16.476 | 15.66 | 15.88 | 18.02 |
| (b) | 2.701 / 2.710 | 16.413 / 16.441 | 15.65 | 15.88 | 17.57 |
| (c) | 2.587 / 2.591 | 16.432 / 16.434 | 15.66 | 15.88 | 17.59 |

Each change moves only the stage it targets. (a) cuts verify at widths 3–4 by 0.16–0.23 ms. (b) cuts drafting by 0.065 ms and width-7 verify by 0.44 ms. (c) cuts drafting by 0.12 ms (seven W2 launches per block).

Final gate, base against (c), 3 interleaved pairs, alternating order:

| Workload | base tok/s | candidate tok/s | median |
|---|---|---|---|
| DSpark chat essay | 148.5, 148.2, 148.6 | 150.6, 150.6, 150.4 | 148.5 → 150.6 (+1.4%) |
| DSpark chat HTML (slow-html) | 187.9, 187.8, 187.5 | 190.2, 189.7, 189.7 | 187.8 → 189.7 (+1.0%) |
| plain essay | 64.6, 64.6, 64.6 | 64.7, 64.7, 64.6 | 64.6 → 64.7 |
| copy (document-copy) | 455.1, 455.6, 455.2 | 455.4, 455.4, 455.7 | 455.2 → 455.4 |

The candidate won every DSpark pair, and the ranges do not overlap. The review expected about +1.3% from the three items together.

## Byte-identical

Every base and candidate output matched within each workload: 6 runs each in the final gate, plus every step run. DSpark essay matched plain essay. DSpark HTML matched a candidate plain-decode HTML run. Acceptance was unchanged: essay 1084/1957 in 564 passes, HTML 1712/2798 in 585.

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings.
