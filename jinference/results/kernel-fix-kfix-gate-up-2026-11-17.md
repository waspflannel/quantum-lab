# Kernel fix 3/5: FFN gate/up projection — 2026-11-17

Qwen3-14B Q4_K_M on RTX 5070 12 GB. Baseline was `origin/main` at `6a9bfa25fbfa6189719d646d27c6994a108397c9`, including fixes 1 and 2.

A 5120-column gate or up row has exactly 20 Q4_K blocks and 20 eight-thread groups, so every group does one pass. The specialization keeps one gate/up pair per block at 3–4 tokens and two pairs at 5–8. Each thread computes its original dp4a slot and scales, then hands off its warp partials. One output thread sums each projection's five warps in the original order and applies the same SwiGLU. A single barrier covers both projections.

## End-to-end decode

Three interleaved pairs per workload in base/candidate, candidate/base, base/candidate order. Runs used `scripts/run.ps1` with uncapped greedy replies, context 8192, and Q8_0 K/V. All 40 layers and the output head were on GPU. Idle VRAM was checked with `nvidia-smi` before DSpark measurement.

| Workload | Baseline runs (tok/s) | Candidate runs (tok/s) | Median (tok/s) | Change |
| --- | --- | --- | ---: | ---: |
| DSpark chat essay | 139.8, 140.0, 139.8 | 143.3, 143.2, 143.4 | 139.8 → 143.3 | +2.50% |
| DSpark chat HTML | 163.1, 168.9, 168.6 | 175.2, 175.1, 175.5 | 168.6 → 175.2 | +3.91% |
| Plain essay | 63.8, 63.5, 63.8 | 63.8, 63.7, 63.4 | 63.8 → 63.7 | −0.16% |
| Document copy | 445.5, 445.7, 438.7 | 445.5, 445.9, 445.7 | 445.5 → 445.7 | +0.04% |

Every reply within each workload matched the pre-change binary byte-for-byte. DSpark also matched plain decode for both essay and HTML on both binaries. The comparison stripped only the run script's mode banner.

## Gate/up kernel

The CUDA driver reported 6 → 7 resident blocks per SM for 3–4 tokens (64 → 55 registers/thread) and 3 → 4 for 5–8 (116–117 → 92–96 registers/thread). All variants had zero local memory and ptxas reported zero spills.

With real layer-0 weights and a 128 MiB L2 flush before each launch, median CUDA event time over 41 launches was:

| Verify tokens | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (µs) | 172.7 | 174.7 | 187.0 | 199.1 | 221.8 | 230.0 |
| Candidate (µs) | 170.7 | 172.7 | 174.6 | 182.8 | 195.2 | 201.3 |

Every isolated output float matched bit-for-bit. In one Nsight Systems DSpark essay pair with CUDA graph-node tracing, target gate/up went from 2.731 to 2.617 ms per emitted token inclusive, and from 2.672 to 2.556 ms after subtracting overlap with earlier kernels. Mean inclusive time at widths 3–8 was 186.2 → 192.7, 192.0 → 190.7, 184.1 → 180.0, 209.9 → 180.8, 239.6 → 201.6, and 240.1 → 208.9 µs per launch, respectively.

`cargo fmt --check`, `cargo check`, `cargo build --release`, and `cargo clippy -- -D warnings` passed without warnings.
