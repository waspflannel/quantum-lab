# Kernel fix 5/5 — RMSNorm and Q8 quantization

Qwen3-14B Q4_K_M on RTX 5070 12 GB. The baseline was `origin/main` at `6644a68a4c112fa9a85aab1f91bf331b23b47d27`, including PRs #61, #62 and #64.

At 5120 channels and 2–8 tokens, each of the original 1024 threads keeps its five inputs in registers. The per-thread F32 accumulation and both XOR reductions keep their original order. Shared partials are written once, so the barrier after reading them is redundant. The fused Q8 epilogue uses warp integer reductions for the unsigned bits of finite magnitudes and for the sum of the 32 codes. The original division, rounding and scale stores are preserved.

## End-to-end decode

Three interleaved base/candidate pairs per workload, reversing the second pair. Runs used `scripts/run.ps1` with uncapped greedy replies, context 8192 and Q8_0 K/V. Every model run held the GPU lock and all timed runs placed 40/40 layers and the output head on GPU.

| Workload | Baseline runs (tok/s) | Candidate runs (tok/s) | Baseline → candidate median | Change |
| --- | --- | --- | ---: | ---: |
| DSpark essay | 144.7, 144.9, 144.8 | 145.3, 145.3, 145.2 | 144.8 → 145.3 | +0.35% |
| DSpark HTML | 176.4, 172.9, 173.1 | 177.2, 173.8, 173.9 | 173.1 → 173.9 | +0.46% |
| Plain essay | 54.5, 62.5, 62.5 | 61.4, 62.5, 62.6 | 62.5 → 62.5 | 0.00% |
| Document copy | 442.0, 440.4, 441.3 | 440.6, 441.4, 440.4 | 441.3 → 440.6 | −0.16% |

The first 11 DSpark essay preflight runs reached 85.3–128.7 tok/s. The 12th reached 144.5 after the display went inactive. The first HTML series was affected by a display-state change and included a 105.2 tok/s baseline. The table uses the repeat with three stable pairs, after checking `nvidia-smi` and a 144.2 tok/s baseline essay. One repeat pair crossed another display-state change and was excluded as a pair. Within each qualifying HTML pair the display state was stable and the candidate gained 0.8–0.9 tok/s.

Every reply matched the baseline byte-for-byte, including DSpark versus plain on both essay and HTML and baseline versus candidate on document copy. The comparison removed only the launcher mode banner.

## Kernel timing

A local CUDA event probe used warm 80-launch graphs and interleaved 24 samples per variant. At widths 2–8, baseline medians were 4.419–4.423 µs per launch and candidate medians were 3.203–3.226 µs. Both the F32 normalized outputs and the Q8 codes and scale pairs matched bit-for-bit. The 512-thread alternative retained the F32 tree but was slower than the original (4.516–4.526 µs), so it was dropped.

One DSpark HTML Nsight Systems graph-node trace per build recorded 49,977 target RMSNorm launches across 617 verify passes:

| RMSNorm time per emitted token | Baseline | Candidate |
| --- | ---: | ---: |
| Target inclusive | 196.21 µs | 164.06 µs |
| Target after subtracting earlier kernel overlap | 99.25 µs | 77.46 µs |
| Draft inclusive | 28.89 µs | 25.37 µs |
| Draft after subtracting earlier kernel overlap | 12.75 µs | 9.96 µs |

The traced runs reached 166.9 and 160.7 tok/s. The unchanged target gate/up also took 3.7% longer in the candidate trace. The throughput gate uses the untraced pairs above.

`cargo fmt --check`, `cargo check`, `cargo build --release`, and `cargo clippy -- -D warnings` passed without warnings.
