# Review fix B8: attention on contiguous KV pages (2026-11-17)

Item B8 (speed table rank 4) of `docs/reviews/full-review-2026-11-17.md`. The idea was to allocate each layer's KV pages from one arena, so attention would stop paying for page misses. The review expected +1–2% on DSpark.

**Result: not adopted. Code unchanged.** The arena is byte-identical and flat: DSpark essay +0.1% and slow-html +0.1%, both inside noise. At 4k and 8k context the profile is flat too. On origin/main the pages are already laid out back to back, so there was no page scattering to remove.

## What was tried (throwaway, kept as `.notes/rfix-kv-contiguous/arena.diff`)

- **Arena.** `GpuCache` held one `CudaSlice<u8>` arena each for K and V instead of one allocation per 16-token page. The page tables pointed into the arenas. Growth moved the cache into a larger arena (doubling, capped at the page limit) and rewrote the tables. Prompt snapshots became one packed `Vec<u8>` per layer. Kernels were unchanged, because they already read through the page tables.
- **Arena without the L2 prefetch pass** (`nopf`). The review said the prefetch "can go" once keys are sequential. Both `prefetch_rows` calls were commented out.

## Why it is flat: the pages were already contiguous

A throwaway probe on origin/main printed the page-table addresses after `reserve_cache`. The run used ctx 8192, q8_0 KV and a 501-page reservation. All 80 tables (40 layers × K/V) had 500 of 500 deltas equal to 34,816 bytes. That is exactly one q8_0 K page (17,408 B) plus one V page. The stream-ordered pool (`cuMemAllocAsync`) hands consecutive small allocations out back to back. Each layer's K pages are therefore one evenly strided region, interleaved only with its V pages. The arena only removes that interleave. #61's "page misses" are per-row DRAM/L2 latency on a 2 KiB-strided head slice, not scattered allocations. Within a page, one KV head's rows are still `width` apart.

## Correctness (40/40 layers on GPU in every run)

Context 8192, q8_0 KV, temperature 0.

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | base vs arena vs nopf, every rep (10 runs) | identical; also identical to plain essay (base and arena) |
| DSpark slow-html | base vs arena vs nopf (10 runs) | identical |
| Plain essay | base vs arena (8 runs) | identical |
| Copy document-copy | base vs arena vs nopf (10 runs) | identical |

The speculation lines were identical for every binary: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy doc 3008/3617, 150 passes.

## Speed (decode tok/s, interleaved, quiet GPU)

The GPU was quiet: 813 MiB used before the runs and no other model process. Base essay ran at 148, above the ~143 gate. Rep 0 was a warm-up and is excluded. Reps 1–3 alternate which binary runs first.

| Workload | Base (origin/main 15fb7f1) | Arena | Median change | Arena without prefetch (reps 2–3) |
|---|---|---|---:|---|
| DSpark essay | 148.3, 148.5, 148.3 | 148.8, 148.4, 148.3 | 148.3 → 148.4 (+0.1%) | 147.0, 146.9 (−0.9%) |
| DSpark slow-html | 187.8, 187.8, 187.6 | 187.9, 187.9, 187.8 | 187.8 → 187.9 (+0.1%) | 186.1, 185.7 (−0.9%) |
| Plain essay | 64.7, 64.6, 64.6 | 64.6, 64.6, 64.6 | 64.6 → 64.6 (0.0%) | 63.9, 63.9 (−1.1%) |
| Copy document | 455.7, 455.5, 455.3 | 455.5, 455.5, 455.3 | 455.5 → 455.5 (0.0%) | 451.8, 451.7 (−0.8%) |

The prefetch pass still pays its way: without it, every workload loses ~1%.

## Long-context profile (plain decode)

`profile` (CUPTI, every graph node) decodes 256 steps after the prompt, with f16 KV and context = prompt + 322. The prompts are `benchmarks/kernels/corpus-ids.json` (35 tokens), tiled to 4,096 and 8,192 tokens. Each cell is the median of 3 alternating pairs (2 at 35 tokens), in µs per token.

| Prompt | Binary | Wall ms/token | `attention` | per launch | `merge_attention` | Attention + merge share of kernel time |
|---:|---|---:|---:|---:|---:|---:|
| 35 | base | 15.13 | 423.7 | 10.6 | 410.0 | 5.3% |
| 35 | arena | 15.07 | 423.4 | 10.6 | 409.6 | 5.3% |
| 4,096 | base | 17.76 | 3,049.7 | 76.2 | 579.2 | 19.5% |
| 4,096 | arena | 17.65 | 3,040.4 | 76.0 | 573.4 | 19.5% |
| 8,192 | base | 20.14 | 5,468.6 | 136.7 | 1,018.9 | 30.2% |
| 8,192 | arena | 20.13 | 5,464.2 | 136.6 | 1,018.9 | 30.2% |

How attention scales:

- **Attention grows linearly with context.** Between 4k and 8k it adds 0.59 µs per context token per decoded token over 40 layers, or 14.8 ns per key per layer. One f16 key plus value across 8 KV heads is 4 KiB, so attention streams K/V at about 280 GB/s. That is under half of the ~600 GB/s read probe, so it remains latency-bound at long context.
- **Plain decode drops from 66 to 56 to 50 tok/s** at 35, 4k and 8k tokens.
- **Attention plus merge goes from 5% to 30% of kernel time.** At 8k, attention plus merge (6.49 ms) costs as much as gate+up (6.49 ms).
- **`merge_attention` grows from 0.58 to 1.02 ms between 4k and 8k,** with 32 splits of 256 keys at 8k. That is a quarter of the attention cost, from a kernel that only combines partials.
- **The arena changes none of this.** Attention is −0.3% at 4k and −0.1% at 8k, and kernel time is within 0.1%. The 4k wall medians differ by 0.6% while kernel time differs by only 17 µs, so that wall gap is host jitter, not attention.

## Method

- RTX 5070 12 GB, Qwen3-14B Q4_K_M, holding `C:\inference-engine\.notes\gpu.lock`, one model process at a time. Settings: context 8192, q8_0 KV, temperature 0, `--verbose`. DSpark: block 7, p-min 0.5, `--draft-vocab 32768`, lookup 5. Copy: lookup 5, draft-max 31.
- Harness: `.notes/tree-fix/gate_measure.py`, driven by `.notes/rfix-kv-contiguous/m.py`. The profiler runs were driven by `prof.py`, and `summary.py` computes the medians. Raw output, the probe's `probe.txt` and the arena diff are in `C:\inference-engine\.notes\rfix-kv-contiguous\`.
- This PR changes no code. `cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` pass with zero warnings, and `scripts/run.ps1 chat` ran once as a smoke test. The arena candidate also passed fmt, check, clippy and release build before it was measured.
- The comment above `prefetch_rows` in `attention.cu` says each 16-key page "is its own allocation". That is still literally true, but the allocations are adjacent. The cost the prefetch hides is per-row latency, not allocation scatter.
