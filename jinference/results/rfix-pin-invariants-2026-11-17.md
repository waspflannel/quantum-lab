# Review fix A2: pin the decode and verify invariants (2026-11-17)

Item A2 (top-10 #4, risk R3) of `docs/reviews/full-review-2026-11-17.md`.

## What changed

- **One `store_q8`.** `common.cu` now holds the integer-reduction body (`__reduce_max_sync` on the absolute value's bits, `__reduce_add_sync` on the codes) that `rmsnorm_5120` used as `store_rmsnorm_q8`. Every caller uses it: `rmsnorm`, `rmsnorm_5120`, `quantize_q8`, attention's epilogues, the prefill SwiGLU GEMM and the EAGLE/DSpark kernels. Finite absolute F32 values sort by their unsigned bits, and 32 int8 codes sum exactly in F32, so the codes and scales are the ones the float shuffles gave.
- **`__fmaf_rn(x, x, squares)`** in `rmsnorm`, `rmsnorm_5120` and `eagle_input`.
- **Constants as NVRTC `-D` defines** from the Rust ones (`kernel_cache::shared_defines`): `HEAD_DIM`, `PAGE_TOKENS`, `ATTENTION_WARPS`, `MAX_CANDIDATES`, `FEATURE_SLOTS`, `KV_F32`/`KV_F16` (from `CacheType`), `TYPE_Q4_K` (from `GgmlType`), `ROPE_THETA`, and the matvec tile tables (`MATVEC_ROWS_<n>`, `GATE_ROWS_<n>`, `OUTPUT_ROWS_<n>` from `TILE_ROWS`/`OUTPUT_TILE_ROWS`). The `#define`s and literals they replace are gone from the `.cu` files. The options already feed the PTX cache key, so a changed constant names a new cache file.
- **One `MMQ_MIN_TOKENS`** (`gpu/mod.rs`), used by `takes_decode_route` and the model's route, batch and verification checks. One Rust `HEAD_DIM` in `gpu`, one `ROPE_THETA` (`model::kv`) shared by the CPU window shift.
- **Named literals:** `placement.rs` uses `2 * MAX_VERIFY + 1` and `MAX_VERIFY` for 67 and 33, and `--streaming-window` uses `PAGE_TOKENS`. The tree-only 33-entry `parents`/`depths` buffers and the 64-bit ancestor mask are left as they are, since that code will be deleted later.

## PTX check (NVRTC 12.8, compute_120, no GPU)

I compiled every family from origin/main and from this branch with a throwaway probe, then compared the PTX kernel by kernel:

- **mmq and draft modules:** byte-identical.
- **Forward module:** only the `store_q8` callers differ (`rmsnorm`, `quantize_q8`, `gemm_q4_swiglu`, `attention`, `merge_attention`, `attention_window`), and each now uses `redux.sync`. `rmsnorm_5120` and all matvec, qkv, gate/up and `_5120` kernels are byte-identical, so the tile defines reproduce the old instantiations exactly.
- **EAGLE module:** only `gather_features`, `eagle_input` and `markov_step` differ (the same `store_q8` change).
- **`fma.rn.f32` counts are unchanged** in every kernel. NVRTC 12.8 already contracted the squares to FMA. `__fmaf_rn` now pins that contraction rather than changing it.

## Correctness (40/40 layers on GPU in every run)

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | vs recorded plain decode (`.notes/deepseek-eagle/plain-essay-1.out`) | all 18 surviving runs from both binaries identical |
| DSpark slow-html | vs recorded plain decode | 12/12 runs identical |
| Plain essay, plain html (candidate) | vs recorded plain decode | identical |
| Copy chat-essay | candidate vs origin/main binary | identical (6 + 6 runs, one distinct output) |
| Copy document-copy | candidate vs origin/main binary | identical (6 + 6 runs) |

The speculation lines are identical for both binaries: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy essay 173/10517, 1601 passes; copy doc 3008/3617, 150 passes.

## Speed (decode tok/s)

**Quiet GPU** (base essay at 145, as in earlier results). These are interleaved pairs, alternating which binary runs first.

| Workload | Base (origin/main 9e59777) | Candidate | Median change |
|---|---|---|---:|
| DSpark essay | 145.3, 145.6, 145.0 | 145.5, 145.5, 145.2 | 145.3 → 145.5 (+0.1%) |
| DSpark slow-html | 184.1, 183.5, 183.2 | 184.4, 184.0, 184.0 | 183.5 → 184.0 (+0.3%) |
| Copy essay | 51.1, 51.2, 51.2 | 51.3, 51.3, 51.5 | 51.2 → 51.3 (+0.2%) |
| Copy document | 446.0, 445.1, 445.0 | 446.5, 446.3, 446.0 | 445.1 → 446.3 (+0.3%) |

**Per-kernel GPU time** (`profile`, CUPTI, plain decode of `benchmarks/kernels/corpus-ids.json`, 256 steps, 3 alternating pairs, median µs per token):

| Kernel | Base | Candidate | Change |
|---|---:|---:|---:|
| `rmsnorm` (81 launches) | 574.6 | 522.2 | −9.1% |
| `quantize_q8` | 145.7 | 139.8 | −4.1% |
| `attention` | 467.6 | 466.3 | −0.3% |
| `merge_attention` | 449.0 | 444.5 | −1.0% |

The matvec kernels have byte-identical PTX. Their medians moved by +1.5–1.9% between the two binaries, and that spread is the profile noise floor.

An earlier window of 4–7 pairs ran while something intermittently loaded the GPU (VRAM stayed free, but the same binary ranged from 105 to 137 tok/s on essay). Its medians were essay 118.7 → 118.1, HTML 151.2 → 153.3, copy essay 47.5 → 47.4 and copy doc 417.1 → 415.4, all within noise. I used that window for output checks only. The tables above come from the quiet window.

## Method

- RTX 5070 12 GB, holding `C:\inference-engine\.notes\gpu.lock`, one model process at a time. Context 8192, q8_0 KV, temperature 0, `--verbose`. DSpark: block 7, p-min 0.5, `--draft-vocab 32768`, lookup 5. Copy: lookup 5, draft-max 31.
- The harness is `.notes/tree-fix/gate_measure.py`, driven by `.notes/rfix-pin/m.py`, and `.notes/rfix-pin/prof.py` for `profile`. Raw output is in `C:\inference-engine\.notes\rfix-pin\`. Copy-essay runs from the first window share file names with DSpark essay reps 1–3 and overwrote those outputs. Later copy runs used the `bc`/`cc` tags.
- `cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` pass with zero warnings. `tests/flow.rs` and `tests/verification` pass. The doctest step fails on main too, because rustdoc does not get `.cargo/config.toml`'s AVX2/FMA flags.
