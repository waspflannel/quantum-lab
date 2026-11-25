# Review fix 15: kernel tidy (2026-11-17)

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `3cc6b60`. Review item E18 of `docs/reviews/full-review-2026-11-17.md` (the GPU rows of the section 2 standards table).

## What changed

| Review row | Done |
|---|---|
| `centered_q6` (prefill.cu) / `q6_signed` (mmq.cu) | One `q6_signed` in common.cu (mmq's `* 6` form; the same integer result as prefill's two shifts). |
| Block argmax in sampling.cu and draft.cu | One `block_argmax` in common.cu. It has no trailing barrier: `argmax` returns after it, and `top_candidates` already syncs after storing `chosen[c]`. |
| prefill.cu SwiGLU → `store_output` / `swiglu` | **Kept the old form at both prefill call sites**, with a comment saying why. The NVRTC 12.8 PTX shows the inline `1.0f + expf(-x)` fused into an FMA (`gemm_q4`: 128 → 96 `fma.rn` and 32 new `add.rn`; `gemm_q4_swiglu` likewise), so the pinned helper would change prefill's bits. |
| prefill.cu "16+ tokens" | "passes of 12+ tokens that need not match decode" (`MMQ_MIN_TOKENS`, `takes_decode_route`). |
| norm.cu:65 | Now describes `rmsnorm_5120`: 5120 channels, 2–8 tokens, five inputs kept in registers, squares summed in `rmsnorm`'s order. |
| mmq register count | ptxas -v (NVRTC 12.8, sm_120): `mmq_matvec` 88, `mmq_gate_up` 88, `mmq_qkv` 90, no spills. mmq.rs said 96; both comments now say 88–90 (NVRTC 12.8). |
| eagle.cu kernel `row_tokens` | Renamed `map_candidate_rows` (kernel, `Kernels` field and launcher). |
| eagle.cu header, `FEATURE_SLOTS`, KV `#define`s | Already fixed by PR #70 (`-DFEATURE_SLOTS`, `-DKV_F32`/`-DKV_F16` from the Rust values); nothing to do. |
| `store_q8` / `store_rmsnorm_q8` | Already one `store_q8` since PR #70; nothing to do. |

## PTX check (CPU only, NVRTC 12.8, compute_120, same sources and defines as `kernel_cache`)

All four families compile: forward 50 kernels, mmq 3, draft 2, EAGLE 5. Against `origin/main`, with shared-array and label names normalized:

- mmq: identical.
- forward: only `gemm_q6` differs (`q6_signed`'s integer form). `argmax` is identical.
- draft: `top_candidates` differs only in its shared arrays' names.
- EAGLE: only the renamed kernel (the `markov_bias` diff is the next kernel's `.globl` line).

So every decode, verify and DSpark drafting kernel runs the same instructions as base, and prefill's float arithmetic is unchanged. Prefill PPL was not rerun, since no float instruction in prefill changed.

## Correctness (40/40 layers on GPU in every run)

Context 8192, q8_0 KV, temperature 0. Base is `origin/main`'s `jinference.exe`; candidate is this branch.

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | base vs candidate, 6 pairs | identical; identical to plain essay |
| DSpark slow-html | base vs candidate, 9 pairs | identical; identical to candidate plain HTML |
| Plain essay | 3 base, 4 candidate runs | identical |
| Copy document-copy | 3 base, 4 candidate runs | identical; identical to plain document-copy |

Speculation lines were identical in every run: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy doc 3008/3617, 150 passes.

## Speed (decode tok/s, interleaved)

GPU at 915–977 MiB and 0% before each round.

Final code (`03a6753`), order alternating per pair:

| Workload | base | candidate | Δ median |
|---|---|---|---:|
| DSpark essay (3 pairs) | 147.2, 145.7, 135.6 (median 145.7) | 147.2, 143.8, 139.6 (median 143.8) | −1.3% |
| DSpark slow-html (3 pairs) | 185.8, 170.8, 186.3 (median 185.8) | 185.3, 182.7, 183.5 (median 183.5) | −1.2% |
| Plain essay | 60.6, 63.2, 63.0 (first round) | 62.4 | — |
| Copy doc | 414.5, 440.6, 420.4 (first round) | 444.4 | — |

First round (`d83fbcd`, which had one extra barrier per `block_argmax` call), base first in every pair:

| Workload | base | candidate | Δ median |
|---|---|---|---:|
| DSpark essay (3 pairs) | 146.9, 143.4, 147.6 (median 146.9) | 141.6, 147.3, 147.1 (median 147.1) | +0.1% |
| DSpark slow-html (3 pairs) | 178.9, 179.7, 185.0 (median 179.7) | 172.9, 174.5, 175.5 (median 174.5) | −2.9% |
| slow-html, candidate first (3 pairs) | 185.1, 181.9, 183.6 (median 183.6) | 185.6, 177.4, 182.9 (median 182.9) | −0.4% |
| Copy doc (3 pairs) | 414.5, 440.6, 420.4 (median 420.4) | 417.9, 446.2, 447.9 (median 446.2) | +6.1% |
| Plain essay (3 pairs) | 60.6, 63.2, 63.0 (median 63.0) | 62.5, 61.6, 60.7 (median 61.6) | −2.2% |

The GPU was noisy today: single-run dips of 135.6 and 170.8 hit the base binary, and slow-html ran 171–186 tok/s against 182–187 in PR #80. The first round's HTML gap went away when the order was reversed. After the extra barrier was removed, the decode-path kernels are PTX-identical to base, and the final medians are within 1.3% on both DSpark workloads. Expected result for a tidy: flat. There is no speed win to claim, and none beyond noise was measured.
