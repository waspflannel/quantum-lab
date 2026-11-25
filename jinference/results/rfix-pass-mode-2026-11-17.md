# Review fix 10: explicit pass mode and shared GPU helpers — 2026-11-17

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `ad488dd`. Review items E16 and A4 (top-10 #10) of `docs/reviews/full-review-2026-11-17.md`.

## Change

- **Pass mode in `Pass` and `Rows`.** `Gpu::packed_verification` is gone. A pass is `exact` (verification or batch step) through `Pass::exact` and `Rows::exact`, and the route is a pure `takes_decode_route(tokens, exact)`. `run_layer` reads the token count from `rows` instead of a second argument.
- **Tree state deleted.** Since #75, verification is always a chain. A chain's tree mask (ancestors of row t = rows 0..t) and RoPE depth (t) equal the causal mask and position `start + t`. So these go: `Gpu::tree_nodes`, `parents` and `depths`, the model's pinned tree buffer and `tree_parents`, `Pass::parents`, the two tree copies per verify pass, and the tree branches in `attention`, `attention_window`, `qk_norm_rope_store` and the CPU attention and RoPE. With CPU-resident layers and the streaming window, chain verification now also repositions cached keys like every other pass. That combination was not measured and is not a gate workload.
- **`gpu::capture`** replaces the three hand-written captures (decode graphs, the batch step, the DSpark block): sync, begin, record, end, check, upload.
- **`impl Drop for Gpu`** syncs its stream. `Gpu` is now the first field of `Model` (it already was in `DSpark`), so both lose their own `Drop`.
- **`Gpu::scratch_bytes`** sits beside `Gpu::new` and replaces the formulas mirrored in `placement.rs` and the DSpark footprint.
- **`Session`** declares `speculation` before `model`, so the head drops before the target whose embedding it reads.
- **A4 fixes.** An empty `--batch-prompts` file is now an error instead of a panic. DSpark's cache grows to `context`, not `context + BLOCK`: the `+ BLOCK` was clamped away, and the real guard is the `MAX_VERIFY` scratch rows, now stated with `const _: () = assert!(BLOCK <= MAX_VERIFY)`. `STAGE_COUNT` is derived from `Stage::Print`, so a stage without a label fails to compile. `from_half` gets its `///` line and a safety comment.

## Byte-identical

3 base + 3 candidate runs per workload. Every output matched within its workload:

| Workload | Acceptance (both binaries) | Also equal to |
|---|---|---|
| DSpark essay | 1084/1957, 564 passes | plain essay (both binaries), #75's output |
| DSpark slow-html | 1712/2798, 585 passes | plain HTML |
| plain essay | — | — |
| copy (document-copy) | 3008/3617, 150 passes | — (copy differs from plain at 32-wide passes for the known mmq reason, #68; unchanged) |

Every run had all 40 layers and the head on the GPU.

## End to end (interleaved base/candidate, 3 pairs, alternating order)

Context 8192, Q8_0 K/V, greedy, uncapped replies, same harness as #75. The GPU was quiet: 813 MiB used by other apps, 0% utilization.

| Workload | base tok/s | candidate tok/s | median |
|---|---|---|---|
| DSpark chat essay | 148.3, 148.1, 148.0 | 148.6, 148.3, 148.2 | 148.1 → 148.3 (+0.1%) |
| DSpark chat HTML (slow-html) | 187.4, 187.1, 187.0 | 187.9, 187.8, 187.8 | 187.1 → 187.8 (+0.4%) |
| plain essay | 64.5, 64.4, 64.5 | 64.6, 64.6, 64.7 | 64.5 → 64.6 (+0.2%) |
| copy (document-copy) | 450.3, 449.9, 450.1 | 455.7, 455.6, 455.7 | 450.1 → 455.7 (+1.2%) |

Nothing regressed. Copy's +1.2% is outside the noise (the ranges do not overlap). It fits the change: 32-wide verify passes no longer walk a parent chain per attention row or copy parents and depths each pass.

The measured candidate differs from the committed binary only by `pub` → `pub(crate)` on two functions. A `scripts/run.ps1 chat` smoke run with the final binary passed: 40 of 40 layers, 124.0 tok/s on a 78-token poem.

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings.
