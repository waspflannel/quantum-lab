# Review fix 16: Rust comment and naming sweep (2026-11-17)

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `d85a992`. Review item E19 of `docs/reviews/full-review-2026-11-17.md` (the section 1.5 notes and the Rust rows of the section 2 standards table).

## What changed

| Review row | Done |
|---|---|
| Stale `src/model` comments | `placement.rs`: the KV budget no longer says "8K" or "paging"; `Usage` no longer claims staging is zero (pinned staging counts as RAM workspace); `usage` says the GPU reads the embedding from the mapping. `dspark.rs`: the head's `Gpu` no longer claims drafting overlaps the commit (it runs in sequence). `weights.rs`: `upload_norm` no longer claims to keep anything alive. `mod.rs`: rewrapped the over-long `host_position` comment. `forward.rs` and the `host_sampled` comment were already fixed by #76/#80. |
| Bare `unwrap()` | All 19 in `src` are now `expect("what must hold")`. The three `target.capture` ones go through one `Model::captured_features`. |
| Unconditional prints | `batch: captured the step` and `prompt cache: reused` print only with `--verbose`. The lane-capacity table in batch mode is gone. `Limits::allow` (which printed "context full" from inside a predicate) is split into `capped` and `full`, and `Session::decode` prints. |
| `pending` in `session.rs` | Already `round_tokens` since #80. |
| `Timer::startup` | Renamed `stop_startup`. |
| Unused derives | `Debug` off `AddedToken`, `Segment`, `Tokenizer`, `Model`, `Role`, `Message`; `PartialEq` off `Segment`; `Clone` off `Message`. `Role` keeps `Clone, Copy` (it is matched by value). |
| Needless `pub` | `Model::extend`, `dspark::BLOCK`, `Model::max_lanes` (its only outside caller was the lane table), safetensors `Tensor::dtype` and `Dtype`. |
| Tokenizer `load(&str)` | Takes `&Path`; the tests lose their `to_str().expect()`. |
| Tokenizer comments | `chat.rs`: "Qwen3-8B" became Qwen3's template, checked byte-equal to the 14B's `tokenizer_config.json`. `charclass.rs` no longer cites the removed `fancy-regex`. `added.rs`'s "No angle-bracket skip" now says `split` already skipped text with no `<`. |
| Safetensors `take(name, head)` | The `head` parameter only decorated an error message; dropped. |
| Test-target clippy lint | `tests/flow.rs` `assert_chat` had 8 arguments; it is now a closure over the shared template, added tokens and encoder. `cargo clippy --all-targets -- -D warnings` is clean. |

Not done: `chat.rs` `Role::System/Assistant/Tool` are used only by the tests; whether multi-role rendering stays is Jaden's call. One-letter names and the `Guess` struct are other rows, not E19.

## Gate 1

`cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings`, `cargo clippy --all-targets -- -D warnings`, `cargo check --features profile --bin profile` and `cargo build --release` are clean. `cargo test --release`: 4 of 4 pass (with `models/` linked into the worktree). The doctest step fails the same way on main: rustdoc drops `.cargo/config.toml`'s AVX2 flags, so `simd.rs`'s `compile_error!` fires.

## Correctness (40/40 layers on GPU in every run)

Context 8192, q8_0 KV, temperature 0. Base is `origin/main`'s `jinference.exe`; candidate is this branch.

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | 7 base, 7 candidate runs | identical; identical to plain essay |
| DSpark slow-html | 7 base, 7 candidate runs | identical; identical to candidate plain HTML and the recorded `.notes/rfix-pin/plain-html-1.out` |
| Plain essay | 1 base, 1 candidate | identical |
| Copy document-copy | 1 base, 1 candidate | identical; identical to candidate plain document-copy |

Speculation lines were identical in every run: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy doc 3008/3617, 150 passes. `scripts/run.ps1 chat` smoke run also completed normally.

## Speed (decode tok/s, interleaved, order alternating per pair)

No hot path changed, so this is a smoke check.

Final code (with `captured_features`), GPU at ~1.3 GiB used and ≤8% before the round:

| Workload | base | candidate | Δ median |
|---|---|---|---:|
| DSpark essay (3 pairs) | 143.3, 143.4, 144.3 (median 143.4) | 143.7, 143.3, 137.0 (median 143.3) | −0.1% |
| DSpark slow-html (3 pairs) | 181.7, 181.8, 173.0 (median 181.7) | 181.8, 181.5, 158.4 (median 181.5) | −0.1% |

First build (before the `captured_features` helper; same code otherwise):

| Workload | base | candidate | Δ median |
|---|---|---|---:|
| DSpark essay (3 pairs) | 138.1, 138.4, 141.6 (median 138.4) | 146.7, 143.3, 141.6 (median 143.3) | +3.5% |
| DSpark slow-html (3 pairs) | 182.2, 174.9, 173.6 (median 174.9) | 174.2, 180.4, 166.4 (median 174.2) | −0.4% |
| Copy doc (1 pair) | 418.1 | 419.7 | — |
| Plain essay (1 pair) | 59.6 | 59.8 | — |

One extra pair between the two rounds ran while another app took the GPU (1.6 GiB used; base essay 122.3, candidate 105.6); its outputs were identical and its speeds are not used. Single dips in the last pair of the final round hit the candidate; the other two pairs match within 0.4 tok/s. Expected result for a comment and naming sweep: flat, and that is what was measured. There is no speed gain to claim.
