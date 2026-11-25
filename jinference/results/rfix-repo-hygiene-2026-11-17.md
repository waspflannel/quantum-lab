# Review fix 17: repo hygiene (2026-11-17)

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `b94ac2b`. Review item E20 of `docs/reviews/full-review-2026-11-17.md` (section 1.9 and the `ninfer-all` CSV row of the deletion list).

## What changed

| Review row | Done |
|---|---|
| No `.gitattributes` | `* text=auto eol=lf`; `.ps1`, `.cmd` and the three benchmark prompts check out CRLF (every recorded run read the prompts with CRLF); `.zip` and `.png` are binary. The index was already LF everywhere except the damaged file, so renormalizing changed nothing else. |
| `comp-07-speculative-decoding` CR CR LF | Line ends fixed; git had stored it as binary because of the lone CRs. |
| `docs/DESIGN.md:3` mojibake | Both `Â·` are `·`. |
| No toolchain pin | `rust-toolchain.toml` pins 1.98.1 (what main builds with) with rustfmt and clippy. |
| Duplicate dev-dependencies | `[dev-dependencies]` removed; tests use the same crates from `[dependencies]`. |
| Identical CSV pair | `ninfer-all-nll-after.csv` deleted; the remaining one is `ninfer-all-2026-11-10-nll.csv`. Nothing linked either. |
| Results file naming | One convention, `<topic>-<YYYY-MM-DD>.md`, with the date the file was added. 18 files renamed with `git mv` (the `comp-0N` files, `batch-scale`, `decode-mmq`, `env`, `fast-decode`, `lean-verification`, `next-speed`, `ninfer-all` and its CSVs, `spec-launcher`), every link updated, and the rule added to AGENTS.md. Untracked `results/batch-scale-run.md` was left alone. |

Not done: `rust-version` in `Cargo.toml` (the toolchain pin covers it).

## Gate 1

`cargo fmt --check`, `cargo check`, `cargo check --all-targets`, `cargo build --release` and `cargo clippy -- -D warnings` are clean on the pinned 1.98.1.

## Correctness (40/40 layers on GPU in every run)

The worktree was re-checked-out under the new attributes before building, so the candidate embeds the chat template, draft vocabulary and kernel sources with LF (base had CRLF). Context 8192, q8_0 KV, temperature 0. Base is `origin/main`'s `jinference.exe`.

| Workload | Runs | Result |
|---|---|---|
| DSpark chat-essay | 1 base, 1 candidate | identical; identical to plain essay |
| DSpark slow-html | 1 base, 1 candidate | identical; identical to recorded `.notes/rfix-pin/plain-html-1.out` |
| Plain essay | 1 base, 1 candidate | identical |
| Copy document-copy | 1 base, 1 candidate | identical; identical to #82's candidate |

Speculation lines identical: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy 3008/3617, 150 passes. `scripts/run.ps1 chat` smoke run completed normally (exit 0). No speed A/B: nothing on a hot path changed. Single-run decode rates, for reference only: DSpark essay 150.1 base / 150.3 candidate, HTML 186.0 / 184.4 tok/s.
