# AGENTS.md

Jinference is a from-scratch Rust inference engine for Qwen3, built one component at a time.
Read `docs/DESIGN.md` and the component doc you are working on before writing code.

## How code here should look

Copy the style of `src/`. A good reference file is `src/tokenizer/decode.rs`.

- **Write only what the component needs now.** No traits with one impl, no config for values that never change, no "for later" code.
- **Small, named functions.** A public function reads as a list of steps; each step is a private helper named for what it does.
  ```rust
  pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
      let raw = self.join_token_bytes(ids, skip_special);
      bytes_to_text(&raw)
  }
  ```
- **Plain loops and `match` over cleverness.** Iterator chains are fine when short (`.map(...).collect()`); switch to a `for` loop when it gets long.
- **Name things for what they mean:** `covered_to`, `is_padding`, `whole_piece_id`. No one-letter names except tiny scopes (`i`, `n`).
- **Borrow, don't clone.** Take `&str` / `&[T]`, return slices or `Cow` when the input often comes back unchanged (`normalize::nfc`).
- **Compute tables, don't hand-write them.** `bytemap` derives the byte alphabet; static data uses `OnceLock`.
- **Use the stdlib or a dependency already in `Cargo.toml`** before writing your own. Add a crate only when it does real work (`aho-corasick`, `minijinja`). A component doc naming a crate is not a reason to add it: `str::contains` already searches bytes fast, so the `<` check needs no `memchr`. `rayon` came in for the CPU kernels and the DSpark head's load-time quantizing; `encode_batch` predates it and runs on `std::thread::scope`.
- **Don't thread diagnostics through the API.** No counters, stats, or debug structs passed as `&mut` through the pipeline.
- **Derive before hand-writing.** Add `#[derive(PartialEq)]` instead of writing a comparison helper for a test.
- **Trust the inputs.** The engine runs Qwen3 checkpoints and `tokenizer.json` from Hugging Face on one machine, not arbitrary files. Don't write code that guards against malformed or hostile inputs: no size caps, overflow-checked arithmetic, coverage or overlap checks, duplicate-name rejection, or custom error messages for each failure. This applies even when a component doc lists those checks. Parse the data into typed structs and let `?` pass errors through (`Gguf::open` maps the file, reads the header, metadata and tensor table, and builds `Gguf`).
- **Rely on facts about the real inputs instead of handling every case.** When the Qwen3 files guarantee something (every added token opens with `<`, no merge pair is listed twice), write code that depends on it. Check the fact against the real file before relying on it.
- **Let types do the rejecting.** A serde enum with only the supported variants (`Dtype`) rejects everything else for free; don't add a separate check.
- **Errors:** return `Result` for things that can fail at runtime (file reads, JSON). `expect("what")` only for things that are bugs if they fail (compiling a constant pattern or template).
- **Keep modules and functions private** unless another component, a binary or the tokenizer tests need them. Never make something `pub` just so a test can reach inside. `lib.rs` re-exports the tokenizer entry points, `encode` and `encode_batch`, and exposes the modules the `jinference`, `numerics` and `profile` binaries use.
- **Replace, don't keep both.** When a fast version of a stage lands, the old version is deleted, not kept as a reference (the hand-written splitter removed `fancy-regex`). When two shortcuts overlap, call the existing one (`encode_piece` calls `whole_piece_id`) instead of repeating its checks.
- **GPU kernels live by family.** Each family is a `.cu` file in `src/gpu` with a launcher `.rs` of the same name that owns its launches; model code calls those named operations, never a kernel name. `kernel_cache.rs` groups families into modules (forward, mmq, draft, EAGLE, qstate) that compile only when a mode loads them (`Gpu::load_*`, `QuantumState`). No env-var A/B switches on main: measure with a throwaway build.

## Comments

- **Code comments are banned.** Write no `//`, `///`, `//!`, `/* ... */`, `#`, or doc comments anywhere in code files. Make names and structure carry the meaning.

## Correctness

- The reference is ground truth. Tokenizer output must match Hugging Face `tokenizers` 0.23.3 ID-for-ID; model math is checked against llama.cpp.
- **Never hand-write an expected ID or number.** Generate it from the reference and record where it came from.
- **No automated tests.** Write no new tests or test files, even when a component doc asks for one. Verification is the cargo gates and manual checks:
  - `cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings`, with no warnings. Cargo never compiles the `.cu` files (NVRTC does at startup), so a kernel change also needs a model run.
  - Greedy output byte-identical to plain decode and to the `origin/main` binary: `scripts/run.ps1 chat` on chat-essay and slow-html, `plain` on chat-essay, `copy` on document-copy, with 40 of 40 layers on the GPU. Copy mode and 9+ lanes go through the mmq and may differ from plain decode (`docs/DESIGN.md`, decisions); they must still match `origin/main`, unless the change reorders the mmq's fp32 sums (its tile shape or K split), in which case report which lanes and prompts change.
  - For a hot-path change, an interleaved A/B of base and candidate, at least 3 pairs per workload, comparing medians.
- The tokenizer's `tests/flow.rs` and `tests/verification/` predate the no-tests rule and check token IDs against recorded Hugging Face output. Keep them as they are; add no cases. Run `cargo test` when you touch the tokenizer (it needs `models/tokenizer.json`).
- Measure speed or allocation work with a throwaway probe, report the numbers, and don't commit it. The committed exceptions are the profiler below, `src/bin/numerics.rs` (prefill vs decode logits and perplexity) and `benchmarks/ab.ps1` (alternating A/B pairs), all described in `docs/kernel-speed/iteration.md`.

## Profiler

`src/bin/profile.rs` is the one committed tool binary outside the default build. It takes `jinference`'s arguments, so it profiles exactly what a run does: with `--draft-model` it profiles DSpark chat rounds, without it plain decode. For each reply it prints, per token, every kernel's GPU time through CUPTI's activity API, captured graph nodes included, split into the prompt and the decode, and the stream column separates the target from the DSpark head.

- Build it with `cargo build --release --features profile`. The `profile` feature turns on cudarc's `cupti`, which nothing else uses; the feature build also relinks `jinference.exe`, so rebuild without it before timing the engine.
- Run it with `cupti64_12.dll` and cudart on PATH; `docs/kernel-speed/iteration.md` has the commands.
- It drives `cli::session::Session` (included with `#[path]`), so a new mode or option reaches it for free. Never re-implement a mode in it.

## Commits

- One change per branch (`comp-NN-<name>` for components, `rfix-<name>` for review fixes), normal merge commits, never squash.
- Commit subject is one plain sentence saying what the change does, ending with a period:
  `Decode token ids back to text.`
- Add a short body only when the *how* isn't obvious.
- Results files are `results/<topic>-<YYYY-MM-DD>.md`; a data file beside one adds a suffix (`ninfer-all-2026-11-10-runs.csv`).
