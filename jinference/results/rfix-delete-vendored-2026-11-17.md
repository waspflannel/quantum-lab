# Review fix D13: delete the vendored llama tokenizer and vs-llama

Item D13 (top-10 #6) of `docs/reviews/full-review-2026-11-17.md`.

## Change

- Deleted `benchmarks/llama-tokenizer` (vendored llama.cpp tokenizer source) and `benchmarks/vs-llama` (tokenizer bench and differential check with its own `Cargo.lock`): 18,646 lines. Nothing in `src/`, `tests/`, `scripts/`, `Cargo.toml` or the docs used either one; `docs/llama-cpp-ref.md` already names the llama.cpp commit.
- `benchmarks/ab.ps1`: a run that exits non-zero, or prints no decode rate, throws `FAILED: <exe> <mode> exited with N` with the run's output instead of counting as 0 tok/s. An unknown mode is rejected before any run, and a mode with every run skipped prints `none` instead of a median of 0. New workloads `dspark` and `copy` use `scripts/run.ps1`'s chat and copy argv on `chat-essay.txt` and `document-copy.txt`, capped at 512 tokens. `draft17` is gone. `-Modes dspark,copy` now binds (`[string[]]`); before this change the documented comma form failed to bind.

No engine code changed, so the binary built from this branch matches origin/main's.

## Gates

- `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy -- -D warnings`: clean, no warnings.
- Smoke run: `scripts/run.ps1 chat` printed a reply with 40 of 40 layers on GPU and exited 0.
- `ab.ps1 -Modes dspark,copy -Pairs 1`, origin/main binary (A) against this branch's binary (B):

  | Mode | A decode tok/s | B decode tok/s |
  | --- | --- | --- |
  | dspark | 24.2 | 34.2 |
  | copy | 469.9 | 381.4 |

  These rates are not representative. Other apps held 2.8 to 4.0 GB of VRAM for the whole session, which pushes part of the model into shared system memory even though placement still reports 40 of 40 layers. A base-binary `run.ps1 chat` essay run showed the same slowdown: 28.0 tok/s against the usual ~143. VRAM did not free up during a 20-minute wait. The two binaries come from the same engine source, so the A/B gap is noise.
- Loud failure: `-Models C:\nope` stopped the script on the first run with `FAILED: ...base.exe copy exited with 1` and the engine's error. `-Modes draft17` stopped with `unknown mode 'draft17'`.
