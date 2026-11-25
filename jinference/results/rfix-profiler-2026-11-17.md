# Review fix 13: the profiler profiles DSpark (2026-11-17)

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `b0da01d`. Review item D15 (cleanup item 15) of `docs/reviews/full-review-2026-11-17.md`. The lead kept `src/bin/profile.rs` and CUPTI, so this blesses the profiler instead of deleting it.

## What changed

- `profile` now takes `jinference`'s arguments and drives the same `cli::session::Session` (included with `#[path]`). A `--draft-model` run profiles DSpark chat rounds, and a run without one profiles plain decode. Each reply prints a prompt table (up to the first sampled token) and a decode table, per token. `launches_per_token` is now fractional, since DSpark passes vary in width.
- The old `model.gguf ids.json [steps]` interface is gone. It also dropped the hand-sized context (`+ 66`, `.max(33)`), the warm-up loop (`Session::new` reserves the cache and captures every graph) and `record`'s seconds-or-tok/s return value. The phase helpers return wall time, and each `unsafe` block has a `SAFETY:` line. For a long-context profile like #77's, pass `--raw --prompt-file long.txt --max-tokens 256`.
- `cupti` moved out of cudarc's default feature list into a `profile` cargo feature, and the `profile` binary requires it. `cargo build --release` no longer builds or links it.
- AGENTS.md names the profiler as the one committed tool binary outside the default build, and `docs/kernel-speed/iteration.md` has the new commands.

The engine code did not change. The only difference in `jinference.exe` is that cudarc's CUPTI module is not compiled in (512 bytes smaller).

## Correctness (40/40 layers on GPU in every run)

Context 8192, q8_0 KV, temperature 0. Base is `origin/main`'s `jinference.exe`; candidate is this branch's default build.

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | base vs candidate, 3 reps each | identical; also identical to plain essay (base and candidate) |
| DSpark slow-html | base vs candidate, 3 reps each | identical |
| Plain essay | base vs candidate | identical |
| Copy document-copy | base vs candidate | identical |

The speculation lines were identical for every run: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy doc 3008/3617, 150 passes. The profiler's own DSpark essay run printed the same line.

## Speed (decode tok/s, interleaved, quiet GPU)

The GPU was at 813 MiB and 0% before the runs.

| Workload | base | candidate | Δ median |
|---|---|---|---:|
| DSpark essay | 151.1, 150.7, 150.9 (median 150.9) | 151.0, 150.7, 150.6 (median 150.7) | −0.1% |
| DSpark slow-html | 190.7, 190.2, 190.0 (median 190.2) | 190.5, 190.0, 190.1 (median 190.1) | −0.1% |
| Plain essay | 64.6 | 64.6 | 0.0% |
| Copy doc | 455.7 | 456.1 | +0.1% |

Flat, as expected for a change that leaves the engine's code alone. There is no speed win to claim.

## Example: one DSpark essay round

```
profile.exe --model Qwen3-14B-Q4_K_M.gguf --tokenizer tokenizer.json --ctx-size 8192 -ctk q8_0 -ctv q8_0 --temperature 0 \
  --prompt-file chat-essay.txt --draft-model dspark-qwen3-14b-block7\model.safetensors --draft-min 1 --draft-max 7 \
  --draft-p-min 0.5 --draft-vocab 32768 --lookup-ngram 5
```

Under CUPTI the run decoded at 148.9 tok/s, against 150.9 without it (−1.3%).

```
prompt: 68 tokens, per token: wall 1.004 ms, kernel time 0.960 ms, first-to-last kernel 0.974 ms
decode: 1645 tokens, per token: wall 6.713 ms, kernel time 7.255 ms, first-to-last kernel 6.712 ms
```

Kernel time exceeds wall time because programmatic dependent launch overlaps neighbouring kernels. Stream 14 is the target and stream 13 the DSpark head. Per emitted token, the target spent 6.18 ms of kernel time and the head 1.08 ms (15%).

By family, in µs per emitted token: target gate/up 2297, down 1022, matvec (lm head and small-width projections) 833, QKV 568, attention 435 + merge 291, output projection 390, rmsnorm 191. Head gate/up 303, down 190, matvec 153, QKV 80, attention 60 + merge 41, `markov_bias` 46, `top_candidates` 41, `row_tokens` 38.

The top 30 decode rows (90% of kernel time):

| stream | kernel | launches/token | µs/token | µs/launch | % |
|---|---|---:|---:|---:|---:|
| 14 | `gate_up_5120_4` | 5.30 | 861.9 | 162.59 | 11.9 |
| 14 | `down_4` | 5.30 | 549.9 | 103.73 | 7.6 |
| 14 | `attention` | 13.71 | 434.5 | 31.68 | 6.0 |
| 14 | `gate_up_2` | 2.48 | 401.7 | 161.95 | 5.5 |
| 14 | `gate_up_5120_8` | 1.73 | 329.4 | 190.81 | 4.5 |
| 14 | `matvec_2` | 2.54 | 320.6 | 126.10 | 4.4 |
| 14 | `gate_up_5120_5` | 1.90 | 311.0 | 163.96 | 4.3 |
| 13 | `gate_up_5120_7` | 1.71 | 302.9 | 176.67 | 4.2 |
| 14 | `matvec_8` | 1.79 | 292.0 | 162.83 | 4.0 |
| 14 | `merge_attention` | 13.71 | 290.7 | 21.19 | 4.0 |
| 14 | `gate_up_5120_6` | 1.36 | 226.5 | 166.35 | 3.1 |
| 14 | `qkv_5120_4` | 5.30 | 207.6 | 39.16 | 2.9 |
| 14 | `down_5` | 1.90 | 206.5 | 108.89 | 2.8 |
| 14 | `rmsnorm_5120` | 27.77 | 190.9 | 6.88 | 2.6 |
| 13 | `down_7` | 1.71 | 189.9 | 110.77 | 2.6 |
| 14 | `gate_up_5120_7` | 0.95 | 166.8 | 175.89 | 2.3 |
| 14 | `down_6` | 1.36 | 152.9 | 112.27 | 2.1 |
| 14 | `matvec_4` | 0.13 | 135.8 | 1024.72 | 1.9 |
| 14 | `qkv_8` | 2.67 | 129.1 | 48.26 | 1.8 |
| 14 | `down_7` | 0.95 | 112.5 | 118.61 | 1.6 |
| 14 | `qkv_2` | 2.48 | 95.9 | 38.66 | 1.3 |
| 13 | `matvec_8` | 0.56 | 86.5 | 155.26 | 1.2 |
| 14 | `output_5120_3` | 2.97 | 80.5 | 27.12 | 1.1 |
| 13 | `qkv_8` | 1.71 | 79.8 | 46.55 | 1.1 |
| 14 | `qkv_5` | 1.90 | 77.1 | 40.65 | 1.1 |
| 14 | `output_5120_2` | 2.48 | 65.3 | 26.32 | 0.9 |
| 14 | `qk_norm_rope_store` | 13.71 | 64.9 | 4.74 | 0.9 |
| 14 | `output_5120_4` | 2.33 | 64.3 | 27.53 | 0.9 |
| 14 | `output_5120_8` | 1.73 | 60.1 | 34.80 | 0.8 |
| 13 | `attention` | 1.71 | 59.5 | 34.69 | 0.8 |

## Gates

- `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy -- -D warnings`: clean, and `cargo clippy --release --features profile --bins -- -D warnings` is clean too. (`--all-targets` trips the existing `too_many_arguments` lint on `tests/flow.rs:159`, which this change does not touch.)
- Harness: `.notes/tree-fix/gate_measure.py`, driven by `.notes/rfix-profiler/m.py`. Raw output, `rows.jsonl` and the profile (`prof-essay-1.out`) are in `C:\inference-engine\.notes\rfix-profiler\`. The plain-essay runs reused the `base-essay-1` / `cand-essay-1` file names, so those two `.out` files hold plain output; all six essay outputs hash the same (`62faf8a3…`).
