# Review fix B6: cut DSpark round overhead (2026-11-17)

Item B6 (top-10 #7, speed rank 3) of `docs/reviews/full-review-2026-11-17.md`.

## What changed

- **The block's five layers call `on_gpu::run_layer`** with `whole_pass: true`, and the copied layer body is gone. `rope_store` never reads `whole_pass`, so the launches are unchanged.
- **The Markov bias goes into `block_logits[slot]` in place.** `W2`'s matvec (one token, so always the matvec) adds into that slot's view, and `top_candidates` reads the same view. This removes the seven device-to-device graph memcpy nodes per block.
- **One copy each way per round.** The block's tokens, position and Markov slot share one device buffer (`inputs`). The first token also serves as the Markov head's previous token, and each step overwrites it after `embed` has read it. Candidates and confidence-logit bits share `results`. A round used to make four pageable host-to-device copies and two blocking `clone_dtoh`s. It now makes one `memcpy_htod` and one `clone_dtoh`.
- **The copies are pageable, not pinned as the review suggested.** The pinned version (cudarc `PinnedHostSlice` plus `synchronize`) measured slower, so it is recorded in `docs/kernel-speed/negative-results.md`.
- Launchers that DSpark now passes views to take `&impl DevicePtr<T>` instead of `&CudaSlice<T>`: `norm::embed`, `matvec::matvec`, `eagle::markov_step` and `row_tokens`, and `draft::top_candidates` and `advance`. Other callers are unchanged.

## Where the time went: drafting stage, `--timings`, DSpark essay

The first quiet A/B, with pinned copies, showed the candidate 0.2–0.3% slower in every pair. `--timings` located the loss in the drafting stage, so I isolated each part with throwaway builds:

| Build | Drafting ms/pass (564 passes) |
|---|---|
| origin/main 4640f22 | 2.806, 2.810, 2.809, 2.817 |
| pinned copies (first candidate) | 2.824, 2.826, 2.824, 2.828 |
| pinned, but Markov bias via the old dtod copy | 2.833, 2.833 |
| pinned, cached (not write-combined) result memory | 2.824, 2.826 |
| **one pageable copy each way (this PR)** | **2.769, 2.783, 2.781, 2.787** |

- The in-place bias saves about 9 µs per pass.
- Pinned copies cost about 40 µs per pass more than a single pageable copy each way.
- The PR's version drafts about 30 µs per pass faster than origin/main, about 1% of the drafting stage.
- Verify, catch-up and every other stage are unchanged.

## Correctness (40/40 layers on GPU in every run)

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | vs recorded plain decode (`.notes/rfix-pin/plain-essay-1.out`) | all 38 runs (base, both candidates, all variants) identical |
| DSpark slow-html | vs recorded plain decode (`.notes/rfix-pin/plain-html-1.out`) | all 22 runs identical |
| Copy document-copy | vs origin/main binary | all 12 runs identical |
| Copy chat-essay | vs origin/main binary | all 12 runs identical |

The speculation lines are identical in every run: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy essay 173/10517, 1601 passes; copy doc 3008/3617, 150 passes.

## Speed (decode tok/s, quiet GPU, final code)

These are interleaved pairs, alternating which binary runs first. Before the runs the GPU showed 0.8 GB used and 0% utilization, with no other model process. Base DSpark essay ran at 146.6.

| Workload | Base (origin/main 4640f22) | Candidate | Median change |
|---|---|---|---:|
| DSpark essay | 146.7, 146.6, 146.5 | 146.8, 146.9, 146.8 | 146.6 → 146.8 (+0.1%) |
| DSpark slow-html | 186.1, 186.1, 186.6 | 186.1, 186.5, 186.0 | 186.1 → 186.1 (0.0%) |
| Copy document | 450.2, 450.0, 450.0 | 449.9, 449.8, 449.9 | 450.0 → 449.9 (−0.0%) |
| Copy essay | 51.8, 51.8, 51.8 | 51.9, 51.8, 51.8 | 51.8 → 51.8 (0.0%) |

Nothing regresses. The DSpark gain is real but small: the drafting stage is about 14% of the wall, so 30 µs per pass is about 0.15% end to end. That is about what the essay median moved, and less than the review's 0.5–1% estimate.

An earlier session's runs on a contended GPU (Unreal Editor holding 3–4 GB, DSpark spilling to 8–12 tok/s) were output checks only and are not used here.

## Method

- RTX 5070 12 GB, holding `C:\inference-engine\.notes\gpu.lock` for every run, one model process at a time. Context 8192, q8_0 KV, temperature 0, `--verbose`. DSpark: block 7, p-min 0.5, `--draft-vocab 32768`, lookup 5. Copy: lookup 5, draft-max 31.
- The harness is `.notes/tree-fix/gate_measure.py`, driven by `.notes/rfix-dspark/m.py`, with `--timings` added for the stage runs. Raw output is in `C:\inference-engine\.notes\rfix-dspark\`. Tags: `gb`/`gc` and `hb`/`hc` are the final DSpark and copy pairs. `qb`/`qc` and `rb`/`rc` are the pinned candidate's quiet pairs. `x*` and `y*` are the drafting-stage variant runs. The base is a fresh `cargo build --release` of `git archive 4640f22`.
- `cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` pass with zero warnings. `cargo test --release --tests` passes (`flow` 3/3, verification 1/1).
