# Review fix 9: retire every speculative mode except DSpark — 2026-11-17

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `6c79543`. Review item D14 of `docs/reviews/full-review-2026-11-17.md`, decided by Jaden on Nov 17: keep plain greedy decode, DSpark, and the n-gram lookup DSpark uses inside its rounds (and copy mode uses alone).

## Change

Removed, with their CLI flags (`--tree-draft`, `--tree-budget`, `--lookahead`, `--adaptive-draft`, `--lookup-rounds`, `--draft-kind`, `--draft-cumulative-min`), `run.ps1` modes (`eagle`, `draft`, `-Draft`, `-DraftModel`) and `ab.ps1`'s `draft06` workload:

- Jacobi lookahead, best-first tree drafts, adaptive draft length and lookup rounds (`speculative/lookahead.rs`, `adaptive.rs`, `tree.rs`).
- The EAGLE3 head (`model/eagle3.rs`, `weightloader/eagle3.rs`), with its kernels `eagle_input` and `gemm_q8` and the RoPE store's skip-norm switch (`normalize`), which only EAGLE3's Llama attention used.
- The draft-model path: chained draft steps, the draft graphs and candidate slots, `shortlist_head` and `reserve_draft_cache`, and rejection sampling against draft proposals.
- With verification always a chain, accepted rows never move, so `commit_path`, `kv/commit.rs`, `gpu/kv.rs` and the `commit_rows` kernel go too.
- The profiler bin profiles plain decode only.

Kept unchanged: plain decode, DSpark (`chat`/`dspark`), lookup and `copy`, batch lanes, the prompt cache and the streaming window. Net `src`: +251 / −1,847 lines.

The `--timings` table loses its `tree build` and `commit_path` rows. `draft position fixups` becomes `round bookkeeping`. The speculation line drops `, N lookup rounds`.

## Byte-identical

Every base and candidate output matched within each workload, 3 + 3 runs each:

| Workload | Acceptance (both binaries) | Matches |
|---|---|---|
| DSpark essay | 1084/1957, 564 passes | base, candidate plain essay, and the #74 run's output |
| DSpark slow-html | 1712/2798, 585 passes | base, candidate plain HTML |
| plain essay | — | base |
| copy (document-copy) | 3008/3617, 150 passes | base. Copy differs from plain decode at 32-wide passes for the known mmq reason (#68); this PR does not change that |

Every run had all 40 layers and the head on the GPU.

## End to end (interleaved base/candidate, 3 pairs, alternating order)

Context 8192, Q8_0 K/V, greedy, uncapped replies, through the `.notes` harness (the base gets `--draft-kind dspark`; the candidate has no such flag). The GPU was quiet: 813 MiB used by other apps, 0% utilization.

| Workload | base tok/s | candidate tok/s | median |
|---|---|---|---|
| DSpark chat essay | 148.3, 147.9, 147.9 | 148.2, 148.0, 148.1 | 147.9 → 148.1 (+0.1%) |
| DSpark chat HTML (slow-html) | 187.3, 187.0, 187.0 | 187.3, 187.1, 187.1 | 187.0 → 187.1 (+0.1%) |
| plain essay | 64.2, 64.6, 64.4 | 64.5, 64.5, 64.4 | 64.4 → 64.5 (+0.2%) |
| copy (document-copy) | 449.7, 450.0, 449.7 | 449.5, 450.0, 450.0 | 449.7 → 450.0 (+0.1%) |

Flat, as expected: the kept paths run the same kernels with the same arguments, apart from one dropped uniform branch in `qk_norm_rope_store`.

The measured candidate binary differs from the committed one only by a rewrapped comment in `norm.cu`. That comment is embedded in the binary and changes the PTX cache key, but not the PTX. `scripts/run.ps1 chat` and `copy` smoke runs with the final binary passed (40 of 40 layers), and `run.ps1 eagle` is now rejected by its `ValidateSet`.

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings.

## Possible later cuts (not in this PR)

- The prompt cache (`kv/prompt.rs`, `--prompt-cache`) and the StreamingLLM window (`--streaming-window`, `recent_pages` in `kv`, `attention.cu`, `norm.cu`): not speculative modes, so out of scope here.
- `HeadRows`' `kept`/`added_start` row mapping in `argmax`/`top_candidates`: only the retired draft model's shortlisted head used a non-full mapping. Every remaining head is full-row (DSpark maps rows with `row_tokens`).
- The `Draft`/`Eagle` kernel families and file names could become one DSpark family.
- Verification still passes chain parents and depths through the tree mask in attention and RoPE. A causal chain mask would drop them, but it changes hot kernels and needs its own A/B.
