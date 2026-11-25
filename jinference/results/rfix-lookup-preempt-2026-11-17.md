# Review fix B5: lookup no longer pre-empts an unsure DSpark block (2026-11-17)

Item B5 (top-10 #2) of `docs/reviews/full-review-2026-11-17.md`. Before this change, any 5-gram lookup hit replaced the DSpark block (`src/model/speculative/mod.rs:194-195`). Now, with the DSpark drafter, a lookup chain replaces the block only when its hit estimate is at least 0.9 (`BEATS_BLOCK` in `lookup.rs`). Otherwise DSpark drafts and its block is verified. Other drafters and copy mode (no drafter) are unchanged.

## Summary

- **HTML +4.1%:** 177.7 → 185.0 tok/s (median of the three quiet pairs). The three quiet pairs each gained +4.0 to +4.2%. Passes fall from 617 to 585, which is fewer than lookup off (586, 182.5 tok/s in one run on the same GPU).
- **Document copy:** 331.0 → 330.2 (−0.2%). Same 413 passes, because copied text keeps the lookup estimate above 0.9.
- **Essay:** 145.8 → 145.8. **Code:** 277.6 → 273.8 (−1.4% median; per-pair deltas −1.0, −1.4 and −0.7%). Code is a 91-token reply with 13 passes in both, so its timing covers a short run.
- **Outputs:** every reply is byte-identical to plain decode (DSpark essay, HTML, doc and code) or to the origin/main binary (copy essay and doc). All runs placed 40 of 40 layers on the GPU.

## Choosing the rule

The speculation lines are deterministic, so I picked the rule from passes per reply. A throwaway build, not committed, switched rules with an environment variable. Settings are DSpark, 7 guesses, p-min 0.5, lookup 5, `--draft-vocab 32768`.

| Rule (DSpark drafter) | HTML passes, tokens/pass | Doc passes, tokens/pass |
|---|---:|---:|
| origin/main: any lookup hit pre-empts | 617, 3.72 | 413, 7.65 |
| Lookup off | 586, 3.92 | — |
| Pre-empt only when `confident` (≥ 0.96) | 586, 3.92 | 421, 7.51 |
| ≥ 0.96, or lookup chain longer than the block | 586, 3.92 | 422, 7.49 |
| Expected lookup length > 0.6 × block length | 585, 3.93 | — |
| ≥ 0.5, or longer | 605, 3.80 | 413, 7.65 |
| ≥ 0.7, or longer | 601, 3.82 | 413, 7.65 |
| ≥ 0.85, or longer | 590, 3.89 | 413, 7.65 |
| ≥ 0.85 | 589, 3.90 | 413, 7.65 |
| ≥ 0.9, or longer | 586, 3.92 | 413, 7.65 |
| **≥ 0.9 (shipped)** | **585, 3.93** | **413, 7.65** |

- The 0.96 bar, the one lookup rounds already use, costs document copy 8 passes, plus a block draft on each round that lookup would have covered.
- **The "longer than the block" clause adds nothing.** A lookup chain almost always fills the whole round (7 tokens), so "longer" fires whenever p-min cuts the block. That is exactly the HTML case the review flagged.
- 0.9 is the lowest threshold that still matches lookup-off on HTML and keeps every doc pass.

## Speed (decode tok/s, interleaved, 5 pairs)

Pairs 1–2 ran while other apps were still using the GPU (base essay 112–126), and pairs 3–5 ran on a quiet GPU (base essay about 145.8). Odd pairs ran base first, even pairs ran the candidate first.

| Prompt | Base (pairs 1–5) | Candidate (pairs 1–5) | Quiet medians (3–5) | Quiet pair deltas |
|---|---|---|---:|---|
| Essay | 112.2, 125.9, 145.9, 145.7, 145.8 | 126.1, 125.5, 145.8, 145.9, 143.6 | 145.8 → 145.8 | −0.1, +0.1, −1.5% |
| HTML (thinking) | 161.8, 129.7, 177.8, 177.7, 175.5 | 143.4, 159.8, 185.0, 185.1, 182.6 | 177.7 → **185.0** | +4.0, +4.2, +4.0% |
| Document copy | 242.8, 256.1, 331.1, 331.0, 322.3 | 259.6, 257.7, 330.2, 330.8, 324.0 | 331.0 → 330.2 | −0.3, −0.1, +0.5% |
| Code | 241.2, 276.9, 277.6, 277.7, 273.7 | 237.6, 250.3, 274.8, 273.8, 271.9 | 277.6 → 273.8 | −1.0, −1.4, −0.7% |

Over all five pairs the medians are essay −1.4%, HTML +4.0%, doc +0.5% and code −1.8%. The noisy pairs widen the spread but change no conclusion.

The HTML gain is smaller than the review's +9.8% (145.4 vs 159.7). That gap was measured before the kernel fixes made verify passes cheaper. On this build, lookup off reaches 182.5, so the candidate's 185.0 recovers all of it.

## Speculation lines (deterministic)

| Prompt | Base | Candidate |
|---|---|---|
| Essay | 1084/1968 (55.1%), 564 passes, 2.92 | 1084/1957 (55.4%), 564 passes, 2.92 |
| HTML | 1680/3050 (55.1%), 617 passes, 3.72 | 1712/2798 (61.2%), 585 passes, 3.93 |
| Document copy | 2747/2890 (95.1%), 413 passes, 7.65 | same |
| Code | 66/91 (72.5%), 13 passes, 6.08 | 68/91 (74.7%), 13 passes, 6.23 |
| Copy mode, essay | 173/10517, 1601 passes | same |
| Copy mode, doc | 3008/3617, 150 passes, 21.05 | same |

## Correctness

- **Plain decode:** fresh runs with the candidate on essay and HTML are byte-identical to the recorded `.notes/deepseek-eagle/plain-*.out`. All 10 DSpark essay and HTML replies from each binary are byte-identical to them, as is the lookup-off HTML reply. Doc and code DSpark replies match the recorded plain doc and code replies.
- **Copy mode:** copy essay and copy doc are byte-identical between base and candidate. Copy essay is compared against the base binary only, not plain decode, because of the mmq route (PR #68).
- Every run printed `last 40 of 40 layers on GPU`.

## Method

- RTX 5070 12 GB, holding `C:\inference-engine\.notes\gpu.lock`, one model process at a time, with the idle check before every run. Context 8192, q8_0 KV, temperature 0, uncapped replies, `--verbose`. The harness is `.notes/tree-fix/gate_measure.py`, driven by `.notes/rfix-lookup/m.py`.
- **Base:** the origin/main binary (7cdd905). **Candidate:** this branch.
- **Unmeasurable window.** Unreal Editor held about 3–4.4 GB of VRAM for the first 20 minutes. The DSpark process then spilled into system RAM: placement still reported 40/40, but decode ran at 9.6–68 tok/s. I used that window only for deterministic pass counts, and took timing only after it freed.
- Raw output is in `C:\inference-engine\.notes\rfix-lookup\` (`rows.jsonl`, `*.out`, `*.err`).
- `cargo fmt --check`, `cargo check`, `cargo clippy -- -D warnings` and `cargo build --release` all pass with zero warnings.
