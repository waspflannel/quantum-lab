# Review fix 14: functions as steps (2026-11-17)

Qwen3-14B Q4_K_M, RTX 5070 12 GB. Base `origin/main` at `dbe4f93`. Review item E17 (cleanup item 17) of `docs/reviews/full-review-2026-11-17.md`: each long public function now reads as a short list of named steps.

## What changed

Pure restructuring; every kernel launch, allocation and host step runs in the same order.

| Function | Steps now |
|---|---|
| `Session::new` | `head_vocab`, `fit_context_for_run`, the prompt check, `load_dspark`, `load_target` (target upload, KV reserve, head attach, graph capture) |
| `Session::reply` | `prefill`, `decode` (the token loop), `emit_round` (one speculative or plain round), `finish_speculation`, the speed lines. The loop's `pending` queue is `round_tokens`. |
| `batch::run` | `encode_prompts`, `fit_lane_context`, `report_lane_capacity`, `lane_samplers`, `prefill_lanes`, `Lanes::next_step`, `sample_step`, `report_lanes` |
| `parse_args` | `Args::default`, `read_flags` (`switch`, `set_value`), `check_args`. `Args::speculates()` replaces three copies of `draft_model.is_some() \|\| lookup != 0`. |
| `Speculation::step` | `guess_limit`, `propose` (lookup chain or DSpark block), `verify`, `commit` |
| `DSpark::block_pass` | `run_block_layers`, `project_block_logits`, `markov_step` per slot |
| `DSpark::new`, `DSpark::footprint` | `upload_layers`, `markov_rows`; `layer_bytes`, `q4k_bytes` |
| `Model::new` | `place_layers`, `place_head`, `register_embedding` |
| CPU `attention` closure | `visible_positions`, `score_keys`, `mix_values` |

The DSpark block graph captures the same kernels in the same order, so the captured graph is unchanged.

## Correctness (40/40 layers on GPU in every run)

Context 8192, q8_0 KV, temperature 0. Base is `origin/main`'s `jinference.exe`; candidate is this branch.

| Workload | Check | Result |
|---|---|---|
| DSpark chat-essay | base vs candidate, 3 reps each | identical; identical to plain essay |
| DSpark slow-html | base vs candidate, 5 reps each | identical; identical to recorded plain HTML (`.notes/rfix-pin/plain-html-1.out`) |
| Plain essay | base vs candidate | identical |
| Copy document-copy | base vs candidate | identical |
| `--batch-prompts`, 2 lanes, 64 tokens | base vs candidate | identical |

Speculation lines were identical in every run: essay 1084/1957, 564 passes; HTML 1712/2798, 585 passes; copy doc 3008/3617, 150 passes.

## Speed (decode tok/s, interleaved)

GPU at 1307 MiB and 3% before the runs.

| Workload | base | candidate | Δ median |
|---|---|---|---:|
| DSpark essay (3 pairs) | 137.8, 147.8, 148.2 (median 147.8) | 147.9, 147.5, 148.1 (median 147.9) | +0.1% |
| DSpark slow-html (5 pairs) | 186.9, 187.2, 187.3, 182.3, 187.0 (median 187.0) | 186.5, 182.7, 187.0, 186.9, 187.1 (median 186.9) | −0.1% |
| Plain essay | 63.4 | 63.4 | 0.0% |
| Copy doc | 448.4 | 448.7 | +0.1% |

Flat, as expected for a restructuring that leaves every GPU launch alone: no regression, and no speed win to claim. The 137.8 and the two ~182.5 runs are single-run dips that hit both binaries.
