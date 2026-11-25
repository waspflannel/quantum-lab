# Full project review: Jinference — 2026-11-17

Report only. Base `origin/main` at `0eed5a4` (includes #61 attention, #62 down, #64 gate/up, #65 O, #66 RMSNorm). Every stage (reading, analysis, writing) used claude-fable-5-2 at high effort. No source file was changed and no model ran on the GPU; every number below comes from `results/` unless marked as a check run in this review.

## Executive summary

**Overall grade: B+.**

| Area | Grade | One line |
| --- | --- | --- |
| Tokenizer, weight loader, CPU kernels | A− | Reads like AGENTS.md asks: step-list entry points, computed tables, typed parsing, explained `unsafe`. |
| GPU launchers and CUDA kernels | A− speed and evidence, B readability | Plain decode sits at about 92% of the DRAM byte floor and beats llama.cpp; bit-identity is checked on every change. The kernels pay for it in template depth, mode flags and hand-mirrored constants. |
| Model, speculative decoding, CLI | B | Correct as far as traced, but it carries every experiment ever tried, passes pass mode through mutable `Gpu` fields, and has eight functions of 85–150 lines. |
| Scripts and benchmarks | C | `run.ps1` is good. `benchmarks/` is 97% vendored C++ nothing builds, plus a committed bench AGENTS.md forbids, and `ab.ps1` records crashes as 0 tok/s. |
| Docs | D+ | `kernel-speed/` is excellent. `DESIGN.md`, the component docs and three wikis describe a 32B CPU-offload project with "no trained heads"; DSpark appears nowhere under `docs/`. |
| Build setup | B+ | 12 dependencies, all used; lockfile tracked; clippy clean at `-D warnings`. No toolchain pin, and `cargo build` never compiles the kernels. |
| Results and measurement discipline | A− | Interleaved A/B, byte-identity checks and honest negative results. Three files are stale or still TODO. |

What matters most:

1. **The engine is fast and close to its floor.** Plain decode runs 62.5–64.4 tok/s against llama.cpp's 60.6–62.9, at about 92% of the byte floor. DSpark chat runs about 145 tok/s on the essay and 174 on HTML, about 82% of the byte floor for its acceptance rate. Kernel tuning has roughly 4–7% left; the head's acceptance sets the rest.
2. **The cheapest speed win is a policy line, not a kernel.** Any 5-gram lookup hit replaces the DSpark block (`src/model/speculative/mod.rs:194-195`). `results/dspark-2026-11-17.md` already measured HTML at 159.7 tok/s without lookup against 145.4 with it (+9.8%), while document copy needs lookup.
3. **One kernel family has no committed evidence.** The decode mmq (exact passes of 12+ tokens: copy mode's 32-token verify and 16-lane batch) is documented as not bit-identical to the matvec, and `results/decode-mmq-2026-11-12.md` and `results/batch-scale-2026-11-12.md` are still TODO tables.
4. **Bit-identity between decode and verify rests on unpinned code in two places.** The two RMSNorm bodies agree only because NVRTC contracts both the same way today (checked in this review), and a dozen constants are mirrored by hand between `.cu` and `.rs`.
5. **The docs tell every agent to start from the wrong project.** AGENTS.md says to read `docs/DESIGN.md` first; it says the goal is Qwen3-32B and that trained heads are out of scope.
6. **About 19,250 lines can go without any product decision**, 18,216 of them a vendored llama.cpp tokenizer that does not build. About 1,500 more go if the dominated speculative modes are retired.

## 0. Checks run, scope and limits

| Check (worktree at `0eed5a4`) | Result |
| --- | --- |
| `cargo fmt --check` | Pass, no diff |
| `cargo check` | Pass, no warnings |
| `cargo build --release` | Pass, no warnings |
| `cargo clippy -- -D warnings` | Pass |
| NVRTC compile of all four kernel families for `compute_120` (CPU only, throwaway probe, not committed) | Pass: forward 45 kernels, mmq 3, draft 2, EAGLE 27 |
| `C:\inference-engine`: `git checkout main && git pull && cargo build --release` | Fast-forwarded `bba3512` → `0eed5a4`, build passed, untracked `results/batch-scale-run.md` untouched |

The combined #65 + #66 tree builds clean. The NVRTC probe was added because `cargo build` only embeds the `.cu` files as strings; they compile at startup, so the four cargo commands cannot catch a kernel that no longer compiles. The probe used the same sources, order and options as `kernel_cache.rs` and NVRTC 12.8 from the usual torch folder.

Not run: `cargo test` (the request listed four commands; the tests need `models/tokenizer.json`), any model, any profiler, ptxas. Register counts are quoted from results files.

Coverage: every line of `src/` (Rust and `.cu`), `tests/`, `scripts/`, `benchmarks/ab.ps1`, `benchmarks/vs-llama`, `Cargo.toml`, `.cargo/config.toml`, `.gitignore`, AGENTS.md, `docs/DESIGN.md`, the component docs, `docs/kernel-speed/*`, and the kernel-profile, kernel-fix and DSpark results files. Limits: the four long wikis (gpu-forward, memory, scale-to-32b, weight-loader) were checked for dead code references and status claims, not read line by line; the vendored C++ under `benchmarks/llama-tokenizer` was sized, not read; `src/model/draft_vocab.txt` was not read; older results files were read only where a finding depends on them.

## 1. Code quality

### 1.1 Structure and module boundaries

The top-level split is right: `tokenizer`, `weightloader`, `cpu`, `gpu`, `model`, `cli`, each with one job. The GPU side follows its own rule exactly: one `.cu` per kernel family with a launcher `.rs` of the same name, four NVRTC modules that compile only when a mode loads them, and no kernel name anywhere in `src/model`. `src/model/on_gpu.rs` is the best file in the repo: `Route` and `route()` turn the matvec / mmq / GEMM choice into one readable decision.

Weak points:

- **Pass mode travels as mutable fields on `Gpu`.** `packed_verification` and `tree_nodes` (`src/gpu/mod.rs:46,48`) are set and cleared around a call (`src/model/graph.rs:54-60`, `src/model/batch.rs:228-232`), and kernel dispatch reads them (`Gpu::is_exact`, `src/gpu/attention.rs:105`). A batch step sets "verification" to get the exact route, which is a misnomer. `Rows` already describes a pass and carries `whole_pass` and `lane_tables`; the flag belongs there.
- **`Model` has 34 fields** mixing target-only, drafter-only (`draft_candidates`, `candidate_slot`) and head-capture state.
- **`lib.rs` exposes four whole module trees** (`src/lib.rs:3-6`) because `main.rs`, the bins and the tests are separate crates. No `pub` item ever gets a dead-code warning, which is how unused surface survives (section 2).
- **`eagle.cu` / `eagle.rs` hold DSpark's kernels** (`markov_step`, `row_tokens`). The family is really "feature-reading draft heads", and DSpark is the default one.
- **`Matrix<D>`** is defined in the GGUF parser (`src/weightloader/gguf.rs:48`) but used only by `gpu` and `model`.

### 1.2 Dead and duplicated code

Duplication that matters, most valuable first:

- `src/model/dspark.rs:359-399` re-implements `on_gpu::run_layer` (`src/model/on_gpu.rs:41-71`) step for step. The only difference is `whole_pass: true`, which `norm::rope_store` never reads.
- Graph capture (sync, begin, run, end, check, upload) is written four times: `src/model/graph.rs:124-136`, `src/model/batch.rs:224-235`, `src/model/dspark.rs:336-344`, `src/model/eagle3.rs:258-266`.
- The VRAM scratch formula is mirrored by hand in three places (`src/model/placement.rs:175-179`, `src/model/dspark.rs:208-213`, `src/model/eagle3.rs:148-152`), each restating what `Gpu::new` allocates, with literals `67` and `33`. DSpark has about 30 MiB of margin, and drift silently moves a layer to the CPU (120 → 44 tok/s).
- Kernel-side: SwiGLU is written out twice in `prefill.cu` (`:162`, `:272`) beside `swiglu()` and `store_output()` in `common.cu`; `centered_q6` (`prefill.cu:21`) and `q6_signed` (`mmq.cu:132`) are the same function; the block argmax reduction is in both `sampling.cu:19-32` and `draft.cu:45-58`; `store_q8` (`common.cu:77`) and `store_rmsnorm_q8` (`norm.cu:53`) implement one contract two ways.
- The Q8 group quantizer exists three times on the host with two rounding modes: `round()` in `src/model/kv/format.rs:47-63` and `src/model/quantize.rs:36-60`, `round_ties_even()` in `src/cpu/mod.rs:49-62`.
- Tree depth is computed three ways (`src/model/forward.rs:99-106`, `src/model/on_cpu.rs:55-61`, `src/model/speculative/tree.rs:40-46`).
- `EagleLayer` repeats `DSparkLayer`'s eleven fields (`src/weightloader/eagle3.rs:7-23`, `src/weightloader/dspark.rs:7-19`).

Dead or dominated code is in section 4 (ponytail), since most of it is a product decision.

### 1.3 Error handling

Good overall: `Result` with `?` for runtime failures, `expect("what")` for bugs, typed serde enums doing the rejecting. Exceptions:

- `src/cli/batch.rs:27`: `.max().unwrap()` panics on an empty `--batch-prompts` file, which is user input.
- `src/timings.rs:116`: `expect` on a GPU `synchronize()`, a runtime-fallible call.
- Bare `unwrap()` where AGENTS.md asks for `expect("what")`: `src/model/speculative/mod.rs:167,266,283,293,319,373,388,411,420`, `src/cli/session.rs:261,312`, `src/model/dspark.rs:272`, `src/model/eagle3.rs:217`, `src/main.rs:38`, `src/gpu/matvec.rs:110,184`, `src/tokenizer/added.rs:31`, `src/tokenizer/bytemap.rs:15`.
- `benchmarks/ab.ps1:43-47`: a crashed run or an unknown mode becomes `0.0` and silently drags the median (`$ErrorActionPreference = 'Continue'`, no `$LASTEXITCODE` check).

### 1.4 Unsafe and FFI hygiene

Strong. `Launch::run` has a `# Safety` contract and every launcher's `unsafe` block carries an "Arguments match `<kernel>`" line. `MappedHost`, the pinned copies, the mmap and `console.rs`'s hand-declared kernel32 calls all explain validity and lifetime. `simd.rs` has one module-level argument enforced by `compile_error!`.

Gaps:

- **Launch arguments are untyped 8-byte slots.** Nothing checks order or type against the kernel; the comment is the only guard. The specialized kernels take unnamed dummy parameters (`matvec.cu:407`, `:464`) so one launcher call fits two signatures. Acceptable, but it makes the `-D` constant fix in section 3 more valuable.
- **Stated lifetime contradicted by field order.** `draft_head.rs:24`, `dspark.rs:83` and `eagle3.rs:62` say the target outlives the head, but `Session` declares `model` before `speculation` (`src/cli/session.rs:56-57`), so the target and its registered embedding drop first. Benign on a normal exit; on an error path the head stream may still be reading.
- `src/model/kv/format.rs:90` `from_half` is `unsafe` with no `///` and no safety line. `src/bin/profile.rs:162,166-167` dereferences CUPTI records with no validity note. `src/weightloader/gguf.rs:73` gives its reason but not in the `SAFETY:` form used at `safetensors.rs:46`.
- `src/cpu/simd.rs:41-58,82-106`: `unsafe` blocks wrap whole loops including the caller's callback; narrow them to the intrinsics.
- `src/cli/console.rs:156-171` does not say that `on_ctrl_c` runs on a thread Windows injects, which is why its flags are atomics.

### 1.5 Naming and comments

Names are mostly role-accurate (`covered_to`, `pending`, `whole_pass`). Comments explain why, often with the measurement that justified the choice, which is exactly the standard. Problems are listed with locations in section 2; the pattern is drift: comments that describe an earlier state of the code (seven in `src/model`, a few in the kernel sources), and a few names that mislead (`is_exact` for a route documented as not bit-identical, `Timer::startup` for stopping a timer, `pending` for two different things in `session.rs`).

### 1.6 The CUDA kernels as code

They are dense but honest. Each file opens with what the family does and where the idea came from (llama.cpp mmvq/mmq, ninfer, with licenses). Each non-obvious choice carries its measurement. Rounding is pinned where it matters (`q4_slot`, `q6_slot`, `swiglu`).

Costs:

- `matvec.cu` is three template parameters deep (`Count`, `Rows`, `Q8`) plus a runtime `type`, gated by `#ifndef EAGLE_HEAD`. The Q8 parameter exists for the draft heads' Q8_0 weights; in the default path that is one matrix (DSpark's Markov `W2`).
- `attention` (`attention.cu:99`) is one 165-line kernel with 19 parameters serving five modes: dense prefill, split decode, tree verification, batch lanes and `whole_pass`.
- The `_5120` specializations (`matvec.cu:369-472`) repeat the generic kernels' load, dot and reduce logic for one shape. That is a measured trade for gate/up; for O it is not yet (section 3).
- Constants are mirrored by hand across the language boundary (section 3, risk R3).

### 1.7 Scripts and benchmarks

`scripts/run.ps1` is a clean launcher: accurate header, `ValidateSet` modes, `Assert-File` before launch, defaults that cite results files. `scripts/draft-vocab.py` generates its table and records provenance.

The rest is weak. `scripts/test-batch-scale.ps1` is a 217-line one-shot probe that runs `Invoke-Expression` on lines of an untracked file (`:31-34`), defaults to a path inside another worktree (`:15`), and bakes old numbers into its output (`:179,187`). The uv-cache NVRTC path is hard-coded three times (`run.ps1:91`, `test-batch-scale.ps1:36`, `ab.ps1:16`); a `uv cache prune` breaks all three. `benchmarks/ab.ps1` has no DSpark or copy workload, so the mode Jaden runs is never A/B'd by the standard script.

### 1.8 Docs

`docs/kernel-speed/negative-results.md` and `iteration.md` are the best documents here: every rejected experiment has numbers, a decision and a retry condition. `muse-okc-ref.md` is clear about what transfers.

Everything else is stale:

- `docs/DESIGN.md:7,11,13,96,103` says GPU work comes later, the goal is Qwen3-32B, only 0.6B was available, no trained heads are required, and trained EAGLE heads are out of scope. Line 113 then adopts an EAGLE3 head for 14B. DSpark is documented only in `scripts/run.ps1` and one results file.
- `docs/DESIGN.md:120` says "No unit tests or code tests of any kind" and cites a `jinference info` command that does not exist. AGENTS.md says `tests/flow.rs` is the main test and to run `cargo test`. Jaden's standards say no automated tests. One of the three has to give.
- Component statuses are wrong: 0 and 1 say "Not started", 3 says runtime verification pending, 4–7 say "0.6B only, 32B pending".
- Wikis link code that no longer exists: `docs/scale-to-32b/WIKI.md:170,176` (`src/gpu/kernels.cu`, `MAX_PER_LANE`, `CONTEXT_LEN`), `docs/memory/WIKI.md:100,371`.
- `docs/weight-loader/TODO.md` is wrong on every row (it says the safetensors loader is deleted; it exists).
- AGENTS.md drift: it cites `read_header` and `split_into_single_chars`, neither of which exists; says `lib.rs` re-exports only `encode` and `encode_batch`; uses "`thread::scope` … without `rayon`" as its example while rayon is now a dependency; says "no benches" and "no other test files" while `benchmarks/` and `src/bin/{numerics,profile}.rs` exist.
- `results/dspark-2026-11-17.md:12` still says DSpark is optional and the chat default is unchanged; `results/kernel-fix-kfix-o-2026-11-17.md:18` still says the PR stays in draft.

### 1.9 Build setup

Lean and reproducible where it counts: 12 dependencies, each with a real use site; cudarc pinned with default features off; `Cargo.lock` tracked; the AVX2/FMA/F16C flags explained. Gaps:

- No `rust-toolchain.toml` or `rust-version`, though the code uses `as_chunks` (stable since 1.88).
- `Cargo.toml:20-23`: all three dev-dependencies duplicate `[dependencies]`.
- `cupti` is enabled in cudarc only for `src/bin/profile.rs`, which cannot profile DSpark and was bypassed for nsys in the last profile.
- No `.gitattributes`: `results/comp-07-speculative-decoding-2026-11-10.md` has CR CR LF line ends, and `docs/DESIGN.md:3` has double-encoded mojibake.
- Kernels are only compiled at run time. A change that breaks a `.cu` passes all four cargo gates.
- Commit subjects: 44 of 176 non-merge commits lack the trailing period AGENTS.md asks for. All 70 merges are merge commits; no squash-style subject was found.

## 2. Adherence to Jaden's coding standards

Verdict scale: **Pass**, **Mostly** (small local fixes), **Partial** (a pattern needs work), **Fail**. AGENTS.md is the project's explicit rule set, so where it and the portable standards disagree the conflict is named instead of resolved.

### Tokenizer — Pass

| Location | Rule | Fix |
| --- | --- | --- |
| `src/tokenizer/mod.rs:1-9`, `src/lib.rs:3-6` | Keep modules private; `lib.rs` re-exports only entry points | Move the CLI behind one lib entry point, or change the AGENTS.md sentence to match. |
| `src/tokenizer/chat.rs:12-15,61` | No "for later" code: `Role::System/Assistant/Tool` and `add_generation_prompt` are used only by `tests/flow.rs` | Keep only if multi-role rendering is a goal; say so in the `///`. |
| `src/tokenizer/added.rs:12`, `loader.rs:8,14`, `chat.rs:10,18` | Unused `Debug`/`Clone`/`PartialEq` derives | Remove. |
| `src/tokenizer/loader.rs:20` | `load(path: &str)` while every weight loader takes `&Path` | Take `&Path`; drops four `to_str().expect()` in tests. |
| `src/tokenizer/chat.rs:6`, `charclass.rs:18`, `added.rs:45` | Comments in sync: "Qwen3-8B", cites removed `fancy-regex`, opaque "No angle-bracket skip." | Rewrite. |

### Weight loader — Pass

| Location | Rule | Fix |
| --- | --- | --- |
| `src/weightloader/eagle3.rs:7-23` | Share repeated nontrivial structure | Reuse `DSparkLayer` and one `take_layer(prefix)`. |
| `src/weightloader/safetensors.rs:21,58` | Narrow surface: `pub dtype` read only in-file; `head` parameter only decorates an error | Make private; drop the parameter. |

### CPU kernels — Mostly

| Location | Rule | Fix |
| --- | --- | --- |
| `src/cpu/mod.rs:163-218` | Small named functions: `attention` is a 55-line closure with seven parameters | Extract `visible_positions`, `score_keys`, `mix_values`. |
| `src/cpu/mod.rs:225` | Names and values in sync: hard-coded theta `1_000_000.0` while `norm_rope_heads` takes `config.rope_theta` | Pass theta. Same literal in `src/gpu/attention.cu:295`. |
| `src/cpu/mod.rs:10,51` | State the fact relied on | One `///` each: `HEAD_DIM` is Qwen3's, and every `cols` is a multiple of 256 so `as_chunks` drops nothing. |
| `src/cpu/mod.rs:192-203` | Two paths, one contract | The CPU path skips window re-rotation when `parents` is non-empty; the GPU path does not. Only `src/cli/args.rs:182-188` keeps them equivalent. State it, or delete the window (section 4). |

### GPU launchers and kernels — Mostly

| Location | Rule | Fix |
| --- | --- | --- |
| `src/gpu/mod.rs:46,48`; `src/model/graph.rs:54-60`; `src/model/batch.rs:228` | Make handoff of mutable state explicit | Carry `exact` and `tree_nodes` in `Rows`; delete the fields. |
| `src/gpu/mod.rs:133` and `src/model/on_gpu.rs:15` | One constant, not two: `12` and `MMQ_MIN_TOKENS` | `is_exact` uses the constant. |
| `src/gpu/mod.rs:86-87`; `src/model/placement.rs:177-178`; `src/cli/args.rs:129` | Name values: `33`, `67`, `16` | `MAX_VERIFY`, `PAGE_TOKENS`. |
| `src/gpu/matvec.rs:24-25,34,44,110,184` | No config for one case: `Option<[CudaFunction; N]>` switched on `suffix.is_empty()`, then `unwrap()` | A `Specialized` struct only the forward module loads. |
| `src/gpu/matvec.rs:13,16` vs `src/gpu/matvec.cu:412-418,469-480` | Compute tables, don't hand-write them: tile rows repeated in both languages, and `GATE_UP_5120`'s pair counts must equal `TILE_ROWS[..].1` with nothing saying so | Emit the tables into the kernel source as `-D` defines, or at least state the coupling. |
| `src/gpu/prefill.cu:162,272` | Call the existing helper | `store_output(out, sum, operation)` and `swiglu(gate, up)`; check prefill PPL after, since the pinned add can move last bits. |
| `src/gpu/prefill.cu:21` / `src/gpu/mmq.cu:132` | Replace, don't keep both | One `q6_signed` in `common.cu`. |
| `src/gpu/sampling.cu:19-32` / `src/gpu/draft.cu:45-58` | Share repeated nontrivial behavior | One `block_argmax` in `common.cu`. |
| `src/gpu/common.cu:77` / `src/gpu/norm.cu:53` | Replace, don't keep both | If the integer-reduction store is bit-equal (results say so) and faster, use it for every caller. |
| `src/gpu/prefill.cu:1` | Comment in sync: "16+ tokens", code routes from 12 | Fix. |
| `src/gpu/norm.cu:65` | Comment says what the code does: "Keep the original 1024 lane chains…" is an instruction from the change, not a description | "RMSNorm for 5120 channels and 2–8 tokens: each thread keeps its five inputs in registers…". |
| `src/gpu/mmq.rs:29` vs `src/gpu/mmq.cu:273-275` | Comments agree: "96 registers" vs "88-90" | Record one number with the NVRTC version. |
| `src/gpu/eagle.cu:2,11,89` | Comment and naming: a run-on header line; literal `5` feature slots; kernel `row_tokens` takes a parameter also named `row_tokens`, beside `row_token()` in `common.cu` | Wrap; define `FEATURE_SLOTS`; rename the kernel `map_candidate_rows`. |
| `src/gpu/kv.cu:12,16-17,24-25`; `src/gpu/attention.cu:36,39` | Name values: KV formats are bare `0`, `1`, `2` | `#define KV_F32 0` etc., from the Rust enum. |
| `src/gpu/mod.rs:132` | Name the actual operation: `is_exact` covers the mmq route, which its own header says is not bit-identical | `uses_decode_route`. |
| `src/gpu/mod.rs:397-410` | Keep helpers near their caller: `token_kernels` is used only by `matvec.rs` | Move it. |
| `src/gpu/kernel_cache.rs:137-164` | Trust the inputs: trailing self-hash, `create_new` against links, temp file and rename for a per-user cache the engine wrote | Temp file and rename is enough; a PTX that fails to load already recompiles. |

### Model and speculative decoding — Partial

| Location | Rule | Fix |
| --- | --- | --- |
| `src/model/dspark.rs:359-399` | Call the existing one | `on_gpu::run_layer(gpu, config, &layer.weights, &rows, work, BLOCK)` with `whole_pass: true`. |
| `src/model/speculative/lookahead.rs`, `tree.rs:101-182`, `adaptive.rs`, `src/model/kv/prompt.rs`, the streaming window | Replace, don't keep both; no "for later" code: each lost its measurement or was never measured, and DSpark rejects most of them | Jaden's decision (section 4); DESIGN.md lists them as component deliverables. |
| `src/model/speculative/mod.rs:160-246`; `src/model/dspark.rs:92-178,348-449`; `src/model/mod.rs:199-289` | A public function reads as a list of steps | Split `step` into propose / build tree / verify / reconcile; extract `load_target`, the Markov slot loop, the footprint. |
| `src/model/graph.rs:124-136` and three copies | Share repeated behavior with one contract | `Gpu::capture(|| …) -> Result<CudaGraph>`. |
| `src/model/placement.rs:175-179` and two copies | Compute, don't hand-mirror | `Gpu::scratch_bytes(quantized_len, parts_len)` beside `Gpu::new`. |
| `src/model/dspark.rs:115-116` | Comment true to behavior: `grow_gpu(context + BLOCK)` is clamped to `page_limit()` (`src/model/kv/on_gpu.rs:26`), so `+ BLOCK` does nothing; the real guard is `Limits.scratch = MAX_VERIFY` | Drop `+ BLOCK`, point the comment at the scratch rows, and state that `BLOCK <= scratch`. |
| `src/model/mod.rs:174`; `placement.rs:56,104-105,161-162`; `dspark.rs:50`; `forward.rs:256`; `weights.rs:200` | Comments in sync (seven stale) | Rewrite each. |
| `src/model/batch.rs:236`; `src/model/kv/prompt.rs:67` | No diagnostics on main: unconditional prints beside siblings gated on `verbose()` | Gate or delete. |
| `src/model/dspark.rs:261` | Name roles: returns `(u32, f32, f32)` | A `Guess { token, log_probability, accepted }` struct. |
| `src/model/forward.rs:60`; `src/model/dspark.rs:36` | Keep private: `pub fn extend`, `pub const BLOCK` have in-crate users only | `pub(crate)` / `pub(super)`. |
| `src/model/on_cpu.rs:55,80`; `src/model/speculative/adaptive.rs:96-108` | No one-letter names outside tiny scopes | `token`, `length`. |

Clean on the rules that are easy to break: no env-var A/B switches, no single-impl traits, no counters threaded as `&mut`, no kernel names in model code.

### CLI — Mostly

| Location | Rule | Fix |
| --- | --- | --- |
| `src/cli/session.rs:76-198,205-296`; `src/cli/batch.rs:14-139`; `src/cli/args.rs:74-225` | List of steps | Extract `fit_context_for_run`, `verify_widths`, `emit_round`; `load_drafter` then no longer needs `#[allow(clippy::too_many_arguments)]`. |
| `src/cli/session.rs:56-57` | Explicit ownership and release order | Declare `speculation` before `model`. |
| `src/cli/batch.rs:27` | Recoverable error for invalid input | `.ok_or("no prompts in the file")?`. |
| `src/cli/batch.rs:55-60`; `src/cli/session.rs:37` | No diagnostics on main: a lane-capacity table on every batch run; a print inside the predicate `Limits::allow` | Delete; print at the caller through `Console`. |
| `src/cli/session.rs:238` | Name by role: `pending` is a queue of emitted tokens here and the uncached last token everywhere else | `round_tokens`. |
| `src/cli/args.rs:182` and `src/cli/session.rs:83-85` | One predicate, not two | `Args::speculates()`. |

### Timings, bins, tests — Partial

| Location | Rule | Fix |
| --- | --- | --- |
| `src/timings.rs:34-48` | Compute tables: `STAGE_COUNT = 12` and `LABELS` kept in step with `enum Stage` by hand; a new variant panics only under `--timings` | `fn label(self) -> &'static str` with a `match`. |
| `src/timings.rs:160` | Name the operation: `Timer::startup(name)` stops a timer | `stop_startup`. |
| `src/bin/profile.rs` (whole file) | Throwaway probes are not committed; it also cannot run DSpark | Delete with the `cupti` feature, or name the exception in AGENTS.md. |
| `src/bin/profile.rs:45,63,134` | Name values and units: `+ 66`, `.max(33)`; `record` returns seconds or tok/s depending on an argument | Constants; return wall time. |
| `src/bin/numerics.rs:17-57` | List of steps: one mode inline in `main`, the other a named function | Extract `compare_prefill_with_decode`. |
| `tests/flow.rs`, `tests/verification/` | **Conflict.** AGENTS.md requires both and says to add each component's cases; Jaden's standards say no automated tests; DESIGN.md says none of any kind. Only tokenizer cases exist. | Decide once; delete the losing text. Until then they are compliant with AGENTS.md. |

### Scripts and benchmarks — Partial

| Location | Rule | Fix |
| --- | --- | --- |
| `benchmarks/vs-llama/` (430 lines, own lockfile) | AGENTS.md: no benches, no differential tests; `sym` uses `transmute_copy` with no safety comment (`src/main.rs:31-36`) and pokes byte 64 of an opaque struct (`:80-86`) | Delete, or state the exception. |
| `benchmarks/llama-tokenizer/` (18,216 lines) | `docs/llama-cpp-ref.md:3`: "Never copy its code into inference-lab" | Delete; the ref doc already names the commit. |
| `benchmarks/ab.ps1:14,43-47` | Do not swallow errors | Check `$LASTEXITCODE`; print `FAILED`. |
| `benchmarks/ab.ps1:9,19-25` | Compare equivalent workloads: no DSpark or copy mode | Add `dspark` and `copy`; drop `draft17`. |
| `scripts/test-batch-scale.ps1:31-34,15,179` | Reproducible setup: `Invoke-Expression` on an untracked file; default path in another worktree; baked-in history | Run once, record the medians, delete the script. |
| `run.ps1:91`, `test-batch-scale.ps1:36`, `ab.ps1:16` | One definition: the uv-cache NVRTC path three times | Copy the two DLLs to a stable folder, or define the path once. |
| `scripts/draft-vocab.py:22-27` | Reproducible inputs: reads `resolve/main` with a hard-coded byte count | Pin a revision hash. |

### Docs and build — Fail (docs), Mostly (build)

Listed in 1.8 and 1.9. The docs fail the one rule that matters for them: "keep comments, names, and examples synchronized with actual behavior".

## 3. Kernel judgment

### How to read the numbers

Byte floor = compulsory bytes / 604 GB/s, the cold-read probe. Compute floor uses NVIDIA's advertised 246.9 int8 TOPS and 61.7 f16 TFLOPS. Both are optimistic lower bounds, not counters. "Credit" is the profile's non-overlapping time per emitted token; it is the right number for ranking because programmatic dependent launch makes inclusive durations overlap.

The profile (`results/kernel-profile-2026-11-17.md`) predates all five kernel fixes. The "after fixes" column scales it by each fix's own measurement. It is an estimate: nobody has re-profiled the merged tree.

DSpark essay, µs per emitted token:

| Family | Profile credit | Floor | Floor / credit | After fixes (estimate) |
| --- | ---: | ---: | ---: | --- |
| gate/up | 2497 | 2292 | 92% | ≈2390, 96% (#64: 2.672 → 2.556 ms credited) |
| down | 1691 | 1404 | 83% | ≈1620, 87% (#62: −87 µs/token end to end) |
| output head | 367 | 364 | 99% | unchanged |
| QKV | 572 | 488 | 85% | untouched |
| O | 460 | 338 | 73% | unknown (#65 could not isolate it in-graph) |
| attention + merge | 733 | 60 | 8% | ≈460, 13% (#61: target −38%) |
| norm / RoPE / quantize | 180 | 25 | 14% | ≈150 (#66: RMSNorm −22%) |
| argmax | 11 | 2 | 15% | unchanged |
| draft, with catch-up | 1199 | 656 | 55% | ≈1040 (#61: draft attention −62%; #64 at T=7) |
| wall not covered by kernels | 180 | — | — | unchanged |

Two totals frame everything else:

- **Plain decode (T=1):** floors sum to 14.35 ms per token; the engine runs about 15.6 ms (64 tok/s). That is **92% of the byte floor**. There is nothing left here but fewer bytes.
- **DSpark essay:** floors sum to 5.63 ms per emitted token (177.7 tok/s); the engine runs 6.9 ms (145 tok/s). That is **82% of the byte floor** at 55% acceptance and 2.92 tokens per pass. Perfect kernels would add at most 22%; a realistic share is 4–7%.

### Projections by dp4a: `matvec.cu` (Q4_K, Q6_K, Q8_0)

**What it does.** Decode, verification and batch passes under 12 tokens. Each thread owns 16 code bytes of a 256-weight block; integer dots per 32-value group against int8 activations, then one float scale per group. Seven width instantiations (1, 2, 4, 5, 6, 8, 16 tokens) with 1–4 rows per block; passes of 4+ tokens share one activation load across the tile's rows. Three entry points per width: `matvec` (O, down, head, and the draft's K, V, `fc`), `qkv` (Q, K, V in one launch), `gate_up` (paired rows with SwiGLU).

- **Q4_K** (`load_q4`, `q4_slot`): the scale header and one 16-byte code slot per thread, loaded evict-first so weights do not push activations out of L2.
- **Q6_K** (`load_q6`, `q6_slot`): weights are repacked at upload into four whole-matrix planes so every load is aligned. Bytes are only moved.
- **Q8_0** (`load_q8`): rows repacked as codes then f16 scales, compiled only into the EAGLE module. In the default path this serves one matrix, DSpark's 33061×256 Markov `W2`.
- **5120-column specializations** (`gate_up_5120_*`, `output_5120_*`): a 5120-column row is exactly 20 blocks, one per eight-thread group in five warps, so the block needs no K loop and one barrier. They cut registers enough to fit more blocks per SM.

**Floor.** At T=1 it is at the DRAM floor: gate/up 98.5%, down 98.0%, head 101%, O 90%, QKV 87% (plain essay). At verify widths it drops as registers rise: gate/up about 96% after #64, down about 87% after #62, QKV 85%, O 73% before #65, the draft's T=7 projections 72–75%. The cause is the same everywhere it was traced: at 5–8 tokens the generic kernels need 114–124 registers, so only two 256-thread blocks fit an SM and nothing hides load latency.

**Correctness risks.**

- The invariant is that a (row, token) sums in the same order in every instantiation, so verify equals decode bit for bit. The generic path keeps it by construction (`block_total`). The `_5120` kernels re-implement the reduction by hand and state that the order matches (`matvec.cu:385,420-421`); the results confirm it bit for bit. It is now two reductions to keep in step.
- `output_5120_*` ignores its `tokens` argument and always computes `Count` tokens (`matvec.cu:384`); correct only because the launcher picks it for exactly that width (`matvec.rs:108`).
- `TILE_ROWS` and `OUTPUT_TILE_ROWS` in `matvec.rs` must match the macro arguments in `matvec.cu`. A mismatch gives wrong rows, not an error.
- Rows never clamp in `qkv_rows`, relying on the stated fact that Qwen3's Q and KV widths are multiples of 128.

**Readability.** B. The comments are good and the helpers are well named, but following one launch means holding `Count`, `Rows`, `Q8`, `type` and the `EAGLE_HEAD` gate at once.

**Change next.** In order: re-measure #65; give down its own rows-per-width table (below); a QKV specialization for 5120 columns on the #64 pattern; then stop. The profile's microbenchmark already shows mmq loses at every width DSpark uses.

### Projections on int8 tensor cores: `mmq.cu` (Q4_K, Q6_K)

**What it does.** Exact passes of 12 or more tokens: copy mode's 32-token verify and 8/16-lane batch steps. A warp owns a 16-row × 16-token tile, multiplies with `mma.sync` int8, and keeps the next unit of weights loading while the current one multiplies. The float epilogue follows llama.cpp's mmq.

**Floor.** Unknown on this PC. `results/decode-mmq-2026-11-12.md:119` and `results/batch-scale-2026-11-12.md:96` are TODO tables, and `scripts/test-batch-scale.ps1` exists to fill them. The only recorded numbers are estimates and the profile's small-T microbenchmark, where it loses by 3–33% at T ≤ 8 (it is never dispatched there).

**Correctness risks.** The highest in the repo.

- Its header says sums are not bit-identical to the matvec's and that "greedy tokens are what must match". The check that would show it (16 of 16 lanes equal to plain decode) has no committed result.
- Copy mode verifies through it. The kernel-fix runs compared copy output between two binaries, never against plain decode.
- `Gpu::is_exact` returns true for this route, so the name hides the caveat from callers.

**Readability.** B−. Carefully explained, but `Q4Half::add` and `Q6Quarter::add` are dense bit work, and the comment on register counts disagrees between `mmq.cu` and `mmq.rs`.

**Change next.** Measure first: copy essay against plain, and 16 lanes against plain, then fill the two results files. If lanes diverge, the fix its own notes suggest (shorter fp32 partial sums) comes before any speed work. If copy mode and batch are not wanted enough to measure, delete the family (456 lines).

### Prefill GEMM: `prefill.cu` (Q4_K, Q6_K, fused SwiGLU), `gemm_q8` in `eagle.cu`

**What it does.** Passes of 12+ tokens that need not repeat decode's arithmetic: prompt chunks and head catch-up. A block owns 128 rows × 64 tokens; eight warps read their own 16 rows straight into MMA fragments and share one staged activation tile. Q4_K stages through registers, Q6_K through a two-stage `cp.async` ring, each choice measured. `gemm_q4_swiglu` computes gate and up together and writes the down projection's int8 input directly.

**Floor.** No floor table exists for it; the profile covered decode only. End to end it is 2034–2089 tok/s on a 3205-token prompt and 2086 at pp512, against llama.cpp's 2556–2799. It is the one place llama.cpp is still ahead.

**Correctness risks.** Low. Its sums differ from decode's by design, bounded by the numerics check (prefill vs decode max NLL difference 0.069, none above 0.1). `gemm_q4_swiglu` reuses one shared array as activation tile then output tile; the barrier that separates the two uses is commented.

**Readability.** B+. The two unexplained duplicates (`store_tile`'s inline SwiGLU, `centered_q6`) are its only flaws, plus a header that says 16+ tokens where the route says 12.

**Change next.** Nothing for chat: prefill is a one-off cost per turn. If long prompts matter, a floor card for one GEMM shape per `iteration.md` is the first step; the 128-token-tile attempt is already a recorded loss.

### Attention and merge: `attention.cu`

**What it does.** FlashAttention-2-style tensor-core attention over the paged KV cache. Query rows of one KV head are (token, head) pairs, so each 32-key K/V tile is staged once as f16 for the whole group. Decode and verification split the keys at fixed multiples of 256 (at context 8192) and give each token its own 16-row tile, so a token's sum order never depends on the pass width. `merge_attention` combines splits for rows longer than one split. `attention_window` is a separate scalar kernel for the StreamingLLM window.

**Floor.** Far from it and it will stay far: 8% before #61, about 13% after. The floor counts only bytes and FLOPs; the real cost is K/V page latency (each 16-key page is its own allocation), about 8 µs fixed per launch and 2.7 µs per 32-key tile after the fix, against 1.25 µs of pure compute. It is still the largest gap in absolute terms, about 455 µs per token across target and draft.

**Correctness risks.**

- K, V, Q and the probabilities go through f16 with f32 accumulation. Quality is bounded by perplexity (21.06 against llama.cpp's 20.74 ± 1.69), not by bit equality with a reference.
- The tree mask is a 64-bit ancestor set and `parents`/`depths` are 33 long. `MAX_VERIFY = 33` fits; nothing ties the three together, and a shift past 63 is undefined.
- Every verification runs the tree path, chains included, so there is one graph per width. That is deliberate and worth its `///`.
- `reposition` hard-codes theta 1e6 (`attention.cu:295`) while the RoPE store takes `config.rope_theta`.

**Readability.** C+. One kernel, 19 parameters, five modes selected by `split_keys != 0`, `tree_nodes`, `whole_pass` and `lane_tables`. The inner loops are well commented; the mode logic at the top (`attention.cu:103-131`) is not followable without the launcher open.

**Change next.** One experiment: allocate each layer's KV pages from one contiguous arena, so a split's keys are sequential in memory and the prefetch pass can go. #61 showed the cost is page misses, and "every key read from page 0" cut per-tile time from 5.35 to 2.1 µs. Then profile at long context: the profile covered positions 68 to about 1,700 of 8,192. Do not retry a one-tile register prefetch (+60 registers for 3%) or attack the padding (1.25 µs per tile with 11 of 16 rows padded).

### Norm, RoPE, quantize, embed: `norm.cu`

**What it does.** `embed` dequantizes Q4_K embedding rows straight from the memory-mapped GGUF over PCIe (2,880 bytes per token). `rmsnorm` is one 1024-thread block per token and also writes the int8 copy the next projection reads. `rmsnorm_5120` (#66) keeps five inputs per thread in registers and uses integer warp reductions for the int8 epilogue. `qk_norm_rope_store` norms and rotates Q in place and writes K and V into the cache in the same launch. `quantize_q8` makes the int8 copy of the SwiGLU output.

**Floor.** 14% for the family. This is launch-bound, not byte-bound: RMSNorm runs 81 times per pass at 3.2 µs per launch after #66, about 89 µs per token. Only fusion removes a launch, and RMSNorm needs a reduction across the whole row, which the wiki correctly says does not fit a projection tile.

**Correctness risks.**

- **Decode uses `rmsnorm`; verify at 2–8 tokens uses `rmsnorm_5120`.** They must agree bit for bit. Both accumulate `squares += x * x` without a pinned intrinsic. The PTX compiled for this review contracts both to `fma.rn.f32` (1 in `rmsnorm`, 5 in `rmsnorm_5120`), so they agree today; a different NVRTC could contract one and not the other. `matvec.cu` pins exactly this hazard and says why.
- `store_rmsnorm_q8` and `store_q8` must produce the same codes and scales. The results confirm it; it is still two implementations of one contract.
- `quantize` relies on every projection width being a multiple of 256; stated.

**Readability.** B+. Short kernels, clear headers. `norm.cu:65` is the weakest comment in the kernels.

**Change next.** Pin the accumulation with `__fmaf_rn(x, x, squares)` in both bodies and in `eagle_input`; one line each, no speed cost. Collapse the two `store_q8` bodies. No further speed work.

### Sampling and the output head: `sampling.cu`, head `matvec`

**What it does.** The head is a `matvec` over 151,936 Q6_K rows; `argmax` is one 1024-thread block per row with ties to the lower id, so only the chosen ids cross to the host.

**Floor.** The head is at 99% of the byte floor. `argmax` is 15% of its floor but costs 11 µs per token.

**Correctness risks.** None found. The tie rule matches a host argmax.

**Readability.** A.

**Change next.** Nothing.

### Draft paths: DSpark and EAGLE3 (`eagle.cu`, `draft.cu`)

**What it does.** The target captures five residual-stream rows per token (`capture_hidden`). Catch-up turns accepted rows into head context: `gather_features`, the `fc` projection, a norm, then K and V per head layer. A DSpark block is one captured graph: embed, five full decoder layers at 7 tokens through the target's own Q4_K kernels with `whole_pass` attention, the pruned 33,061-row head, then per slot `markov_step`, a Q8_0 `W2` matvec, `top_candidates`, `row_tokens` and `draft_advance`. EAGLE3 adds `eagle_input` and the Q8_0 `qkv`, `gate_up` and `gemm_q8` instantiations.

**Floor.** 55% for the stream as a whole at profile time: the big projections at 72–75% (the T=7 block through 8-token kernels), `matvec_q8_1` at 48%, `top_candidates` at 1%. After #61 and #64 the stream is about 1.04 ms per emitted token, 15% of the wall.

**Correctness risks.** Low: a wrong draft costs speed, never output, and every reply is byte-identical to plain decode in the results. Two things to state in code: a block at the end of the context is safe only because `Limits.scratch` (33) is at least `BLOCK` (7), and `capture_hidden` hard-codes five slots.

**Readability.** B. The kernels are small and clear. The naming works against the reader: the default drafter's kernels live in a family called EAGLE.

**Change next.** Host-side, not arithmetic, and all three are risk-free for output:

- The block graph copies each slot's 33,061 logits device-to-device before the `W2` matvec (`src/model/dspark.rs:425-426`), seven graph memcpy nodes per block. `negative-results.md` already records that graph memcpy nodes are expensive. Let the launchers take a view and add `W2`'s bias into `block_logits[slot]` in place.
- Each round does four pageable host-to-device copies and two blocking device-to-host copies (`dspark.rs:265-268,273-274`). The target path replaced exactly this with one pinned copy and measured 4–5%.
- `W2` is 33,061 rows of 272 bytes launched as 33,061 one-row, 32-thread blocks, seven times per block. A kernel that packs eight rows into a 256-thread block should move it from 48% toward the floor.

### KV commit: `kv.cu`

**What it does.** The cache row format (F32, F16, Q8_0) used by the RoPE store and attention, and `commit_rows`, which moves an accepted tree path's rows into place.

**Floor.** Not applicable: chain drafting commits by prefix, so the profile saw zero commit kernels.

**Correctness risks.** The ordering argument in its header (`path[j] >= j`) was traced and holds. `write_kv` rounds half away from zero and multiplies by a reciprocal; `store_q8` rounds to even and divides. Not a bug, but two Q8 quantizers.

**Readability.** A−, apart from the bare format ids.

**Change next.** Nothing, unless tree drafting is retired, in which case `commit_rows` and its launcher go with it.

### Cross-cutting risks

- **R1. The mmq route has no recorded equality or speed result** (above). Highest priority.
- **R2. Decode/verify bit-identity depends on unpinned contraction** in the RMSNorm bodies (above).
- **R3. Constants are mirrored by hand across `.cu` and `.rs`:** `HEAD_DIM` (three places), `PAGE_TOKENS`, `ATTENTION_WARPS`, the tile-row tables, the 12-token threshold (twice in Rust alone), `MAX_CANDIDATES`, the KV format ids, the GGML type id, RoPE theta, the 33-entry tree buffers, the five feature slots. A mismatch is wrong text or a stray write, never a compile error. NVRTC already takes options per family (`kernel_cache.rs:58-68`); emit these as `-D` defines from the Rust constants.
- **R4. #65 was merged against its own gate.** Its results file says the PR stays in draft because the DSpark speed gate was inconclusive (essay −0.43%, HTML +0.58%, with an in-graph trace that showed O slower in a disturbed run). The cold-L2 microbenchmark is strongly positive (width 3: 51.2 → 33.9 µs). It needs one quiet-GPU A/B, then keep or revert.
- **R5. Kernels are not compiled by any cargo gate** (section 0).

### Ranked speed opportunities

Gaps are µs per emitted token on the DSpark essay after the fixes, as estimated above; 69 µs is 1% of the wall. "Expected" is a judgment, not a measurement.

| Rank | Opportunity | Gap or evidence | Output risk | Expected |
| ---: | --- | --- | --- | --- |
| 1 | Lookup pre-empts a DSpark block only when confident or longer than the block (`speculative/mod.rs:194-195`) | Measured: HTML 159.7 vs 145.4 tok/s without lookup; essay and code neutral; copy needs lookup | None (verify decides) | Up to +10% on HTML-like prompts, 0 on essay |
| 2 | Down projection: its own rows-per-width table, 2 rows at 5–8 tokens, Q4_K and Q6_K separately | ≈215 µs target, largest projection gap; 114–124 registers, 2 blocks per SM; #65 found 2-row tiles keep 5 blocks per SM at width 8 | None if order is unchanged (it is per row) | 1–1.5% |
| 3 | DSpark round overhead: no in-graph logits copies, one pinned copy each way | Part of 180 µs uncovered wall; the target path measured 4–5% for the same change | None | 0.5–1% |
| 4 | Attention: contiguous KV pages per layer | ≈455 µs; page misses are the measured cost | Low (bytes only move) | 1–2% |
| 5 | Re-measure #65 (O) on a quiet GPU | ≤122 µs; currently unproven either way | None | 0–1%, or −60 lines |
| 6 | QKV for 5120 columns on the #64 pattern | 84 µs; same 116-register cause | Low (bit-identity check as #64) | 0.5% |
| 7 | Exact 7-token instantiations for the draft block's gate/up and down | ≈130 µs across the draft's projections; the block is always 7 tokens | None for output | 0.5% |
| 8 | Markov `W2`: several rows per block | 39 µs over floor, 48% efficient | None for output | 0.3% |

Not worth doing: mmq or any MMA projection under 12 tokens (measured loss, seven variants); planar repacks; `cp.async` staging for Q4_K; graph-captured host copies; RMSNorm fusion; the output head; argmax. The lever that is not a kernel is acceptance: the head's per-slot accuracy (80 / 62 / 44 / 35 / 26 / 17 / 15%) sets tokens per pass, and tokens per pass divide every byte the target reads.

## 4. Ponytail review

Scope: over-engineering only. Line counts are estimates. Where a finding conflicts with Jaden's standards or AGENTS.md, the conflict is marked and Jaden's standards win.

### No product decision needed

- `benchmarks/llama-tokenizer/:L1: delete: 18,216 vendored lines nobody builds. docs/llama-cpp-ref.md already names the commit.` (−18,216)
- `benchmarks/vs-llama/:L1: delete: committed tokenizer bench and differential check with its own Cargo.lock. A throwaway probe when needed.` (−430)
- `scripts/test-batch-scale.ps1:L1-217: delete: one-shot measurement probe. Run once, paste the medians into results/batch-scale-2026-11-12.md.` (−217)
- `docs/weight-loader/TODO.md:L1-45: delete: every row is done, retired or wrong. Nothing.` (−45)
- `docs/tokenizer/tokenizer.zip, docs/weight-loader/weight-loader.zip: delete: zipped specs AGENTS.md tells agents to ignore. Git history.` (2 binaries)
- `results/ninfer-all-nll-after.csv:L1: delete: byte-identical to -before.csv. One file.` (−37)
- `Cargo.toml:L20-23: delete: dev-dependencies repeating dependencies. Nothing.` (−4)
- `docs/llama-cpp-ref.md:L1-8: shrink: second reference-commit note with a dead Linux path. One line in results/env-2026-11-06.md.` (−7)
- `scripts/run.ps1:L16,38,86: yagni: dspark mode is an alias of chat. Drop the alias.` (−2)
- `src/model/dspark.rs:L359-399: shrink: inline layer body. on_gpu::run_layer(gpu, config, &layer.weights, &rows, work, BLOCK)?.` (−31)
- `src/model/graph.rs:L124-136: shrink: capture boilerplate in four files. One Gpu::capture(closure).` (−24)
- `src/model/mod.rs:L310-315: shrink: three identical Drop syncs (dspark.rs:L452-457, eagle3.rs:L337-342). One impl Drop for Gpu.` (−12)
- `src/model/speculative/mod.rs:L68-72: shrink: five counters reset and updated in four places. #[derive(Default)] struct Tally.` (−10)
- `src/model/placement.rs:L175-179: shrink: scratch formula in three files. Gpu::scratch_bytes.` (−8)
- `src/cli/batch.rs:L55-60: delete: lane-capacity table printed on every run. Nothing.` (−6)
- `src/cli/batch.rs:L62-67: shrink: hand-built sampler. args.sampler() taking a seed.` (−4)
- `src/model/sampler.rs:L31-32: shrink: repeats sample_logits. Ok(self.sample_logits(&model.logits()?)).` (−1)
- `src/model/dspark.rs:L115-116: delete: + BLOCK that page_limit() clamps away. memory.context.` (−1)
- `src/gpu/kernel_cache.rs:L137-164: shrink: self-hash trailer plus create_new plus temp file. fs::write to a temp name, then rename.` (−12)
- `src/gpu/mod.rs:L401-409, src/gpu/matvec.rs:L35-53: shrink: eighteen hand-listed load_function calls. Map over [1, 2, 4, 5, 6, 8, 16] and collect.` (−12)
- `src/gpu/draft.cu:L45-58: shrink: block argmax reduction repeated from sampling.cu:L19-32. One block_argmax in common.cu.` (−12)
- `src/gpu/norm.cu:L53-63: delete: second store_q8. One body for every caller.` (−10)
- `src/gpu/prefill.cu:L20-25: delete: centered_q6 duplicates mmq.cu q6_signed. One copy in common.cu.` (−6)
- `src/gpu/matvec.rs:L24-25: yagni: Option arrays switched on suffix.is_empty(). A Specialized struct the forward module loads.` (−6)
- `src/gpu/prefill.cu:L148,L162,L272: shrink: SwiGLU written out twice. store_output(out, sum, operation) and swiglu(gate, up).` (−1)
- `tests/verification/verification.rs:L109-204: shrink: six helpers build a mismatch report. assert_eq!(ids, &case.ids, "{}", preview(&case.text)).` (−75)
- `tests/verification/verification.rs:L43-77: delete: header, version and corpus checks guard a recorded file. Parse golden only.` (−30)
- `src/weightloader/eagle3.rs:L7-23: shrink: eleven fields repeat DSparkLayer. One shared layer struct and take_layer(prefix).` (−14)
- `tests/flow.rs:L220-225: stdlib: hand-coded combining-accent case. text.nfc().collect().` (−4)
- `src/tokenizer/cache.rs:L11-13: delete: new() beside #[derive(Default)]. PieceCache::default().` (−3)
- `tests/flow.rs:L34-35,L76-77: shrink: repeats load_tokenizer(). Call it.` (−2)
- `src/weightloader/safetensors.rs:L58: yagni: head parameter only decorates an error. "{name} is not in the checkpoint".` (−2)
- `src/tokenizer/bpe.rs:L101: stdlib: best.map(..).unwrap_or(true). best.is_none_or(|(best_rank, _)| rank < best_rank).` (0)

### Needs Jaden's decision

- `src/model/speculative/lookahead.rs:L1-43: delete: Jacobi lookahead, measured 35.3 vs 226.1 tok/s plain on 0.6B. Nothing.` (−90 with `speculative/mod.rs:L311-332`) **Conflict:** a DESIGN.md component 7 deliverable. AGENTS.md "replace, don't keep both" agrees with the cut.
- `src/model/speculative/tree.rs:L101-182: yagni: best-first trees, --tree-budget, --lookup-rounds; a measured loser that DSpark rejects. Tree::chain only.` (−135, and about −200 more once `kv/commit.rs` and `gpu/kv.*` have no non-identity path) **Conflict:** DESIGN.md component 7.
- `src/model/speculative/adaptive.rs:L1-116: delete: adaptive draft length, no measured win on 0.6B (107–134 vs 142.9). Static --draft-max.` (−136) **Conflict:** DESIGN.md component 7.
- `src/model/kv/prompt.rs:L1-100: delete: prompt snapshot no script sets; interactive mode already keeps the cache. Nothing.` (−120) **Conflict:** DESIGN.md component 5.
- `src/model/kv/mod.rs:L104-122: yagni: StreamingLLM window no script sets and speculation rejects. page = pos / 16.` (−40, plus `src/gpu/attention.cu:L291-368`, −78) **Conflict:** DESIGN.md component 5.
- `src/model/eagle3.rs:L1-342: delete: EAGLE3 drafter, slower than DSpark on four of four prompts. Nothing.` (−470 with `weightloader/eagle3.rs`, `speculative/mod.rs:L362-397,L502-520`; then `eagle_input`, `gemm_q8` and the Q8_0 `qkv`/`gate_up` instantiations) **Conflict:** `run.ps1 eagle` is a current mode and the VRAM fallback the launcher recommends.
- `src/model/graph.rs:L96-113,L189-215: delete: draft-model path, slower than DSpark on four of four prompts. Nothing.` (−230 with `weights.rs:L134-169`, `speculative/mod.rs:L463-485,L548-610`, `session.rs:L353-377`) **Conflict:** `run.ps1 draft` and `ab.ps1` baselines.
- `src/bin/profile.rs:L1-182: delete: CUPTI profiler that cannot run DSpark and was bypassed for nsys. Drop the cupti feature.` (−182) **Conflict:** `docs/kernel-speed/iteration.md` sanctions it.
- `src/gpu/mmq.cu:L1-331: yagni: a family for 12+ token exact passes with no recorded result. Measure it, or delete it with mmq.rs.` (−456) **Conflict:** copy mode and batch lanes depend on it.
- `src/gpu/matvec.cu:L369-418: delete: O specialization whose speed gate was inconclusive. The generic matvec, unless a quiet A/B says otherwise.` (−60) **Conflict:** "optimize measured bottlenecks" decides; measure first.
- `src/model/draft_vocab.txt:L32769-65536: yagni: rows above the 32768 the launcher uses. LISTED = 32768 in draft-vocab.py.` (data, not counted)

### Conflicts where Jaden's standards win outright

- **Small named helpers.** Ponytail would inline one-liners such as `normalize.rs:15-21`, `decode.rs:74-76` and `added.rs:63-69`. AGENTS.md requires named steps. Not flagged.
- **The chat template.** Ponytail: `src/tokenizer/chat.rs` plus the Jinja file render what production uses as one user turn; a `format!` would save 165 lines and two crates. AGENTS.md names `minijinja` as a crate doing real work and the template is the unmodified Hugging Face reference. Keep.
- **`encode_batch`.** Ponytail: rayon is now a dependency, so `par_iter().map_init(…)` replaces the hand-rolled chunk-and-spawn (−15). AGENTS.md cites `thread::scope` here as the reason not to add rayon. Keep until that sentence changes.
- **A runnable check.** Ponytail asks for one self-check per non-trivial change. Jaden's standards say no automated tests. Not suggested anywhere.
- **The `_5120` gate/up kernels.** Ponytail sees 50 lines repeating the generic reduction. They measured +2.5% and +3.9% end to end. Keep.
- **The CPU path.** About 600 lines (`src/model/on_cpu.rs`, `src/cpu`) that every head and batch path rejects. It is the live fallback when VRAM runs short. Keep.

`net: -19,250 lines possible` with no product decision; about −21,400 if every decision item goes too (−21,000 keeping the mmq).

## 5. Prioritized fix list

One PR each, in order. Each is sized to review in one sitting.

### A. Correctness and evidence

1. **Record the mmq route's equality and speed, or remove it.** Run copy essay and 16 lanes against plain decode; fill `results/decode-mmq-2026-11-12.md` and `results/batch-scale-2026-11-12.md`; delete `scripts/test-batch-scale.ps1`. Rename `Gpu::is_exact`.
2. **Pin the kernel invariants.** `__fmaf_rn` in `rmsnorm`, `rmsnorm_5120` and `eagle_input`; one `store_q8`; shared constants passed as `-D` defines from Rust; one `MMQ_MIN_TOKENS`; named `MAX_VERIFY`/`PAGE_TOKENS` where literals stand. Output must stay byte-identical.
3. **Settle #65.** One quiet-GPU interleaved A/B for O; keep or revert; correct the results file's "stays in draft".
4. **Small Rust correctness.** `Session` field order; `batch.rs:27`; `dspark.rs:115-116` and the `BLOCK <= scratch` fact; `timings.rs` label `match`; `from_half` safety line.

### B. Speed

5. **Lookup must not replace a confident DSpark block.** Pre-empt only when the lookup chain is confident or at least as long as the block would be. Gate: HTML near 159.7, copy still near 282.8, all replies identical to plain.
6. **DSpark round overhead.** Reuse `on_gpu::run_layer`; write the Markov bias into `block_logits[slot]` in place; one pinned copy in and out.
7. **Down projection rows per width.** Separate table for the 17408-column shape; sweep 2 and 4 rows at 5–8 tokens for Q4_K and Q6_K.
8. **Attention on contiguous KV pages**, then a long-context profile.
9. **QKV 5120 specialization, exact 7-token draft kernels, packed `W2` rows**, each only after 7 shows the register theory holds for down.

### C. Truth in docs

10. **Rewrite `docs/DESIGN.md` for the project that exists**: 14B Q4_K_M all on GPU, DSpark as the chat default, kernel families, a Decisions entry for DSpark. Fix the eight component statuses. Resolve the tests contradiction between DESIGN.md, AGENTS.md and Jaden's standards.
11. **AGENTS.md drift**: `read_header`, `split_into_single_chars`, the `lib.rs` sentence, the rayon example, and the bins and benchmarks exception (or their removal).
12. **Stale pages**: delete `docs/weight-loader/TODO.md` and the two zips; mark the three old wikis as background with a date and strip dead code links; fix `results/dspark-2026-11-17.md:12`.

### D. Deletion

13. **Benchmarks**: delete `benchmarks/llama-tokenizer` and `benchmarks/vs-llama`; in `ab.ps1` check exit codes and add `dspark` and `copy` workloads; define the NVRTC path once.
14. **Retire dominated modes** (after Jaden decides which): lookahead, trees and lookup rounds, adaptive length, prompt cache, streaming window with `attention_window`; then EAGLE3 and the draft-model path if `run.ps1 eagle|draft` are no longer wanted.
15. **Profiler bin**: delete `src/bin/profile.rs` and the `cupti` feature, or bless it in AGENTS.md and teach it DSpark.

### E. Structure and hygiene

16. **Explicit pass mode and shared helpers**: move `packed_verification`/`tree_nodes` into `Rows`; `Gpu::capture`; `impl Drop for Gpu`; `Gpu::scratch_bytes`.
17. **Functions as steps**: `Session::new`, `Session::reply`, `batch::run`, `Speculation::step`, `DSpark::block_pass`, `Model::new`, `parse_args`, and the CPU `attention` closure.
18. **Kernel tidy**: the `prefill.cu`, `draft.cu` and `mmq.cu` duplicates; the four stale kernel comments; `row_tokens` naming; KV format defines.
19. **Comment and naming sweep in Rust**: the seven stale `src/model` comments, bare `unwrap()` to `expect("what")`, unconditional prints, `pending`, `Timer::startup`, unused derives and `pub`.
20. **Repo hygiene**: `.gitattributes` with `eol=lf` and the two damaged files; `rust-toolchain.toml`; duplicate dev-dependencies; the identical CSV pair; results file naming.

### Top 10

1. Record the mmq route's equality and speed against plain decode, or remove it (A1).
2. Stop lookup from replacing a confident DSpark block: +9.8% on HTML already measured (B5).
3. Rewrite `docs/DESIGN.md` and the component statuses for 14B + DSpark, and resolve the tests contradiction (C10).
4. Pin the decode/verify invariants: `__fmaf_rn` in RMSNorm, one `store_q8`, constants as `-D` defines (A2).
5. Settle #65 with a quiet A/B; it was merged while its results file says the gate was inconclusive (A3).
6. Delete the vendored llama.cpp tokenizer and `vs-llama` (−18,646 lines) and make `ab.ps1` fail loudly and cover DSpark (D13).
7. Cut DSpark round overhead: reuse `run_layer`, no in-graph logits copies, one pinned copy each way (B6).
8. Give the down projection its own rows-per-width table; it is the largest projection gap left (B7).
9. Decide which dominated speculative modes to retire, about −1,500 lines (D14).
10. Carry pass mode in `Rows` instead of mutable `Gpu` fields, with shared `capture` and `scratch_bytes` helpers and the `Session` drop order fixed (E16, A4).
