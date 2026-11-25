# Fast decode on RTX 5070

Measured 2026-11-10, Windows WDDM, RTX 5070 12 GB, driver 610.88, NVRTC compute_120. Base: `f1dced1` (PR #18). Qwen3-14B-Q4_K_M, greedy raw prompt `The capital of France is`, 128 emitted tokens (127 timed decode steps). One process at a time. No automated tests.

## Outcome

Plain decode improved **23.7 → 28.8 tok/s** (+22%). The 0.6B draft improved **19.8 → 37.2 tok/s** (+88%), beating final plain decode by 29%. **The >60 tok/s plain target was not reached.** llama.cpp b12177 still wins: tg128 **59.98 ± 0.98 tok/s**, completion **59.24 tok/s**. These are measured results, not a claim that the full proposed optimization plan is complete.

## Changes kept

- Packed Q4_K/Q6_K matvec moves adjacent lanes to adjacent codes and input elements. Two warps share each output row, four rows per 256-thread block. Separate format and 1/2/4/8-token entry points specialize the block stride and accumulator registers. The kernel stays in `src/gpu/matvec.cu`; prefill keeps its existing bounded tensor-core kernel.
- Small batches reuse each unpacked weight for every activation row before moving on. Three tokens use the four-token specialization; five through eight use eight accumulators. Larger verification trees walk groups of eight. The old generic GPU matvec is removed. Arithmetic remains F32; reduction order changes.
- Default draft maximum becomes two, retaining p-min 0.5. No online controller was added.

Existing projection residual adds, up-projection SwiGLU stores, Q/K norm + RoPE + KV writes and the whole GPU decode graph are retained. This branch adds no new fusion or PDL. Input RMSNorm is still separate. Gate and up still use separate projections. Embedding, uploads and argmax remain outside the graph; argmax reads one u32. No claim of a newly fused gate/up kernel, residual+norm, repacked weight layout, async loads or tensor-core small-T verification.

## Before / after

Prompt speeds include TTFT, first forward and sampling, and draft prefill where enabled. llama-bench prompt figures below exclude those engine-level costs, so they are not strictly equivalent to TTFT throughput. Device peaks are sampled with nvidia-smi every ~300 ms, **include desktop/other applications**, and may miss transient peaks. They are not model-only allocations.

| Run | Prompt tok/s before → after | Decode tok/s before → after | Device peak MiB before → after | Acceptance before → after | Tokens/pass before → after | Text matches plain |
|---|---:|---:|---:|---:|---:|---|
| Plain | 34.4 → 56.8 | 23.7 → 28.8 | 9909 → 10145 | — | 1 → 1 | yes |
| Draft 0.6B | 33.5 → 58.9 | 19.8 → 37.2 | 10322 → 10319 | 58.5% → 66.3% | 2.19 → 2.12 | yes |
| Draft 1.7B | 27.9 → 43.5 | 16.9 → 30.2 | 10798 → 10798 | 57.1% → 71.3% | 2.49 → 2.31 | yes |
| Lookup3 | 34.3 → 57.5 | 22.7 → 28.3 | 9934 → 10514 | 38.9% → 58.3% | 1.06 → 1.06 | yes |
| Plain, 512-token prompt | 87.5 → 80.9 | 16.6 → 18.6 | 10067 → 10556 | — | 1 → 1 | yes, against its own before output |
| llama.cpp completion | 129.31 | 59.24 | 11343 | — | 1 | prefix only; late divergence below |
| llama.cpp bench | pp5 249.93 ± 18.79; pp512 2715.40 ± 17.78 | tg128 59.98 ± 0.98 | see note below | — | 1 | not an output run |

The before defaults are three drafts / p-min 0.5; after defaults are two / 0.5. Target placement: all 40 layers plus head on GPU except draft17: before 39 GPU layers, after 39. The two models plus reserved cache budgets do not permit all 40 with that draft under the current automatic placement policy. Therefore draft17 is not an all-GPU comparison. No placement policy or headroom was changed. llama-bench peak was 10556 MiB (whole device).

All four before and after short outputs are byte-identical after separating stderr diagnostics. The 512-token prompt is exactly 512 `a` tokens separated by spaces; before/after completion text also matches. A forced seven-draft / eight-token verification run emitted the same 128-token text, 18.3 tok/s, 25.7% acceptance, 2.76 tokens/pass; long, poorly accepted drafts remain expensive.

llama.cpp matches through `... and was established as the capital in 1800` except that it inserts `it` after `and` at that late point. Our before and after both omit it. This reproduces the reported late near-tie behavior; no new short-prompt text divergence was observed. This is a text check, not a logit/KLD or proof of equality for all prompts.

## CUDA-event profile

No nsys executable was available. A throwaway build disabled graph capture and used cudarc `record_kernel_launch(CU_EVENT_DEFAULT)` around each norm, projection, RoPE/cache and attention launch, then synchronized the end event and read `elapsed_ms`. Discarded the five-token prefill and averaged nine decode steps. Instrumentation and binaries stay in ignored `.notes/`; none is part of the engine API. CUDA events measure stream elapsed time and incur submission/synchronization overhead; **these sums are not graph-replay latency**. Particularly the tiny kernels include event/host submission gaps. Sampling argmax, transfers, embedding and page allocation are outside this profile.

| Kernel / projection (rows × columns) | Calls/step | Before ms/step | After ms/step |
|---|---:|---:|---:|
| RMSNorm | 81 | 1.846 | 2.601 |
| Q4_K Q / attention output, 5120 × 5120 | 80 | 7.256 | 6.135 |
| Q4_K K/V, 1024 × 5120 | 60 | 1.740 | 2.142 |
| Q6_K V, 1024 × 5120 | 20 | 0.651 | 0.554 |
| Q/K norm + RoPE + KV write | 40 | 0.530 | 0.942 |
| Attention | 40 | 0.843 | 0.964 |
| Q4_K gate/up, 17408 × 5120 | 80 | 20.136 | 18.333 |
| Q6_K down, 5120 × 17408 | 20 | 5.608 | 4.253 |
| Q4_K down, 5120 × 17408 | 20 | 5.369 | 4.198 |
| Q6_K LM head, 151936 × 5120 | 1 | 2.120 | 1.499 |
| **Profiled projections** | **321** | **42.879** | **37.113** |
| **Profiled total** | **442** | **46.099** | **41.619** |

The baseline profile makes gate/up the first target. Afterward, projections still account for 89% of the instrumented time. Unchanged tiny kernels varied upward; event-instrumented results should not be used to infer they regressed in graph replay. The uninstrumented end-to-end results above decide which experiments survive.

A separate final event run with the 0.6B draft, max three, 32 emitted tokens observed target projection sums of **33.77 ms at T=1, 37.97 at T=2, 50.29 at T=3, 53.29 at T=4** (normalizing each shape by its calls per target pass, excluding draft kernels). Four-token projections cost ~1.58 times one-token projections; two cost ~1.12 times. These exclude norms/attention/sampling and are not complete verification round times. Reuse now pays for the default short draft, but longer verification still costs substantially more than decode.

## Experiments and tuning

Sequential development runs, same short prompt, before the final serial suite:

| Experiment | Plain tok/s | 0.6B tok/s | Decision |
|---|---:|---:|---|
| Original | 23.2 | 19.2 | baseline |
| Coalesced lanes, token-count specialization | 29.2 | 35.4 | keep idea |
| Four warps/row, two rows/block | 30.4 | 36.4 | compare schedule |
| Packed-word nibble loads | 22.5 | 27.5 | discard |
| Separate format/count entry points, four warps/row | 30.6 | 33.9 | retain specialization, tune geometry |
| One warp/row | 29.9 | 34.9 | discard geometry |
| Eight warps/row | 28.5 | — | discard geometry |
| Two warps/row | 31.0 | see sweep | keep; final suite is authoritative |

An accidentally overlapping lookup/profile run was discarded and rerun serially. These single development runs are not statistically significant rankings of small differences. Final serial speeds are lower than the best development run; no cherry-picked 31/38 tok/s headline.

| Max drafts | p-min | Decode tok/s | Acceptance | Tokens/pass |
|---:|---:|---:|---:|---:|
| 2 | 0 | 35.8 | 61.4% | 2.23 |
| 2 | 0.5 | 37.2 | 66.3% | 2.12 |
| 2 | 0.7 | 38.1 | 70.5% | 1.95 |
| 4 | 0 | 27.4 | 40.0% | 2.59 |
| 4 | 0.5 | 35.6 | 57.6% | 2.31 |
| 4 | 0.7 | 37.8 | 64.1% | 2.08 |
| 6 | 0 | 25.1 | 29.9% | 2.76 |
| 6 | 0.5 | 35.3 | 54.0% | 2.40 |
| 6 | 0.7 | 38.1 | 63.2% | 2.12 |

Choose two drafts, retaining 0.5: short rounds work well, and a single-prompt ~2% advantage does not establish a better universal probability threshold. No adaptive round-time controller.

## Limits and reference comparison

This is still a scalar F32 dequant/multiply kernel, not a near-bandwidth-ceiling implementation. At 28.8 tok/s and ~8.56 GB resident weights it achieves only ~247 GB/s of effective weight throughput, vs the nominal 672 GB/s. That effective number includes all step costs; it is not a measured DRAM counter. No claim that launch overhead alone explains the remaining gap. With projections dominating and graphs already active, extra small fusions cannot plausibly bridge it alone.

Read llama.cpp **b12177 / 6c01da6278ab6c69ed67d9124806b50d2b299ba7**, `ggml/src/ggml-cuda/mmvq.cu` and `vecdotq.cuh`: Q4_K and Q6_K use Q8_1 activation dot products, packed integer operations and dp4a, unlike this engine's F32 activations. Adopting that arithmetic needs explicit numerical validation rather than assuming identical reductions. Its source and actual binary timing, not an isolated mmvq microbenchmark, are the comparison here.

Read [ninfer](https://github.com/dylanbrodiefafard/ninfer) at `c3bb9dfcf374632591f886ff15b25c02e194c154`: row/warp schedules, packed-word/async loads, scale storage and small-T weight reuse informed the experiments. Its row-split Q4 uses one symmetric scale per 64 values; GGUF Q4_K has distinct packed scale/min groups. Directly treating those layouts as interchangeable is incorrect. No ninfer code was copied; the technique is credited in the kernel. A GEMV repack with vector/async loads, fused gate+up and small-T MMA remain unimplemented. PDL was not added or benchmarked. The 60 tok/s goal needs further projection work, and long prefill still needs a substantially better tensor-core schedule.

## Reproduce

Run from this worktree; models are external. Before executable was built from unchanged `f1dced1`, copied to ignored `.notes/before.exe`; final build copied to `.notes/final.exe`. Both use release Rust and runtime NVRTC. Raw logs and throwaway probes remain under `.notes/` on this machine.

```powershell
$env:PATH = 'C:\Users\jaden\AppData\Local\uv\cache\archive-v0\hlTrU5PclE-TRZ6X\torch\lib;' + $env:PATH
cargo fmt --check
cargo check
cargo build --release
cargo clippy
$m = 'C:\inference-engine\models\'
$c = @('--model', "${m}Qwen3-14B-Q4_K_M.gguf", '--tokenizer', "${m}tokenizer.json", '--raw', '--prompt', 'The capital of France is', '--max-tokens', '128')
$jin = '.\target\release\jinference.exe'
& $jin @c
& $jin @c --draft-model "${m}Qwen_Qwen3-0.6B-Q4_K_M.gguf"
& $jin @c --draft-model "${m}Qwen3-1.7B-Q4_K_M.gguf"
& $jin @c --lookup-ngram 3
# Explicit old defaults when comparing the final kernel alone:
& $jin @c --draft-model "${m}Qwen_Qwen3-0.6B-Q4_K_M.gguf" --draft-max 3 --draft-p-min 0.5
# Sweep: K = 2,4,6; P = 0,0.5,0.7, sequentially:
& $jin @c --draft-model "${m}Qwen_Qwen3-0.6B-Q4_K_M.gguf" --draft-max 2 --draft-p-min 0.5
& $jin @c --draft-model "${m}Qwen_Qwen3-0.6B-Q4_K_M.gguf" --draft-max 7 --draft-min 7 --draft-p-min 0
$long = (1..512 | ForEach-Object { 'a' }) -join ' '
& $jin --model "${m}Qwen3-14B-Q4_K_M.gguf" --tokenizer "${m}tokenizer.json" --raw --prompt $long --max-tokens 128
$d = 'C:\Users\jaden\.t3\worktrees\inference-engine\comp-03-gpu-forward\.notes\tools\llama.cpp\b12177-cuda13.5'
& "$d\llama-bench.exe" -m "${m}Qwen3-14B-Q4_K_M.gguf" -ngl 99 -p 5,512 -n 128 -r 3
& "$d\llama-completion.exe" -m "${m}Qwen3-14B-Q4_K_M.gguf" -ngl 99 -c 4096 --temp 0 -n 128 -p 'The capital of France is' -no-cnv
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
# Local throwaway event-profile scripts; they back up and restore source:
python .notes/profile.py
cargo build --release
Copy-Item target/release/jinference.exe .notes/profile.exe
python .notes/unprofile.py
python .notes/profile-run.py
cargo build --release
```

Final `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`, and `git diff --check` passed. Clippy emits the two pre-existing `new_without_default` warnings in tokenizer cache/chat. An extra `cargo clippy -- -D warnings` failed on those warnings; no unrelated tokenizer edits were made. No cargo test, automated tests, committed benchmark probes, profiler hooks or dependencies were added.
