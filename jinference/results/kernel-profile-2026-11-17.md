# Kernel profile: Qwen3-14B Q4_K_M on RTX 5070 — 2026-11-17

Analysis only, base `80efef66d30c9f5ae1c44085b3ec3f52170b7e58`, branch `kernel-profile`. All measurement, analysis and review used gpt-6-astra at high reasoning effort. No engine optimization, committed instrumentation, tests or dependency changes.

## Method and accounting

RTX 5070 12 GB, WDDM, driver 610.88. Main-checkout release binary SHA256 `057659F07E9EDFF5D78E9C6DA6376685EEDA3D3C410D5821ADFC356DAF0EAD06`; main checkout and its untracked batch-scale results were untouched during measurement. Model files came from `C:/inference-engine/models`. Every model run held `.notes/gpu.lock` in that checkout, exclusively created and removed by this campaign. No unrelated process was stopped. All workload runs placed 40/40 layers and the output head on GPU.

Three complete, uncapped replies per workload with Nsight Systems graph-node tracing and `--timings`; three additional complete replies without either instrument. Workload order in each repetition: plain essay, DSpark essay, DSpark HTML. Context 8192; Q8_0 K/V; temperature 0. Essay is `scripts/prompts/chat-essay.txt` (68 templated tokens); HTML is `C:/inference-engine/.notes/slow-html/prompt.txt` (21). DSpark argv is exactly the current `scripts/run.ps1 chat` configuration: block7 safetensors, draft-max 7, draft-min 1, draft-p-min 0.5, draft-vocab 32768, lookup-ngram 5. Direct executable invocation avoids PowerShell output handling.

Profiler: bundled `Nsight Compute 2026.4.0/host/target-windows-x64/nsys.exe profile --trace=cuda --cuda-graph-trace=node --sample=none --export=sqlite -o <run> <engine> <args> --verbose --timings`. The [Nsight guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) warns that node tracing adds overhead. CPU context-switch tracing was unavailable without admin privileges; CUDA activity worked. No ncu counters were requested. `src/bin/profile.rs` was read but does not configure DSpark; Nsight supplies the same CUPTI kernel activity without changing it. The organization pass removed kernel-bench source, as documented in `docs/kernel-speed/iteration.md`; its old executable was not used.

SQLite extraction joins `CUPTI_ACTIVITY_KIND_KERNEL.demangledName` to `StringIds.id`; application stderr is recovered from `ProcessStreams`. Exclude startup/warm-up/prefill through the first argmax after the last prefill GEMM. Assert exactly 40 target QKV launches per reported decode pass. Identify the draft graph by `markov_step` and its separate catch-up stream by `gather_features`; target graphs have a distinct stream per width. Separate O/down/head using matvec grid and block shape, not the shared kernel name. All observed KV commits are chain-prefix no-ops (`src/model/kv/commit.rs`); there are zero commit kernels.

Denominator is the CLI decode-token count: essay 1645 and HTML 2294, excluding the first token sampled during prefill. The terminal pass detecting EOS is included. Width is submitted tokens, **not** emitted tokens/pass. All table cells are medians of three per-run normalized values; medians need not add exactly.

**PDL overlap:** an inclusive duration is kernel end minus start, including waiting for dependencies. Summing these double-counts GPU time. For a disjoint descriptive split, sort starts, keep `covered_end`, and credit each kernel only `max(0,end-max(start,covered_end))`; update covered_end. These chronological credits sum to the union of kernel intervals. This is an accounting convention, not an execution-unit counter or a proven critical-path decomposition. Wall minus union includes host work, CUDA copies, launch/queue gaps, WDDM scheduling and idle time; this trace cannot causally separate those. In particular, merge_attention and row_tokens must not be ranked using their inclusive waits.

Local reproducibility artifacts are under this worktree’s `.notes/`: `suite.py`, `analyze.py`, `bare.py`, `micro.csv`, `summary.json`, per-run argv JSON, stderr and small `*.kernels.csv` files. Nine SQLite files and nsys reports total well below 1 GB, kept local, not committed. Only this results file belongs to the PR.

## Compact DSpark time split

Disjoint chronological credits, ms per emitted token; lookup and host KV bookkeeping are contained in uncovered wall.

| Category | Essay | HTML |
| --- | --- | --- |
| QKV | 0.5721 | 0.4757 |
| O | 0.4595 | 0.3879 |
| gate/up | 2.4969 | 2.1793 |
| down | 1.6910 | 1.3978 |
| output head | 0.3672 | 0.2909 |
| attention + merge | 0.7337 | 0.5917 |
| norm/rope/quantize | 0.1796 | 0.1454 |
| argmax | 0.0107 | 0.0083 |
| other target | 0.0080 | 0.0066 |
| draft, including catch-up | 1.1993 | 0.8285 |
| wall not covered by kernels | 0.1799 | 0.1386 |
| KV commit kernels | 0 | 0 |

## Raw workload runs

| Workload / rep | Profile tok/s | Wall ms | Kernel union ms/token | Uncovered ms/token | Verify width | Acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| chat-essay-1 | 126.372 | 13017.1 | 7.7271 | 0.1861 | 4.4894 | 55.1% |
| chat-essay-2 | 126.447 | 13009.4 | 7.7285 | 0.1799 | 4.4894 | 55.1% |
| chat-essay-3 | 127.082 | 12944.4 | 7.7007 | 0.1682 | 4.4894 | 55.1% |
| chat-html-1 | 154.789 | 14820.2 | 6.3222 | 0.1382 | 5.9433 | 55.1% |
| chat-html-2 | 155.175 | 14783.3 | 6.3033 | 0.1411 | 5.9433 | 55.1% |
| chat-html-3 | 155.087 | 14791.7 | 6.3094 | 0.1386 | 5.9433 | 55.1% |
| plain-essay-1 | 58.858 | 27948.7 | 16.8161 | 0.1740 | 1.0000 | — |
| plain-essay-2 | 58.735 | 28007.1 | 16.8088 | 0.2168 | 1.0000 | — |
| plain-essay-3 | 59.249 | 27764.4 | 16.7236 | 0.1545 | 1.0000 | — |

Unprofiled runs (no stage synchronization or tracing):

| plain-essay tok/s: run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- |
| 60.1 | 60.2 | 60.2 | 60.2 |

| chat-essay tok/s: run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- |
| 129.6 | 130.0 | 130.4 | 130.0 |

| chat-html tok/s: run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- |
| 159.2 | 159.3 | 159.3 | 159.3 |

Acceptance and width distributions were identical across repetitions. Essay: 1084/1968 guesses accepted, 564 passes, 2.92 emitted tokens/pass. HTML: 1680/3050, 617 passes, 3.72 emitted tokens/pass. Both have zero lookup rounds (lookup was enabled).

| Verify width | Essay passes | HTML passes |
| --- | --- | --- |
| 2 | 102 | 64 |
| 3 | 121 | 73 |
| 4 | 95 | 67 |
| 5 | 78 | 52 |
| 6 | 55 | 41 |
| 7 | 39 | 14 |
| 8 | 74 | 306 |

## Per-kernel time per emitted token

Microseconds. `I / C` means inclusive duration / non-overlapping chronological credit. The split preserves the producer wait distinction above. Specialized matvec names are grouped by operation for the target; draft names retain their specialization. Raw per-shape launch counts and sums are in the local CSVs.

| Operation / kernel | Plain essay I / C | DSpark essay I / C | DSpark HTML I / C |
| --- | --- | --- | --- |
| draft/attention | 0.00 / 0.00 | 161.98 / 158.57 | 115.13 / 112.75 |
| draft/draft_advance | 0.00 / 0.00 | 3.31 / 1.86 | 2.27 / 1.27 |
| draft/embed | 0.00 / 0.00 | 6.77 / 6.77 | 4.66 / 4.66 |
| draft/gate_up_8 | 0.00 / 0.00 | 381.97 / 375.08 | 257.76 / 252.89 |
| draft/gather_features | 0.00 / 0.00 | 0.73 / 0.73 | 0.62 / 0.62 |
| draft/markov_step | 0.00 / 0.00 | 12.53 / 11.33 | 8.65 / 7.77 |
| draft/matvec_1 | 0.00 / 0.00 | 13.67 / 13.67 | 11.93 / 11.93 |
| draft/matvec_2 | 0.00 / 0.00 | 18.54 / 18.54 | 11.72 / 11.72 |
| draft/matvec_4 | 0.00 / 0.00 | 25.48 / 25.48 | 12.90 / 12.90 |
| draft/matvec_5 | 0.00 / 0.00 | 5.86 / 5.86 | 2.41 / 2.41 |
| draft/matvec_6 | 0.00 / 0.00 | 3.23 / 3.23 | 2.63 / 2.63 |
| draft/matvec_8 | 0.00 / 0.00 | 359.77 / 354.63 | 256.24 / 252.96 |
| draft/matvec_q8_1 | 0.00 / 0.00 | 74.62 / 74.62 | 50.33 / 50.33 |
| draft/merge_attention | 0.00 / 0.00 | 73.78 / 3.78 | 49.12 / 2.35 |
| draft/qk_norm_rope_store | 0.00 / 0.00 | 11.87 / 8.83 | 8.42 / 6.55 |
| draft/qkv_8 | 0.00 / 0.00 | 81.99 / 74.84 | 55.68 / 50.75 |
| draft/quantize_q8 | 0.00 / 0.00 | 8.52 / 2.47 | 5.57 / 1.77 |
| draft/rmsnorm | 0.00 / 0.00 | 43.14 / 18.24 | 29.00 / 12.41 |
| draft/row_tokens | 0.00 / 0.00 | 40.35 / 2.28 | 27.35 / 1.45 |
| draft/top_candidates | 0.00 / 0.00 | 40.73 / 38.85 | 27.48 / 26.31 |
| target/argmax | 30.05 / 28.04 | 11.53 / 10.67 | 9.12 / 8.33 |
| target/attention | 2009.28 / 1929.36 | 739.19 / 708.58 | 594.66 / 570.32 |
| target/capture_hidden | 0.00 / 0.00 | 14.96 / 5.09 | 13.84 / 4.16 |
| target/down | 4170.86 / 4148.34 | 1698.23 / 1691.05 | 1403.24 / 1397.75 |
| target/embed | 6.01 / 6.01 | 2.78 / 2.78 | 2.47 / 2.47 |
| target/gate_up | 6754.25 / 6585.27 | 2553.36 / 2496.87 | 2224.13 / 2179.27 |
| target/head | 1046.68 / 1042.45 | 368.69 / 367.21 | 292.00 / 290.89 |
| target/merge_attention | 1957.60 / 57.81 | 718.48 / 24.33 | 544.44 / 21.33 |
| target/o | 1085.07 / 1039.82 | 479.15 / 459.46 | 404.48 / 387.92 |
| target/qk_norm_rope_store | 174.07 / 93.28 | 62.84 / 39.24 | 52.95 / 31.64 |
| target/qkv | 1630.09 / 1461.34 | 629.73 / 572.14 | 521.64 / 475.68 |
| target/quantize_q8 | 145.63 / 36.56 | 54.44 / 16.09 | 49.01 / 15.03 |
| target/rmsnorm | 550.45 / 365.09 | 226.70 / 124.39 | 195.61 / 98.66 |

Target norm/rope comprises rmsnorm, qk_norm_rope_store and quantize_q8; attention comprises attention and merge_attention; greedy sampling is argmax. KV writes are already fused into rope_store; chain commit adds no device bytes or FLOPs. Lookup host totals are 1.1/1.1/1.2 ms on essay and 1.5/1.5/1.6 ms on HTML (rounded stage output), below 0.001 ms/token; they are already inside uncovered wall, not an additional GPU category.

## Floors and useful work

Decimal units throughout. Sustained-read reference **604 GB/s**, the requested prior cold read probe (~603–607 GB/s in `results/ninfer-all-2026-11-10.md`), not a newly measured hardware counter. Floor = bytes/604e9. [NVIDIA RTX Blackwell architecture V1.1, Table 6, pp. 54–56](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) gives RTX 5070 dense INT8 tensor **246.9 TOPS**, dense FP16 tensor with FP32 accumulation **61.7 TFLOPS**, FP16 accumulation 123.5 TFLOPS, and ordinary FP32 30.9 TFLOPS at 2512 MHz boost. The 987.8 sparse FP4 AI TOPS number is inapplicable. These are advertised theoretical compute floors, not measured sustainable compute rates. dp4a matvec does not use tensor cores: its INT8 tensor floor is a comparison with a possible MMA implementation, not its own attainable instruction ceiling.

For projections use useful operations `2*N*K*T` (integer dot work reported as FLOP-equivalent); compulsory bytes `packed_weight_bytes + T*(1.25*K + 4*N)`, counting Q8 activations and their two F32 group statistics. Q4_K is 144/256 B/weight; Q6_K 210/256; Q8_0 34/32. Target per layer: QKV N=7168,K=5120 (Q/K Q4, half V Q4 and half Q6); O 5120×5120 Q4; gate/up 34816×5120 Q4; down 5120×17408, half Q4/half Q6; head 151936×5120 Q6. Residual-read/epilogue traffic, repeated L1/L2 fetches, unpack/scale integer instructions, padded MMA work and page-table reads are excluded: these are optimistic lower bounds, not actual DRAM bytes moved.

Draft block: five Q4 decoder layers, T=7; head 33061×5120 Q6; Markov projection 33061×256 Q8 (shapes checked from the safetensors header). Catch-up FC is 5120×25600 Q4 plus five K/V pairs 1024×5120 Q4, at each observed gather_features width. Actual draft block calls: 560 essay and 528 HTML; final token/context handling explains why these differ from target pass counts.

Attention useful FLOPs = `4*5120*T*mean_keys`; compulsory bytes = `2176*(position+T) + 9.25*5120*T`, one unique Q8 K/V read, Q input and F32/Q8 output. Position is reconstructed from prompt length and catch-up widths (plain increments one per pass); triangular within-pass keys use `position+(T+1)/2`. Actual attention rereads K/V across query tiles, so compulsory-byte bandwidth is deliberately lower than executed traffic. Merge uses `T*(40*130*4*splits + 5120*5.25)` bytes, `T*40*128*3*splits` ordinary operations, splits=ceil((position+T)/256). These logical estimates exclude tree-mask/padding/SFU costs; they do not establish DRAM limitation. Norm uses `T*5120*9.25 + 4*5120` bytes and `5*5120*T` operations. Rope and quantization use the visible input/output sizes, with approximate scalar work (10 operations/normalized or rotated element and 3/quantized element); transcendental latency is not represented by FP32 FLOPs.

The following essay table covers every significant family (=1% inclusive time), plus relevant small operations. MB and GOP are per emitted token. Effective GB/s uses **inclusive** time, and efficiency is `100*max(byte_floor,compute_floor)/inclusive_time`; low efficiency can mean launch, waits, occupancy or instruction overhead rather than excess DRAM traffic. Use credited gap only for ranking.

| Family | MB/token | GOP/token | Byte floor µs | Compute floor µs | Logical GB/s | Floor/time |
| --- | --- | --- | --- | --- | --- | --- |
| draft/attention | 3.908 | 0.2196 | 6.47 | 3.56 | 24.1 | 4.0% |
| draft/gate_up_8 | 172.408 | 4.2478 | 285.44 | 17.20 | 451.4 | 74.7% |
| draft/matvec_8 | 160.890 | 3.6096 | 266.37 | 14.62 | 447.2 | 74.0% |
| draft/matvec_q8_1 | 21.745 | 0.0403 | 36.00 | 0.16 | 291.4 | 48.2% |
| draft/merge_attention | 1.316 | 0.0007 | 2.18 | 0.02 | 17.8 | 3.0% |
| draft/qkv_8 | 35.556 | 0.8746 | 58.87 | 3.54 | 433.7 | 71.8% |
| draft/top_candidates | 0.315 | 0.0004 | 0.52 | 0.01 | 7.7 | 1.3% |
| target/argmax | 0.935 | 0.0002 | 1.55 | 0.01 | 81.1 | 13.4% |
| target/attention | 29.800 | 1.1157 | 49.34 | 18.08 | 40.3 | 6.7% |
| target/down | 847.734 | 10.9751 | 1403.53 | 44.45 | 499.2 | 82.6% |
| target/gate_up | 1384.101 | 21.9501 | 2291.56 | 88.90 | 542.1 | 89.7% |
| target/head | 219.733 | 2.3947 | 363.80 | 9.70 | 596.0 | 98.7% |
| target/merge_attention | 6.730 | 0.0037 | 11.14 | 0.12 | 9.4 | 1.6% |
| target/o | 203.880 | 3.2280 | 337.55 | 13.07 | 425.5 | 70.4% |
| target/qk_norm_rope_store | 3.174 | 0.0038 | 5.26 | 0.12 | 50.5 | 8.4% |
| target/qkv | 294.544 | 4.5191 | 487.65 | 18.30 | 467.7 | 77.4% |
| target/quantize_q8 | 5.627 | 0.0032 | 9.32 | 0.10 | 103.4 | 17.1% |
| target/rmsnorm | 6.473 | 0.0032 | 10.72 | 0.10 | 28.6 | 4.7% |

## Matvec versus mmq at the observed widths

A throwaway copy under `.notes/probe` exposed the existing GPU module only to a local probe; production source is unchanged. It used the existing upload, quantize and launch functions and actual layer-0 O/gate/down and output weights. CUDA event medians of 21 launches per width/route, each preceded by a 128 MiB device memset to evict the 48 MiB L2. T=1 through 8; identical constant activations, no output-quality claim. Weighted times use the full measured width histogram rather than rounding the average to 4 or 6. Single gate is **not** the fused gate/up production kernel; down here is Q6 only, not the 50/50 target mixture. No QKV microbenchmark was fabricated.

| essay operation | T=1 matvec µs | Width-weighted matvec µs | Width-weighted mmq µs | mmq / matvec |
| --- | --- | --- | --- | --- |
| o | 31.39 | 39.31 | 46.86 | 1.192× |
| gate | 89.25 | 105.94 | 111.90 | 1.056× |
| down | 127.68 | 147.25 | 195.28 | 1.326× |
| head | 1043.07 | 1070.53 | 1184.01 | 1.106× |

| html operation | T=1 matvec µs | Width-weighted matvec µs | Width-weighted mmq µs | mmq / matvec |
| --- | --- | --- | --- | --- |
| o | 31.39 | 41.90 | 48.08 | 1.147× |
| gate | 89.25 | 109.78 | 113.30 | 1.032× |
| down | 127.68 | 155.27 | 199.53 | 1.285× |
| head | 1043.07 | 1079.39 | 1210.72 | 1.122× |

Production DSpark never reaches mmq’s T>=12 dispatch. Current mmq loses at both measured width distributions; the isolated T=4 gate is a small exception (111.26 versus 115.33 µs). Do not switch dispatch based on that exception. This agrees with the prior small-T MMA rejection in `negative-results.md`; no new reason to retry that implementation unchanged.

## Ranked five tuning experiments

Rank by `credited_share × max(0,1-floor/credited_time)`, equivalently `(credit-floor)/wall`. Combine target and draft attention because the same family implements both. This subtracts overlapping waits before estimating opportunity. Floors are optimistic; they are not predictions. Expected-gain scenarios below hold acceptance, output length and all other work fixed, recovering 25% of the attention gap and 50% of each projection/norm gap. This explicitly assumed recovery fraction is **not measured evidence**. Changes could fail or have zero gain; measure before adopting. Gains are standalone and must not simply be added.

| Rank / family | Credit µs | Floor µs | Gap / profile wall | Assumed saving µs/token | Essay tok/s scenario |
| --- | --- | --- | --- | --- | --- |
| 1. Attention: target + draft | 867.2 | 55.8 | 10.26% | 202.8 | 130.0 -> 133.5 (+3.5) |
| 2. Target down | 1691.0 | 1403.5 | 3.64% | 143.8 | 130.0 -> 132.5 (+2.5) |
| 3. Target gate/up | 2496.9 | 2291.6 | 2.60% | 102.7 | 130.0 -> 131.8 (+1.8) |
| 4. Target O | 459.5 | 337.6 | 1.54% | 61.0 | 130.0 -> 131.0 (+1.0) |
| 5. Target rmsnorm | 124.4 | 10.7 | 1.44% | 56.8 | 130.0 -> 131.0 (+1.0) |

Arithmetic for every row: new tok/s = `1,000,000 / (7692.31 - saved_microseconds)`; saved = recovery_fraction × (credited_time - floor).

1. **Attention:** specialize narrow GQA work for the five real query heads per KV head and reuse staged K/V across the active query tokens; remove padded arithmetic where possible while retaining per-token key splits and reduction order. First inspect active-warp/padding cost and compare at the same contexts. Greedy risk: **medium/high** if softmax or MMA reduction order changes; preserving the current order is a hard acceptance condition. Prior tensor-core attention already landed; this targets the current seven-token draft and width histogram, not a return to the old scalar attention or a changed split policy.

2. **Down:** tune Q6 plane load scheduling and per-thread live values for the existing 5/6/8-token row tiles, then separately validate Q4 layers. Keep dp4a groups, scale application and F32 reduction order intact. Greedy risk: **low if strictly scheduling-only**, high if factored arithmetic changes. Prior packed layouts and tiny cp.async stages lost; retry only with current Q6 planes, unchanged bytes, and a demonstrably different register/live-range schedule. No generic repack or small per-block shared-memory copy.

3. **Gate/up:** reduce register lifetime across the fused gate/up/SwiGLU path and tune row ownership specifically for the 3/4-token versus 5–8-token specializations. Greedy risk: **low for scheduling**, medium if SwiGLU/quantization changes. Old one-warp and activation-staging experiments are negative evidence; current 4.49-wide traffic and fused two-row tiles are a new shape-specific reason to inspect, not permission to repeat those implementations. The remaining gap is small: do not predict a 2× projection win.

4. **O:** shape-specialized grid/block scheduling for the 5120-row output and the observed widths, retaining each row’s reduction order; target launch/grid-fill overhead rather than weight-layout conversion. Greedy risk: **low** if arithmetic is identical. Earlier one-warp/row and shared activation trials lost on older T=1 shapes. A retry requires measurements at current T=3–8 and no regression at T=1; the isolated mmq result does not support replacing matvec.

5. **RMSNorm:** reduce block-level reduction and Q8-store overhead at width 2–8; inspect a warp-partitioned implementation that preserves the exact summation tree, or schedule the existing tree more efficiently. Greedy risk: **medium** because norm/Q8 scales can change tokens. Do not replicate a full norm inside every projection tile. No direct prior RMSNorm-negative row; generic fusion is not automatically safe. The credited time, not its larger inclusive duration, bounds this experiment.

Not in the top five: target output head (already near the byte floor), argmax, chain KV commit (no kernels), lookup (<0.001 ms/token), graph memcpy capture (four prior negative variants), Q4 cp.async staging, planar repacks, or an unchanged small-T MMA retry. Norm/attention floors omit SFU and synchronization costs, so their apparent gaps are investigation budgets, not promised recoverable time.

## Review and limitations

Reviewed against `docs/DESIGN.md`, `results/ninfer-all-2026-11-10.md` items 37/41 and CUPTI notes, `results/fast-decode-2026-11-10.md`, `results/dspark-2026-11-17.md`, `results/deepseek-vocab-prune-2026-11-17.md`, and `docs/kernel-speed/negative-results.md`. No performance counters, measured compute-throughput probe, or optimized engine was used. Thus actual DRAM bytes, occupancy/stall cause and byte-identical output of the proposed fixes remain unverified. All three unprofiled outputs matched byte-for-byte within each workload; DSpark essay matched plain essay byte-for-byte. No new plain HTML comparison was requested or run. No engine code gates were needed for this results-only diff; no automated tests ran, as requested. The throwaway measurement crate is excluded from the deliverable.

## Supplemental floors and raw microbenchmark medians

### plain-essay

| Family | MB/token | GOP/token | Byte floor us | Compute floor us | Logical GB/s | Floor/time |
| --- | --- | --- | --- | --- | --- | --- |
| target/attention | 79.539 | 0.7308 | 131.69 | 11.84 | 39.6 | 6.6% |
| target/down | 2468.162 | 7.1347 | 4086.36 | 28.90 | 591.8 | 98.0% |
| target/gate_up | 4019.071 | 14.2693 | 6654.09 | 57.79 | 595.0 | 98.5% |
| target/head | 639.134 | 1.5568 | 1058.17 | 6.31 | 610.6 | 101.1% |
| target/merge_attention | 4.391 | 0.0024 | 7.27 | 0.08 | 2.2 | 0.4% |
| target/o | 591.258 | 2.0984 | 978.90 | 8.50 | 544.9 | 90.2% |
| target/qk_norm_rope_store | 2.095 | 0.0025 | 3.47 | 0.08 | 12.0 | 2.0% |
| target/qkv | 854.709 | 2.9378 | 1415.08 | 11.90 | 524.3 | 86.8% |
| target/quantize_q8 | 3.658 | 0.0021 | 6.06 | 0.07 | 25.1 | 4.2% |
| target/rmsnorm | 5.498 | 0.0021 | 9.10 | 0.07 | 10.0 | 1.7% |

### chat-html

| Family | MB/token | GOP/token | Byte floor us | Compute floor us | Logical GB/s | Floor/time |
| --- | --- | --- | --- | --- | --- | --- |
| draft/attention | 2.779 | 0.1575 | 4.60 | 2.55 | 24.1 | 4.0% |
| draft/gate_up_8 | 116.567 | 2.8720 | 192.99 | 11.63 | 452.2 | 74.9% |
| draft/matvec_8 | 114.010 | 2.5872 | 188.76 | 10.48 | 444.9 | 73.7% |
| target/attention | 27.037 | 1.4638 | 44.76 | 23.72 | 45.5 | 7.5% |
| target/down | 665.686 | 11.3979 | 1102.13 | 46.16 | 474.4 | 78.5% |
| target/gate_up | 1088.070 | 22.7959 | 1801.44 | 92.33 | 489.2 | 81.0% |
| target/head | 172.615 | 2.4870 | 285.79 | 10.07 | 591.1 | 97.9% |
| target/merge_attention | 8.214 | 0.0048 | 13.60 | 0.16 | 15.1 | 2.5% |
| target/o | 160.359 | 3.3523 | 265.50 | 13.58 | 396.5 | 65.6% |
| target/qkv | 231.610 | 4.6933 | 383.46 | 19.01 | 444.0 | 73.5% |
| target/rmsnorm | 6.578 | 0.0033 | 10.89 | 0.11 | 33.6 | 5.6% |

### Raw cold-L2 microbenchmark

Each entry is a 21-launch median in microseconds, `matvec / mmq`. These are isolated kernels, not the profile’s graph timings.

| Width | O | Single gate | Down Q6 | Head Q6 |
| --- | --- | --- | --- | --- |
| 1 | 31.39 / 43.68 | 89.25 / 107.14 | 127.68 / 180.90 | 1043.07 / 1100.45 |
| 2 | 33.41 / 45.70 | 91.39 / 109.22 | 131.71 / 184.93 | 1053.34 / 1120.90 |
| 3 | 39.58 / 45.70 | 111.20 / 111.20 | 139.94 / 191.14 | 1071.74 / 1160.00 |
| 4 | 41.63 / 45.70 | 115.33 / 111.26 | 146.75 / 195.23 | 1077.89 / 1180.03 |
| 5 | 35.46 / 47.74 | 94.85 / 111.26 | 148.19 / 197.31 | 1055.23 / 1200.80 |
| 6 | 39.49 / 47.71 | 103.04 / 113.28 | 156.06 / 201.38 | 1071.74 / 1215.26 |
| 7 | 43.65 / 47.78 | 113.22 / 115.36 | 160.90 / 203.36 | 1081.98 / 1233.50 |
| 8 | 45.63 / 49.79 | 115.36 / 115.36 | 166.56 / 205.47 | 1092.00 / 1248.35 |
