# Efficiency fixes, 2026-11-13

## 1. Copy mode defaults to 31 guesses

Base: `2031d8edf1b2c524455e340d7438365d03f874b6`. Only the launcher default and comments change; the release binary is unchanged. The pending token plus 31 guesses fits two 16-token mmq tiles rather than three.

Measurements: RTX 5070, Qwen3-14B Q4_K_M, context 8192, q8_0 K/V, temperature 0, uncapped full replies. Built origin/main in this worktree before editing. Ran `scripts/run.ps1 <mode> -PromptFile <prompt> -Engine <worktree>/target/release/jinference.exe -Verbose` twice per workload before and after. Prompts: `scripts/prompts/chat-essay.txt`, `C:/inference-engine/.notes/slow-html/prompt.txt` (chat), `scripts/prompts/document-copy.txt` (copy), chat-essay (plain). No stage timings in these throughput runs.

| Workload | Before tok/s (2 reps) | After tok/s (2 reps) | Mean before -> after | Peak total VRAM MiB before -> after |
|---|---|---|---|---|
| Chat essay | 85.8, 85.2 | 83.0, 83.8 | 85.50 -> 83.40 | 11195 -> 11016 |
| Chat HTML | 108.8, 108.5 | 110.5, 111.4 | 108.65 -> 110.95 | 10655 -> 11029 |
| Copy | 309.0, 308.1 | 364.1, 359.3 | 308.55 -> 361.70 | 10745 -> 10900 |
| Plain | 57.2, 57.0 | 58.6, 58.1 | 57.10 -> 58.35 | 10208 -> 10138 |

Copy gains **17.2%**; 204 passes become 207, mean tokens/pass 15.48 -> 15.26, with cheaper verification. All four replies are byte-identical across all before/after repetitions after removing the launcher's verbose mode line (1645 / 2294 / 3157 / 1645 generated tokens). The other modes use identical arguments and the same executable, so their movement is measurement variation, not changed inference work. The essay variation is -2.5%; HTML +2.1%; plain +2.2%.

`--verbose` reports 40/40 target layers on GPU in every run. VRAM above is device-wide `nvidia-smi memory.used`, sampled about every 100 ms plus query latency; it includes desktop/other apps and may miss brief peaks. The planned target KV budget is 680 MiB. Checked `Get-Process jinference` before each run; held `C:/inference-engine/.notes/gpu.lock` for each measurement batch and removed it afterwards. No other engine was running.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy` passed without warnings. No automated tests added or run, as requested. Raw stdout, stderr and sampled peaks: `%TEMP%/jinference-efficiency-2026-11-13/fix1-{before,after}-<workload>-{1,2}.{out,err,json}`. Throwaway measurement scripts stay outside the repository.

## 2. Reuse mmq weights across 32 tokens

Base: `cbbee68ea67ee28137d75b00b7c38f4c31ad2807`. Same full-reply protocol, prompts, q8_0 KV, 8192 context and GPU lock as fix 1. Two repetitions each, temperature 0, `-Verbose`, no reply cap.

| Workload | Before tok/s | After tok/s | Mean before -> after | Peak total VRAM MiB before -> after | Greedy reply identical |
|---|---|---|---|---|---|
| chat | 89.5, 90.0 | 90.0, 91.0 | 89.75 -> 90.50 | 11024 -> 10876 | True |
| chat-html | 109.2, 111.8 | 114.7, 109.8 | 110.50 -> 112.25 | 10829 -> 10752 | True |
| copy | 372.3, 377.8 | 379.4, 383.1 | 375.05 -> 381.25 | 10591 -> 10657 | True |
| plain | 59.0, 58.4 | 58.7, 57.2 | 58.70 -> 57.95 | 9977 -> 10002 | True |

All runs retain 40/40 target layers on GPU. Peaks are sampled total-device usage, including other apps. Raw artifacts: `%TEMP%/jinference-efficiency-2026-11-13/fix2-{before,after}-<workload>-{1,2}.{out,err,json}`.

The 32-token tile reuses loaded Q4_K/Q6_K weight units across four n8 MMA tiles. 640- and 320-thread candidates exceeded CUDA launch resources in copy mode. The final 256-thread maximum runs successfully; fewer warps change partial-sum grouping but all measured greedy replies match. Copy mean improves 1.7%, far short of the requested 40-60% goal. Prefill retains its existing GEMM route. Disposition: leave open as [no gain]; the small movement is not a reliable throughput improvement given the batch variation. No merge.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`; no automated tests.

## 3. Fuse draft gate/up quantization

Base: `cbbee68ea67ee28137d75b00b7c38f4c31ad2807`. Same full-reply protocol, prompts, q8_0 KV, 8192 context and GPU lock as fix 1. Two repetitions each, temperature 0, `-Verbose`, no reply cap.

| Workload | Before tok/s | After tok/s | Mean before -> after | Peak total VRAM MiB before -> after | Greedy reply identical |
|---|---|---|---|---|---|
| chat | 91.1, 92.2 | 91.7, 91.9 | 91.65 -> 91.80 | 10928 -> 10609 | True |
| chat-html | 113.9, 112.2 | 113.6, 113.2 | 113.05 -> 113.40 | 10734 -> 10604 | True |
| copy | 384.2, 388.0 | 383.7, 378.2 | 386.10 -> 380.95 | 10573 -> 10416 | True |
| plain | 57.4, 58.3 | 59.0, 58.3 | 57.85 -> 58.65 | 9899 -> 10367 | True |

All runs retain 40/40 target layers on GPU. Peaks are sampled total-device usage, including other apps. Raw artifacts: `%TEMP%/jinference-efficiency-2026-11-13/fix3-{before,after}-<workload>-{1,2}.{out,err,json}`.

Enable the existing gate/up-to-quantization fusion for model drafts, removing one launch per layer (28 per 0.6B step). Norm/quantization, QK norm/RoPE/store and projection/residual add are already fused. Attention merge remains separate. All replies match. Essay mean changes only +0.16%, HTML +0.31%; no demonstrated gain. Leave open as [no gain], without merging.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`; no automated tests.

## 4. Queue greedy draft chains before downloading candidates

Base: `cbbee68ea67ee28137d75b00b7c38f4c31ad2807`. Same full-reply protocol, prompts, q8_0 KV, 8192 context and GPU lock as fix 1. Two repetitions each, temperature 0, `-Verbose`, no reply cap.

| Workload | Before tok/s | After tok/s | Mean before -> after | Peak total VRAM MiB before -> after | Greedy reply identical |
|---|---|---|---|---|---|
| chat | 89.2, 90.6 | 76.4, 78.3 | 89.90 -> 77.35 | 11726 -> 11330 | True |
| chat-html | 113.3, 114.9 | 107.9, 102.4 | 114.10 -> 105.15 | 11762 -> 11559 | True |
| copy | 382.3, 382.2 | 362.2, 357.4 | 382.25 -> 359.80 | 11517 -> 11150 | True |
| plain | 60.1, 59.5 | 58.0, 59.7 | 59.80 -> 58.85 | 10524 -> 11043 | True |

All runs retain 40/40 target layers on GPU. Peaks are sampled total-device usage, including other apps. Raw artifacts: `%TEMP%/jinference-efficiency-2026-11-13/fix4-{before,after}-<workload>-{1,2}.{out,err,json}`.

Queue the existing chained graphs without per-guess host reads, download all candidate slots together, then apply the original CPU confidence cutoff. Rewind unused draft cache via existing fixup. Greedy replies and acceptance counts match, but chat throughput regresses: computing steps beyond the cutoff outweighs synchronization savings. Device-wide conditions also shifted (unchanged copy/plain slowed). Leave open as [no gain], no merge.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`; no automated tests.

## 5. Fall back to shorter lookup matches

Base: `cbbee68ea67ee28137d75b00b7c38f4c31ad2807`. Same full-reply protocol, prompts, q8_0 KV, 8192 context and GPU lock as fix 1. Two repetitions each, temperature 0, `-Verbose`, no reply cap.

| Workload | Before tok/s | After tok/s | Mean before -> after | Peak total VRAM MiB before -> after | Greedy reply identical |
|---|---|---|---|---|---|
| chat | 92.5, 91.4 | 92.4, 91.0 | 91.95 -> 91.70 | 11656 -> 11718 | True |
| chat-html | 114.3, 115.0 | 111.5, 112.8 | 114.65 -> 112.15 | 11672 -> 11651 | True |
| copy | 384.5, 380.2 | 409.1, 387.1 | 382.35 -> 398.10 | 11386 -> 11547 | True |
| plain | 59.9, 59.9 | 59.5, 60.1 | 59.90 -> 59.80 | 10839 -> 10894 | True |

All runs retain 40/40 target layers on GPU. Peaks are sampled total-device usage, including other apps. Raw artifacts: `%TEMP%/jinference-efficiency-2026-11-13/fix5-{before,after}-<workload>-{1,2}.{out,err,json}`.

Lookup-only drafting tries suffix widths from the configured width down to 2. Each width indexes independently, retaining the latest matching continuation. Model-drafted chat keeps its configured width. Copy verification passes fall 207 -> 150, tokens/pass rise 15.26 -> 21.05; all reply bytes match. Chat/plain arguments and arithmetic are unchanged, with batch throughput variation reported above.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`; no automated tests.

## 6. Specialize five- and six-token verification projections

Base: `7dde7f0a422c5167ffff274e96bc663749c86574`. Same full-reply protocol, prompts, q8_0 KV, 8192 context and GPU lock as fix 1. Two repetitions each, temperature 0, `-Verbose`, no reply cap.

| Workload | Before tok/s | After tok/s | Mean before -> after | Peak total VRAM MiB before -> after | Greedy reply identical |
|---|---|---|---|---|---|
| chat | 85.1, 92.3 | 89.7, 93.1 | 88.70 -> 91.40 | 11303 -> 11516 | True |
| chat-html | 110.4, 110.5 | 116.5, 116.4 | 110.45 -> 116.45 | 11670 -> 11621 | True |
| copy | 383.0, 368.5 | 383.4, 393.9 | 375.75 -> 388.65 | 11112 -> 11536 | True |
| plain | 57.6, 59.4 | 59.7, 59.0 | 58.50 -> 59.35 | 11110 -> 10691 | True |

All runs retain 40/40 target layers on GPU. Peaks are sampled total-device usage, including other apps. Raw artifacts: `%TEMP%/jinference-efficiency-2026-11-13/fix6-{before,after}-<workload>-{1,2}.{out,err,json}`.

Add 5- and 6-token matvec, QKV, gate/up, Q8 and fused gate/up instantiations. Keep the 8-token row tiling and per-token reduction order. Dispatch only widths 5 and 6 to the new variants; all measured reply bytes and acceptance counts match.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`; no automated tests.

## 7. Reserve planned KV pages at startup

Base: `79735d41f82ea02e1d6af069796f3bc0ae6620c3`. Same full-reply protocol, prompts, q8_0 KV, 8192 context and GPU lock as fix 1. Two repetitions each, temperature 0, `-Verbose`, no reply cap.

| Workload | Before tok/s | After tok/s | Mean before -> after | Peak total VRAM MiB before -> after | Greedy reply identical |
|---|---|---|---|---|---|
| chat | 95.0, 95.0 | 95.3, 95.4 | 95.00 -> 95.35 | 11301 -> 11513 | True |
| chat-html | 119.8, 119.7 | 120.3, 119.3 | 119.75 -> 119.80 | 11333 -> 11467 | True |
| copy | 389.7, 411.1 | 419.6, 419.6 | 400.40 -> 419.60 | 11403 -> 11262 | True |
| plain | 60.6, 60.4 | 61.0, 61.0 | 60.50 -> 61.00 | 10521 -> 10713 | True |

All runs retain 40/40 target layers on GPU. Peaks are sampled total-device usage, including other apps. Raw artifacts: `%TEMP%/jinference-efficiency-2026-11-13/fix7-{before,after}-<workload>-{1,2}.{out,err,json}`.

Uncapped and interactive sessions reserve the planned target context before graph capture; capped sessions retain their smaller planned reservation. Model drafts already reserve before target placement. EAGLE now reserves its full head cache before target placement too. Page growth uploads only new addresses into existing table slices. The target KV stays exactly 713359360 bytes from prefill through completed replies in every after run. Two uncapped EAGLE smoke runs (Say OK. /no_think, -Verbose -Timings) retain 40/40 target layers; raw logs fix7-eagle-{1,2}.{out,err}. All measured greedy reply bytes match.

Validation: `cargo fmt --check`, `cargo check`, `cargo build --release`, `cargo clippy`; no automated tests.

## Cumulative result

The accepted changes are copy defaults (#45, merge `cbbee68ea67ee28137d75b00b7c38f4c31ad2807`), lookup fallback (#49, merge `7dde7f0a422c5167ffff274e96bc663749c86574`), verify widths (#50, merge `79735d41f82ea02e1d6af069796f3bc0ae6620c3`), and KV reservation (this branch). Experiments #46 (mmq), #47 (draft fusion), #48 (draft chain) stay open as `[no gain]`; their code is excluded from the final build. Fix 3 only evaluates the existing gate/up fusion; attention merge fusion remains unimplemented. Fix 2 does not achieve the requested large mmq gain.

| Workload | Supplied 2031d8e baseline tok/s | Fresh 2031d8e mean | Final mean | Change vs supplied baseline |
|---|---|---|---|---|
| Chat essay | 87.3 | 85.50 | 95.35 | +9.2% |
| Chat HTML | 109.7 | 108.65 | 119.80 | +9.2% |
| Copy | 313.4 | 308.55 | 419.60 | +33.9% |
| Plain | 56.2 | 57.10 | 61.00 | +8.5% |

Final measured peak total-device VRAM: 11513 MiB chat essay, 11467 MiB HTML, 11262 MiB copy, 10713 MiB plain. Total-device usage includes other apps; it is not an engine-only peak. Final target cache allocation is 680.3 MiB and constant through generation. The final measured binary contains exactly the code proposed for main; normal merge commits do not alter that code.

The final four greedy replies also match the fresh original baseline reply bytes (launcher verbose line excluded). Throughput comparisons span changing desktop conditions; plain's gain despite unchanged decode kernels illustrates this variation. These are end-to-end observations, not isolated causal percentages for every change. No universal numerical or non-greedy certification is claimed.
