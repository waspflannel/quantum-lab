# Q-Seq Part 4: sequential Born decoding · 2026-11-28

**Result: every check passed.** `jinference::qdecode::decode` applies a loaded `Circuit` once per token, measures the token register bit by bit, resets it and carries the collapsed memory into the next step. It returns a scored transcript or a recoverable `ImpossiblePrompt`. On 288 token scores compared with NumPy complex128, the worst probability error is 0.0208 of the allowed `2e-6 + 1e-5·p`, the worst log-score error is 4.6e-7 (limit 1e-4) and the worst state error is 1.09e-6 relative L2 (limit 1e-5). All 64 three-token sequences of a `(1,2)` depth-3 circuit match `‖A_c A_b A_a|0⟩‖²` within 0.0043 of tolerance. Impossible prompts restore the state bit for bit. A 30-qubit decode fits in one 8 GiB state: process VRAM stays at 8,367.6 MiB, and generation runs at 0.288 tokens/s at depth 1. The only device allocations are the two made at construction. The four Qwen fixtures are byte-identical to the `79b1452` binary, with 40 of 40 layers on the GPU.

## What was compared

- **Candidate:** branch `part4-decode` on top of `79b1452` (main). **Baseline:** `79b1452`, exported with `git archive` and built in a separate directory.
- **Reference:** NumPy 2.4.1 on Python 3.13.7, `scripts/qstate-reference.py`, seed 20261125. The script replays the Rust seed in Python's own SplitMix64 and makes each bit choice from conditional sums over its own dense complex128 distribution.
- **Machine:** RTX 5070, 12,227 MiB, driver 610.88, WDDM, Ryzen 7 9700X, Rust 1.98.1. NVRTC is the CUDA 12.8 build in `C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin`.
- **GPU load:** before every timing the card held 1.4–1.9 GiB with no `UnrealEditor.exe` running, and the check after each batch found none. An Unreal Editor job from another session appeared during two Qwen fixture runs. Their bytes were identical anyway, and both were rerun on the quiet card (see the Qwen section). Nothing was killed.

Commands, from `jinference/` in PowerShell:

```
$env:PATH = 'C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin;' + $env:PATH
cargo fmt --check; cargo check; cargo build --release; cargo clippy -- -D warnings
python scripts/qstate-reference.py
```

## What was built

- `src/gpu/qdecode.rs` (154 lines, host only, no new CUDA source or dependency) has `BornSampler::new(seed)`, `TokenScore`, `DecodeOutput`, `DecodeOutcome::{Complete, ImpossiblePrompt { accepted, index, id }}` and `decode(&circuit, &mut state, prompt, generate, &mut sampler)`. It is re-exported as `jinference::qdecode` next to `qcircuit` and `qstate`.
- `qstate.rs` adds four crate-private helpers. `qubit_weights` does one reduction for one qubit's two raw `f64` branch weights. `keep_branch` does one projection with a weight the caller supplies. `save_memory_slab` copies the token-zero slab into a reused host `Vec`, and `load_memory_slab` does a memset and then an upload. `probability_one` and `project` now call the first two helpers, `read_amplitudes` shares the copy-out helper with `save_memory_slab`, and `zero` is `load_memory_slab(&[[1, 0]])`. The issued driver calls are unchanged.
- `Circuit::check_widths` is now crate-visible. `SplitMix64` in `model/sampler.rs` is crate-visible and gains `new` and `next_f64` (the high 53 bits over `2^53`). Qwen's 24-bit `next_f32` is untouched.
- `numerics qstate` adds `decode:SEED|same:COUNT:IDS:PATH`. `same` continues the previous sampler, and the path is the unsplit remainder. It prints `complete` or `impossible index=I id=T`, then `prompt=` and `generated=` lists of `id/probability/log`, `prompt_log=` and `generated_log=`. `norm` and `read` can follow in the same process.
- `docs/DESIGN.md` gains a Part 4 section covering the API, bit order, sampling rule, likelihood semantics and the recovery contract.

**Behavior.** The register split and every prompt ID are checked before any launch. Each step applies the circuit, then visits token bits low to high, at global qubit `n_m + j`. Each bit does one reduction for `[w0, w1]` and one projection that keeps the chosen branch scaled by `1/sqrt(w_chosen)`, and adds `ln(w_chosen / (w0 + w1))` to the token's log score. The last bit is followed by one `reset_measured_token`. A forced bit uses the prompt ID and draws nothing. A generated bit draws one uniform `u`, deterministic bits included, and takes 1 when `w1 > 0` and either `w0 == 0` or `u < w1/(w0+w1)`. With `n_v = 0` a step is the circuit plus one `renormalize`, and the token is 0 with probability 1. Before each forced token with `n_v > 0`, the `8·2^n_m`-byte memory slab goes to one host buffer that is reused across tokens. An exactly zero forced weight triggers a memset and an upload of that slab, and decode returns `ImpossiblePrompt` with the failing index and ID plus the accepted prefix's scores.

## Numerical comparison with NumPy

One full run of the script: 594 processes, 186.5 s. The 499 Part 1–3 processes ran first and reproduced Part 3's figures exactly: worst gate error 0.0760 of tolerance, reductions 3.767e-16, circuits 1.079e-6 relative L2, 89 rejections. Then came the 95 decode processes:

| Check | Count | Tolerance | Worst |
|---|---:|---|---|
| Token probability vs reference (replay, split, rollback continuation, sequences) | 288 scores | `2e-6 + 1e-5·p` | 0.0208 of tolerance |
| Token log score | 288 | ≤ 1e-4 | 4.643e-7 |
| Prompt and generated log-likelihood vs the reference sum, per token | 34 transcripts × 2 | ≤ 1e-4 per token | 2.747e-7 |
| Printed probability equals `exp` of the printed log, and printed totals equal the sum of printed logs | every score | 1e-14 / 1e-12 relative | held |
| Collapsed state after the decode vs reference, full vector | 15 reads | relative L2 ≤ 1e-5 | 1.089e-6; every amplitude outside the token-zero slab exactly 0 |
| Reference distribution total before normalization, relative to the pre-step norm | every step | \|sum − 1\| ≤ 1e-12 | 1.332e-15 |
| 64 forced sequences vs `‖A_c A_b A_a\|0⟩‖²` | 64 | `2e-6 + 1e-5·p` | 0.0043 of tolerance |
| Sum of the 64 sequence probabilities | 1 | \|Σ − 1\| ≤ 64 · 2e-6 | 2.2e-16 |
| Sum of the GPU's four next-token probabilities at each of 21 prefixes | 21 | ≤ 4 · 2e-6 | 2.2e-16 |
| Tiny branches, relative probability and log | 2 transcripts | relative ≤ 1e-5, log ≤ 1e-4 | 2.347e-7 both |
| Exact matches (same-seed replay, split vs whole, restored state, continuation) | 21 | identical bytes or strings | all |

The two bit-decomposition sums are close to exact by construction, because each bit's two conditionals are `w0/(w0+w1)` and `w1/(w0+w1)`, so they check consistency rather than accuracy. The independent check is the comparison against `‖A_c A_b A_a|0⟩‖²`.

The cases. Every file lives in a temporary folder named `decode files with spaces`, and its SHA-256 prefix is listed. Angles are uniform in ±π unless stated.

- **Replay**, each with a random 64-bit seed, compared on IDs, scores, both likelihoods, norm and the full state after reset:
  - `(3,2)` depth 2, prompt `[1,3,0]` then 8 generated (`7dee021c3e29d082`)
  - `(4,3)` depth 3, prompt `[5,2]` then 6, from an uploaded normalized memory state (`0dde40367d076d15`)
  - `(2,4)` depth 2, generation only, 10 tokens (`8aeb0a535ac15a9a`)
  - `(6,4)` depth 2, prompt only, `[9,1,14]` (`2419eeebd40e1a65`)
  - `(10,4)` depth 2, `[3]` then 5, uploaded (`7f0c98a7261b110a`)
  - `(0,3)` depth 2, `[6]` then 6, no memory (`ddc9487a14c17ed2`)
  - `(3,0)` depth 2, `[0,0]` then 4, no token register, uploaded (`a9e2bbb0af68f018`)
  - `(0,0)` depth 1, `[0]` then 3 (`b89849efd1122493`)

  Each case ran in a second process with the same seed and gave byte-identical output. For the `(3,2)` circuit the reference's next-token distribution after each possible first token differs by up to 0.0536 (the check requires at least 0.01), so the continuation depends on the measured history. Seeds `…269` and `…270` generated `[0,1,0,1,3,1,1,1]` and `[1,3,3,0,1,2,1,1]`.
- **Split sampling** (`a02fee2bf6b4f55b`, `(3,2)` depth 2, seed 20261128): calls of 2, 3 and 5 tokens with `same` give the same 10 score tuples and the same final state bytes as one 10-token call, and the 10-token call matches the reference.
- **Exact sequences** (`d1d72b83c55a1f1d`): `n_m = 1`, `n_v = 2`, depth 3, all 64 prompts of length 3 forced from zero in 64 processes. `A_x = ⟨x|U|0⟩` is built from the two NumPy basis columns of the circuit. Each prefix's scores are bit-identical whatever tokens follow.
- **Rejections** (`3286194b54ec5b6e`, `(3,2)` uploaded state). Every case below returns an error, and the next full read is bit-identical to the upload:
  - an empty request, which returns `complete` with empty lists and both logs zero
  - an out-of-range ID after valid ones, including on a zero-generation call, and ID `2³²−1`
  - a negative ID
  - a `(2,3)` circuit and a `(4,2)` circuit
  - a missing file
  - a bad seed
  - too few fields
  - prompt token 1 on `(0,0)` and on `(3,0)`

  Messages: `prompt token 2 is 4, outside 2 token qubits`, `the circuit is for 2 memory and 3 token qubits, the state has 3 and 2`.
- **Impossible prompts** (`53969a4d7ec6d491`): a `(2,2)` depth-2 circuit with RX and RY on qubit 3 set to 0 in both layers, so token bit 1 has weight exactly 0 while bit 0 stays possible (asserted in the reference). Three cases:
  - `[1,0,2,1]` stops at index 2 on token 2
  - `[3]` stops at index 0
  - `[0,3,2]` from an uploaded memory state stops at index 1

  In each case the first bit succeeds and the second has zero weight. The accepted scores, the restored state and a 4-token continuation (`same` sampler) match, byte for byte, a separate process that forced only the accepted prefix. So the rollback also consumed no draws. With an empty prefix the restored state is the start. The continuation also matches the reference.
- **Tiny branches**, `(2,2)` depth 1:
  - **Tiny one-branch** (`50e4a4fe5ce943c2`): qubit 3 has RX(1e-20). Forcing bit 1 on that qubit gives 1.123055e-41 on the GPU and 1.123055e-41 in the reference, while the other branch rounds to exactly 1 in `f64`.
  - **Tiny zero-branch** (`8d98c5bcb0929484`): qubit 3 has RY(π as `f32`), so the zero branch carries `cos²(π_f32/2)`. Forcing it gives 5.359083e-16 against 5.359084e-16.

  Both transcripts also generate 3 tokens.

**The verifier fails when the decoder is wrong.** Four throwaway builds were each checked with the decode groups and then reverted, not committed:

| Throwaway change | Failures | Caught by |
|---|---:|---|
| Bit probability computed as `1 − other/(w0+w1)` | 8 | Tiny one-branch case, which got probability 0 and log `−∞` |
| Rollback removed | 20 | The three impossible-prompt cases |
| Sampling the wrong branch (`u < w0/(w0+w1)`) | 33 | Replay |
| Token bits visited high to low | 259 | Replay and the other comparisons |

## Throughput on the RTX 5070

A throwaway probe (`examples/qdecode_probe.rs`, not committed) loaded the depth 1, 2 and 4 files for one width with `n_v = 4`, created one zero state and one `BornSampler(20261128)`. For each depth it ran a timed 2-token warm-up and sized the batch to `max(2, ceil(1 s / warm-up per-token time))`. It then timed three batches. Each batch had a one-amplitude `read_amplitudes` as a stream completion boundary on both sides and was timed on the host. File loading, NVRTC, allocation and printing are outside the interval. The sampler and state carry on from one batch to the next. One process per width.

Angle files were seeded `default_rng(20261128)`, uniform in ±π, generated in width then depth order. SHA-256 prefixes, depths 1/2/4:

| Width | Depth 1 | Depth 2 | Depth 4 |
|---:|---|---|---|
| 12 | `d321a49bc126bc6d` | `5ee49aeddbaacd91` | `51e2071829f43cc0` |
| 16 | `8d1846b679240695` | `e7e0796ad9c43eb5` | `f8ae65c3e543ebf1` |
| 20 | `75674f17e96f5006` | `20c0b538af5ad2b0` | `af3943b6e2b0acd7` |
| 24 | `0ad97aceb2d1ccc5` | `c4b515a71f1adbd2` | `fa97a2b3151df90a` |
| 28 | `4311d9c57759ffc6` | `60934379eeee8e8b` | `ca0fe8a65e3029c1` |
| 30 | `6ea5f894f783ec57` | `5d272933aa923c08` | `817b6b85e0368ca2` |

**Generation:**

| Qubits (`n_m`,`n_v`) | State | Depth | Batch | Median tokens/s | Range (3 batches) | ms per token | Part 3 circuit alone, ms |
|---|---:|---:|---:|---:|---|---:|---:|
| 12 (8,4) | 32 KiB | 1 | 1,417 | 1,497.6 | 1,488.5–1,542.9 | 0.668 | — |
| | | 2 | 1,095 | 958.7 | 885.3–1,045.7 | 1.043 | — |
| | | 4 | 675 | 634.2 | 633.0–636.3 | 1.577 | — |
| 16 (12,4) | 512 KiB | 1 | 1,298 | 1,236.7 | 1,168.3–1,286.4 | 0.809 | — |
| | | 2 | 742 | 792.9 | 772.4–805.0 | 1.261 | — |
| | | 4 | 427 | 464.1 | 456.2–500.1 | 2.155 | — |
| 20 (16,4) | 8 MiB | 1 | 578 | 593.4 | 592.3–607.7 | 1.685 | 0.870 |
| | | 2 | 385 | 399.9 | 391.5–400.8 | 2.501 | 1.389 |
| | | 4 | 237 | 236.4 | 223.3–247.4 | 4.230 | 2.771 |
| 24 (20,4) | 128 MiB | 1 | 23 | 22.23 | 21.86–22.26 | 44.98 | 40.72 |
| | | 2 | 12 | 11.62 | 11.61–11.68 | 86.09 | 80.49 |
| | | 4 | 6 | 5.970 | 5.956–5.997 | 167.5 | 161.22 |
| 28 (24,4) | 2 GiB | 1 | 2 | 1.228 | 1.224–1.233 | 814.1 | 776.7 |
| | | 2 | 2 | 0.6284 | 0.6280–0.6291 | 1,591 | 1,539.9 |
| | | 4 | 2 | 0.3222 | 0.3214–0.3226 | 3,104 | 3,084.7 |
| 30 (26,4) | 8 GiB | 1 | 2 | 0.2876 | 0.2868–0.2882 | 3,477 | 3,332.7 |
| | | 2 | 2 | 0.1494 | 0.1467–0.1496 | 6,693 | 6,554.5 |
| | | 4 | 2 | 0.0755 | 0.0753–0.0758 | 13,245 | 13,045.9 |

- **A token costs the circuit plus a measurement.** From 24 qubits up, the circuit accounts for 90–99% of a token. At depth 1 the difference from Part 3's circuit-only time is about 4 ms at 24 qubits, 37 ms at 28 and 144 ms at 30. That difference is the four reductions and four projections (each reads the whole vector, and a projection also writes it) plus one reset. The breakdown is inferred from the two measurements, not profiled, and Part 3's numbers come from a different session.
- **Up to 20 qubits, decoding is bound by launches and synchronization.** A depth-1 token at 12 qubits is 42 circuit launches plus 13 measurement launches and 4 host round trips (one weight readback per bit), 0.67 ms in all.

**Forced prompt** (same files and probe, `generate = 0`, prompt = IDs the probe had just generated, so every token is possible):

| Qubits | Depth | Batch | Median tokens/s | Range | ms per token | vs generation | Checkpoint |
|---|---:|---:|---:|---|---:|---:|---|
| 24 (20,4) | 1 | 23 | 21.57 | 21.49–21.65 | 46.37 | +1.39 ms (+3.1%) | 8 MiB per token |
| | 2 | 12 | 11.54 | 11.53–11.56 | 86.63 | +0.54 ms | |
| | 4 | 6 | 5.925 | 5.899–5.956 | 168.8 | +1.28 ms | |
| 30 (26,4) | 1 | 2 | 0.2758 | 0.2755–0.2763 | 3,626 | +148.7 ms (+4.3%) | 512 MiB per token, about 3.6 GB/s to pageable host memory |

The checkpoint is the plan's main tradeoff. It is a few percent of a token here because `n_v = 4` keeps the slab at 1/16 of the vector. It would grow relative to the circuit with fewer token bits.

## VRAM and allocations

**Device-wide**, from `nvidia-smi --query-gpu=timestamp,memory.used,memory.free -lms 20`, aligned to timestamps printed by the probe. All values are MiB.

- **Baseline** is the median over the 1.3 s idle before the state was created.
- **Resident** is the median over 1.3 s idle after each depth's warm-up.
- **Peak** is the highest sample from warm-up to the end of the three batches.
- **Least free** is the lowest free reading over the whole process.

| Qubits | Baseline used | Resident d1 / d2 / d4 | Peak d1 / d2 / d4 | Least free | Samples (d1 / d2 / d4) |
|---|---:|---|---|---:|---|
| 12 | 1,851 | 1,969 / 1,780 / 1,820 | 2,163 / 1,930 / 1,930 | 9,781 | 157 / 175 / 167 |
| 16 | 1,601 | 1,781 / 1,809 / 1,779 | 1,785 / 1,823 / 1,781 | 10,121 | 162 / 153 / 149 |
| 20 | 1,630 | 1,835 / 1,828 / 1,896 | 1,858 / 1,916 / 2,376 | 9,440 | 141 / 141 / 146 |
| 24 | 1,579 | 1,863 / 1,824 / 1,849 | 1,864 / 1,851 / 1,851 | 10,012 | 151 / 154 / 157 |
| 24 prompt | 1,517 | 1,839 / 1,831 / 1,839 | 1,844 / 1,842 / 1,839 | 10,100 | 153 / 153 / 157 |
| 28 | 1,540 | 3,895 / 3,853 / 3,742 | 3,898 / 3,953 / 3,811 | 7,991 | 256 / 455 / 845 |
| 30 | 1,516 | 9,883 / 9,987 / 9,999 | 10,062 / 10,251 / 10,362 | 1,582 | 939 / 1,772 / 3,434 |
| 30 prompt | 1,860 | 10,008 (d1) | 10,273 | 1,640 | 970 |

The desktop moves by a few hundred MiB in these readings. For example, the 28-qubit resident value fell below baseline plus state at depth 4. So the per-process counter `\GPU Process Memory(pid_N_*)\Dedicated Usage` and `Shared Usage` was sampled with `Get-Counter` throughout every probe:

| Qubits | State | Process dedicated, every sample from warm-up to the last batch, all depths | Beyond the state | Shared | Samples |
|---|---:|---|---:|---:|---|
| 12 | 0.03 | 175.5 | 175.5 | 76.0 | 3 / 4 / 4 |
| 16 | 0.5 | 175.5 | 175.0 | 76.0 | 4 / 3 / 3 |
| 20 | 8 | 175.5 | 167.5 | 76.0 | 3 / 4 / 3 |
| 24 (generate and prompt) | 128 | 303.5 | 175.5 | 76.0 | 3–4 each |
| 28 | 2,048 | 2,223.5 | 175.5 | 76.0 | 6 / 11 / 21 |
| 30 (generate and prompt) | 8,192 | 8,367.6 | 175.6 | 76.0 | 23 / 44 / 84; prompt 24 |

The process holds the state plus 167.5–175.6 MiB (context, module, 16 KiB of reduction scratch), the same as Parts 1–3. It did not change between generation and forced prompts or between depths, and did not grow while decoding. The 30-qubit run had 10.4 GiB free before it started, and shared usage stayed at 76 MiB, so the state did not spill. **Generation fits in one 8 GiB state allocation.**

**CUDA API trace at 24 qubits.** Under `nsys profile --trace=cuda` (Nsight Compute 2026.4's bundled nsys), the probe ran on `w24-d1` with no idle time. Generate mode decoded 71 tokens: a 2-token warm-up and 3 × 23. Prompt mode decoded the 2-token warm-up and then forced 3 × 23 tokens. Totals from `nsys stats --report cuda_api_sum`:

| Call | Generate | Prompt | Expected |
|---|---:|---:|---|
| `cuMemAllocAsync` | **2** | **2** | the state and the reduction scratch, at construction |
| `cuMemsetD8Async`, `cuMemcpyHtoDAsync` | 2, 1 | 2, 1 | `zero` |
| `cuLaunchKernelEx` | 6,887 | 6,887 | 71 × (84 circuit + 4 × 3 measurement + 1 reset) = 6,887 |
| `cuMemcpyDtoHAsync` and `cuStreamSynchronize` | 293 each | 362 each | 71 × 4 weight readbacks + 9 probe reads = 293; prompt adds 69 checkpoints |
| `cuMemFreeAsync`, `cuStreamDestroy` | 2, 1 | 2, 1 | teardown |

Decoding makes no device allocation in either mode. The only per-token traffic beyond the launches is one 16-byte weight readback per bit and, for a forced token, the slab download into the reused host buffer.

## Cargo gates

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings on the committed tree.

## Qwen regression

The Qwen sampler's RNG became crate-visible. Its stream and `next_f32` are unchanged, and the library and `numerics` gained code, so the fixtures ran on both binaries through the candidate's `scripts/run.ps1`. They were launched from Git Bash, so the redirect stores raw bytes:

```
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 <mode> -PromptFile <prompt> -Engine <exe> -Verbose > <name>.out 2> <name>.err
```

The model is Qwen3-14B Q4_K_M, at context 8192 with Q8_0 K/V, temperature 0 and uncapped replies. Each fixture ran once per binary, baseline then candidate. All eight runs reported `last 40 of 40 layers on GPU, output on GPU`.

| Mode / prompt | Stdout bytes (engine bytes) | Decode tokens | tok/s, baseline → candidate | Candidate vs baseline |
|---|---:|---:|---|---|
| chat / `chat-essay.txt` | 8,984 (8,922) | 1,645 | 135.0 → 138.6 | byte-identical, SHA-256 `3b1474c22ca5…` |
| chat / slow-html (`C:\inference-engine\.notes\slow-html\prompt.txt`) | 8,550 (8,488) | 2,294 | 171.9 → 169.6 (rerun 182.8) | byte-identical, `d7fb6502b29b…` |
| plain / `chat-essay.txt` | 8,957 (8,922) | 1,645 | 17.2 (rerun 59.0) → 57.4 | byte-identical, `a62c8ae9feb1…` |
| copy / `document-copy.txt` | 14,613 (14,561) | 3,157 | 476.9 → 488.3 | byte-identical, `cce4a284b346…` |

The hashes, byte counts and token counts equal Part 3's. An Unreal Editor job from another session started during the slow-HTML candidate run and was still running during the plain-essay baseline run. Every placement line still read 40 of 40, but the plain baseline slowed to 17.2 tok/s. After the job had exited, both runs were repeated on the quiet card. The plain baseline gave 59.0 tok/s and the slow-HTML candidate 182.8 tok/s, with stdout byte-identical to the first runs. These speeds are single runs, not an A/B. No Qwen hot path changed.

## Where this differs from the plan

- **The NumPy script grew by 416 lines, not 150–250.** The replay, sequence, rollback, tiny-branch and rejection groups each needed their own process plans and checks, and reporting adds about 25 lines. The library Rust is about 200 lines (154 in `qdecode.rs`, the rest in `qstate.rs` and `sampler.rs`) and `numerics` gained 57 lines, both inside the planned sizes.
- **"Distribution sums to one" is checked relative to the pre-step norm.** An uploaded memory state is an `f32` rounding of a unit vector and is about 1e-8 off unit norm in complex128. The check divides by the state's norm before each step and then requires 1e-12. Without that, the first run failed on exactly those cases.
- **The prompt checkpoint uses a pageable `Vec`**, not pinned memory. It measured 3.6 GB/s at 30 qubits (4.3% of a token). Pinned memory was not tried.
- **The empty-sum log-likelihood prints as `-0e0`**, because Rust's `f64` `Sum` starts at −0.0. Its exponential is exactly 1, and the script compares numerically.
- **The probe's per-process counter samples about every 0.75 s**, because each `Get-Counter` call is slow. That gives 3–4 samples per depth at small widths, and every sample showed the same value.
- **The probe synchronized with a one-amplitude read**, as in Part 3, so the library has no probe-only code.
