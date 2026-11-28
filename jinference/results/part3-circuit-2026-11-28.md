# Q-Seq Part 3: brick-wall circuit from an angles file · 2026-11-28

**Result: every check passed.** `jinference::qcircuit::Circuit` loads one `.qseq` angles file on the host and applies it, or its inverse, to a `QuantumState` through the Part 2 gates. On 240 full-state comparisons with NumPy complex128 the worst relative L2 error is 1.08e-6 (limit 1e-5). Zero angles return the input bit for bit at every depth tested. All 89 malformed-file and wrong-register operations are rejected and leave the state bit-identical. A circuit costs its launch count times the Part 2 gate cost: 3.33 s for one 105-launch layer at 30 qubits. An apply makes no device allocation (CUDA API trace at 28 qubits) and the process's VRAM does not grow with depth. The four Qwen fixtures are byte-identical to the `49e1615` binary, with 40 of 40 layers on the GPU.

## What was compared

- **Candidate:** branch `part3-circuit` on top of `49e1615` (main). **Baseline:** `49e1615`, exported with `git archive` and built in a separate directory.
- **Reference:** NumPy 2.4.1 on Python 3.13.7. `scripts/qstate-reference.py` writes each `.qseq` file, reopens it independently, rebuilds the gate list from the header, and applies the same complex128 matrices as the Part 2 gate checks, starting from the same uploaded complex64 values and the same `f32` angles. Seed 20261125.
- **Machine:** RTX 5070, 12,227 MiB, driver 610.88, WDDM, Ryzen 7 9700X. Rust 1.98.1. NVRTC is the CUDA 12.8 build in `C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin`.
- **GPU load:** the session started with an Unreal Editor job from another session holding about 5 GiB (6.5 GiB device-wide). A dry benchmark run at 20 and 24 qubits overlapped it and is reported separately under "Run under VRAM pressure". Every number in the main tables was taken after `UnrealEditor.exe` had exited, with desktop clients holding 1.4–2.3 GiB at 0–5% utilization and no other compute job. Nothing was killed.

Commands, from `jinference/` in PowerShell:

```
$env:PATH = 'C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin;' + $env:PATH
cargo fmt --check; cargo check; cargo build --release; cargo clippy -- -D warnings
python scripts/qstate-reference.py
```

## What was built

- `src/gpu/qcircuit.rs` (179 lines, host only, no new CUDA source, no dependency): `Circuit::load(&Path)`, `apply(&mut QuantumState)` and `apply_inverse(&mut QuantumState)`. The register widths, depth and flat `Vec<f32>` stay private. Re-exported as `jinference::qcircuit` next to `qstate`.
- `QuantumState::register_widths()` (crate-visible), and the state's `MAX_QUBITS` (30) is now `pub(super)` so the loader checks against the same limit.
- `numerics qstate` operations `circuit:PATH` and `circuit-inverse:PATH`, matched by prefix before the colon splitter so `C:\...` paths with spaces survive.
- `docs/DESIGN.md`: a Part 3 section with the wire format, layer order, angle count, inverse and error boundary.

The file is `QSEQ`, a little-endian `u32` header length, a JSON header with exactly `version` (1), `layout` (`"brickwall_xyz_rzz"`), `n_m`, `n_v` and `depth`, then `3nd + ceil(d/2)·floor(n/2) + floor(d/2)·floor((n−1)/2)` little-endian `f32` angles. Layer `l` applies RX, RY, RZ to each qubit in ascending order, then RZZ on `(q, q+1)` from `q = l % 2` in steps of 2 while `q + 1 < n`. The same count formula gives each layer's offset into the flat array, so neither direction builds a gate list. The inverse walks layers, then pairs, then qubits in reverse, applies RZ, RY, RX, and negates each angle.

## Numerical comparison with NumPy

One full run of the script, 499 processes, 228 s. The 306 Part 1 and 2 processes run first and reproduce Part 2's figures exactly (worst gate error 0.0760 of tolerance, round-trip 1.885e-7, reductions 3.767e-16). The 193 circuit processes:

| Check | Count | Tolerance | Worst |
|---|---:|---|---|
| Circuit output vs NumPy, full state, relative L2 | 240 comparisons (forward, inverse, round-trip forward, round trip) | ≤ 1e-5 | 1.079e-6 |
| Same, per real/imaginary component | 240 | ≤ 2e-6 · ‖input‖₂ + 1e-5 · \|reference\| | 0.0854 of the allowed error (1.431e-5 absolute, on a scale-3.7 input) |
| Relative squared-norm drift after forward, inverse and round trip | 240 | ≤ 1e-5 | 1.804e-6 |
| Forward then inverse in one process, vs the uploaded input | 60 | the two rows above | 1.079e-6 L2; 1.804e-6 squared-norm drift |
| All-zero angles, forward and forward-then-inverse | 24 reads | bit-identical to the input | 0 mismatches |
| Malformed files and mismatched registers | 89 operations | error returned; the next full read bit-identical | all rejected, 89 reads identical |

12,312 gate launches were compared in total. The cases:

- **Angle count and topology:** for `n` 0–8 and depth 0–9 the closed-form count equals the number of gates the reference enumerates. For `(3,2)` the reference's pair lists equal the hand-enumerated `[(0,1),(2,3)]` and `[(1,2),(3,4)]`.
- **Ordering fixture:** `(3,2)`, depth 2, 34 distinct angles (`0.0937k − 1.6`). The NumPy reference here takes its pairs from the hand-enumerated lists, not from the shared parity rule. Forward, inverse and round trip, on a unit-scale and a scale-3.7 input, complex components compared including phase.
- **Identity:** all-zero angles on `(3,2)` at depths 1 and 2, `(3,3)` at 7, `(2,2)` at 8, `(1,0)`, `(0,1)`, `(4,0)` and `(0,4)`, depth 0 on `(3,2)`, and `(0,0)` at depths 0, 5 and 4,294,967,295. Each input is a seeded scale-2.3 complex state with every component nonzero. Forward, then forward followed by inverse: both reads bit-identical to the upload.
- **Random angles:** uniform in ±2π. `(2,2)`, `(3,2)`, `(3,3)`, `(1,0)`, `(0,1)`, `(4,0)`, `(0,4)`, `(1,1)` and `(2,5)` at depths 1, 2 and 8, and `(8,6)` (14 qubits) at depths 1 and 4, each with a normalized input and an unnormalized scale-3.7 input. Forward and inverse run in separate processes against their own NumPy references; a third process runs forward, reads, runs inverse and reads.
- **Rejections:** one process on a `(3,2)` state, each operation followed by a full read. 40 malformed files, each through both `circuit:` and `circuit-inverse:`: empty, 3 bytes, bad and lowercase magic, a truncated length prefix, a header length past the end of the file (including `2³²−1`), incomplete, empty, array-valued, trailing-garbage and non-UTF-8 JSON, each of the three missing fields, an unknown field, a duplicate `n_m`, versions 2, 0 and `"1"`, layout `brickwall_xyz_cz` and `1`, `n_m = −1`, `n_v = 1.5`, `n_m = 2³²`, 31 qubits, `n_m = 2³²−1, n_v = 1`, depth −1, 2³² and `null`, payloads one angle or one byte short or long, an empty payload, depth 3 and 1 against a depth-2 payload, and NaN, +Inf and −Inf in the final slot. Also a missing file, and valid files for `(2,3)` at depth 2 and depth 0, `(5,0)` and `(4,2)`. Every load error starts with the file path. The count error says `the layout needs 34 angles (136 bytes), the payload has 132 bytes`, and the NaN error says `angle 33 is NaN, not finite`.
- **Paths:** every circuit file lives in a temporary folder named `circuit files with spaces`, so every successful case passes an absolute `C:\...` path containing spaces.

**The verifier fails when the circuit is wrong.** A throwaway build that started the pairs at the wrong parity, applied RZ before RX, and dropped the RZZ negation in the inverse produced 228 failures in the ordering-fixture and random groups. It was reverted, not committed. The identity group still passed under that build, as it should, since zero angles make every order the identity.

## Circuit latency on the RTX 5070

A throwaway probe (not committed) loaded the depth 1, 2 and 4 files for one size, created one state from `zero` with `n_v = 4`, and for each depth ran one warm-up apply, then timed batches. Each batch synchronized the stream, applied the circuit `k` times back to back, and synchronized again, timed on the host. The sync was a one-amplitude `read_amplitudes`, which costs 6–10 µs (measured in the same process) and is included. File I/O, NVRTC, state construction and norm readback are outside the interval. Angles were seeded, uniform in ±π, every one nonzero. One process per size, 5 batches (3 at 30 qubits).

| Qubits (`n_m`,`n_v`) | State | Depth | Launches | Batches × applies | Median ms per circuit | Range | ms per launch |
|---|---:|---:|---:|---|---:|---|---:|
| 20 (16,4) | 8 MiB | 1 | 70 | 5 × 20 | 0.870 | 0.791–0.885 | 0.0124 |
| | | 2 | 139 | 5 × 20 | 1.389 | 1.368–1.416 | 0.0100 |
| | | 4 | 278 | 5 × 20 | 2.771 | 2.760–3.483 | 0.0100 |
| 24 (20,4) | 128 MiB | 1 | 84 | 5 × 4 | 40.72 | 40.52–40.76 | 0.485 |
| | | 2 | 167 | 5 × 4 | 80.49 | 80.23–80.72 | 0.482 |
| | | 4 | 334 | 5 × 4 | 161.22 | 160.72–161.25 | 0.483 |
| 28 (24,4) | 2 GiB | 1 | 98 | 5 × 1 | 776.7 | 771.8–786.6 | 7.93 |
| | | 2 | 195 | 5 × 1 | 1,539.9 | 1,533.9–1,762.1 | 7.90 |
| | | 4 | 390 | 5 × 1 | 3,084.7 | 3,073.2–3,150.3 | 7.91 |
| 30 (26,4) | 8 GiB | 1 | 105 | 3 × 1 | 3,332.7 | 3,316.1–3,384.5 | 31.7 |
| | | 2 | 209 | 3 × 1 | 6,554.5 | 6,552.8–6,566.8 | 31.4 |
| | | 4 | 418 | 3 × 1 | 13,045.9 | 13,006.8–13,131.9 | 31.2 |

- **A circuit is its gates.** Time is linear in launches at every size, and the per-launch cost is Part 2's single-gate cost: 0.48 ms at 24 qubits (Part 2: 0.467–0.472), 7.9 ms at 28 (Part 2: 7.5–7.9), 31.2–31.7 ms at 30 (Part 2: 29.7–30.1). The 30-qubit layer took 3.33 s against the planned "roughly three seconds".
- **30 qubits ran about 5% above Part 2's per-gate time.** A second process with the same files gave 3,315.7, 6,595.2 and 13,142.8 ms, so the figure repeats. The desktop held about 1 GiB more than in Part 2. The cause was not investigated; it is not a gate.
- **20 qubits is launch-bound.** About 10 µs per launch, close to Part 2's 9 µs for a repeated single gate. The traced `cuLaunchKernelEx` call averages 9 µs on the host (under nsys), so the host side of each launch is most of this. That reading is inferred, not separately measured.
- The vector at 20 qubits (8 MiB) fits in the GPU's cache, as Part 2 noted, so these figures are not bandwidth numbers.

## VRAM and allocations

**Device-wide**, from `nvidia-smi --query-gpu=timestamp,memory.used,memory.free -lms 20` (a sample about every 30 ms), aligned to timestamps the probe printed. Baseline is the median over the 1.5 s before the probe created its CUDA context; resident is the median over 1.5 s of idle after each depth's warm-up; peak is the highest sample from warm-up to the end of a ≥1.5 s loop of repeated applies. MiB.

| Qubits | Baseline used | Depth | Resident | Apply peak | Least free | Apply phase, samples |
|---|---:|---:|---:|---:|---:|---|
| 20 | 1,659 | 1 / 2 / 4 | 1,834 / 1,906 / 1,891 | 1,912 / 1,911 / 1,892 | 10,032 | 3.1–3.3 s, 101–109 |
| 24 | 1,711 | 1 / 2 / 4 | 2,014 / 2,012 / 2,010 | 2,014 / 2,013 / 2,162 | 9,782 | 3.9–6.4 s, 125–209 |
| 28 | 1,887 | 1 / 2 / 4 | 4,236 / 4,155 / 4,166 | 4,263 / 4,298 / 4,645 | 7,299 | 7.7–23.3 s, 291–813 |
| 30 | 2,219 | 1 / 2 / 4 | 10,526 / 10,604 / 10,529 | 10,816 / 10,816 / 10,830 | 1,114 | 18.2–66.8 s, 592–2,162 |

The desktop moved by up to 480 MiB during these runs (the baseline itself climbed from 1,659 to 2,219 MiB across the four processes), which is too noisy to rule out a small allocation. So the probe was run once more per size with **the process's own counter**, `\GPU Process Memory(pid_N_*)\Dedicated Usage`, sampled about every 0.5 s with `Get-Counter`:

| Qubits | State | Process dedicated, after warm-up and while applying, depths 1, 2, 4 | Beyond the state | Shared usage | Samples while applying |
|---|---:|---|---:|---:|---|
| 20 | 8 | 175.5 at every sample | 167.5 | 76.0 | 3 / 3 / 4 |
| 24 | 128 | 303.5 at every sample | 175.5 | 76.0 | 3 / 3 / 4 |
| 28 | 2,048 | 2,223.5 at every sample | 175.5 | 76.0 | 6 / 9 / 17 |
| 30 | 8,192 | 8,367.6 at every sample | 175.6 | 76.0 | 18 / 34 / 66 |

The process holds the state plus 167–176 MiB (context, module, 16 KiB reduction scratch), the same as Parts 1 and 2, with no change from depth 1 to depth 4 and no growth while applying. The device-wide peaks above that level came from other processes.

**CUDA API trace at 28 qubits.** `nsys profile --trace=cuda` (Nsight Compute 2026.4's bundled nsys) on a probe that created a `(24,4)` state, synchronized, applied the depth 1, 2 and 4 circuits with a one-amplitude read after each, and read the norm. The calls, split at each device-to-host copy:

| Segment | Calls |
|---|---|
| Construction, first read | `cuCtxSetCurrent` 1, `cuStreamCreate` 1, `cuModuleLoadData` 1, **`cuMemAllocAsync` 2**, `cuMemsetD8Async` 2, `cuMemcpyHtoDAsync` 1, `cuMemcpyDtoHAsync` 1 |
| Apply depth 1, read | `cuStreamSynchronize` 1, `cuLaunchKernelEx` 98, `cuMemcpyDtoHAsync` 1 |
| Apply depth 2, read | `cuStreamSynchronize` 1, `cuLaunchKernelEx` 195, `cuMemcpyDtoHAsync` 1 |
| Apply depth 4, read | `cuStreamSynchronize` 1, `cuLaunchKernelEx` 390, `cuMemcpyDtoHAsync` 1 |
| Norm, read | `cuStreamSynchronize` 1, `cuLaunchKernelEx` 2, `cuMemcpyDtoHAsync` 1 |
| Teardown | `cuStreamSynchronize` 1, `cuMemFreeAsync` 2, `cuStreamDestroy` 1, `cuCtxSynchronize` 1 |

The two allocations are the state and the reduction scratch, both at construction. Each apply makes exactly its launch count of `cuLaunchKernelEx` calls (98, 195 and 390, matching the formula) and no other driver call: no allocation, free, copy or synchronization between gates.

### Run under VRAM pressure

The first benchmark pass at 20 and 24 qubits overlapped the Unreal Editor job (6.5 GiB used device-wide before the probe). It finished without error, but 20 qubits was slower and noisier: 1.12, 2.78 and 3.33 ms at depths 1, 2 and 4 (quiet: 0.87, 1.39, 2.77). 24 qubits was within 5% (42.4, 79.2, 160.5 ms). 28 and 30 qubits were run only on the quiet card. At 30 qubits the baseline was 2,219 MiB used and 9.7 GiB free, above the 8.4 GiB a 30-qubit process needs, and the process's shared usage stayed at 76 MiB, so the state did not spill.

## Cargo gates

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings on the committed tree.

## Qwen regression

No Qwen source changed, but the library gained a module and `numerics` changed, so the fixtures ran on both binaries through the candidate's `scripts/run.ps1`:

```
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 <mode> -PromptFile <prompt> -Engine <exe> -Verbose > <name>.out 2> <name>.err
```

Launched from Git Bash, so the redirect stores the raw bytes. A check run showed that capture is byte-identical to `jinference.exe` run directly, multibyte UTF-8 included; redirecting inside Windows PowerShell 5.1 instead re-encodes to UTF-16, so a first attempt captured that way was stopped after one run and discarded. Qwen3-14B Q4_K_M, context 8192, Q8_0 K/V, temperature 0, uncapped replies, one run each, baseline then candidate. All eight runs reported `last 40 of 40 layers on GPU, output on GPU`. VRAM in use before each run was 1,066–1,373 MiB, and no Unreal Editor process was running at any start.

| Mode / prompt | Stdout bytes (engine bytes) | Decode tokens | tok/s, baseline → candidate | Candidate vs baseline |
|---|---:|---:|---|---|
| chat / `chat-essay.txt` | 8,984 (8,922) | 1,645 | 128.5 → 122.1 | byte-identical, SHA-256 `3b1474c22ca5…` |
| chat / slow-html (`C:\inference-engine\.notes\slow-html\prompt.txt`) | 8,550 (8,488) | 2,294 | 173.3 → 159.6 | byte-identical, `d7fb6502b29b…` |
| plain / `chat-essay.txt` | 8,957 (8,922) | 1,645 | 56.3 → 56.2 | byte-identical, `a62c8ae9feb1…` |
| copy / `document-copy.txt` | 14,613 (14,561) | 3,157 | 463.4 → 472.8 | byte-identical, `cce4a284b346…` |

Stdout bytes include PowerShell's `VERBOSE: Mode: ...` first line, the same on both sides; engine bytes exclude it. The totals and token counts equal Part 2's. The essay reply is the same 8,922 bytes in chat and plain mode. The speeds are single runs, not an A/B. They sit 5–12% below Part 2's single runs on both binaries alike, and no Qwen hot path changed, so no A/B was run.

## Where this differs from the plan

- **The reference script grew by 322 lines, not 100–160.** Most of the extra is the table of 40 malformed files and the reporting. The loader and executor (179 lines) and the integration (19 lines) are inside the planned sizes.
- **Validation follows the plan, not AGENTS.md's "trust the inputs".** The approved plan asks for rejections of malformed files, so the loader checks them. Most of the rejecting is done by types: `deny_unknown_fields`, a one-variant serde `Layout` enum and `u32` fields reject unknown, duplicate, missing, negative, fractional and oversized values. The explicit checks are the magic, the header length, the version, the qubit total, the payload size and the finite angles.
- **The identity check requires bit-identical amplitudes**, stronger than equal values. With every input component nonzero there is no signed-zero ambiguity, and it held.
- **The random cases cover more shapes** than `(2,2)`, `(3,2)` and `(3,3)`: also each register empty, one qubit in each register, `(1,1)`, `(2,5)`, and `(8,6)` at depths 1 and 4 (not 8, to keep the run time down).
- **The probe synchronized with a one-amplitude read** instead of a new stream-sync method, so the library carries no probe-only code. The closing read's 6–10 µs is inside each timed batch, under 0.1% of the shortest one (20 applies, 15.8 ms).
- **VRAM was also measured per process**, because the device-wide numbers moved by up to 480 MiB with the desktop.
- **`numerics` reloads the file for each `circuit:` operation**, which keeps the operation protocol unchanged. Loading is CPU-only.
