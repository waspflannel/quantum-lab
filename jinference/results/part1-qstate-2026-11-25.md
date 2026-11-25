# Q-Seq Part 1: GPU-resident quantum state · 2026-11-25

**Result: every check passed.** `gpu::qstate::QuantumState` holds one dense complex64 state vector on the RTX 5070, up to 30 qubits (8 GiB). It matches NumPy complex128 on 158 verifier processes, runs at 29 and 30 qubits, rejects 31 before CUDA starts, and leaves the Qwen fixtures byte-identical to the baseline binary.

## What was compared

- **Candidate:** branch `part1-qstate` on top of `aa405d7` (main). **Baseline:** `aa405d7`, built from a clean worktree.
- **Reference:** NumPy 2.4.1 on Python 3.13.7. `scripts/qstate-reference.py` writes each input as little-endian complex64 pairs, runs `target/release/numerics.exe qstate`, promotes the same uploaded values to complex128, and computes every expectation by reshaping and slicing. Seed 20261125.
- **Machine:** RTX 5070, 12,227 MiB, driver 610.88, WDDM. NVRTC is the CUDA 12.8 build in `C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin`; the directory `scripts/run.ps1` names no longer exists, so it went on PATH by hand.
- **GPU load:** desktop clients held 1.2–1.9 GiB of VRAM and 1–2% utilization throughout. No other compute job ran. One verifier or model process at a time.

Command, from `jinference/` with NVRTC on PATH:

```
cargo build --release
python scripts/qstate-reference.py
```

## Numerical comparison with NumPy

One run from a cold PTX cache and one warm run gave the same numbers. An earlier run before the amplitude file was memory-mapped also gave the same numbers.

| Check | Count | Tolerance | Worst |
|---|---:|---|---|
| Exact comparisons: zero initialization, uploads, ranged reads, state after a rejected operation, state after reset | 140 | bit-identical | 0 mismatches |
| Scaled amplitudes after `project` and `renormalize`, against one NumPy step from the state the GPU held and against the complex128 chain from the upload | 603 | atol 2e-7, rtol 2e-6 | 5.227e-8 absolute, 0.0431 of the allowed error |
| Reductions (`norm`, `probability`) from identical input | 1,259 | rtol 1e-11, atol 0 | 3.767e-16 relative |
| Reductions in the tiny-branch cases | in the row above | rtol 1e-11, atol 0 | 2.361e-16 relative |
| Operations and constructions that must return an error | 54 | error returned; where a state exists, the next full read is bit-identical | all returned |

158 processes, 30 s. The cases:

- **Zero initialization:** `(0,0)`, `(1,0)`, `(0,1)`, `(3,2)`, `(2,7)`, `(9,3)`, `(1,10)`. Full read, norm, every bit probability, the impossible outcome `1` on the top qubit, an out-of-range qubit and token.
- **Upload and ranged readback:** `(4,3)`, `(3,5)`, `(0,6)`, `(6,0)`, `(7,2)` with unnormalized values, a negative zero, a subnormal and ±3e38. Full, empty, first, last and middle ranges; a range past the end and a reversed range return errors.
- **Unnormalized input:** norm and every bit probability before and after `renormalize` on the same five shapes.
- **Zero-width registers:** the scalar state `(0,0)` holding `3 - 4i`; `(5,0)`; `(0,5)` measured to tokens 0, 19 and 31 and reset.
- **Phased, entangled states:** random complex states on `(3,2)`, `(2,3)`, `(5,1)`, `(1,4)`, `(4,3)`, a phased GHZ state and a phased one-hot state on `(3,2)`. Each qubit is forced to 0 and to 1 on a fresh copy. Each token ID is measured bit by bit on a fresh copy, comparing every conditional probability and projected state, then reset and compared in full. Impossible tokens stop at the projection that must fail.
- **Tiny branch:** a token branch scaled by 1e-25 and by 1e-38, giving branch weights of roughly 6e-49 and 6e-75. The probability matches to 2.4e-16 relative, and projecting onto the branch gives amplitudes of order one.
- **Impossible outcome, zero norm, nonfinite input:** each rejected operation returns an error and the following full read is bit-identical to the upload.
- **Large states:** 22 qubits `(20,2)` measured, reset and read in full; 24 qubits `(14,10)` with reductions over the whole vector and ranged reads at both ends, a slab boundary and the middle.
- **Rejected constructions:** `(31,0)`, `(0,31)`, `(16,15)`, `(30,1)` and `(40,40)` exit with the size error in 6–15 ms. Uploads of 31 and 33 amplitudes for a 32-amplitude state are rejected.

**The verifier fails when the kernels are wrong.** A throwaway build that squared in `f32` instead of `f64` and left the measured slab uncleared after reset produced 1,024 failures across every group. The change was reverted and not committed.

## Capacity on the RTX 5070

Each size ran in its own process on the zero state: norm, a read of the first and last two amplitudes, the probability of the top qubit, the impossible projection, the possible projection, the norm again, then `reset` from the last token slab as an addressing probe (the zero state is in token 0, so moving the empty last slab onto slab zero takes the norm from 1 to 0). VRAM is device-wide dedicated memory from `nvidia-smi`, sampled every 20 ms, so it includes the desktop clients.

| Qubits (`n_m`,`n_v`) | Amplitude bytes | Used before, MiB | Peak used, MiB | Process cost, MiB | Least free, MiB | Wall time | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| 28 (18,10) | 2 GiB | 1,215 | 3,438 | 2,223 | 8,506 | 310 ms | all values as expected |
| 29 (20,9) | 4 GiB | 1,214 | 5,485 | 4,271 | 6,459 | 360 ms | all values as expected |
| 30 (20,10) | 8 GiB | 1,217 | 9,584 | 8,367 | 2,360 | 514 ms | all values as expected |
| 31 (21,10) | 16 GiB | 1,217 | 1,217 | 0 | 10,727 | 36 ms | size error, nothing allocated |

- **Largest successful allocation: 30 qubits, 8 GiB**, which is the designed ceiling. Outside the amplitudes a process costs about 175 MiB (CUDA context, module, scratch).
- An earlier pass of the same commands with 1.9 GiB of desktop use peaked at 10,242 MiB used with 1,702 MiB free at 30 qubits. `(30,0)` and `(0,30)` also ran. 30 qubits costs 8,367 MiB of the card's 12,227, so it fits in dedicated memory only while other programs hold less than about 3.8 GiB. That limit was not pushed.
- **Nonzero amplitudes at the top of a 30-qubit vector.** A throwaway probe uploaded a sparse 8 GiB file at `(20,10)` with amplitudes at indices 0, 2^29 + 5, 2^30 − 2^20 and 2^30 − 1. Reads of all four were bit-identical. Norm (1.53125) and the probabilities of qubits 0, 20 and 29 matched the hand-computed values to the last digit. After projecting all ten token bits to 1 and resetting token 1023, the two surviving amplitudes sat at memory indices 0 and 2^20 − 1 within 1.7e-8 of the expected values, and the last slab read back as zeros. 11.6 s, peak 10,022 MiB used. The probe is not committed.

## Kernel cache

With the qstate PTX file deleted, the first verifier process took 346 ms and wrote one 19 KB PTX file; the next three took 175–186 ms. The reference script passed from a cold cache and again warm.

## Cargo gates

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed with no warnings.

## Qwen regression

Stream and launch setup are now shared with `QuantumState`, so the Qwen fixtures ran on both binaries through `scripts/run.ps1 <mode> -PromptFile <prompt> -Engine <exe> -Verbose`: Qwen3-14B Q4_K_M, context 8192, Q8_0 K/V, temperature 0, uncapped replies, one run each. Every run reported 40 of 40 layers and the output head on GPU.

| Mode / prompt | Stdout bytes | Decode tokens | tok/s, baseline → candidate | Candidate vs baseline |
|---|---:|---:|---|---|
| chat / `chat-essay.txt` | 8,984 | 1,645 | 114.1 → 137.0 | byte-identical |
| chat / slow-html (`C:\inference-engine\.notes\slow-html\prompt.txt`) | 8,550 | 2,294 | 166.4 → 164.6 | byte-identical |
| plain / `chat-essay.txt` | 8,957 | 1,645 | 57.9 → 57.7 | byte-identical |
| copy / `document-copy.txt` | 14,613 | 3,157 | 478.8 → 476.0 | byte-identical |

Chat and plain on the essay are identical after the first stdout line, which is `run.ps1`'s own mode banner. The speeds are single runs with desktop clients on the GPU and are not an A/B. The baseline chat essay run was the first model load of the session, which may explain its 114 tok/s. No Qwen hot path changed.
