# Jinference Engine: Design

**Status:** All eight components built; the engine runs Qwen3-14B with DSpark as the chat default · **Date:** 2026-11-18 · **Owner:** Jaden

## 1. What this is

Jinference is our own inference engine for Qwen3, written from scratch in **Rust** (edition 2021, toolchain pinned in `rust-toolchain.toml`), with CUDA kernels in `.cu` files that NVRTC compiles at startup for `sm_120`. It runs on one Windows PC: an **RTX 5070 (12 GB VRAM)**, 32 GB RAM and a Ryzen 7 9700X. It serves one user. A single prompt decodes at batch 1; `--batch-prompts` can decode several prompts together as lanes.

**The model is Qwen3-14B Q4_K_M** (`C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf`), with all 40 layers and the output head on the GPU at the default 8192-token context with Q8_0 K/V.

**Stock llama.cpp is the reference.** Model math and speed are checked against it (b12177 on this PC). Hugging Face `tokenizers` 0.23.3 is the reference for token IDs.

**Where it stands (2026-11-17 measurements, greedy, 40/40 layers on GPU):**

| Mode | Decode tok/s | Source |
| --- | --- | --- |
| Plain decode, essay | about 64 | `results/kernel-fix-kfix-attention-2026-11-17.md` |
| llama.cpp b12177, no speculation | 60.6–66.0 by prompt | `results/eagle-serving-2026-11-16.md` |
| DSpark chat, essay | about 146–150 | `results/rfix-lookup-preempt-2026-11-17.md`, `results/rfix-repo-hygiene-2026-11-17.md` |
| DSpark chat, slow HTML | about 185 | same |
| Copy, document | about 330 | `results/rfix-lookup-preempt-2026-11-17.md` |

Plain decode runs at about 92% of the byte floor (every token reads every weight once). The rest of the DSpark speed is set by how many of the head's guesses the target accepts. `docs/reviews/full-review-2026-11-17.md` section 3 has the kernel-by-kernel picture.

## 2. Memory

- **Qwen3-14B:** 40 layers, hidden 5120, 40 Q heads / 8 KV heads, head dim 128, FFN 17,408. The Q4_K_M file is about 9 GB, so the whole model fits in 12 GB.
- **KV cache:** 160 KiB per token at F16, half that at Q8_0. `scripts/run.ps1` uses F16 up to 6144 tokens and Q8_0 above, so 8192 tokens keep every layer on the GPU.
- **DSpark head:** five Qwen3 layers quantized to Q4_K at load, plus Q8_0 Markov matrices. With it loaded, a long prompt at 8192 leaves about 30 MiB of VRAM spare. If other apps take more, a layer moves to the CPU and decode slows sharply; `-Verbose` prints the placement line, and anything short of "40 of 40 layers on GPU" means rerun with `-CtxSize 4096`.
- **Batch 1 is bandwidth-bound:** the GPU reads about 672 GB/s, and every decoded token reads every weight. Checking several guessed tokens in one pass costs little more than one token, which is why speculative decoding pays.

## 3. How a run works

`scripts/run.ps1` is the way to run the engine. It has three modes:

- **`chat`** (default; `dspark` is the same): the DeepSeek DSpark head drafts a block of up to 7 tokens in one pass, from the 32,768 most frequent tokens, and the block is cut where its confidence head drops below 0.5. The target verifies the block in one pass and keeps the accepted prefix plus one token of its own. N-gram lookup (5-grams over the context) runs inside each round: when a lookup chain's hit estimate is at least 0.9 it replaces the DSpark block for that round. See `results/dspark-2026-11-17.md` and `results/rfix-lookup-preempt-2026-11-17.md`.
- **`copy`**: no drafter. Lookup alone guesses up to 31 tokens per pass, for reproducing, quoting or lightly editing text from the prompt.
- **`plain`**: no drafting. This is the correctness baseline: greedy output from every other mode is compared with it.

Greedy output from DSpark chat equals plain decode byte for byte. Copy mode and batches of 9 or more lanes run their verify passes through the mmq kernels and may differ from plain decode (see the decision in section 6).

Other features from the earlier components still in the code: the CPU layer path (the fallback when VRAM runs short), selectable F32/F16/Q8_0 K/V, paged KV, the StreamingLLM window (`--streaming-window`), the prompt cache (`--prompt-cache`) and batch lanes (`--batch-prompts`). `run.ps1` uses none of the last three.

### Kernel families

Each family is a `.cu` file in `src/gpu` with a launcher `.rs` of the same name. `kernel_cache.rs` compiles the families a mode needs into one module each, once per process, and caches their PTX on disk:

- **forward:** `common`, `matvec` (dp4a Q4_K/Q6_K projections for 1–8 tokens), `prefill` (tensor-core prompt GEMM), `attention`, `norm`, `kv`, `sampling`.
- **mmq:** int8 tensor-core projections for exact passes of 9 or more tokens (copy verify, wide batches). A block holds 1, 2 or 8 groups of 16 rows, and each group splits K over its own warps, so the groups share activation loads while each row streams in adjacent K pieces. `mmq.rs` picks the group count from the matrix shape: long-K down keeps 1, a matrix whose 128-row grid fits in one wave of SMs (o_proj) takes 8 from 10 tokens and 1 below that, everything else 2 (`results/mmq-redesign-2026-11-24.md`, `results/mmq-token-groups-2026-11-24.md`).
- **draft:** picks the head's candidate tokens and advances the draft on the GPU (`top_candidates`, `draft_advance`).
- **EAGLE:** DSpark's hidden-state capture, feature gather and Markov head (`capture_hidden`, `gather_features`, `markov_bias`, `markov_step`). The name is left from the EAGLE3 head that first used them.
- **qstate:** the Q-Seq state vector (`qstate`: `branch_weights`, `finish_weights`, `scale_branch`, `reset_token`) and its gates (`qgate`: `rx`, `ry`, `rz_parity`, `cz`), two families in one module. It compiles with `common` only, without the Qwen defines, and loads through `QuantumState::zero` or `from_amplitudes` instead of `Gpu::new`, so it needs no GGUF and allocates no Qwen scratch.

`docs/kernel-speed/` records how kernels are measured and every rejected experiment (`negative-results.md`).

### Quantum state (Q-Seq Part 1)

`gpu::qstate::QuantumState` (re-exported as `jinference::qstate`) is one exact, dense state vector on the GPU: `n_m` memory qubits and `n_v` token qubits. Gates are Part 2 and the circuit Part 3, below. Sampling, the decode loop and the CLI mode are later parts.

- **Storage:** complex64, interleaved, in one `CudaSlice<f32>` laid out `[re0, im0, re1, im1, ...]`. Kernels read it as `float2*`; host calls take and return `[f32; 2]` pairs, real then imaginary.
- **Basis order:** memory in the low bits, token in the high bits. The amplitude index is `(token_id << n_m) | memory_id`, bit zero least significant in each register. Global qubit `q` has mask `1 << q`; token bit `j` is global qubit `n_m + j`. Each token's conditional memory vector is one contiguous slab of `2^n_m` amplitudes, and token zero is the prefix of the vector.
- **Capacity:** `8 * 2^(n_m + n_v)` bytes, so 28, 29 and 30 qubits take 2, 4 and 8 GiB. 30 is the ceiling on the 12 GB card; 31 or more is rejected before CUDA starts. Either register may have zero width, down to the one-amplitude state `(0, 0)`. Kernel indices and strides are 64-bit.
- **Operations:** `zero`, `from_amplitudes` (uploads into the final allocation and keeps the caller's scale), `read_amplitudes` (a range, synchronized before it returns), `norm_squared`, `renormalize`, `probability_one`, `project` and `reset_measured_token`. A wrong qubit index, upload length, read range or token ID returns an error.
- **Reductions:** squared components are summed in `f64`. `branch_weights` writes at most 1,024 pairs of block sums and `finish_weights` reduces them in one block, in 16 KiB of scratch. `probability_one` returns `w1 / (w0 + w1)`, so it is right for an unnormalized state too.
- **Measurement:** `project(qubit, value)` sums the selected branch directly, returns an error and writes nothing when that weight is zero or not finite, and otherwise zeroes the other branch and scales the kept amplitudes by `1 / sqrt(w)`, computed in `f64` and stored as `f32`. `renormalize` applies the same rule to the whole state.
- **Reset contract:** `reset_measured_token(token_id)` is valid only after every token bit has been projected, and the caller passes the measured ID. It copies that token's slab onto slab zero and clears the source, which keeps the conditional memory amplitudes and their phases exactly. Token zero is a no-op. The state does not record which bits were measured; the decode loop (Part 4) owns that, and a reset on an unmeasured token is a caller bug.
- **Verification:** `python scripts/qstate-reference.py`, after `cargo build --release` and with NVRTC on PATH. It drives `numerics qstate n_m n_v zero|amplitudes.bin operation...` (`norm`, `renormalize`, `probability:Q`, `project:Q:0|1`, `reset:TOKEN`, `read:START:END`), which launches every qstate kernel, and compares each result with NumPy complex128 on the same uploaded values. The capacity check is `numerics qstate 20 10 zero norm read:0:2 read:1073741822:1073741824` (30 qubits) and `numerics qstate 21 10 zero norm` (31, rejected). Results: `results/part1-qstate-2026-11-25.md`.

### Quantum gates (Q-Seq Part 2)

Five in-place gates on `QuantumState`: `rx(qubit, theta)`, `ry(qubit, theta)`, `rz(qubit, theta)`, `cz(first, second)` and `rzz(first, second, theta)`. Each call applies one gate to global qubits the caller picks and queues one kernel on the state's stream. The brick-wall circuit that calls them is Part 3, below.

- **Conventions:** angles are `f32` radians. With `c = cos(theta/2)` and `s = sin(theta/2)`, `RX = exp(-i theta X/2) = [[c, -is], [-is, c]]`, `RY = exp(-i theta Y/2) = [[c, -s], [s, c]]`, `RZ = exp(-i theta Z/2) = diag(c - is, c + is)`, `RZZ = exp(-i theta Z⊗Z/2)`, which multiplies by `c - is` where the two bits are equal and `c + is` where they differ, and `CZ = diag(1, 1, 1, -1)`. No global phase is dropped. Negating the angle inverts a rotation, CZ is its own inverse, and RZZ at zero is the identity. Qubits are Part 1's global indices, so a pair may be memory–memory, token–token or memory–token, adjacent or not, in either order.
- **Coefficients:** the host computes `c` and `s` once per call in `f64` from the `f32` angle, rounds them to `f32` and passes them by value. No matrix is uploaded.
- **Kernels:** `qgate.cu` with its launcher `qgate.rs`, 256 threads per block, 64-bit indices. `rx` and `ry` run one thread per pair (`N/2`): the thread index gets a zero bit inserted at the target qubit, its partner has that bit set, and both amplitudes are loaded before either is stored. `rz_parity` runs one thread per amplitude and multiplies by `c + is` when `index & mask` has odd parity, `c - is` when even; the mask holds one bit for RZ and both bits for RZZ, so the two gates share the kernel. `cz` runs one thread per affected amplitude (`N/4`, both bits set) and negates it; every other address is untouched. Each address has exactly one writer, so there are no atomics, no second state vector and no barrier.
- **Ownership:** `QuantumState` holds a `qgate::Kernels` handle loaded from the same module. Each public method validates its arguments and passes its stream and `&mut` amplitudes to the launcher; the allocation, stream and reduction scratch stay private.
- **Errors:** a qubit outside the state, the same qubit twice, or an angle that is not finite returns an error before anything is queued, and the state is unchanged. A zero-qubit state rejects every gate.
- **Ordering:** a gate returns once its kernel is queued. The next operation on the state's stream sees its result with no host synchronization between gates; reads and reductions synchronize as in Part 1.
- **Precision:** amplitudes are `f32`, and nothing renormalizes between gates. Measured on the RTX 5070: one gate moves the squared norm by at most 8.1e-8 relative, and 16 random gates followed by their inverses return within 1.9e-7 relative L2 of the start.
- **Cost:** a rotation or RZZ reads and writes the whole vector at about 575 GB/s: 0.47 ms at 24 qubits, 7.7 ms at 28, 15 ms at 29 and 30 ms at 30. CZ writes a quarter of the amplitudes and takes a quarter of that time for an adjacent pair, half for bits 0 and `n - 1`. At 20 qubits every gate is about 9 µs. A gate allocates nothing, so VRAM stays at the state's size.
- **Verification:** `python scripts/qstate-reference.py` covers the gates too. The `numerics qstate` operations are `rx:Q:ANGLE`, `ry:Q:ANGLE`, `rz:Q:ANGLE`, `cz:A:B` and `rzz:A:B:ANGLE`, each printing `ok` or `error ...`. The script builds complex128 gate matrices, moves the target axes of the NumPy tensor into place (axis `n - 1 - q` is global qubit `q`) and multiplies there, from the same uploaded complex64 values and the same `f32` angle. It ends with a 30-qubit check, so it needs about 8.4 GiB of free VRAM. It starts `numerics.exe` directly, not through `scripts/run.ps1`, so put NVRTC on PATH first: `$env:PATH = 'C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin;' + $env:PATH`. Results: `results/part2-gates-2026-11-26.md`.

### Circuit layouts (Q-Seq Parts 3 and 7)

`gpu::qcircuit::Circuit` (re-exported as `jinference::qcircuit`) loads one angles file on the host and applies it to a `QuantumState` through the Part 2 gates: `Circuit::load(path)`, `apply(&mut state)` and `apply_inverse(&mut state)`. The decode loop that calls it is Part 4.

- **File (`.qseq`, version 1):** the 4 ASCII bytes `QSEQ`, a little-endian `u32` byte length, a UTF-8 JSON header of that length, then the angles as contiguous little-endian `f32` radians to the end of the file, with no padding. The header is an object with exactly the fields `version` (1), `layout` (`"brickwall_xyz_rzz"` or `"bipartite_xyz_rzz_ry"`), `n_m`, `n_v` and `depth`, all required, each once, numbers as `u32`. `n_m + n_v` is at most 30, the state's limit; `depth` may be 0, and either register may be empty, down to `(0, 0)`.
- **Brick-wall layout:** with `n = n_m + n_v` and global qubits `0..n` (memory first), layer `l` reads, in this order: three angles per qubit, ascending, applied as RX, RY, RZ (the local operator is `RZ · RY · RX`); then one RZZ angle for each pair `(q, q+1)` with `q` starting at `l % 2` and stepping by 2 while `q + 1 < n`. The chain is open and crosses the memory/token boundary like any other edge, and an idle endpoint has no placeholder. For `n = 5`, layer 0 has pairs `(0,1), (2,3)` and layer 1 `(1,2), (3,4)`. A file of depth `d` holds exactly `3nd + ceil(d/2)·floor(n/2) + floor(d/2)·floor((n-1)/2)` angles, which is also the number of launches per apply; the same formula gives each layer's offset. All angles zero is the identity at every depth.
- **Bipartite layout.** Each layer starts with the same local XYZ rotations. Next come alternating open-chain RZZ pairs within the token register, starting at token bit `layer % 2`. Then come all memory-token RZZ pairs in ascending memory-major, token-minor order. A final RY on each token bit in ascending order converts relative phases into observable probability differences. Layer offsets sum the preceding layers' counts. Each contributes `3*(m+v) + token_neighbor_pairs + m*v + v` angles. Empty blocks consume zero. Both layouts use amplitude index `(token_id << m) | memory_id`. PyTorch combines the commuting RZZ gates using precomputed basis parity signs and reuses each layer's differentiable phase vector across the window. Rust issues individual gates and inverts all four blocks in reverse order with negated angles.
- **Loading:** CPU only. The magic, header length, typed header (serde rejects malformed JSON, missing, duplicate and unknown fields, wrong types and the other layouts), version and width are checked, then the payload length is compared with the count above in 64-bit arithmetic before anything is allocated, and every angle must be finite. Errors start with the path and say the cause: the expected and actual payload sizes for a count mismatch, the flat index for a nonfinite angle.
- **Execution:** `apply` first checks that the state's `(n_m, n_v)` equals the file's (a different split of the same total is an error, depth 0 included), then walks the host angles in place and queues each gate on the state's stream through the public gate methods. `apply_inverse` walks layers, pairs and qubits in reverse, applies RZ, RY, RX per qubit, and negates every angle. Neither keeps an expanded gate list or a device angle buffer, allocates, synchronizes between gates or renormalizes.
- **Errors:** a file, header or width error returns before the first launch and leaves the state untouched. A CUDA error after launches have started returns that error with the earlier gates already applied; the caller recreates the input before retrying.
- **Verification:** `python scripts/qstate-reference.py` adds the `numerics qstate` operations `circuit:PATH` and `circuit-inverse:PATH` (`ok` or `error ...`; everything after the first colon is the path, so an absolute Windows path works). The script reopens each file it wrote, rebuilds the gate sequence from the header, and applies the same complex128 matrices as the gate checks. Results: `results/part3-circuit-2026-11-28.md`.

### Sequential Born decoding (Q-Seq Part 4)

`gpu::qdecode` (re-exported as `jinference::qdecode`) runs the sequence: `decode(&circuit, &mut state, prompt, generate, &mut sampler)` applies the loaded `Circuit` once per token, measures the token register, resets it and carries the collapsed memory into the next step. It returns `DecodeOutcome::Complete(DecodeOutput)` or `DecodeOutcome::ImpossiblePrompt { accepted, index, id }`. The CLI mode and tokenizer are Part 5.

- **Inputs:** the caller loads the angles once, builds the state with `QuantumState::zero(n_m, n_v)` (or uploads a normalized memory state whose amplitudes all sit in the token-zero slab) and may pass the same state and sampler to later calls, which continue from where the last one stopped. The circuit's register split and every prompt ID (`id < 2^n_v`) are checked before the first launch, so a rejected call, including one with `generate = 0`, leaves the state untouched.
- **One step:** apply the circuit, then visit token bits low to high (bit `j` is global qubit `n_m + j`). Each bit makes one reduction for its two raw `f64` branch weights `w0`, `w1` and one projection that keeps the chosen branch and scales it by `1 / sqrt(w_chosen)`. The bit's probability is `w_chosen / (w0 + w1)`, computed from the chosen branch's own weight so a tiny branch keeps its value when the other rounds to one; there is no epsilon cutoff. After the last bit `reset_measured_token(id)` moves the slab to token zero. With `n_v = 0` the only token is 0 with probability one, and the step is the circuit and one `renormalize`.
- **Sampling:** `BornSampler::new(seed)` is the SplitMix64 stream Qwen's sampler uses, read as the high 53 bits of one `u64` over `2^53`. A generated bit draws one uniform `u`, deterministic bits included, and is 1 when `w1 > 0` and either `w0 = 0` or `u < w1 / (w0 + w1)`. Forced prompt bits draw nothing. Only native Born sampling exists: a per-bit greedy choice can miss the most probable token, and per-bit temperature is order-dependent and not token-level temperature.
- **Scores:** each `TokenScore` has `id`, `probability` (the exponential) and `log_probability`, the sum of the bits' natural logs in `f64`, which stays useful when the exponential underflows. `prompt_log_probability` is the log of the prompt's post-selection probability, zero for an empty prompt. `generated_log_probability` is the generated tokens' log-likelihood given the prompt, so the two add to the joint log-likelihood.
- **Impossible prompts:** before each forced token (when `n_v > 0`) the live token-zero memory slab, `8 · 2^n_m` bytes, is copied to one reusable host buffer. If a forced bit's weight is exactly zero, the vector is cleared with a stream memset and the slab uploaded back, so the state is bit-identical to its value after the accepted prefix, and `ImpossiblePrompt` returns the zero-based failing index and ID with `accepted` holding the successful prefix and its finite score. The requested prompt has probability zero (log `−∞`), and generation has not started or drawn. Generation that finds no weight at all, a nonfinite weight, or a CUDA error is an ordinary `Err` with the state partly advanced; the caller recreates the state, as in Part 3.
- **Verification:** `python scripts/qstate-reference.py` adds the `numerics qstate` operation `decode:SEED|same:COUNT:IDS:PATH` (`IDS` comma-separated, possibly empty; `same` continues the previous sampler; the path is the unsplit rest). It prints `complete` or `impossible index=I id=T`, then `prompt=` and `generated=` lists of `id/probability/log`, `prompt_log=` and `generated_log=`. The script replays the seed and bit order on NumPy complex128 slab distributions, checks a `(1, 2)` circuit's 64 three-token sequences against `‖A_c A_b A_a|0⟩‖²` built from basis columns, and covers rollback, tiny branches, split sampling and rejections. Results: `results/part4-decode-2026-11-28.md`.

### Text and training (Q-Seq Part 5)

`qseq/tokenizer.json` is the UTF-8 sidecar for the character model. It stores `version: 1`, `kind: "qseq_char"`, `n_v: 5` and an ordered `tokens` array. IDs are array indices. The bundled order is space, lowercase a through z, LF, apostrophe, comma, period and `<unk>`. Each ordinary entry is one distinct Unicode scalar. The final slot is reserved for unknowns.

`qtokenizer::QSeqTokenizer::load` reads the table. `encode` maps CRLF and lone CR to LF, lowercases ASCII letters and emits one ID per resulting scalar, including one unknown for each unsupported scalar. `decode` renders unknowns as U+FFFD and rejects out-of-range IDs. Round trips return normalized text. Fixed training windows and the generation count supply boundaries, so there are no pad, BOS or EOS tokens. The first character is scored from zero memory.

`numerics qseq-text MODEL TOKENIZER SEED COUNT PROMPT` compares `token_qubits()` with `Circuit::register_widths()` before allocating the state, then calls Part 4 decode once. Its JSON contains the encoded prompt, outcome, accepted prompt and generated scores, both log sums and the decoded continuation. An impossible prompt includes the failing index and ID. The header identifies the register split only. Keep the exported tokenizer beside its model and verify both hashes.

The repository-root notebook `notebooks/qseq_train.ipynb` and manual checker `scripts/qseq-reference.py` share `qseq/qseq.py`. PyTorch evolves a batched complex64 state out of place, sums raw slab weights in float64, scores the observed slab relative to total weight and returns the normalized selected memory to token slot zero. Gradients flow through collapse across the window. Results and reproduction instructions are in `results/part5-tokenizer-train-2026-11-29.md`.

## 4. How we work

- **One change = one branch = one PR.** Components used `comp-NN-<name>`; review fixes use `rfix-<name>`. Normal merge commits, never squash. Jaden lets agents merge when the gates pass.
- **No automated tests.** Verification is the cargo gates plus manual checks:
  1. `cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings`, with no warnings.
  2. Greedy output byte-identical to plain decode and to the `origin/main` binary on the fixed prompts (`scripts/prompts/`: chat-essay, document-copy; plus the slow-HTML prompt), with 40/40 layers on the GPU.
  3. For hot-path changes, an interleaved A/B of base and candidate, at least 3 pairs per workload, comparing medians.

  The tokenizer's `tests/flow.rs` and `tests/verification/` are the one exception. They were written with Component 1 and check token IDs against recorded Hugging Face output. They stay as they are; no new test cases or test files are added.
- **Cargo does not compile the kernels.** The `.cu` files are embedded as strings and compiled at startup, so a broken kernel passes all four cargo gates. A model run, or a CPU-only NVRTC probe, catches it.
- **Results** go in `results/<topic>-<YYYY-MM-DD>.md`. Each file says what it compares against, how many runs, and whether the GPU was quiet. Record slower results too.

## 5. Components

Each component doc in `docs/components/` keeps its original plan; its status line says what happened.

| # | Component | Status |
| --- | --- | --- |
| 0 | Model and baseline | Done. llama.cpp b12177 (`results/env-2026-11-06.md`) measured on 0.6B, then on 14B (`results/fast-decode-2026-11-10.md`, `results/eagle-serving-2026-11-16.md`). The 32B baseline was never run. |
| 1 | Tokenizer | Done. Byte-level BPE, special tokens and the Qwen3 chat template, ID-for-ID with Hugging Face on the recorded corpus. |
| 2 | Weight loader | Done. The safetensors loader was replaced by GGUF in Component 3; a smaller BF16 safetensors reader came back for the DSpark head. |
| 3 | GPU forward pass | Done. Q4_K_M GGUF on the GPU, tokens in, text out. |
| 4 | Scale up: CPU layers and placement | Done, but now a fallback. The target became 14B, which fits on the GPU; the CPU path only runs when VRAM is short. 32B was never run. |
| 5 | Memory | Done. KV formats and paged KV are in use; the streaming window and prompt cache exist but no script uses them. |
| 6 | Kernel speed | Done and ongoing. Plain decode beats llama.cpp; later kernel work is in `docs/kernel-speed/` and the `kernel-fix-*` and `rfix-*` results. |
| 7 | Speculative decoding | Replaced by DSpark. Of this component only n-gram lookup is left, inside DSpark rounds and as copy mode. |

## 6. Decisions

- **Outside libraries are allowed when they do real work** (e.g. JSON parsing, the chat template). We write the inference parts ourselves: tokenizer logic, forward pass, kernels. (Jaden, 2026-10-22)
- **No quantizer.** Models run from downloaded quantized GGUFs. The only quantizing is the DSpark head's BF16 weights to Q4_K/Q8_0 at load. (Jaden, 2026-10-30)
- **Eight components, each adding to the last.** Layer-skip self-speculation and Medusa were dropped because they need training. (Jaden, 2026-10-30)
- **Muse ideas are measured on the 5070**, reimplemented, never copied ([takeaways](muse-okc-ref.md)). (Jaden, 2026-11-09)
- **Target Qwen3-14B Q4_K_M, all on the GPU.** It fits in 12 GB with its KV cache, while 32B would need CPU offload and run far slower. The first 14B results are `results/fast-decode-2026-11-10.md`; every measurement since is on 14B. (Jaden, 2026-11-10)
- **Pretrained draft heads are allowed.** This lifted the old "no trained heads" rule: first the EAGLE3 head and batch lanes (`results/deepseek-eagle-2026-11-16.md`), then the DSpark head. (Jaden, 2026-11-16)
- **DSpark is the chat default**, with n-gram lookup inside its rounds. It beat EAGLE3 on all four prompts (`results/dspark-2026-11-17.md`). (Jaden, 2026-11-17)
- **Every speculative mode except DSpark is retired**, along with everything but plain decode and the lookup that DSpark and copy mode use: lookahead, tree drafts, adaptive length, lookup rounds, the EAGLE3 head and the draft-model path. Each measured slower than DSpark or plain lookup (review item D14). Removed in PR #75 (`results/rfix-retire-modes-2026-11-17.md`). (Jaden, 2026-11-17)
- **Keep the mmq route for copy mode and 9+ lanes.** It is about 2x the matvec there, but its output is no longer promised to be byte-identical to plain decode: copy on the essay diverges about 218 tokens in, and 16 lanes diverge in 4–10 of 16 lanes. DSpark chat never reaches it. The threshold moved from 12 to 9 lanes in PR #88 (`results/batch-attn-mmq-2026-11-24.md`). (PR #68, `results/rfix-mmq-evidence-2026-11-17.md`; Jaden, 2026-11-17)
- **No automated tests.** Verification is the cargo gates and manual byte-identity checks (section 4). The tokenizer's existing tests stay. (Jaden, 2026-10-24; restated 2026-11-17)

## 7. Open questions

1. Whether the streaming window, prompt cache and batch lanes stay, now that no script uses them (review "Needs Jaden's decision").
