# Part 9 — Can Q-Seq represent the sonnet bigram?

Yes. With five memory qubits the circuit can store the distribution of the next character after each observed character. The resulting sequence model scores **2.461067993 nats/character** analytically. Storing the last character as an orthogonal token ID faces a separate obstruction.

## What the engine can store

Write P[x,y] = (N[x,y]+0.1)/(N[x]+3.2). Measuring the complete token register and resetting it to slot zero leaves one linear map K_y = ⟨y|U|0⟩ on memory per outcome. Unitarity implies Σ_y K_y†K_y = I.

Literal overwrite would send each basis vector |x⟩ to B[y,x]|y⟩ under K_y, with |B[y,x]|² = P[x,y]. Completeness forces B†B = I. Since B is square (32 by 32), BB† = I too. Its space row would need squared norm one. **The training counts give 4.509782616456507.** Phases cannot change that sum. This rules out literal overwrite at every depth in either layout. A channel with separate Kraus operators √P[x,y]|y⟩⟨x| could do it by discarding a five-qubit register that records x.

Instead define |s_x⟩ = Σ_y √P[x,y]|y⟩. Take K_y = |s_y⟩⟨y|. These maps satisfy completeness on the entire memory space because each row sums to one. Acting on |s_x⟩, the joint output is Σ_y √P[x,y]|y⟩|s_y⟩. Distinct token labels are orthogonal, so this map preserves every pairwise input inner product. Observing y leaves the same predictive state |s_y⟩ for every possible history.

Let A prepare square-root amplitudes of the unsmoothed training unigram u from zero. The stored states are A†|s_y⟩. Each step applies A to memory, swaps memory into the zero token register, prepares |s_y⟩ on the cleared memory conditional on token y, then applies A† there. Zero memory at a window start therefore gives u. After space (ID zero), memory contains the encoding of the space row and predicts its successors under the same circuit.

## Finite-depth compilation

At each tree node the RY angle is 2 atan2(√right, √left), using subtree masses and zero for an unreachable node. Five levels prepare the most significant memory bit first. Row preparation also controls on the five high token bits. For each multiplexed rotation the compiler takes the signed Walsh averages of its angle table in cyclic Gray order. Each Gray-bit flip supplies the next CNOT, including the closing flip.

A cross-register CNOT uses target RY(-π/2), local RZ(π/2) on both qubits, RZZ(-π/2), then target RY(π/2), up to a global phase. A memory-to-memory CNOT routes through token bit zero by repeating the pair of CNOTs control→bridge and bridge→target twice, restoring the bridge for arbitrary input. Three CNOTs swap each memory/token pair. Adjacent target Y rotations share a layer slot. Other slots carry zero. The brickwall layout can use the same local decomposition and route through adjacent SWAPs on its connected line, waiting for the corresponding brick parity. The measured export uses the bipartite layout.

The v1 export has **1,338 layers**, 5,734 nonzero angle slots, 82,956 serialized float32 angles and 331,915 bytes. Its SHA-256 is `a8fca6cfebfb404eac980f993b047fca1a9c5a2b1aa4f4d49f9ae3ef3ac0384b`. This is one constructive upper bound on depth.

## Held-out likelihood and training

The checked-in tokenizer gives 4,895 characters in sonnets 1–8. Counts include all adjacent pairs within each poem. Sonnets 9–10 give 1,238 characters in 155 nonoverlapping windows of up to eight, including both tails. Each window contributes one unigram start. Direct counts score **2.985560492715** for unigram and **2.461067992924** for add-0.1 bigram. The float64 recurrence agrees with the direct bigram score to 4.44e-16 nats/character. All scores below are nats/character.

| Row-tree initialization | Initial held-out | Update 50 | Update 200 | Recompiled float32 | Final excess training NLL | Max final cell error |
|---|---:|---:|---:|---:|---:|---:|
| Analytical plus noise | 2.464176191 | 2.460855537 | 2.461067945 | 2.461068426 | 1.44e-12 | 7.57e-7 |
| Uniform plus noise | 3.411023598 | 2.524874570 | 2.461063732 | 2.461064224 | 1.04e-7 | 3.63e-5 |

Both runs optimized 992 angles on CPU in float64 with 200 full-batch Adam updates, learning rate 0.02. Each used the same NumPy seed-5070 Gaussian perturbation (σ = 0.05 radians). Scratch started at π/2 before noise. The objective weights each training transition by its count plus 0.1, normalized by total smoothed count. Its row-wise minimum is P. The fixed unigram supplies window starts throughout. The tree-product evaluator and explicit joint-state selection, normalization and reset agreed within 1e-10 for every held-out token log probability before and after both runs. Both final angle sets were compiled and scored gate by gate.

## Verification on the desktop

The staged check applies the compiled layers separately to zero and all 32 physical predecessor states, then compares all 32 probabilities per input and each positive-probability normalized memory slab up to phase. Log errors cover positive reference probabilities. The middle row isolates serialization by promoting the saved angles back to double for evolution.

| Angles / state arithmetic | Max probability error | Max token log error | Max conditional L2 distance |
|---|---:|---:|---:|
| Float64 / complex128 | 4.50e-15 | 6.10e-14 | 4.09e-14 |
| Reloaded float32 / complex128 | 1.28e-7 | 2.28e-5 | 5.19e-5 |
| Reloaded float32 / complex64 | 3.12e-6 | 6.38e-5 | 1.96e-5 |

The independent nonzero-gate evaluator scores the reloaded hand-built circuit at **2.461068505** over all 155 windows. The existing Python Circuit.forward scores the same file at **2.461068168583**, 1.76e-7 above the analytical result. Its full held-out pass took 77.52 seconds on one CPU thread (101.27 seconds including compilation and the preceding checks).

Rust loaded the same file on the RTX 5070. Six forced prompts covered single `a` and space, two spaces, `aaaa`, `the world` and `z z`. All 20 forced IDs matched. Across those tokens Rust versus the existing Python forward path differed by at most **2.25e-6** in probability and **2.90e-5** in log probability. Rust versus the analytical process differed by **2.62e-6** and **4.81e-5** respectively. Both comparisons passed the 1e-5 and 1e-4 limits. Six CLI invocations including process and GPU startup took 9.89 seconds in total.

## What this establishes for Part 8

1. Orthogonal ID overwrite with five memory qubits is impossible for this table under the existing complete measurement and reset.
2. Both layouts can express the exact bigram process at finite depth using nonorthogonal predictive memory. The loadable bipartite circuit realizes it to float32 accuracy. Both structured training runs recovered essentially the same likelihood.
3. Jaden’s Colab T4 run reached 2.9747 with six memory qubits at update 1,100 and 2.9796 with four. It stopped at 1,174/2,000 updates under the 0.60 CU cap, with a reset gap of about +0.02. The roughly 0.51-nat remaining gap has no identified single cause here. Part 8 used depth 12, a frozen prefix and freely trained gate angles in its trainable portion. This experiment supplies the routing and measurement structure in advance. Its scratch run leaves open how much depth Part 8 needs and whether its optimizer can discover that structure.

## Reproduce locally

From the repository root in PowerShell, with NumPy and CPU PyTorch available and the CUDA 12.8+ 12.x NVRTC DLL directory on PATH, run the following. The release numerics binary from Part 7 was reused for the measurement because its Rust sources match this branch.

~~~powershell
Push-Location jinference
cargo build --release --bin numerics
Pop-Location
python -B jinference/qseq/part9_bigram.py --numerics jinference/target/release/numerics.exe
~~~

The command regenerates `jinference/qseq/part9-bigram.qseq` beside the existing tokenizer. All work ran locally.
