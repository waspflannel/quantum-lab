# Following one token through our GPU simulator

Imagine the entire state as a flat GPU array. Each possible pair of memory and token IDs owns one slot. To ask how likely token one is, you add the squared lengths of the amplitudes in the corresponding slots. To keep that token, you clear the other slots and scale the survivors. To reuse the output register, you move the survivors to the beginning. These operations are the substance of Q-Seq Part 1. They can be understood and checked long before there is a trained circuit to supply interesting amplitudes.

## Finding an amplitude

A qubit has two basis labels. With $n_m$ memory qubits and $n_v$ token qubits there are $2^{n_m+n_v}$ joint labels. Their amplitudes are complex numbers, each with a real and an imaginary component. The Rust type QuantumState stores one dense vector on the graphics processing unit (GPU). Dense means allocating a slot even when its current amplitude is exactly zero. Exact state-vector simulation here means keeping the full vector without compression. Arithmetic still has floating-point rounding.

Write $M=2^{n_m}$. The address in amplitude units is

$$
j=xM+m=(x\ll n_m)\mathbin{|}m,
$$

where $x$ is the token ID, $m$ is the memory ID, the shift moves token bits left, and the bitwise OR fills in the low memory bits. For two memory qubits and one token qubit, token zero owns indices 0 through 3. Token one owns 4 through 7. Index 6 is binary 110: token one, memory two. Testing global qubit $q$ uses mask $2^q$. The lowest token bit is global qubit $n_m$, even when someone calls it “token bit zero.” A contiguous group of $M$ amplitudes for one token is called a slab.

Storage is complex64, meaning 64 bits *total* per complex number. The allocation is a CudaSlice of f32, or single-precision 32-bit floats, in the order real zero, imaginary zero, real one, imaginary one, and so on. CUDA kernels view adjacent floats as a float2 pair. Amplitude 6 begins at float offset 12 and byte offset 48. The host, meaning the CPU side of the program, sees pairs in the same order. A ranged read waits for GPU work to finish before returning the requested pairs. It can inspect two slots near the end of a huge vector without copying the entire allocation.

## A budget before launching any kernels

The vector alone takes $8\cdot2^n$ bytes for $n=n_m+n_v$. At 28, 29 and 30 qubits that gives 2, 4 and 8 GiB, respectively. A gibibyte (GiB) is $2^{30}$ bytes. At 31 qubits one vector requires 16 GiB. The RTX 5070 is a 12 GB card, and the recorded machine reported 12,227 MiB of total device memory. Part 1 imposes a 30-qubit limit and rejects 31 before starting CUDA. A 30-qubit simulation still needs driver resources, temporary storage, and enough free device memory after desktop applications take their share.

A single extra token bit costs as much as an extra memory bit at fixed values of the other widths. For example, 18 memory bits with 12 token bits use 8 GiB. Raising vocabulary capacity from 4,096 to 8,192 codes takes a thirteenth token bit, which exceeds the limit unless the memory shrinks. Conversely, rearranging the same 30 bits between the two registers leaves vector size unchanged while changing slab length and the number of measurement calls per token. This distinction matters when comparing proposed configurations.

QuantumState::zero clears the allocation and writes amplitude one at index zero. QuantumState::from_amplitudes uploads the supplied pairs at the caller's scale. A size mismatch is an error. Zero-width registers also make sense: two registers of width zero give $2^0=1$ slot. A scalar $3-4i$ there has squared norm 25 and normalizes to $(3-4i)/5$. There is no qubit on which to request a bit probability in that case.

## What a reduction calculates

A GPU kernel is a function run by many workers over portions of an array. A reduction combines their partial results into a small answer. For a chosen mask, branch_weights reads each complex pair, promotes its components to 64-bit double precision, computes $a^2+b^2$, and adds the result to one of two buckets according to the index bit. Workers collaborate within blocks. At most 1,024 blocks write two partial doubles apiece. The second kernel, finish_weights, reduces those pairs in a single block. This scratch area is 16 KiB. Using mask zero routes every term to bucket zero for norm_squared.

If the two sums are $w_0,w_1$, probability_one returns $w_1/(w_0+w_1)$. Consider the two-qubit upload $(3,4i,0,12)^T$, with one memory and one token bit. The squared norm is 169. For the token mask 2, the sums are 25 and 144, so token one has probability $144/169$. For the memory mask 1 the sums are 9 and 160, so memory one has probability $160/169$. Both answers describe the same array. For an all-zero upload there is no probability distribution and the ratio is undefined.

Squaring after promotion is important. A single-precision amplitude near $10^{-38}$ can be stored, but its square near $10^{-76}$ falls far below the range of single precision. Promoting the squared value afterward cannot recover a lost branch. Part 1 computes the small branch directly as well. Computing it by subtracting a large branch from a rounded total could produce zero. Both decisions matter when the verification suite explicitly projects onto a very unlikely outcome.

## Projection and reset in memory order

The project operation takes a qubit and a requested Boolean result. It reduces both weights and checks that the selected one is finite and positive. If the check fails it returns an error before mutating the array. Otherwise scale_branch writes zeros to the rejected indices and multiplies the retained amplitudes by the inverse square root of their branch weight. The multiplication uses a double factor and the final components are stored in single precision. Whole-state renormalization uses the same scaling mechanism with all indices retained.

Project the preceding upload onto token zero. The scaling factor is $1/\sqrt{25}=1/5$, giving $(3/5,4i/5,0,0)^T$. Requesting token one from that new state would be impossible. Starting from the original upload and projecting token one instead leaves $(0,0,0,1)^T$. Calling reset_measured_token with ID one copies slots 2 and 3 to slots 0 and 1 and clears the old slab. The result is $(0,1,0,0)^T$: memory one, token zero. Passing ID zero when zero was measured simply returns. Copying preserves the real and imaginary bits exactly.

The reset routine checks the token ID is in range. Its caller must ensure *every* token bit has actually been projected and that the ID matches. There is no stored list of measurements to verify that precondition. In particular, a capacity probe in the results intentionally moved an empty final slab over slab zero to exercise addressing. Its norm then dropped to zero. That is a meaningful address test and would be an invalid generation step.

## Evidence from the Part 1 branch

The Python reference writes complex64 input pairs, runs the numerics executable, and promotes the same already-rounded inputs to NumPy complex128 for its own arithmetic. This controls the starting values. Readbacks and slab copies should match bit for bit. Scaled amplitudes should agree within tolerances because single-precision outputs round. The report records 158 verifier processes, 140 exact comparisons with zero mismatches, 603 scaled comparisons with worst absolute error $5.227\times10^{-8}$, and 1,259 reductions with worst relative error $3.767\times10^{-16}$. The tiny-branch cases specifically test the precision decision above.

The 30-qubit capacity run consumed about 8,367 MiB beyond prior device use. A separate sparse-input probe checked nonzero values at high indices, then projected ten token bits and moved token 1023 back to the prefix. All-zero initialization alone could conceal an indexing error there. For the existing Qwen engine the recorded fixture outputs remained byte-identical. Its reported tokens per second refer to Qwen workloads. Part 1 has no Q-Seq text-generation throughput to report.

## From primitives to a decoder

Part 2 is intended to add gates that mix pairs or groups of four amplitudes. Part 3 assembles gates into a brick-wall circuit, alternating neighboring pairs so information can cross previous pair boundaries. Part 4 wraps it in a decode loop: apply gates, compute conditional bit probabilities, draw and project each bit, emit the ID, reset, repeat. Part 5 provides the command-line interface (CLI) for running the generator. Part 6 benchmarks the full path. The existing numerics command is an operation-level verification interface. Timing one reduction or one allocation omits most of a token's future work.

The proposed PyTorch training path uses observed text and the same gate definitions. At each step a differentiable calculation obtains the observed token's probability, accumulates its negative logarithm, and advances with that token's normalized memory. Differentiation tracks how changing each angle changes the accumulated loss. An optimizer adjusts the angles, and inference can use the resulting values as fixed weights. Matching wire order, rotation signs, and the order of gates matters just as much as transferring the numbers. An informative comparison would feed the same small input through both implementations and compare conditional probabilities and memory amplitudes after each step.

The implementation snapshot for these details is branch **part1-qstate**. The Rust contract is in jinference/src/gpu/qstate.rs and the four kernels are in jinference/src/gpu/qstate.cu. The independent calculation is in jinference/scripts/qstate-reference.py, with recorded observations in jinference/results/part1-qstate-2026-11-25.md. The surrounding engine architecture is described in jinference/docs/DESIGN.md. The larger Q-Seq proposal also discusses compressed tensor networks and future quantum hardware. Neither is needed to explain the dense array that Part 1 actually allocated and verified.
