# Q-Seq study glossary

Picture two qubits with amplitudes $3/5$ on 00 and $4i/5$ on 11. Squaring their lengths gives probabilities $9/25$ and $16/25$. Reading the left bit as one leaves only 11, and normalizing that branch gives it amplitude $i$. This little experiment connects the entries for amplitude, Born rule, branch, projection and global phase. The terms below can also be read individually when listening to a chapter.

**Accessible information** — The amount of classical information a receiver can recover from an encoded ensemble by choosing a measurement. Overlapping quantum states can limit it even when their descriptions differ.

**Amplitude** — A complex coefficient attached to a basis label. Contributions reaching the same output add before taking the squared magnitude.

**Amplitude amplification** — A search procedure alternating phase marking and a reflection about the prepared state. For initial success probability $p$, ideal coherent search needs order $1/\sqrt p$ preparation and oracle calls for substantial success.

**Angle** — A continuous parameter specifying a rotation, measured in radians. In Q-Seq an optimizer can adjust gate angles during training.

**Attention** — See Transformer and attention. Each position computes weights for combining information from other positions.

**Autoregressive generation** — Producing one symbol at a time from probabilities conditioned on earlier symbols. The probability of a complete string is the product of its successive conditional probabilities.

**Barren plateau** — A training regime in which gradients concentrate near zero as system size grows. It can make estimates of a useful update direction prohibitively costly.

**Basis** — A set of independent directions in terms of which every vector has a unique expansion. Quantum readout here uses perpendicular unit directions.

**Bell state** — One of four maximally entangled two-qubit states obtained by pairing 00 with 11 or 01 with 10 with equal magnitudes and a relative plus or minus sign.

**Binary label** — A bit string interpreted as an integer, with the rightmost bit carrying weight one in the simulator convention.

**Bit** — A classical variable with two possible values, conventionally zero and one.

**Bit mask** — An integer used to select binary positions. Taking bitwise AND with $2^q$ tests whether position $q$ is set.

**Black box** — A computation accessed through calls to its interface. Search query counts treat each such call as one unit even when its implementation needs many gates.

**Block** — A group of CUDA workers that can share temporary values and synchronize during a kernel. Part 1 writes one pair of partial sums per reduction block.

**Bond** — An internal index shared between neighboring tensors and summed over when the tensors are contracted.

**Bond dimension** — The number of values a bond index can take. An exact chain representation needs at least the Schmidt rank across its corresponding cut.

**Born rule** — The rule assigning an outcome probability from its squared amplitude magnitude. An outcome covering multiple distinct basis labels receives the sum of their probabilities.

**Bra and ket** — A ket such as $|m\rangle$ denotes a state column. The corresponding bra $\langle m|$ is its complex-conjugate transpose.

**Branch** — The part of a state consistent with a specified measurement outcome. Its squared norm gives that outcome's probability for a normalized input.

**Brick-wall circuit** — A sequence of gate layers on alternating neighboring pairs, for example pairs (0,1) and (2,3) followed by (1,2).

**Byte-pair encoding (BPE)** — A tokenization method that builds a vocabulary by successively merging frequent adjacent units. Its tokens can represent pieces of words.

**Channel** — A linear physical update of a density matrix that preserves total probability and remains physically valid even when another system is attached. Ignoring an emission gives a channel on memory.

**Circuit** — An ordered collection of gates on named qubits, possibly interspersed with measurements and resets. Its depth counts successive layers of dependent work.

**Classical mixture** — A preparation selected randomly from alternatives. Its predictions average the individual preparations' probabilities with their selection weights.

**Classical probability tree** — A branching diagram whose edges carry conditional probabilities. Multiplying successive edges gives the probability of a complete path.

**CLI** — A command-line interface accepts textual arguments to run a program. The Part 1 numerical probe drives individual operations this way.

**CNOT** — Controlled NOT flips a target qubit when its control is one in the computational basis. Its action on superpositions follows by linearity.

**Coherence** — Phase relationships among alternatives that allow their amplitudes to interfere. Measuring an alternative and forgetting the result removes coherence between the distinguished outcomes.

**Collapse** — Updating the state after observing a measurement outcome. For a computational-basis bit measurement, keep matching entries and divide them by their branch norm.

**Completeness** — The condition $\sum_x A_x^\dagger A_x=I$ ensuring that all labeled quantum branches together account for total input probability.

**Complex number** — A number $a+ib$ with real part $a$, imaginary part $b$, and $i^2=-1$. Its squared magnitude is $a^2+b^2$.

**Complex64 and complex128** — Floating-point formats using respectively two 32-bit or two 64-bit components per complex number. The GPU stores the former and the numerical reference computes with the latter.

**Computational basis** — The standard readout basis indexed by bit strings. A prepared basis state returns its own label with probability one.

**Conditional probability** — The probability of an outcome given a known event. For positive $P(B)$ it is $P(A,B)/P(B)$.

**Conjugate** — The complex conjugate of $a+ib$ is $a-ib$. Multiplying a value by its conjugate produces its squared magnitude.

**Contraction** — Multiplying tensor entries and summing over shared internal indices. Matrix multiplication contracts a column index with a row index.

**Control and target** — The control wire selects which transformation acts on a target wire. Their order matters for an asymmetric gate.

**Correlation** — A dependence between outcomes that prevents their joint probabilities from factoring into individual probabilities. Classical and quantum preparations can both show correlations.

**Cross-entropy** — The average negative log probability assigned to observed outcomes when averaged over a data distribution. Exponentiating empirical token cross-entropy in natural units gives perplexity.

**CUDA** — NVIDIA's programming platform for running computations on its GPUs. Part 1 uses custom CUDA kernels for state-vector operations.

**Cut** — A division of the qubits or tensor chain into two groups. Entanglement measures and exact bond requirements refer to a specified cut.

**Dagger** — The superscript $\dagger$ means transpose and complex-conjugate a matrix. For a unitary this gives the inverse.

**Decode loop** — The repeated inference procedure that produces successive tokens. Q-Seq proposes to apply the circuit, sample, project and reset each time.

**Dense state vector** — An array explicitly storing every basis amplitude, including zero entries. It has $2^n$ slots for $n$ qubits.

**Density matrix** — A matrix encoding a pure state or mixture. For a pure state $m$ it is $mm^\dagger$, and its trace is one for a normalized preparation.

**Determinant** — For a two-by-two table with rows $(a,b)$ and $(c,d)$ this is $ad-bc$. A nonzero two-qubit amplitude table factors exactly when its determinant vanishes.

**Differentiation** — Computing how an output changes with respect to each input parameter. Training uses derivatives of loss with respect to circuit angles.

**Dimension** — The number of independent coordinates needed to describe a vector in a space. An $n$-qubit state space has dimension $2^n$.

**Ensemble** — A collection of possible preparations with their classical probabilities. The density matrix averages over these preparations.

**Entanglement** — For a joint pure state, the inability to express it as a product of states on the two sides of a chosen cut. For mixtures, entanglement excludes even statistical mixtures of product states.

**Entanglement entropy** — For a pure-state cut, the entropy of the squared Schmidt coefficients. With logarithms base two a Bell pair gives one bit.

**Exact simulation** — In these notes, keeping the full state without deliberately discarding components. Finite numerical precision still introduces rounding.

**External memory** — Storage outside the recurrent register, such as a lookup table. The proposed hybrid design could use it to retrieve exact identifiers.

**Fault tolerance** — Encoding and correcting quantum information so that errors in individual components can be tolerated during a long computation.

**Fidelity** — For two normalized pure states, their squared inner-product magnitude. It equals one when their physical states agree.

**Float2** — A CUDA pair of single-precision floats used to read or write one interleaved amplitude.

**Floating point** — A finite representation of real numbers using a significand and exponent. It entails rounding and a finite range of representable magnitudes.

**Gate** — A reversible, norm-preserving transformation on the qubits it addresses. Its matrix columns give outputs for basis inputs.

**Gibibyte (GiB)** — A binary unit equal to $2^{30}$ bytes. A mebibyte (MiB) is $2^{20}$ bytes and a kibibyte (KiB) is $2^{10}$ bytes.

**Global phase** — A common unit-magnitude multiplier on an entire state vector. It leaves every observable probability unchanged.

**GPU and VRAM** — A graphics processing unit runs many parallel workers. VRAM is its device memory, which must hold the full amplitude array in Part 1.

**Gradient** — A collection of derivatives giving the local sensitivity of a scalar loss to its parameters.

**Hadamard gate** — A gate mapping amplitudes $(a,b)$ to $(a+b,a-b)/\sqrt2$. Applying it twice restores the input.

**Held-out data** — Examples withheld from fitting the parameters. Their probabilities test how well the learned distribution generalizes.

**Hidden Markov model (HMM)** — A sequential probability model with hidden classical state and observed emissions. Given the current hidden state its transition rule is independent of earlier history.

**Holevo bound** — An upper bound on accessible classical information in a quantum ensemble. Without pre-shared entanglement an encoding in $n$ qubits carries at most $n$ accessible classical bits per transmitted system.

**Host** — The CPU side of a GPU program. Here it allocates state, launches kernels and receives scalar or ranged results.

**Identity** — The matrix $I$ that leaves every vector unchanged. A gate followed by its inverse acts as identity.

**Independent trials** — Repeated experiments for which knowing earlier outcomes leaves the probabilities for the next trial unchanged.

**Index and stride** — An index identifies an array entry, and a stride is the distance between successive entries in an access pattern. A single-qubit gate pairs indices separated by $2^q$.

**Inference** — Using already chosen model weights to predict probabilities or generate output. Training adjusts those weights using observations.

**Inner product** — For complex columns $u,v$ the scalar $u^\dagger v$ measures overlap. Zero means orthogonal and the inner product of a vector with itself is its squared norm.

**Instrument** — A collection of labeled quantum updates specifying both outcome probabilities and conditional output states. Summing over forgotten labels gives a channel.

**Interference** — Addition of amplitudes reaching the same final state. Relative phases determine whether their combined probability increases or decreases.

**Interleaved storage** — A layout alternating real and imaginary components of successive amplitudes. The pair for index $j$ starts at float offset $2j$.

**Isometric MPS (isoMPS)** — A matrix product state whose local maps obey an isometry condition in the chosen orientation. The Q-Seq emission stack has this form.

**Isometry** — A map $W$ satisfying $W^\dagger W=I$. It preserves inner products and may have a larger output dimension than input dimension.

**Joint probability** — The probability of a combination of outcomes, such as a particular token and memory label measured together.

**Kernel** — A function launched on the GPU across many workers. Part 1 uses four named kernels for reductions, scaling and slab movement.

**Key-value (KV) cache** — Stored key and value vectors for prior positions in a Transformer, used by later attention computations. Its size grows with retained history.

**Kraus operator** — A matrix describing one contribution to a quantum operation. In the proposed pure-memory decoder, applying $A_x$ produces the unnormalized memory branch for token $x$.

**Layer** — A group of operations that may act in parallel on disjoint wires. Reordering gates that share a wire can change the result.

**Likelihood** — The probability a specified model assigns to observations, viewed as a function of model parameters.

**Linear combination** — A sum of vectors multiplied by scalar coefficients. The coefficients may be complex when combining quantum state vectors.

**Linear map** — An operation satisfying $G(au+bv)=aGu+bGv$. This makes the action on a basis sufficient to specify an entire gate.

**Logit and softmax** — A logit is a real-valued output score. Softmax exponentiates scores and divides by their sum to obtain probabilities.

**Marginal probability** — The probability of a selected part of an outcome after summing over the possible values of everything else.

**Matrix product state (MPS)** — A tensor-chain representation in which fixing all physical labels leaves a product of matrices and boundary factors. Its storage depends on the bond dimensions.

**Measurement** — An operation producing a classical outcome with a probability set by the state and measurement choice. These notes mainly use projective measurements in the computational basis.

**Memory register** — The persistent qubits carrying Q-Seq's predictive state from one token to the next.

**Mid-circuit measurement** — Reading a subsystem while the computation continues on the surviving state. Q-Seq proposes to read the token this way every step.

**Negative log-likelihood** — The penalty $-\log p$ for an observed event assigned probability $p$. String losses add because conditional probabilities multiply along the string.

**No-fast-forwarding** — Lower-bound results limiting generic shortcuts for certain black-box time evolutions. The proposed coherent rollout itself applies one dependent update per position.

**Nonfinite value** — A floating-point infinity or a value marked as not a number. It cannot serve as a normalizable branch weight.

**Norm and normalization** — A vector's norm is the square root of the sum of squared magnitudes. Normalization divides by a nonzero norm to obtain total probability one.

**NumPy** — The numerical array library used for the independent CPU reference calculation on the same inputs uploaded to the GPU.

**Optimizer** — A procedure that adjusts learned parameters to reduce a training objective. Circuit rotation formulas preserve unitarity as their angles change.

**Oracle** — A callable operation representing a test in a search algorithm. A phase oracle multiplies accepted components by minus one while retaining coherence.

**Oracle query complexity** — The number of calls an algorithm needs to its problem-specific test. It omits the cost of building and running that test.

**Orthogonal and orthonormal** — Orthogonal vectors have zero inner product. An orthonormal set also gives each vector unit norm.

**Overlap** — The complex inner product of two state vectors. Its magnitude measures how closely the two directions align.

**Parameterized gate** — A gate specified by one or more adjustable numbers. An axis rotation uses one real angle.

**Pauli X** — The bit-flip gate, exchanging the amplitudes for zero and one. It is its own inverse.

**Perplexity** — The exponential of the mean negative natural log probability per observed token. Values depend on the tokenizer and evaluation data.

**Phase** — The angle of a nonzero complex amplitude regarded as an arrow in a plane. Relative phase can affect the interference of amplitudes.

**Post-selection** — Retaining only the branch of a measurement with a specified outcome. Physical rejection sampling incurs the inverse success probability in expected attempts.

**Product state** — A joint pure state expressible as a tensor product of local states. Its joint amplitudes factor across the chosen division.

**Projection** — Applying a projector that keeps the subspace consistent with a measurement result. Divide the surviving vector by its norm to obtain the conditional state.

**Prompt and prefill** — The prompt is the supplied starting text. Prefill processes its tokens to establish the state from which generation begins.

**Pure state** — A preparation represented by a single normalized vector up to global phase.

**PyTorch** — A numerical framework supporting differentiation through computations. The design proposes using it to fit gate angles from observed sequences.

**Quantum chain-of-thought (Q-CoT)** — Q-Seq's proposed experiment retaining distinct reasoning traces in unmeasured registers so a reversible verifier and amplitude amplification can act on them.

**Quantum hidden Markov model (qHMM)** — A sequence model using a quantum memory and labeled quantum operations to emit symbols and condition its next hidden state.

**Qubit** — A quantum system with a two-dimensional state space and two computational basis outcomes. A pure preparation has two normalized complex amplitudes.

**Qwen** — The existing classical language-model family served by Jinference. Its regression fixtures provide a check on shared engine infrastructure.

**Radian** — A unit of angle with $2\pi$ radians in a full turn. The rotation matrices in these notes use half the physical rotation angle inside their sine and cosine.

**Rank** — The number of linearly independent matrix columns, equivalently rows. Across a pure-state cut the coefficient matrix rank equals the Schmidt rank.

**Recurrent neural network (RNN)** — A learned model repeatedly updating a hidden vector with a shared rule as a sequence advances.

**Reduction** — Combining many input values into a smaller result such as a sum. Part 1 reduces squared amplitudes into two branch weights.

**Reflection** — A reversible transformation preserving vectors along one subspace and reversing those perpendicular to it. Amplitude amplification uses a reflection about the prepared state.

**Register** — A group of qubits assigned one role. Memory, token and scratch registers differ in how the circuit uses them.

**Rejection sampling** — Repeatedly drawing proposals until one passes a test. Independent trials with success probability $p>0$ take $1/p$ attempts on average.

**Relative phase** — The phase difference between amplitudes. It survives a common rotation of all amplitudes and can affect later readouts.

**Reset** — Preparing a register in its all-zero basis state for reuse. The Part 1 slab copy requires a fully measured token and its correct ID.

**Reversible verifier** — A computation marking valid candidates while retaining enough information to undo its work. Temporary information must be uncomputed when implementing a clean phase mark.

**Rotation gates (RX, RY, RZ)** — Single-qubit unitaries rotating about three conventional axes. An RZ changes phases in the computational basis and can change later probabilities when combined with mixing gates.

**Sampling** — Drawing a classical result from a specified probability distribution. A probability query alone makes no draw.

**Scalar** — A single number, such as one real-valued probability or a single complex coefficient.

**Schmidt coefficients and rank** — The positive singular values of a pure-state coefficient matrix for a specified cut, and their count. Their squares sum to one.

**Schmidt decomposition** — An expansion into paired orthonormal states on opposite sides of a cut with nonnegative coefficients. It gives the shortest exact sum of such product terms.

**Scratch register** — Temporary qubits used during a computation. In coherent decoding each unmeasured token needs space until the search operations finish.

**Singular value decomposition (SVD)** — A factorization into changes of orthonormal basis and a diagonal list of nonnegative strengths. Dropping small strengths gives a controlled approximation at one cut.

**Slab** — The contiguous memory amplitudes belonging to one token ID in the dense simulator. Slab zero begins at the start of the allocation.

**Sparse representation** — A description storing selected entries and their locations. A state with only a few occupied basis labels can benefit from this representation.

**Spectrum (Schmidt)** — The list of Schmidt coefficients at one cut, sometimes reported as their squares. The convention determines whether the entries or their squares sum to one.

**Squared magnitude** — For $a+ib$ the real number $a^2+b^2$. The squared norm sums this quantity over the vector.

**State vector** — The column of complex coefficients specifying a pure quantum state in a chosen basis. Its entry count doubles per added qubit.

**Superposition** — A coherent linear combination of basis states. Its terms retain relative phases that can affect later operations.

**Teacher forcing** — Updating a sequence model with supplied ground-truth tokens during scoring or training. Each Q-Seq update conditions memory on that observed branch.

**Tensor** — A table of numbers with one or more indices, also allowing scalars as the zero-index case. Named indices clarify what gets contracted.

**Tensor network** — A collection of tensors and a prescription for contracting shared indices. Its computational cost depends on shapes and contraction order.

**Tensor product** — The operation forming joint coordinates by multiplying every component of one factor by every component of another. It is written $\otimes$.

**Throughput and latency** — Throughput counts completed work per unit time, such as tokens per second. Latency is the time needed for a particular operation or response.

**Token and tokenizer** — A token is one discrete vocabulary item. A tokenizer encodes text as token IDs and supplies the mapping used to decode the IDs.

**Token register** — The output qubits whose measured binary label becomes a token ID. With $n_v$ wires it has $2^{n_v}$ possible labels.

**Trace** — For a matrix, the sum of diagonal entries. In the reasoning experiment a reasoning trace instead means an ordered sequence of candidate tokens.

**Transformer and attention** — A neural architecture in which attention lets each position combine information from relevant positions using data-dependent weights.

**Transpose** — Exchanging the rows and columns of an array. A conjugate transpose also conjugates the entries.

**Truncation** — Discarding smaller singular-value components to limit bond dimension. The sum of their squared values is the discarded weight for a normalized pure-state cut.

**Underflow** — Rounding a nonzero number down into the tiny or zero range of a floating-point format. It can hide rare measurement branches.

**Uniform random draw** — A draw with equal probability per unit interval. Comparing a draw on the interval from zero to one to a branch probability samples a binary result.

**Unitary** — A square matrix whose conjugate transpose is its inverse. It preserves norms and inner products.

**Vocabulary** — The set of distinct symbols available for emission. Binary labels beyond its size require an explicit policy or zero probability.

**Weight** — In training, an adjustable model parameter such as a gate angle. In measurement, a branch weight is the squared norm before conditional normalization.

**Wire** — A circuit label tracking one qubit through successive operations. Its simulator index determines which amplitudes a local gate mixes.
