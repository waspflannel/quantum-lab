# Matrix product states and quantum hidden Markov models

Imagine generating a string one character at a time. A small hidden memory influences which character you print, and the act of printing it updates that memory. There are two ways to describe the same computation. You can follow one memory state through time, as you would in an inference loop. Or you can lay all the steps side by side and ask for the weight of a particular complete string. The first picture leads to a quantum hidden Markov model. The second leads to a matrix product state. The connection is easiest to see with actual matrices.

## A tensor is a table with named indices

A scalar is one number, a vector has one index, and a matrix has two. **Tensor** extends this idea to any number of indices. For example $B_{bxa}$ is a table addressed by an incoming memory label $a$, an emitted character $x$, and an outgoing memory label $b$. Fix $x$ and the remaining table is a matrix $A_x$ with rows $b$ and columns $a$. A **contraction** sums products over a shared index. Ordinary matrix multiplication is a contraction. A tensor network specifies which indices to sum and which to leave open as output labels.

Take a normalized initial memory column $m$ and two successive character labels $x,y$. The amplitude of ending with memory label $c$ is

$$
(A_y A_x m)_c=\sum_{a,b}(A_y)_{cb}(A_x)_{ba}m_a .
$$

The memory leaving the first step becomes the memory entering the next. Matrix multiplication reads from right to left because the state is a column. The intermediate index $b$ is a **bond**, a link between neighboring factors. Its range is the **bond dimension**, usually written $\chi$. If $b$ has two possible values then $\chi=2$. Summing over $b$ adds amplitudes for different internal paths that reach the same final memory label and output string.

A **matrix product state** (MPS) describes joint amplitudes along a chain by multiplying one small matrix per selected local label and supplying boundaries at the ends. One boundary here is $m$. You may keep the final memory index open as part of the state or select a final memory basis label with a row vector. If you only want the probability of a token string, sum squared amplitudes over the possible final memory labels. Summing the amplitudes across those *distinct* labels and squaring would correspond to a different experiment.

## Making the network a probability model

A quantum state uses complex amplitudes. The squared magnitude of each amplitude gives its basis readout probability. A normalized vector has squared norm one. To preserve normalization over all possible outputs, stack the matrices $A_x$ vertically into a tall matrix $W$. Require

$$
W^\dagger W=\sum_x A_x^\dagger A_x=I.
$$

The dagger transposes and complex-conjugates. Such a map is an **isometry**: it preserves inner products even though its output may have more coordinates than its input. The identity above says $\sum_x\|A_xm\|^2=1$ for every unit input. It justifies choosing the next character $x$ with probability $\|A_xm\|^2$. Once $x$ is known, divide $A_xm$ by its norm to obtain the next memory. A single selected matrix usually loses norm. It is the stack that is an isometry. An MPS built from these norm-preserving steps is called an isometric MPS.

A physical way to implement the stack is to supply an extra token register in its all-zero basis state, apply a joint unitary (a reversible norm-preserving matrix), then read the token. For an input dimension $D$ and two possible tokens the stack has size $2D$ by $D$. Its $D$ orthonormal columns can be completed to an orthonormal basis with another $D$ columns. That makes a square unitary. Only the columns reached by the initialized token participate during generation.

## Two qubits that emit a correlated string

Use one memory qubit and one token qubit. Call token zero “a” and token one “b.” Define

$$
A_a=\begin{pmatrix}\sqrt3/2&0\\0&1/2\end{pmatrix},
\qquad A_b=\begin{pmatrix}0&\sqrt3/2\\1/2&0\end{pmatrix}.
$$

The two squared-column matrices $A_a^\dagger A_a$ and $A_b^\dagger A_b$ are diagonal with entries $(3/4,1/4)$ and $(1/4,3/4)$. Adding gives the identity, so these matrices define valid outputs for *any* input qubit. In memory zero the model emits “a” with probability $3/4$ and stays in zero, or “b” with probability $1/4$ and flips to one. From memory one, “a” has probability $1/4$ and leaves memory one, while “b” has probability $3/4$ and returns memory to zero.

Start in zero and ask for “bb.” The first b produces the unnormalized column $(0,1/2)^T$. The second produces $(\sqrt3/4,0)^T$. Its squared norm is $3/16$. Alternatively condition on the first b, normalize to memory one, and multiply the two probabilities $1/4$ and $3/4$. They agree. You can check every other pair as well. The sequence probabilities of aa, ab, ba, bb are respectively $9/16,3/16,1/16,3/16$, totaling one. The second b is more likely immediately after the first. That is the smallest sense in which this generator has syntax: the probability of the next symbol depends on what came before.

Keeping the intermediate memory unnormalized during scoring folds all earlier probabilities into its squared norm. Over long strings this can underflow, meaning the machine rounds a tiny positive number to zero. Normalizing at each step and adding logarithms of conditional probabilities avoids multiplying thousands of small numbers. The normalized memory still contains everything this model uses to predict the next symbol.

## Remembering or forgetting the readout

A **density matrix** $\rho$ describes a pure preparation or a statistical mixture of preparations. For a pure vector $m$, $\rho=mm^\dagger$. For an ensemble, average those matrices with their preparation probabilities. Diagonal entries are basis probabilities. Off-diagonal entries encode coherence, the relative phase information that later operations can turn into observable interference. The **trace** is the sum of the diagonal entries. A physical density matrix has trace one and nonnegative probabilities in every basis.

The $A_x$ are called **Kraus operators** for the following quantum channel, the physical update of memory when the token result is discarded:

$$
\rho'=\sum_x A_x\rho A_x^\dagger .
$$

From memory zero in our example this gives a diagonal mixture with weights $3/4,1/4$. Keeping a particular result instead gives the corresponding term divided by its trace. That trace is exactly the chance of observing the result. The collection of branch updates with their classical labels is sometimes called an instrument. It is the appropriate description for generation, since the emitted symbol is part of the output.

To see what off-diagonal entries do, compare a coherent memory $(|0\rangle+|1\rangle)/\sqrt2$ with an even mixture of zero and one. Both have diagonal entries one half. Only the coherent input has off-diagonal entries one half. A Hadamard gate, which maps the positive equal superposition to zero and its negative-sign counterpart to one, turns the coherent input into certain zero. The even mixture stays even. Including such a gate before the emission matrices makes the next “a” probability $3/4$ for the coherent input and $1/2$ for the mixture.

## A hidden Markov model and an RNN

A **hidden Markov model** (HMM) maintains a probability distribution over hidden classical states. A token-labeled transition matrix has nonnegative entries giving joint transition-and-emission probabilities. Multiply the current probability column by the observed token's matrix, sum the output entries for its likelihood, then normalize. In the worked example with basis-state initialization a two-state classical HMM reproduces every sequence probability. Doubling the vocabulary or writing the calculation with qubits does not establish an advantage. Quantum HMMs allow coherent hidden memory, so internal paths can also add or cancel before squaring.

A **recurrent neural network** (RNN) learns a function that maps a hidden vector and an observed token into the next hidden vector. Often a separate output layer turns scores into token probabilities. In Q-Seq the token probability and update both come from one matrix acting on the memory. Shared weights and a fixed-size recurrent state will look familiar. Its normalization, interference and allowed transitions come from the quantum construction. Comparing memory budgets requires saying whether one counts logical qubits, stored floating-point entries, or accessible classical bits.

Finally, distinguish two chains. Along *time*, an $n_m$-qubit memory supplies a bond of dimension at most $2^{n_m}$ between successive token emissions. Inside *one time step*, a simulator may also factor the memory qubits into a spatial MPS, whose needed ranks depend on entanglement between groups of wires. A compact temporal diagram alone does not make the spatial computation cheap. Part 1 stores that spatial state densely. Whether truncating small components can keep later token probabilities accurate on trained text models remains an experimental question for Q-Seq.

## Reading a model as a string scorer

Imagine asking the two-state example which prefix is the better prompt for another b. After “aa” the memory is still zero, so the next b has probability $1/4$. After “ab” the memory is one, so the next b has probability $3/4$. Yet “aab” and “abb” have equal *unconditional* probabilities: $(9/16)(1/4)=9/64$ and $(3/16)(3/4)=9/64$. One prefix starts out more likely, the other makes the requested continuation more likely. Scoring only the final memory would lose the distinction between the probability of the prompt and the probability of its continuation. This is why a practical string scorer keeps both a normalized predictive state and a running scalar log probability.
