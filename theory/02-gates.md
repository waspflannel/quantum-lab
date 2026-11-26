# Gates as small matrix operations

Imagine updating a two-element complex array in place. You read both old entries into registers, take two different weighted sums, then write the results back. A single-qubit **gate** does exactly that arithmetic. A physical gate acting in isolation must also be reversible and preserve the sum of squared lengths. These restrictions still leave room for trainable weights. In Q-Seq the weights can be angles shared across every generation step.

## Why the columns matter

A **state vector** lists the amplitudes for the possible bit strings. An amplitude is a complex number whose squared magnitude gives the probability of its label when measured. A qubit has labels zero and one. Write their unit columns as $|0\rangle$ and $|1\rangle$. If a matrix $G$ acts on the column $(a,b)^T$, the result is $a$ times its first column plus $b$ times its second. The columns therefore tell you everything the gate does. They give the outputs for the two basis inputs.

A **unitary** matrix satisfies $G^\dagger G=I$. The dagger means transpose the matrix and complex-conjugate its entries, replacing $i$ by $-i$. The identity $I$ leaves its input unchanged. Consequently $G^\dagger$ undoes $G$, and the squared norm after the update is $\psi^\dagger G^\dagger G\psi=\psi^\dagger\psi$. In plain language, the columns each have length one and their inner product is zero. The inner product of two columns conjugates the first and sums the pairwise products. Zero inner product is called orthogonality. Mapping both basis inputs to the same output would lose the information needed to run the gate backward. That is why reset requires special treatment.

## A flip and a change of basis

The Pauli $X$ gate interchanges zero and one. The Hadamard $H$ mixes them with a relative sign.

$$
X=\begin{pmatrix}0&1\\1&0\end{pmatrix},
\qquad H=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.
$$

Apply $H$ to zero. The first column gives $(1,1)^T/\sqrt2$. Apply $H$ again. The first component adds the two previous amplitudes and divides by $\sqrt2$, giving one. The second subtracts them, giving zero. This return to the original state is a sensitive test. A program that randomly chose a bit after the first gate would give a random answer after the second. It would have thrown away the ability of the two paths to cancel, called interference.

Now use $X$ on $(3,4i)^T/5$. The output is $(4i,3)^T/5$. The probabilities swap from $(0.36,0.64)$ to $(0.64,0.36)$ and the imaginary part travels with the amplitude. A gate works on the entire state even if the ordinary bit-flip description sounds like an operation on a stored Boolean.

## Rotations with an adjustable knob

A **rotation** turns a qubit about a specified axis by an angle $\theta$ measured in radians, where $2\pi$ is one full turn. The conventional axis names are X, Y and Z. Let $c=\cos(\theta/2)$ and $s=\sin(\theta/2)$. The three common matrices are

$$
R_X=\begin{pmatrix}c&-is\\-is&c\end{pmatrix},\quad
R_Y=\begin{pmatrix}c&-s\\s&c\end{pmatrix},\quad
R_Z=\begin{pmatrix}e^{-i\theta/2}&0\\0&e^{i\theta/2}\end{pmatrix}.
$$

Here $e^{iu}=\cos u+i\sin u$ has unit magnitude. Each formula automatically gives a unitary for every real angle. For example the columns of $R_Y$ have squared length $c^2+s^2=1$ and inner product $-cs+sc=0$. Start at zero and choose $\theta=\pi/3$. The output of $R_Y$ is $(\sqrt3/2,1/2)^T$, giving a one with probability $1/4$. Increasing the angle to $\pi/2$ raises that probability to $1/2$. Using $\pi/3$ in place of the half-angle inside the matrix would give $3/4$ for the original experiment. This common bug passes a norm check.

With the same zero input, $R_X(\pi/3)$ gives $(\sqrt3/2,-i/2)^T$. The immediate readout has the same distribution as for $R_Y$. A later $H$ reveals the difference. Its zero probability after $R_X$ is $|\sqrt3-i|^2/8=1/2$. After $R_Y$ it is $(\sqrt3+1)^2/8$, about 0.933. The $Z$ rotation changes only phases in this basis. Sandwiched between two Hadamards on an initially zero qubit, it gives zero with probability $\cos^2(\theta/2)$. At $\theta=\pi$ both individual phase factors have magnitude one, yet the final bit is certainly one.

## One gate, many pairs

Index a three-qubit array in binary as $q_2q_1q_0$, with $q_0$ the rightmost bit. Acting on $q_1$ mixes only entries that agree on $q_2$ and $q_0$. The pairs of decimal indices are $(0,2),(1,3),(4,6),(5,7)$. For any target $q$, visit each index $j$ whose target bit is zero. Pair it with $k=j+2^q$. The old values $a=\psi_j$ and $b=\psi_k$ produce

$$
\psi'_j=G_{00}a+G_{01}b,\qquad
\psi'_k=G_{10}a+G_{11}b .
$$

Read both values before either write. Each pair is disjoint, so different pairs can be assigned to different workers. The cost is proportional to the number of array entries. Building a separate $2^n$ by $2^n$ matrix for the whole operation would hide that useful structure.

For a numerical trace, put amplitude $3/5$ at index 1 and $4/5$ at index 3, everything else zero. A Hadamard on $q_1$ touches these numbers together. Index 1 becomes $7/(5\sqrt2)$ and index 3 becomes $-1/(5\sqrt2)$. Their probabilities are $49/50$ and $1/50$. Applying the same gate to $q_0$ pairs each occupied entry with an empty neighbor instead. The four probabilities at indices 0 through 3 would then be $9/50,9/50,16/50,16/50$. Both calculations preserve total probability. Only the first implements the requested wire.

## Gates that connect wires

The **controlled NOT**, or CNOT, flips a target bit exactly when the control bit is one. Choose the left bit as control and the right bit as target. In order 00, 01, 10, 11 its matrix is

$$
\begin{pmatrix}
1&0&0&0\\0&1&0&0\\0&0&0&1\\0&0&1&0
\end{pmatrix}.
$$

It leaves 00 and 01 fixed and swaps 10 with 11. Prepare $(|00\rangle+|10\rangle)/\sqrt2$ by applying $H$ on the left bit of 00. CNOT sends this to $(|00\rangle+|11\rangle)/\sqrt2$. Measuring either bit alone gives a fair result, but the bits always agree. The joint pure state cannot be written as a separate state per wire. This property is called entanglement. On the input $|00\rangle$ the same CNOT produces no entanglement. An entangling gate is named for what it *can* do.

A general two-qubit unitary has four orthogonal unit columns. For each fixed assignment to all other wires, gather the four amplitudes in the local basis order, multiply by the $4\times4$ matrix, then scatter to the same four indices. For target wires $(q_2,q_0)$ in that order, fixing $q_1=1$ gives indices $(2,3,6,7)$. Swapping the order of the targets swaps the roles of the middle two entries. Symmetric gates can hide this mistake. Testing CNOT in both directions exposes it.

## What a learned weight buys

Consider a tiny generator with one memory qubit and one output qubit initially zero. Apply $R_Y(\theta)$ to the output and then use the output as CNOT control with memory as target. Starting with memory zero gives a zero token with probability $c^2$ and a one with probability $s^2$. On a one, the memory flips. A training example demanding a one incurs the negative log-likelihood $-\log s^2$, the penalty for assigning that observation a small probability. Changing one real weight changes the odds while preserving normalization for every input. To let memory influence the odds in turn, further gates must bring its information back to the token.

The Q-Seq simulator roadmap places gate application after the state storage and measurement primitives of Part 1. Its proposed layers use local rotations and neighboring two-qubit gates. Their order matters. A flip followed by a controlled operation can activate a control that would have been zero had the order been reversed. A trained circuit therefore needs its wire numbering, target order, gate order, and angle convention to agree between trainer and decoder. A file of perfectly accurate floating-point weights alone cannot specify those choices.

## A small gradient you can check on paper

Take two wires initially in 00. Apply $R_Y(\theta)$ to the left wire and CNOT from left to right. The only final possibilities are 00 and 11, so either wire alone has one probability $p=\sin^2(\theta/2)$. For a training set containing three examples of 11 and one of 00, the average loss is

$$
L=-\tfrac34\log p-\tfrac14\log(1-p).
$$

At $\theta=\pi/2$, both outcomes have probability one half and the loss is $\log 2$, about 0.693. Increasing the angle to $2\pi/3$ gives $p=3/4$ and loss about 0.562. The observations favored 11, so putting more weight on that outcome paid off. Going all the way to $\pi$ would assign zero to the observed 00 and make its loss infinite. A trainable gate balances competing observations just as a classical probabilistic predictor must.

For a numerical gradient check, differentiating the probability gives $dp/d\theta=\sin(\theta)/2$. At $\pi/2$, nudging the angle upward by 0.01 radians should increase the probability by about 0.005. You can predict this before implementing any differentiation. Both plus and minus perturbations should still give total probability one. Checking the sign of the change is particularly helpful when two programs agree on probabilities at a symmetric starting angle but disagree on which direction learning should move the weight.

This circuit also illustrates parameter sharing. Each repetition reuses a single angle. If a decoder reused the gate over a long sequence, a change to that angle could affect the current emission and the memory seen by later emissions. A training calculation would have to include both effects when differentiating the sequence loss.
