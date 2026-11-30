# Qubits and amplitudes

Imagine implementing a coin in a game. One bit holds its last result. One floating-point number could instead hold its chance of landing heads next time. A **qubit** is a physical system with two distinguishable reference outcomes. Describing a qubit prepared in a known way takes a different kind of number, an **amplitude**, for each outcome. Amplitudes predict coin-like results when you read the qubit. They also predict what happens if you manipulate it *before* you read it. Two preparations with identical heads frequencies today can give opposite answers after exactly the same manipulation tomorrow. That distinction matters to Q-Seq because the memory goes through another update after each token.

## Reading a ket

The symbol $|0\rangle$, pronounced “ket zero,” names the state that always gives zero when read in the usual way. Similarly $|1\rangle$ always gives one. These form the **computational basis**, the reference directions associated with ordinary bit labels. In coordinates they are the columns $(1,0)^T$ and $(0,1)^T$. Here $T$ turns a row into a column. A **pure state** describes a single coherent preparation. Its state vector can be written

$$
|\psi\rangle=\alpha|0\rangle+\beta|1\rangle
=\begin{pmatrix}\alpha\\\beta\end{pmatrix}.
$$

The Greek letter psi just names this state. The plus sign tells you how to combine the reference directions. Such a linear combination is called a **superposition**. A linear operation acts on each term and then adds the results. If an operation sends both input terms partly toward the same output, those contributions can reinforce or cancel. A classical lottery over two possible inputs adds their *probabilities* after computing their separate outcomes. This difference gives us a test we can actually do.

## Turning an amplitude into a frequency

An amplitude is a complex number $z=a+ib$, with real part $a$, imaginary part $b$, and $i^2=-1$. You can picture it as an arrow pointing from the origin to $(a,b)$. Its complex conjugate $z^*=a-ib$ reflects that arrow across the real axis. Its squared length is $z^*z=a^2+b^2$, also written $|z|^2$. In particular $|i|^2=1$. Squaring $i$ without taking the conjugate would give a negative number and break the probability calculation.

The **Born rule** says that the probability of a basis outcome is the squared length of its amplitude in that basis. For example, prepare

$$
|\psi\rangle=\tfrac35|0\rangle+\tfrac{4i}5|1\rangle.
$$

The probability of zero is $9/25=0.36$, and that of one is $16/25=0.64$. Across 100 fresh preparations you expect about 64 ones, with ordinary sampling variation. Reading the same prepared qubit again immediately after getting one gives one with certainty in this basis. To estimate the original 64 percent you need fresh preparations. In simulation you can also calculate that probability directly by inspecting the vector.

**Normalization** means the probabilities add to one. The norm of a vector is the square root of the sum of squared amplitude lengths. Dividing each entry by this norm gives a unit vector. For example $(3,4i)^T$ has norm five, so dividing by five gives the preparation above. The all-zero array has norm zero and cannot represent any physical preparation. This is worth remembering when initializing a simulator. The state called “zero” has amplitude **one** in slot zero.

## Why adding a qubit doubles the array

Give each of two qubits its own bit label. The joint readout can be 00, 01, 10, or 11. A general preparation assigns a complex amplitude to every joint label. When you add a third qubit, each old label can be prefixed by either 0 or 1. There are now eight labels. Repeating the argument gives $2^n$ entries for $n$ qubits. The physical apparatus has $n$ qubits. The classical array describing their joint state is what grows exponentially.

Write the left bit first and count upward in binary. For a two-qubit example let the left bit label a token and the right bit label memory. Prepare

$$
|\psi\rangle=\tfrac12|00\rangle+\tfrac{i}{2}|01\rangle
              -\tfrac12|10\rangle+\tfrac12|11\rangle .
$$

The corresponding array is $(1,i,-1,1)^T/2$. Each outcome has probability $1/4$ and the sum is one. Reading just the token gives one with probability $1/4+1/4=1/2$, since both 10 and 11 count. Adding the two amplitudes first would give zero. That would answer a different question, one in which the two memory alternatives had been made to reach the *same* final state coherently. Ignoring the memory label during a readout simply sums the probabilities.

What if the third qubit you append on the left is prepared in zero? The first four entries are the old four and the last four are zero. A sparse representation could exploit those zeros. A dense simulator reserves all eight slots because a later operation can fill any of them. Conversely, if the new qubit starts equally in zero and one with positive amplitudes, the two halves are copies of the old array each divided by $\sqrt2$. Without that divisor the new vector would have squared norm two.

## When a minus sign becomes visible

The **phase** of a nonzero amplitude is its arrow's angle in the complex plane. Multiplying the entire vector by $i$ turns every arrow a quarter turn. This **global phase** leaves all outcome probabilities unchanged, even after further linear gates, since the same factor can be pulled outside the whole calculation. A **relative phase** rotates one contribution compared with another. It can matter as soon as contributions meet.

Try the **Hadamard gate**, a reversible operation that turns $|0\rangle$ into $(|0\rangle+|1\rangle)/\sqrt2$ and $|1\rangle$ into $(|0\rangle-|1\rangle)/\sqrt2$. Its output amplitudes for inputs $a,b$ are $(a+b)/\sqrt2$ and $(a-b)/\sqrt2$. Feed it $(1,1)^T/\sqrt2$. The first output is $(1+1)/2=1$ and the second is zero. Feed it $(1,-1)^T/\sqrt2$ and the answers swap. Both inputs had perfectly fair readout probabilities before the gate. **Interference** is this addition of amplitudes reaching a common output. A random choice of which basis state to prepare with equal probability stays fair after a Hadamard, since each individual basis input gives a fair readout.

There is a way to check the same idea without using minus one as the input phase. Feed the gate $(1,i)^T/\sqrt2$. The first output is $(1+i)/2$ and the second is $(1-i)/2$. Both squared lengths equal $(1^2+1^2)/4=1/2$. The arrows reached each output at right angles, so their lengths squared add without a cross term. If the arrows point in opposite directions instead, the cross term is negative. This is why changing phase can continuously vary the readout frequencies between the extremes.

## What Q-Seq carries forward

In Q-Seq a **register** is a named group of qubits. The token register will be measured to produce a classical symbol. The memory register carries amplitudes into the next step. For the two-qubit example above, suppose the token was zero. The surviving memory vector is $(1,i)^T/\sqrt2$. Recording only its two probabilities loses the relative quarter turn. A future gate that first multiplies the second amplitude by $-i$ and then applies a Hadamard predicts memory zero with certainty. Replacing that memory with a fair classical lottery would predict only one half. Even a decoder that prints nothing but integers has a reason to preserve complex numbers internally.

In Part 1, the Rust type QuantumState in jinference/src/gpu/qstate.rs stores each amplitude as two 32-bit floating-point values. The two-qubit example takes four pairs, or 32 bytes, before temporary work space. Its first pair is $(0.5,0)$ and its second pair is $(0,0.5)$. Swapping these components silently changes phase. A probability-only test might miss the error, which is one reason the reference checks also read back amplitude pairs.

A final mental check connects all three ideas. If you multiply the four amplitudes by two, the squared norm becomes four. Normalizing recovers the original state. If you multiply all four by $-1$, the norm stays one and every possible readout remains equivalent. If you multiply only the last entry by $-1$, today's four probabilities still look identical, but a later gate mixing entries 10 and 11 can distinguish the two preparations. Those three edits respectively change scale, global phase, and relative phase.

## Predicting a readout in a different basis

There is one more way to think about phase if you are used to vector search. To ask “how much of this state points along a chosen unit vector?” take an inner product, the complex analogue of a dot product. If the reference direction is $u$, its overlap with a state $\psi$ is $\langle u|\psi\rangle=\sum_j u_j^*\psi_j$. The probability of finding that direction in a measurement that includes it is the squared magnitude of the overlap. In the ordinary binary basis this just selects one array element.

Take the two-qubit state $(|00\rangle+i|11\rangle)/\sqrt2$. Ask for its overlap with $(|00\rangle+|11\rangle)/\sqrt2$. The answer is $(1+i)/2$, so the corresponding probability is one half. Ask instead for its overlap with itself. Conjugating the reference turns its $i$ into $-i$, giving $(1+(-i)i)/2=1$, as it must. Without conjugation the same calculation would say the state is perpendicular to itself. This gives a quick diagnostic for any formula involving complex vectors.

A measurement with a direction like this needs a way to distinguish that direction physically. One approach is to undo the gates that prepared the reference state from all zeros, then read every bit. The probability of all zeros is the squared overlap. The simulator can compute the same answer by a dot product because it holds both descriptions explicitly.
