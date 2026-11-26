# Entanglement and the cost of keeping a joint state

Suppose you want to store a two-dimensional table cheaply. If every row is a scaled copy of one row, you can keep that row and a list of scale factors. With quantum amplitudes the same trick has a physical interpretation. If the joint table of two qubits factors in this way, each qubit has its own pure state. When the table needs multiple independent rows, a description that assigns a pure state to each qubit misses something. That failure to factor is **entanglement** for a joint pure state.

## Building a product by hand

A qubit has two computational basis labels, zero and one. Its pure state is a column of two complex amplitudes whose squared lengths sum to one. A joint measurement of several qubits returns one bit string, with probability equal to the squared length of its amplitude. When two systems are prepared separately their joint state is a **product state**. The tensor product, written $\otimes$, forms it by multiplying every amplitude of the first state by every amplitude of the second.

Prepare the left qubit in $(3|0\rangle+4|1\rangle)/5$ and the right qubit in $(|0\rangle-|1\rangle)/\sqrt2$. The joint amplitude table, with the left bit naming the row, is

$$
C=\frac{1}{5\sqrt2}\begin{pmatrix}3&-3\\4&-4\end{pmatrix}.
$$

Take any row and read across. The relative proportions of the two right-bit amplitudes are the same. Measuring left zero happens with probability $9/25$, and measuring left one happens with probability $16/25$. Either outcome leaves the same normalized right-qubit state. The product description needs only the two local columns. Although all four joint labels occur, the joint state has a short exact description.

More generally, if the coefficients in binary order are $a,b,c,d$, a nonzero two-qubit pure state factors exactly when $ad-bc=0$. This is the determinant of the two-by-two table. One independent row means zero determinant. The test uses amplitudes, including their signs and complex phases. Using a table of frequencies instead can give a different conclusion.

## A Bell pair

Prepare $|00\rangle$. Apply a Hadamard to the left qubit, which sends zero to an equal positive sum of zero and one. Then apply controlled NOT, which flips the right qubit if the left is one. This creates

$$
|\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt2 .
$$

The table is diagonal with two entries $1/\sqrt2$. Its determinant is $1/2$, so it cannot factor. Measuring the left bit gives either outcome with probability one half. Given zero, the right bit is certainly zero. Given one, it is certainly one. Someone with access only to the right qubit sees a fair bit regardless of whether the left observer chooses to record an outcome. Comparing the records later reveals the correlations.

The four **Bell states** are $(|00\rangle\pm|11\rangle)/\sqrt2$ and $(|01\rangle\pm|10\rangle)/\sqrt2$. The first pair always agrees in the usual readout and the second pair always disagrees. To see why the sign matters, run the preparation circuit backwards: apply the same controlled NOT, then the same left Hadamard. The positive agreeing pair becomes 00. The negative agreeing pair first becomes $(|00\rangle-|10\rangle)/\sqrt2$ and finally 10. This experiment reveals a relative phase that ordinary paired readouts miss.

A classical source that sends 00 on half its runs and 11 on the rest reproduces the agreement frequencies. Running that mixture through the inverse circuit gives 00 and 10 with equal probabilities. Each original alternative separately becomes a fair left bit with a fixed right zero. It lacks the coherent addition that gave a definite inverse-circuit result for the positive Bell state. This gives an operational meaning to the distinction between a Bell pair and a shared classical random bit.

Even uncorrelated frequencies in one basis do not prove separability. The state $(|00\rangle+|01\rangle+|10\rangle-|11\rangle)/2$ assigns probability $1/4$ to every label. Its determinant is $-1/2$. Measuring the left bit leaves either $(|0\rangle+|1\rangle)/\sqrt2$ or $(|0\rangle-|1\rangle)/\sqrt2$ on the right. Apply a Hadamard on the right before reading it and these alternatives become distinguishable with certainty. One minus sign has changed the joint state dramatically.

## Counting how many products a cut needs

A **cut** divides the qubits into two groups, called left and right. Regroup the amplitudes into a matrix with one row per left string and one column per right string. A **singular value decomposition** factors a matrix into two changes of orthonormal basis and a diagonal list of nonnegative numbers. Orthonormal vectors each have unit length and are perpendicular to one another under the complex inner product. Applied to the amplitude table, this gives the **Schmidt decomposition**

$$
|\psi\rangle=\sum_{j=1}^{r}s_j|L_j\rangle|R_j\rangle,\qquad
s_j>0,\quad \sum_j s_j^2=1 .
$$

Each term pairs one left direction with one right direction. The Schmidt rank $r$ counts the necessary pairs. For a product it is one. For a Bell pair it is two. The coefficients tell you something that the rank misses. The normalized state $\sqrt{0.99}|00\rangle+0.1|11\rangle$ has rank two like the Bell pair, but the second direction carries only one percent of the probability weight. Approximating it by $|00\rangle$ gives squared overlap 0.99. Keeping just one direction of a Bell pair gives at most 0.5.

The **entanglement entropy** across a pure-state cut summarizes the distribution of $p_j=s_j^2$:

$$
S=-\sum_j p_j\log_2 p_j .
$$

The base-two logarithm makes the unit a bit. A probability of one contributes zero. Two probabilities of one half contribute half a bit each, for a total of one. The 99-to-1 example gives about 0.081 bits. This entropy equals the uncertainty of a readout on one side in its Schmidt basis, where measuring one side identifies its partner label on the other. A fair local readout in an arbitrary basis need not mean any entanglement. Even a single independently prepared plus state gives a fair computational-basis readout.

## Which cuts become expensive?

For three qubits consider $(|000\rangle+|111\rangle)/\sqrt2$. On the cut between the first qubit and the last two, the two right states are 00 and 11. They are perpendicular, so the two visible coefficients are already Schmidt coefficients. The rank is two and the entropy one bit. Extending both strings to a hundred qubits still needs only two product terms. Strong long-range correlations alone do not force a huge classical representation.

Now imagine $k$ independent Bell pairs, each with one partner on either side of a cut. For two pairs, the left strings 00, 01, 10 and 11 each occur paired with the same string on the right, with amplitude $1/2$. All four terms are needed. For $k$ pairs the rank is $2^k$ and the entropy is $k$ bits. A chain representation split there needs enough intermediate states to distinguish every pair label. Moving the two partners of each pair next to each other in the chain can make the largest rank much smaller. The ordering of wires is a numerical decision with a physical explanation.

Part 1 of Q-Seq uses a dense state vector, so its allocation depends only on total qubits. A product of 30 qubits takes the same allocated space as a highly entangled 30-qubit state. A proposed matrix product state simulator stores factors along a chain and can exploit small ranks across *every* cut along that chain. For approximate simulation the weight discarded at each cut matters too. A small entropy seen at one cut after emitting a token gives limited evidence about the cost halfway through the next circuit. Gates can grow entanglement and measurement can reduce it again.

This suggests a concrete reading of the research question. Measure spectra during the learned updates, try several retained ranks, and see how much the predicted token probabilities change alongside runtime and memory. High ranks can make this particular simulation strategy expensive. Establishing a hardware advantage would additionally require comparing other classical methods and counting the cost of preparing, running and reading the quantum circuit. The theoretical link between bounded entanglement and efficient simulation is developed in [Vidal's paper on classical simulation](https://arxiv.org/abs/quant-ph/0301063).

## Accounting for an approximation

Take a simulator that keeps only the largest Schmidt term of $\sqrt{0.99}|00\rangle+0.1|11\rangle$. After normalization it always predicts 00. For a workload that scores many ordinary 00 observations the difference in the first token probability is just one percentage point. For a workload that deliberately conditions on 11 the difference is decisive: the original model can follow that branch, whereas the approximation assigns it zero. The discarded weight measures a precise loss of state fidelity, the squared overlap with the original pure state. Its practical significance depends on how the state will be used.

On the other hand, the two states $(|00\rangle+|11\rangle)/\sqrt2$ and $(|00\rangle-|11\rangle)/\sqrt2$ have exactly the same Schmidt coefficients and entropy. No amount of care recording just that entropy would tell you which pure state you have. In an MPS calculation the factors also store the directions and phases needed to reconstruct the amplitudes. Entropy is an informative diagnostic while the full set of retained factors is what lets the simulation continue. Keeping those roles distinct makes an entropy plot easier to interpret during a Q-Seq experiment.
