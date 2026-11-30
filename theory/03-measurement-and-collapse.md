# Measuring one qubit and keeping the memory

Suppose a decoder can answer “what is the chance the next token starts with 1?” After it draws that first bit, it needs a different distribution to draw the second. This resembles walking down a probability tree. In a quantum decoder there is also a vector to carry forward. Observing an outcome selects a slice of that vector, and the surviving amplitudes determine which tree the decoder sees next time.

## Three operations hiding in the word measure

A **qubit** has two reference outcomes, zero and one. For several qubits the **state vector** gives a complex amplitude for each joint outcome in the computational basis, the usual binary readout. The **Born rule** assigns a bit string probability equal to the squared magnitude of its amplitude. The probabilities sum to one for a normalized state. A **marginal probability** answers a question about only part of the string by summing over the hidden labels.

To simulate a measurement, first calculate the marginal. Second, draw a classical random outcome with those odds. Third, change the state to agree with the outcome. That last operation is **projection** followed by **renormalization**, also called collapse for this kind of measurement. You can ask a simulator for a probability without drawing anything. You can also tell it which outcome to project onto, provided that outcome has positive weight. These are useful distinctions when comparing training, generation, and numerical tests.

Take one token bit $t$ as the high bit and one memory bit $m$ as the low bit. In order $|tm\rangle=00,01,10,11$, prepare

$$
|\psi\rangle=(3|00\rangle+4i|01\rangle+4|10\rangle-3i|11\rangle)/\sqrt{50}.
$$

The four probabilities are $9/50,16/50,16/50,9/50$. Adding the first two gives the chance of token zero, $25/50$. If the token reads zero, the surviving amplitudes are $3/\sqrt{50}$ and $4i/\sqrt{50}$. Together they still have squared length $1/2$. Divide both by $\sqrt{1/2}$ to give the conditional memory vector $(3,4i)^T/5$. If the token reads one, memory becomes $(4,-3i)^T/5$. The relative phase, the angle between the two complex amplitudes, survives within each branch. With a fixed token result, memory can still be in a superposition of multiple basis values.

A programmer might divide by the branch probability because that is the denominator in the usual conditional-probability formula. Here we are scaling amplitudes. Dividing by the *square root* makes squared magnitudes acquire exactly the ordinary conditional denominator. For example memory one given token zero has probability $|4i/5|^2=16/25$. Computing from the original joint table gives $(16/50)/(25/50)=16/25$ too.

## The projection formula

Let $P_b$ be the diagonal matrix that keeps entries with the measured bit equal to $b$ and sets the other entries to zero. Let $\|v\|^2$ denote the sum of squared magnitudes of a vector. The branch weight and updated state are

$$
w_b=\|P_b\psi\|^2,\qquad
|\psi_b\rangle=P_b|\psi\rangle/\sqrt{w_b}.
$$

For normalized input, $w_b$ is also the probability. For an uploaded vector with arbitrary nonzero finite scale, the probability is $w_b/(w_0+w_1)$. Multiplying every input by three multiplies both weights by nine and cancels out of the ratio. Projecting with the actual weight also removes the extra factor of three from the output. When $w_b=0$ there is nothing to normalize. An impossible outcome is a meaningful error when testing a forced branch. A valid sampler never chooses that branch.

Repeated measurement in the same basis is predictable. After selecting token zero, every entry with token one is exactly zero. Measuring the token again returns zero with probability one. If a gate first rotates the token, the next measurement can have new odds. This is why a request to “measure a qubit” needs both a basis and a place in the sequence of operations.

## Two token bits, one draw at a time

Use two token bits and a memory bit, ordered $|t_1t_0m\rangle$. Put amplitudes $\sqrt{0.1},\sqrt{0.2},\sqrt{0.3},\sqrt{0.4}$ on 000, 011, 100, 111 respectively. All other entries are zero. The token IDs 0, 1, 2 and 3 have probabilities 0.1, 0.2, 0.3 and 0.4. The low token bit $t_0$ equals one on 011 and 111, so its marginal is 0.6. Say we draw one. The new squared amplitudes are $0.2/0.6=1/3$ on 011 and $0.4/0.6=2/3$ on 111. The high token bit $t_1$ now reads one with probability $2/3$.

Multiplying along the path gives the chance of token 3 as $0.6(2/3)=0.4$, exactly the joint answer. If we had cached the original high-bit marginal, we would have used $0.3+0.4=0.7$ and predicted 0.42. The error comes from drawing correlated bits independently. Reading the high bit first also works if you condition at each step. For token 3 in that order the path probability is $0.7(0.4/0.7)=0.4$. Sampling order can change which uniform random numbers lead to which token in a given run while preserving the distribution across runs.

The equality works because the two tests refer to distinct bits in the same basis. Their projectors simply keep the intersection of two sets of binary indices. Keeping even indices and then keeping indices less than four has the same effect as doing those two filters in reverse. Rotating a bit between the two tests changes the experiment. One use of this observation is to validate a sampler with small vectors where you can calculate every complete token probability directly.

## Reusing the output register

A **register** is a group of qubits assigned a role. After all token bits have been projected, the joint state has one definite token value attached to a conditional memory state. Resetting the token means preparing all its bits as zero while keeping that memory. On hardware with a known measurement result, one way is to flip each bit that read one. In the three-qubit example, selecting 111 leaves token 11 and memory one. Flipping the two token bits gives 001. For the earlier two-qubit example, after token one the two surviving amplitudes move from indices 2 and 3 to indices 0 and 1 with their minus sign and imaginary part intact.

Resetting an unknown, unmeasured token is a different operation. Suppose the token and memory jointly occupy $(|00\rangle+|11\rangle)/\sqrt2$. If you measure the token, forget which result occurred, and prepare token zero, memory is a classical mixture of zero and one with equal weights. If you keep the result, each run has a known conditional pure memory state. Silently adding both old token slabs into the zero slab would instead manufacture coherent interference between outcomes that were distinguishable. Silently overwriting one slab would throw away probability. Both mistakes can produce plausible-looking arrays.

A **mid-circuit measurement** reads part of a system while further gates are still to come. In Q-Seq the token is emitted to the caller and the reset register can be reused by the learned update. The memory is left in the state appropriate to that particular history. Reinitializing memory with the token would erase the mechanism that gives the next step history-dependent probabilities.

## Reading the Part 1 interface

On branch part1-qstate, jinference/src/gpu/qstate.rs exposes probability_one, project, and reset_measured_token. The probability call computes the ratio of weights. The projection call recomputes the weight of the requested outcome directly. This matters for an extremely unlikely zero: subtracting an almost-one probability from one can round it away. Part 1 rejects zero or nonfinite selected weights before writing the projected state. Its reset routine assumes the caller projected every token bit and supplied the matching ID. It does not keep a measurement log. A reset with an in-range but incorrect ID can overwrite valid memory with an empty slab.

For a mental test, start with amplitudes $(0,0,3,4i)^T$ before normalization. The token-one probability is one, its raw branch weight is 25, and projecting it leaves $(0,0,3/5,4i/5)^T$. Reset moves the last pair to the first two slots. If the next operation reads memory one, its probability is $16/25$. This short trace checks the distinction between raw weight and normalized probability, the square root in projection, the register ordering, and phase-preserving reset. It exercises all the measurement arithmetic without making the expected result depend on a random draw.

## Checking a conditional tree without sampling it

Consider an independent reference test for the three-qubit example. Write down the four complete token weights, then compare each with the product of the probabilities encountered along a forced bit path. For token zero, the low bit reads zero with probability 0.4 and the high bit then reads zero with probability $0.1/0.4=0.25$. The product gives 0.1. For token two the first answer is still 0.4, but the high bit must now read one, giving $0.4(0.3/0.4)=0.3$. Working down both sides of the same split checks that the conditional branches exhaust their parent.

The path test is deterministic even though it checks the distribution used by a random sampler. A histogram of 100 independent draws can deviate visibly from these four numbers for purely statistical reasons. A forced projection on a known input should give its predicted conditional state on every run. The two tests therefore answer different questions about a future decoder. One validates the state arithmetic and bit ordering, the other checks the code that converts the conditional probability into a random choice. Part 1 exercises the former and provides the primitives needed for the latter.
