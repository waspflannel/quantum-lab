# The Q-Seq experiment

This is a plain-language account of Project Q-Seq: what we tried to build, how we tested it, the numbers we got, and why we are stopping. An [arXiv-style PDF](paper/qseq-paper.pdf) of this write-up is also in the repository.

The lab notes for each step live under [`jinference/results/`](jinference/results/). Every number in this document comes from those files.

## What we were trying to do

Today's language models are transformers. When they write the next letter or word, they look back over everything they have already written — that is attention — and then pick what comes next.

We wanted to see if a different idea could replace that. Q-Seq is a quantum-inspired sequential language engine. Instead of looking back over the whole history, it would keep a small "memory" made of qubits, update that memory as it goes, and sample the next character from it. If a tiny memory could predict text as well as a transformer, we would have a simpler engine. If it needed the kind of entanglement that is hard to simulate classically, we would have a reason to think about real quantum hardware later.

The first goal was modest and testable: train this engine on a small text, see if it could beat simple classical predictors, and then get close to a tiny transformer with a similar number of parameters.

## How Q-Seq works

Think of two little registers of qubits sitting in GPU memory:

1. **Memory.** A handful of qubits that are supposed to remember what has been read so far, in compressed form.
2. **Token.** A few more qubits that stand for the next character. Five qubits can label 32 possible characters.

A learned circuit — a sequence of small rotations whose angles we train — mixes the two registers together. Then we **measure** the token qubits. In quantum mechanics, the chance of each outcome is given by Born's rule (the squared size of its amplitude). That measurement is how the model picks the next letter.

After the measurement, the state **collapses**: it is forced to be consistent with the letter we just observed. We **reset** the token qubits back to zero, keep the updated memory, and repeat the same circuit for the next letter.

That is the whole loop: mix, read a letter, collapse, reset, carry the memory forward.

## The test setup

We used the same small, public-domain experiment all the way through:

- **Text.** Shakespeare's sonnets 1–10. Sonnets 1–8 were the training set (4,895 characters). Sonnets 9–10 were held out (1,238 characters).
- **Tokenizer.** A 32-character alphabet: space, a–z, newline, apostrophe, comma, period, and an unknown-character token.
- **Score.** Held-out negative log-likelihood (NLL), in nats per character. Lower is better. It measures how surprised the model is by the held-out poems. (A nat is just the unit you get when you use the natural logarithm. The comparisons are what matter.)
- **Baselines.** Simple classical predictors, and later two tiny character-level transformers, all scored on the same split.

The headline baselines, from the [Part 10 results](jinference/results/part10-decisive-test-2026-11-29.md), are:

| Model | Parameters | Held-out NLL |
|---|---:|---:|
| Uniform (every character equally likely) | 0 | 3.466 |
| Unigram (uses how often each character appears) | 31 | 2.986 |
| Bigram (uses the previous character, with add-0.1 smoothing) | 1,023 | 2.461 |
| Trigram (uses the previous two characters, add-0.1 smoothing) | 32,767 | 2.363 |
| Matched transformer (same size as the largest Q-Seq model) | 8,160 | 2.232 |
| Larger transformer (about 2.4× the matched model) | 19,296 | 2.246 |

The table rounds to three decimals. The results files keep more digits — for example unigram 2.985560493 and bigram 2.461067993.

The trigram's smoothing constant was chosen on a held-in slice of the training poems and then refit on all eight. The two transformers used tied embeddings, a short context of seven characters, and one causal attention block. The slightly larger transformer scored a little worse than the matched one on this tiny held-out set (2.246 vs 2.232), which is not surprising with only two validation sonnets.

## The story, part by part

### Parts 1–4: the engine

We forked [Jinference](https://github.com/waspflannel/inference-lab) and built a GPU simulator on an RTX 5070.

- **[Part 1](jinference/results/part1-qstate-2026-11-25.md).** A quantum state is a long list of complex amplitudes in VRAM. The simulator could hold up to 30 qubits (8 GiB) and matched an independent NumPy reference.
- **[Part 2](jinference/results/part2-gates-2026-11-26.md).** We added the rotation and entangling gates (RX, RY, RZ, CZ, RZZ) that the circuit needs. They also matched the reference.
- **[Part 3](jinference/results/part3-circuit-2026-11-28.md).** We loaded a learned circuit from a `.qseq` file and applied it, or its inverse, to the state.
- **[Part 4](jinference/results/part4-decode-2026-11-28.md).** We closed the loop: apply the circuit, measure the token bits under Born's rule, collapse, reset, and carry memory into the next character.

These parts all passed their checks. The engine was real. What remained was whether it could learn language.

### [Part 5](jinference/results/part5-tokenizer-train-2026-11-29.md): a tokenizer and a first training run

We added the 32-character tokenizer, a PyTorch trainer, and a Colab notebook, and we checked that Rust and PyTorch agreed on an exported model. A short smoke train lowered the loss, but this was only a wiring test. Its numbers are not comparable to the full held-out scores later on.

### [Part 6](jinference/results/part6-train-sweep-2026-11-29.md): first real comparison

We trained a few circuit sizes and compared them to uniform, unigram, and bigram. On the local RTX 5070 smoke run recorded in the results file, the best model (three memory qubits, six layers) reached held-out NLL **3.367**. That beat uniform (3.466) but was still worse than the memoryless unigram (2.986). Resetting the memory before every character barely changed the score (a gap of about −0.00003), which means the model was not really using its memory. The generated samples were gibberish. A longer Colab run was planned; that results file does not record a T4 score.

### [Part 7](jinference/results/part7-redesign-2026-11-29.md): proving the trainer, and trying a better mixer

To check that training itself was not broken, we trained a memoryless circuit (zero memory qubits). It reached held-out NLL **2.986** (2.985802412), essentially the unigram. The trainer worked.

We also tried a new circuit layout that couples every memory qubit to every token bit, plus a stronger start and a warmup/cosine learning-rate schedule. On the local smoke run, the better of the two memory models reached **3.278**. That improved on Part 6, and it showed a small benefit from carrying memory (resetting raised NLL by about 0.022), but it still did not beat the unigram.

### [Part 8](jinference/results/part8-warmstart-2026-11-29.md): start from the unigram, then add memory

We first trained the token-only circuit to the unigram, copied those angles into a larger memory model, and started the memory-coupling angles at zero. At step zero the model matched the unigram, as intended. After a short local train, the best checkpoint was still that starting point (NLL **2.986**).

A longer Colab T4 run, recorded in the [Part 9](jinference/results/part9-bigram-test-2026-11-29.md) and [Part 10](jinference/results/part10-decisive-test-2026-11-29.md) results, reached **2.975** (2.9747) with six memory qubits at update 1,100, and 2.980 (2.9796) with four memory qubits. That is a hair better than unigram, and still about 0.51 nats worse than the bigram. The memory-reset gap was only about +0.02.

### [Part 9](jinference/results/part9-bigram-test-2026-11-29.md): can Q-Seq even represent a bigram?

This was the turning-point question. If the architecture cannot even express "the next letter depends on the last letter," then training was never going to help.

A literal plan — write the last character's ID into memory, then look it up — is impossible under our measure-and-reset rule. Unitarity gets in the way: the numbers do not add up. The relevant row would need squared norm 1, and the training counts give about 4.51.

But a different plan works. Instead of storing the last character as an ordinary ID, memory stores a *predictive* state: a compressed picture of what usually follows that character. With five memory qubits we hand-built that circuit, with no training. It scored **2.461** — the exact add-0.1 bigram, within float32 rounding. (The loaded circuit scored 2.461068168583, about 1.76×10⁻⁷ above the analytical 2.461067992924.) The export used **1,338 layers**. Training from a noisy copy of this construction, and from scratch in the same structured parameterization, both recovered the same score.

So the stall in Parts 6–8 was not "a bigram is inexpressible." It was "a shallow circuit with freely trained gate angles did not find it."

### [Part 10](jinference/results/part10-decisive-test-2026-11-29.md): the decisive test

We then trained the Part 9 whole-step isometry directly, with more memory — 6, 7, and 8 memory qubits — on the same sonnet split, and compared it to a trigram and to two tiny transformers.

All three Q-Seq widths started at the exact bigram score. After training they **stayed there**. Each one early-stopped and selected update zero as its best checkpoint:

| Model | Parameters | Held-out NLL | Best update |
|---|---:|---:|---:|
| Q-Seq, 6 memory qubits | 2,016 | 2.461 | 0 |
| Q-Seq, 7 memory qubits | 4,064 | 2.461 | 0 |
| Q-Seq, 8 memory qubits | 8,160 | 2.461 | 0 |

The best reported float32 number, for 8 memory qubits, was 2.461067858 — a 0.00000013 difference from the bigram, which is numerical noise, not a real gain. Their memory-reset gaps matched the bigram's, and their samples were identical to the bigram's.

The trigram reached **2.363**. The matched transformer (8,160 parameters, the same count as Q-Seq with 8 memory qubits) reached **2.232**. The larger transformer reached **2.246**.

The pre-committed stop rule was: Q-Seq earns its keep if it beats the bigram by at least 0.02 nats/character and finishes within 0.05 of the matched transformer. It missed both thresholds. That is a practical stall. We are writing it up as a negative result and moving on.

## Where it fell short

Four things, in ordinary language:

**1. One small memory, overwritten every step, is not attention.**
A transformer can look back at every previous character when it picks the next one. Q-Seq has to squeeze the past into a fixed handful of qubits and then overwrite that memory as it goes. That is a much tighter bottleneck. More memory qubits — we tried 6, 7, and 8 — did not break the stall on this corpus.

**2. Measuring and collapsing makes the model behave like a classical hidden Markov model.**
Because we measure the letter at every step and reset the token qubits, the only thing that carries forward is a compressed hidden state. The math of that update is the math of a (quantum) hidden Markov model. Superposition inside one step does not give the model a free pass to do transformer-style attention over the history. We never delayed measurement across many letters — that "coherent reasoning" idea was a later phase we did not reach, and it would not have fixed this training result.

**3. Training is a hard, constrained optimization.**
The circuit cannot be an arbitrary function. It has to be an isometry (a rigid, reversible map on amplitudes). Part 9 showed that the bigram *is* representable, but the obvious gate-angle training of Parts 6–8 did not find it, and the structured isometry training of Part 10 started at the bigram and could not move past it in the budget we used. So even when the target is representable, the path to it — and the path beyond it — is difficult.

**4. Simulating this on a GPU did not buy us a modeling advantage.**
The Rust, PyTorch, and NumPy simulator was accurate. That is necessary, but it is not a reason to prefer the model. A full state-vector simulation costs a lot of memory and time to replay a process that, after measure and reset, is doing hidden-Markov work. Running the same circuit on a real quantum computer would not have changed the Part 10 scores, and it would not remove the memory-versus-attention bottleneck.

## What is fixable, and what looks fundamental

**Fixable, or at least improvable, with more design work:**

- How we parameterize and initialize the circuit (Part 9's predictive-memory construction was a real fix for expressivity).
- Optimizer, depth, and learning-rate choices (Parts 6–8 left a lot on the table before the isometry existed).
- Training on a larger corpus, or with a different objective.

**Looks structural, and is why we are stopping:**

- A single overwritten memory is a different, weaker interface to history than attention.
- Measure-and-reset at every character commits the model to a hidden-state recurrence. That is not a bug in the implementation; it is the decode loop we chose.
- Once we gave the model a parameterization that could represent the bigram exactly, extra memory and further training did not beat 2.461, while a tiny transformer with the same parameter count reached 2.232.

A different architecture — for example one that does not collapse every character, or one that compresses a transformer rather than replacing it — is a new project, not a patch on this one.

## What we learned

- A careful GPU quantum-state engine, with gates, a circuit file format, and a measure/reset decode loop, can be built and checked against independent references (Parts 1–5).
- The trainer can learn a simple distribution when the architecture can express it (the memoryless unigram test in Part 7).
- "The model is quantum" does not automatically give better sequence modeling. After collapse, the useful part of Q-Seq is a constrained hidden-state model.
- Representability and trainability are different questions. We had to prove the first before we could fairly judge the second.
- On this sonnet test, Q-Seq did not earn its keep against a bigram, a trigram, or a matched transformer.

The conclusion is limited to these poems, this tokenizer, and these training budgets, as the Part 10 report says. We do not claim that no quantum-inspired recurrence could ever work. We do claim that this one, pushed through the tests we set, stalled.

## What happens next

Project Q-Seq in this repository is complete. The interesting remaining thread is not "replace the transformer with a qubit memory." It is **tensor-network compression of transformers**: keep the model that already works, and see whether tensor networks can make it smaller or cheaper to run. That work continues in [Inference Lab](https://github.com/waspflannel/inference-lab).

If you want the technical walk-through of qubits, gates, measurement, and the simulator, see the notes under [`theory/`](theory/). The per-part lab reports are in [`jinference/results/`](jinference/results/).
