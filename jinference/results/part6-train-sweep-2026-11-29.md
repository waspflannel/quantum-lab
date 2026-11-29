# Part 6 | Does carried memory improve held-out character prediction?

On the RTX 5070 smoke schedule, C (three memory qubits, six layers) won both at equal budget and after continuation. It beat uniform after eight updates. Unigram and bigram both assigned higher likelihood to the held-out text. Resetting C's memory changed NLL by only −0.000030 per character. The longer T4 experiment is pending.

## Sweep and expected Colab T4 cost

Run all cells with a GPU attached. The notebook prefers a complete local checkout, supports QSEQ_ROOT, and otherwise manages a shallow clone of the Part 6 branch in Colab. Failed or incomplete checkouts support zip upload. Keep the downloaded model and tokenizer together. [Open the notebook in Colab](https://colab.research.google.com/github/waspflannel/quantum-lab/blob/part6-train-sweep/notebooks/qseq_train.ipynb)

| Candidate | Memory / token qubits | Layers | Angles | Common target | Leader limit |
|---|---:|---:|---:|---:|---:|
| A | 3 / 5 | 3 | 83 | 100 | 500 total |
| B | 6 / 5 | 3 | 114 | 100 | 500 total |
| C | 3 / 5 | 6 | 165 | 100 | 500 total |

All candidates use seed 5070, the same sequence of fresh two-window batches, eight characters per window, normal angle initialization with σ = 0.08 radians, and Adam at 0.02. The five-update pilots count toward training. Full-validation NLL ranks candidates at the last common round (10, 20, …, 100, or the pilot if time is short). The leader keeps its optimizer state. Continuation evaluates every 50 additional updates and at the final stop. Each architecture retains its best eligible checkpoint. Exact ties favor fewer angles and then the earlier update. The maximum is 700 architecture updates and two ten-update A probes outside selection.

**Expected T4 execution budget: up to 25 minutes**, including a five-minute finishing reserve. At the illustrative 1.5 CU/hour this is **0.625 CU**. Set the displayed rate in setup or with QSEQ_CU_PER_HOUR. The time ceiling in minutes is min(25, 60 × 0.75 / rate). The notebook reports execution seconds and the corresponding CU estimate. Attached idle time before or after execution is separate and unmeasured here. No T4 runtime was attached for this report. Colab limits and availability vary. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

Part 5 measured 2.540 s for eight A updates including its sampled evaluations on the 5070. A 20-minute training allocation provides about 1.7 s per architecture update at maximum schedule before probe overhead. T4 speed is unmeasured. Synchronized per-candidate pilots time real updates and full validation. Admission forecasts include a 25% margin, evaluation costs and finishing time. Continuation uses time left after common training and diagnostics.

## Local smoke and classical baselines

A fresh nbclient kernel ran the smoke profile on Windows with the NVIDIA GeForce RTX 5070. The initial GPU observation was 10% utilization and 2,014 MiB occupied. The recorded run completed four common updates, two per probe, and four additional C updates. No budget stop occurred. Sonnets 1–8 supplied 4,895 training characters. The 155 disjoint windows of sonnets 9–10 covered all 1,238 validation characters, including short tails and unknown IDs. Every window began from zero memory. NLL is summed negative natural log likelihood divided by 1,238, and PPL is its exponential.

| Model | NLL at four updates | Selected update | Held-out NLL | PPL |
|---|---:|---:|---:|---:|
| Uniform | | | 3.465735903 | 32.00000 |
| Unigram | | | 2.985560493 | 19.79760 |
| Bigram | | | 2.461067993 | 11.71732 |
| A | 6.026759617 | 4 | 6.026759617 | 414.37013 |
| B | 6.228489472 | 4 | 6.228489472 | 506.98908 |
| C | 4.065454340 | 8 | 3.367336228 | 29.00117 |

Unigram uses raw training frequencies. Bigram uses unigram at each window start, within-poem training pairs, and fixed add-0.1 smoothing (3.2 pseudo-observations per row). All 32 conditional rows normalized and uniform PPL checked against 32.

| Local pilot | Seconds/update | Full validation seconds | Live state KiB | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|
| A | 0.284 | 0.487 | 4 | 3.04 / 4 |
| B | 0.323 | 0.624 | 32 | 29.62 / 30 |
| C | 0.464 | 0.917 | 4 | 5.93 / 30 |

The live complex64 state uses 8 × batch × 2^(memory + 5) bytes. Peak allocation includes autograd intermediates, and reserved memory includes the allocator cache. Validation runs without gradients, in batches of at most 16. Setup took 1.90 s, pilots 8.92 s, additional equal rounds under 0.01 s, probes 2.95 s, continuation 2.92 s, and finishing 5.44 s. Total notebook execution was 22.14 s.

## Plateau probes

| A configuration | Initial → update 2 validation NLL | First → second gradient L2 | Initial → update 2 overall reset gap |
|---|---|---|---|
| σ 0.08, LR 0.02 | 10.988390 → 7.486538 | 53.657 → 20.727 | +0.007755 → −0.000342 |
| σ 0.30, LR 0.02 | 6.780750 → 5.278675 | 22.555 → 11.362 | −0.007152 → −0.019416 |
| σ 0.08, LR 0.005 | 10.988390 → 9.675105 | 53.657 → 37.057 | +0.007755 → +0.004002 |

With paired normal draws and batches, the wider initialization improved starting likelihood and retained an advantage after two updates. The lower LR improved more slowly. Neither probe entered selection. These short trajectories establish sensitivity to initialization and LR. They cannot establish the cause of a long-run plateau.

| Model | Last batch NLL | Gradient L2 first / median / max / last | Initial gap overall / positions 2–8 | Selected gap overall / positions 2–8 |
|---|---:|---|---|---|
| A @ 4 | 6.444109 | 53.657 / 14.738 / 53.657 / 7.191 | +0.007755 / +0.008865 | −0.001031 / −0.001178 |
| B @ 4 | 6.880569 | 52.034 / 15.982 / 52.034 / 8.294 | +0.004001 / +0.004574 | −0.006695 / −0.007653 |
| C @ 8 | 3.331281 | 21.265 / 4.166 / 21.265 / 1.754 | +0.009149 / +0.010458 | −0.000030 / −0.000034 |

All losses and recorded gradients were finite. Every first-position difference was exactly zero. Positive gaps mean carried memory improved likelihood. The selected weights provided little predictive benefit from memory on these windows. Two held-out sonnets, one seed and eight-character windows limit conclusions about memory capacity.

Each entry below is a 24-character continuation from the selected checkpoint. All candidates received the same sampling seed per prompt, in prompt order 5070, 5071 and 5072. Quotes delimit whitespace and escapes show newlines.

~~~text
A 'Is it for fear t' '   hb    h  d    bfd  b '
A 'the world'        '    h   pb h    h h  b  '
A 'shall i'          '     b    b h    ab   bb'
B 'Is it for fear t' '   hb    h  d    bfd    '
B 'the world'        '  p h   pb h    h p     '
B 'shall i'          '            h    ab   b '
C 'Is it for fear t' ' sehbi.ajkcxd godbfdecb '
C 'the world'        "rfpj\n qlpbph\nqbukphlr'\nk"
C 'shall i'          "\ne'mxezfhgbrhjh wabyewzr"
~~~

## Export and parity

Reloading both files and encoding the validation poems again reproduced C's winning NLL of 3.3673362277191585. The local export lives under jinference/target/qseq-export.

| File | SHA-256 |
|---|---|
| model.qseq | 095cb084a8a602a509cca6bb2772100aee700acb81272db1ce5079a001b33808 |
| tokenizer.json (byte copy) | 602c4a6b7e9ebb1a9f3e2a8afe266fe8dc9c4fc5ae7a899de3b76343b78cac8b |

From jinference/, the Part 5 release binary and unchanged checker ran with `python scripts/qseq-reference.py target/qseq-export`. Tokenizer, width rejection, invalid-ID and impossible-prefix checks passed. Seed 5070 produced the Rust eight-character continuation `b exypsx` on the held-out prefix.

| Worst absolute error | Observed | Part 5 limit | Fixture |
|---|---:|---:|---|
| Token probability | 1.293250504e-7 | 1e-5 | Held-out position 5, ID 0 |
| Token log probability | 1.376732696e-6 | 1e-4 | Held-out position 5, ID 0 |
| Sequence log probability | 2.016604427e-6 | length × 1e-4 (0.0032 here) | Distinct-angle prompt, length 32 |

Setup checks exercised parent discovery, explicit QSEQ_ROOT, shallow clone, managed fast-forward to an advanced fixture commit, and nested zip discovery after an incomplete checkout. The fast-forward fixture used a temporary local Git remote on the requested branch. Rust sources were unchanged, so the full cargo and Qwen fixture suites were skipped.
