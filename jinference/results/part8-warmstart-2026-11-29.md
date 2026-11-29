# Part 8 | Warm-starting the memory mixer

Both memory widths reproduced the pretrained token distribution on the RTX 5070. At 40 updates, both had a worse held-out NLL than at initialization. Validation selected update zero for each. These selected checkpoints show no measurable benefit from memory. The 2,000-update T4 experiment is pending.

## Warm-start gate

A fresh Windows notebook kernel used seed 5070, 4,895 training characters from sonnets 1–8 and all 1,238 held-out characters in 155 windows of sonnets 9–10, including the short tails. The depth-12 brick-wall pretrain reached training NLL 2.991389314 at update 299, within 0.0001 of histogram entropy 2.991291494. Its held-out NLL was 0.000241919 above unigram.

| Production scorer | Starting NLL | Difference from token only | Max per-position log difference from token only | Reset minus carried NLL |
|---|---:|---:|---:|---:|
| Token only | 2.985802412 | 0 | 0 | −1.38e-8 |
| Four memory bits | 2.985802389 | −2.27e-8 | 4.08e-6 | +1.05e-8 |
| Six memory bits | 2.985802422 | +1.02e-8 | 6.74e-6 | +4.67e-10 |

Both widths passed the pre-optimizer limits of 1e-5 for absolute NLL difference and reset gap and 1e-4 for per-position log-score difference. The copy preserves all 12 layers of token rotations and alternating token-neighbor RZZs. Cross-register RZZs and readout RYs start at exactly zero. Only the last three layers have memory-local RX/RY noise (independent Gaussian draws, sigma 0.05). Memory therefore factors out of the starting token probabilities.

The trainer computes the first nine token layers once and combines their amplitudes with the carried memory before each three-layer suffix. The four/six-bit models train 162/210 of 648/840 exported angles. Two Adam groups peak at 0.001 for copied token angles and 0.01 for new angles. Both widths see the same pairs of eight-token windows. Rates warm up for 50 updates, then decay by cosine to 10% of peak at 2,000.

| Shortcut vs full on the same training batch | Max log-score difference | Max suffix gradient difference |
|---|---:|---:|
| Four bits, initialization | 2.81e-6 | 3.99e-7 |
| Four bits, nonzero couplings | 2.26e-6 | 5.39e-7 |
| Six bits, initialization | 1.21e-6 | 4.63e-7 |
| Six bits, nonzero couplings | 2.14e-6 | 1.18e-6 |

## Local smoke and samples

NLL is in nats per character. Uniform scored 3.465735903 (PPL 32), unigram 2.985560493 (19.79760), and add-0.1 bigram 2.461067993 (11.71732). Bigram uses unigram for the first token in every window.

| Memory bits | Pilot NLL at 20 | Final NLL at 40 | Selected update | Selected full NLL | PPL | Minus unigram | Minus bigram |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.986880230 | 2.996400688 | 0 | 2.985802389 | 19.80239 | +0.000241897 | +0.524734396 |
| 6 | 2.987857868 | 2.996375106 | 0 | 2.985802422 | 19.80239 | +0.000241930 | +0.524734429 |

The selected overall reset gaps are in the gate table. Over positions 2–8, the gaps rounded to +0.000000012 and +0.000000001 respectively. First-position log scores agreed exactly for both. Both selected models produced the same three incoherent 24-character continuations.

~~~text
Seed  Prompt              Continuation (escaped)
5070  'Is it for fear t'  ' seorietthyrd goobfdecs '
5071  'the world'         "\nelt\n  lpinhe euhthnr'\n "
5072  'shall i'           '\neseueyn gbre n waboewir'
~~~

## Export and Rust parity

Four bits won by a rounding-scale margin. Its shortcut checkpoint scored 2.985802381836. Reloading the flat v1 mixer and tokenizer from `jinference/target/qseq-export` and re-encoding both poems gave production NLL 2.985802389423, a difference of 7.59e-9.

| Export file | SHA-256 |
|---|---|
| model.qseq | 53620892097302c91cc9917370342d0b241b299fde49df5b8f767f5dd1096781 |
| tokenizer.json | 602c4a6b7e9ebb1a9f3e2a8afe266fe8dc9c4fc5ae7a899de3b76343b78cac8b |

| Worst absolute Rust/PyTorch error | Actual export | Overall including both layout fixtures | Limit |
|---|---:|---:|---:|
| Token probability | 7.42301e-8 | 5.69255e-7 | 1e-5 |
| Token log probability | 5.16340e-6 | 1.14374e-5 | 1e-4 |
| Segment log probability | 7.63904e-6 | 2.44255e-5 | length × 1e-4 |

The Part 7 release numerics binary passed the export and both distinct-angle fixtures, tokenizer parity, width rejection, invalid IDs and impossible-prefix checks. All overall maxima occurred in the bipartite fixture. Both segment maxima were on 32-token prompts. Rust and the format needed no edits, so cargo gates and Qwen fixtures were skipped.

## Expected Colab T4 runtime and CU

The local smoke took 68.60 s on the desktop RTX 5070, including 1.38 s setup, 19.21 s token pretrain with validation and 10.26 s finishing. The 20-update pilots took 0.2334 and 0.2762 s/update for four and six bits. Full shortcut validations took 0.453 and 0.538 s. The desktop also drove display applications. A second fresh kernel completed in 68.51 s and reproduced the scores, samples and both SHA-256 hashes.

**Conditional T4 estimate for 2,000 updates each: 18 min 06 s, 0.374 CU** if T4 update, validation, setup and finishing times match this PC. At pilot completion 47.11 s had elapsed. Add 1,980 more updates per width, 20 more validations per width and measured finishing time. With the notebook's 20% margin on remaining work and full three-minute reserve, the admission estimate rises to **24 min 22 s, 0.503 CU**. Neither is a T4 measurement.

The notebook recalibrates on Jaden's T4. At 1.24 CU/hour the target is 24 min 12 s (0.50 CU) and the cap is 29 min 02 s (0.60 CU), measured from the first code cell. The controller uses the extra allowance only while completing both widths is forecast to fit the cap. Otherwise it bounds training by the target, reserves finishing time, and reports actual counts and projected completion CU. Attached idle time is separate.

[Open the Part 8 notebook in Colab](https://colab.research.google.com/github/waspflannel/quantum-lab/blob/part8-warmstart/notebooks/qseq_train.ipynb)
