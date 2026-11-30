# Part 10 | Can predictive memory beat the sonnet bigram?

**Practical stall.** All three Q-Seq widths selected update zero. Width 8 had the lowest float32 NLL, 2.461067858319. Its apparent improvement over the precommitted 2.461067993 anchor was 0.000000134681 nats/character, attributable to numerical precision. The trained checkpoints produced no gain. The matched transformer beat width 8 by 0.229411 nats/character and the trigram beat it by 0.097595.

Earning its keep required at least 0.02 improvement over bigram and at most 0.05 behind the matched transformer. Q-Seq missed both thresholds. Write up the negative result and move on. Sonnets 9 and 10 selected both the checkpoints and the best width, so the conclusion applies to these two poems and this training budget. Jaden's Part 8 T4 run freely trained shallow gate angles and reached 2.9747 at width 6, update 1,100. Here the improvement over Part 8 was present at initialization.

## Held-out scores

NLL is in nats per character. PPL is exp(NLL). The reset gap subtracts carried NLL from NLL with context cleared before every character. Each selected Q-Seq checkpoint uses the preceding character exactly as the bigram does. Its positive reset gap therefore gives no evidence of a gain from longer history.

| Model | Parameters | NLL | PPL | Reset gap | Best update | Stopping update | Stop reason |
|---|---:|---:|---:|---:|---:|---:|---|
| Uniform | 0 | 3.465735903 | 32.00000 | 0.000000000 | — | — | — |
| Unigram | 31 | 2.985560493 | 19.79760 | 0.000000000 | — | — | — |
| Bigram | 1,023 | 2.461067993 | 11.71732 | 0.524492500 | — | — | — |
| Trigram | 32,767 | 2.363473116 | 10.62780 | 0.622087377 | — | — | — |
| Matched transformer | 8,160 | 2.231657096 | 9.31529 | 0.753903427 | 1375 | 1575 | early stopping |
| Larger transformer | 19,296 | 2.245552148 | 9.44563 | 0.740008375 | 1100 | 1300 | early stopping |
| Q-Seq 6 | 2,016 | 2.461067875 | 11.71732 | 0.524492650 | 0 | 200 | early stopping |
| Q-Seq 7 | 4,064 | 2.461067861 | 11.71732 | 0.524492666 | 0 | 200 | early stopping |
| Q-Seq 8 | 8,160 | 2.461067858 | 11.71732 | 0.524492668 | 0 | 200 | early stopping |

Training used sonnets 1–8 (4,895 characters). Each neural model consumed the same seed-5070 stream of 32 eight-character windows per update, sampling poem and valid offset uniformly. Evaluation covered 155 disjoint windows including both tails, with a fresh start per window and 1,238 characters in the denominator. Each model had a 2,000-update target, evaluations every 25 updates and patience of eight evaluations. The five pilot updates counted toward the target. All five stopped on patience.

The n-gram counts use 31 independent probabilities per row, including the lower-order fallback tables. The trigram smoothing constant is a separate selected hyperparameter. With counts from poems 1–7, poem 8 NLLs were 2.641120, 2.533699, 2.471449, 2.499577, 2.642776 and 2.843294 for k = 0.01, 0.03, 0.1, 0.3, 1 and 3 respectively. The final fit used k = 0.1 and all eight training poems.

Neural counts come from trainable tensors. All five also use a fixed training unigram (31 fitted degrees of freedom outside those counts). The isometries have 1,984 + 32, 3,968 + 96 and 7,936 + 224 predictive and mixer angles respectively, trained with Adam at 0.003. Both transformers use tied embeddings, seven position embeddings, one causal block and three scale-only RMSNorms. Width/heads/feed-forward size are 30/3/55 and 48/4/84. The larger has 2.36 times the matched parameters. Both used AdamW at 0.001 with weight decay 0.01.

## Isometry and memory checks

The recurrence stays in Part 9's unigram predictive basis, where physical zero has predictive amplitudes equal to the square roots of unigram probabilities and history index zero. Encoding and decoding the predictive basis cancel between steps. Each observed token selects a history vector, whose squared norm scores the token. Its normalized amplitudes mix before preparing the next predictive rows.

CPU float64 NLL at initialization was **2.461067992924322** at all widths. For the joint projection and sensitivity checks, the second history branch's root angle was shifted by 0.8 radians. The projection column is the maximum error over observed log probabilities and successor probabilities along token IDs 1, 4, 2, 1. Sensitivity is the maximum successor probability difference between prefixes [1, 4] and [2, 4].

| Width | Max absolute Gram error | Joint projection error | Sensitivity | Reset gap, all | Reset gap, positions 2–8 | Max first-position log difference |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 1.78e-15 | 2.22e-15 | 0.073060 | 0.524492650 | 0.599558542 | 0 |
| 7 | 2.11e-15 | 2.22e-15 | 0.141181 | 0.524492666 | 0.599558560 | 0 |
| 8 | 3.22e-15 | 2.22e-15 | 0.079570 | 0.524492668 | 0.599558562 | 0 |

## Seeded continuations

Each cell contains the next 24 characters, with line feeds escaped as `\n`. Sampling used the selected checkpoints, full prompt conditioning for Q-Seq and the most recent seven characters for transformers.

| Model | “Is it for fear t” · 5070 | “the world” · 5071 | “shall i” · 5072 |
|---|---|---|---|
| Uniform | `" md'.jgkcentnnfjvi\nwn\npa"` | `"rdjuhjlby,sru. hugiy,buh"` | `"\n.y,ugxqr  o.zvwmeixyvol"` |
| Unigram | `" h w\nede ahoiiberetshul "` | `"n eodeg tynnp\n epdety rd"` | `"u'twodsmn  i\ntrshaestrig"` |
| Bigram | `" lauthed deore honounqu "` | `"ifarean ty rmu folesw te"` | `"t'sus thic ntouse housee"` |
| Trigram | `"ame,\nif gegrearine,\nmwpa"` | `"s hillact,\nsow looe,\nand"` | `"t,\nwillse any,\nthappysno"` |
| Matched transformer | `"ald,\nhe beauth foruim\nof"` | `"s hle ifty pru foont, th"` | `"vuith tin ansure cing no"` |
| Larger transformer | `" iftualge ling hke,\nis a"` | `", ereanchy sruanss to se"` | `"stirgess a nothine tinga"` |
| Q-Seq 6 | `" lauthed deore honounqu "` | `"ifarean ty rmu folesw te"` | `"t'sus thic ntouse housee"` |
| Q-Seq 7 | `" lauthed deore honounqu "` | `"ifarean ty rmu folesw te"` | `"t'sus thic ntouse housee"` |
| Q-Seq 8 | `" lauthed deore honounqu "` | `"ifarean ty rmu folesw te"` | `"t'sus thic ntouse housee"` |

## Runtime and reproduction

The final local worker took **14.51 seconds** from argument setup through controls, training, final scoring and sampling on an NVIDIA GeForce RTX 5070 with PyTorch 2.11.0+cu128. Counts and float64 controls ran on CPU. The GPU also drove desktop applications (2% utilization before the run). An earlier local run selected the same checkpoints. No schedule reduction was needed.

Run `python jinference/qseq/part10_decisive.py --output <directory>` with CUDA PyTorch. For Colab, Run All in `notebooks/qseq_train.ipynb` on this branch. Allow Drive access to save checkpoints, revision, worker log and results under MyDrive/qseq-part10. At 1.24 CU/hour the planning estimate is **1.86 CU** if setup uses 6 minutes, models use 16/20/24/8/8 minutes and finishing uses 8 minutes. The whole-run ceiling is **1.90 estimated CU** (91 min 56 s). The notebook scales the allowances with the configured rate and measures a fresh pilot on the attached GPU. Early stopping can reduce actual use substantially. T4 runtime and billed CU await Jaden's run.
