# Part 7 | Trainer sanity and memory-token mixing

**The token-only gate passed on the RTX 5070.** At update 299 the 204-angle depth-12 brick-wall circuit scored 2.985802412 NLL (19.80239 PPL) over all 1,238 held-out characters, below the fixed 3.015560493 ceiling. Training NLL was 2.991389314 against empirical training entropy 2.991291494, an excess of 0.000097820. Sequential and one-step token log scores differed by at most 8.57e-6. Resetting changed NLL by -1.38e-8, consistent with complex64 rounding.

The fresh Windows notebook kernel used seed 5070, the 4,895-character histogram of sonnets 1-8 and all 155 windows of sonnets 9-10, including both short tails. Training minimized frequency-weighted one-step NLL through the production scorer. Both profiles stop when the best training NLL comes within 0.0001 of entropy or after 800 updates. Selection and early stopping use training data alone. Sanity took 24.27 s and passed on its first run.

## Layout and training

Each layer of `bipartite_xyz_rzz_ry` packs ascending global-qubit RX/RY/RZ triples, alternating token-neighbor RZZs, all memory-token RZZs in memory-major order, and one ascending RY readout per token bit. The readout converts phase changes into measurable probabilities. Three layers with five token bits use 114 angles for two memory bits and 162 for four. The loader accepts both v1 layouts.

First-layer local RYs and all readout RYs start near pi/2 with Gaussian noise of 0.15 radians. Other local rotations use sigma 0.35 and RZZs use 0.60. Both mixers use identical two-window, eight-character batches and Adam's 800-update schedule, warming from 0.003 to 0.03 over 20 updates and then decaying by cosine to 0.003. The common-round leader continues with its optimizer state.

## RTX 5070 smoke

| Model | NLL at 5 | NLL at 20 | Selected update | Held-out NLL | PPL |
|---|---:|---:|---:|---:|---:|
| Uniform | | | | 3.465735903 | 32.00000 |
| Unigram | | | | 2.985560493 | 19.79760 |
| Bigram | | | | 2.461067993 | 11.71732 |
| Small | 3.793069870 | 3.356093619 | 40 | 3.278164371 | 26.52703 |
| Larger | 3.487640533 | 3.362743418 | 20 | 3.362743418 | 28.86828 |

The small mixer overtook the larger at the last equal checkpoint. Both beat uniform. Neither beat unigram (below 2.98556) or bigram (below 2.46107). At the selected checkpoints, resetting the small mixer's memory raised NLL by 0.022352298 overall and 0.025551380 over positions 2-8. Resetting the larger mixer lowered NLL by 0.007588556 overall and 0.008674637 over positions 2-8. First-position log scores agreed exactly for both. The small mixer used some predictive history, but its improvement fell short of a count-only marginal. The token-only result establishes that the trainer can learn that marginal. This short sweep does not isolate which design or optimizer change accounts for the memory effect.

The small/larger pilots took 0.352/0.324 s per update and 0.456/0.701 s per full validation. First/last gradient norms were 3.785/1.961 (small) and 1.553/1.204 (larger). The local pilot forecast 105.85 s for the remaining full common schedule including margin. The smoke reached both scheduled stops, with 11.49 s in the common round after pilots, 5.30 s in continuation and 3.38 s in finishing. Total notebook time was 50.40 s. A second fresh kernel reproduced the same scores, samples and export hashes in 53.66 s.

Each row gives a prompt and the selected model's 24-character continuation. Both models used seeds 5070, 5071 and 5072 in prompt order. Neither produced coherent text.

~~~text
small 'Is it for fear t' '  eobi.ajklxd golbfdecb '
small 'the world' "fel h glpbphelbukphlr'\n "
small 'shall i' 'wemeueyf gbrovn waboewct'
larger 'Is it for fear t' 'isehb..ajkcxdggoobfdecb '
larger 'the world' "\nel \n qlpbni\nqbukbpnr'\nk"
larger 'shall i' '\nemmueyn gbrevnn,abnewzm'
~~~

## Export and reference checks

The export under `jinference/target/qseq-export/` contains the small mixer's update-40 checkpoint and a byte copy of the tokenizer. Reloading both and re-encoding the validation poems reproduced NLL 3.278164370513945 exactly.

| File | SHA-256 |
|---|---|
| model.qseq | 717bd479b60637e84f2bd8c13e35d9dae1f6d8c8e1e540b8387955bc62dc241c |
| tokenizer.json | 602c4a6b7e9ebb1a9f3e2a8afe266fe8dc9c4fc5ae7a899de3b76343b78cac8b |

Rust decoded the actual export and both distinct-angle layout fixtures. The seeded eight-character Rust continuation for `Is it for fear t` was `b expqsy`. Tokenizer parity, width rejection, invalid IDs and impossible-prefix checks passed.

| Worst Rust/PyTorch absolute error | Observed | Limit |
|---|---:|---:|
| Token probability | 5.69255e-7 | 1e-5 |
| Token log probability | 1.14374e-5 | 1e-4 |
| Sequence log probability | 2.44255e-5 | length x 1e-4 (0.0032 here) |

All three maxima occurred in the distinct-angle bipartite fixture. The independent complex128 state reference checked forward and inverse amplitudes directly, including nonadjacent pairs, both layer parities, empty registers and zero depth. Across both layouts, 260 circuit comparisons passed. Worst relative L2 error and worst inverse round-trip relative L2 error were both 1.004e-6 (limit 1e-5). Cargo fmt --check, check, build --release and clippy -- -D warnings passed. Qwen byte fixtures were skipped because only the Q-Seq circuit execution path changed.

## Colab T4 estimate

Expected execution is 18-22 minutes, approximately 0.37-0.45 CU at the default 1.24 CU/hour, conditional on measured T4 pilot speed. The first code cell starts the clock. The deadline is the smaller of 22 minutes and 0.5 CU divided by the configured rate (24 min 12 s at the default). Three minutes are reserved inside the deadline for scoring, samples and export. Attached idle time is separate. Five pilot updates count toward 120 common updates per mixer. Admission uses measured update and full-validation times with a 25% margin. The leader can reach 800 total updates if enough time remains. These are forecasts. Jaden owns the browser run.

[Open the Part 7 notebook in Colab](https://colab.research.google.com/github/waspflannel/quantum-lab/blob/part7-redesign/notebooks/qseq_train.ipynb)
