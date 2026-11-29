# Part 5 | Train, export and score text in Rust

One local clean-kernel smoke run on the NVIDIA GeForce RTX 5070 completed all notebook cells, exported both files and rescored the prompt after reloading them. Rust and PyTorch agreed on the exported circuit within all three tolerances.

## Running the notebook

Open `notebooks/qseq_train.ipynb` in Colab, select a GPU runtime and run all cells. Set `QSEQ_ROOT` to the checkout if it is outside the working directory and its parents. With only the notebook, upload a zip containing `jinference/qseq/` when the setup cell prompts. That directory holds the Python module, sidecar and corpus. Colab defaults to 100 Adam steps with batches of eight 16-character windows. Its live complex64 state occupies 16 KiB. The notebook offers the two exported files for download at the end.

For the local run, Python 3.13.5, PyTorch 2.11.0+cu128 and CUDA 12.8 ran the notebook through nbclient with a fresh Python kernel, `QSEQ_PROFILE=smoke` and `QSEQ_OUTPUT` set to `jinference/target/qseq-export`. The download cell ran unattended. The timing and metrics below describe this local profile only.

From `jinference/` after building release, use the CUDA 12.8 NVRTC path for both manual references and the text diagnostic:

```powershell
$env:PATH = 'C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin;' + $env:PATH
python scripts/qseq-reference.py target/qseq-export
python scripts/qstate-reference.py
.\target\release\numerics.exe qseq-text target/qseq-export/model.qseq target/qseq-export/tokenizer.json 5070 8 'Is it for fear t'
```

## Corpus and training

William Shakespeare's public-domain sonnets 1–10 come from Project Gutenberg ebook 1041, transcribed by Joseph S. Miller and Embry-Riddle Aeronautical University Library. The bundled UTF-8 text removes Roman headings and line indentation, retains verse line breaks and punctuation, and separates poems with one blank line. A window stays inside one poem. Unknown tokens accounted for 48 of 4,895 training characters (0.98%, sonnets 1–8) and 13 of 1,238 validation characters (1.05%, sonnets 9–10). [Source transcription](https://raw.githubusercontent.com/GITenberg/Shakespeare-s-Sonnets_1041/master/1041.txt)

Seed 5070 set the window sampler and the float32 normal initializer (standard deviation 0.08 radians). The 3-memory / 5-token circuit used three layers, 83 angles and both pair offsets. Adam at 0.02 minimized mean natural-log NLL over the same two eight-character windows for eight updates. Every gradient was finite. Validation used a separate fixed pair of held-out windows.

| Update | Train NLL | Train perplexity | Held-out NLL | Held-out perplexity |
|---:|---:|---:|---:|---:|
| 0 | 12.64698449 | 310824.739049 | 12.16977186 | 192870.037931 |
| 2 | 8.44619800 | 4657.331847 | 8.30022823 | 4024.790854 |
| 4 | 6.71560600 | 825.183675 | 6.62197404 | 751.426982 |
| 6 | 5.68327196 | 293.909518 | 5.60822461 | 272.659731 |
| 8 | 5.00502933 | 149.161458 | 4.93798499 | 139.488894 |

Synchronized training and fixed-window evaluations took 2.540 s. Peak PyTorch CUDA allocation was 3,168,768 bytes (includes autograd). The local batch's live state used 4 KiB. Reloading gave the prompt `the world` IDs `[20,8,5,0,23,15,18,12,4]` and per-token natural logs `[-4.648727,-2.626394,-4.587927,-0.744572,-8.380846,-7.912982,-4.495140,-4.178023,-2.271602]`.

| Export | Bytes | SHA-256 |
|---|---:|---|
| model.qseq | 417 (332 angle payload) | `95d687827a7f5ec674f423e600c4d5b2db95108cc2e6e45428184db396da9222` |
| tokenizer.json | 365 | `602c4a6b7e9ebb1a9f3e2a8afe266fe8dc9c4fc5ae7a899de3b76343b78cac8b` |

The sidecar is a byte copy of the input. Keep both files together. A different vocabulary of the same width passes the circuit's width check.

## Manual reference checks

All five tokenizer fixtures matched ID-for-ID and every Rust continuation matched Python rendering. The fixtures cover empty input, the entire ordinary vocabulary, ASCII case, mixed line endings, a combining mark and an emoji. Width mismatch was rejected. Python rejected negative and out-of-range IDs. A temporary Rust caller independently checked rejection of ID 32 and normalized rendering with two consecutive unknown scalars. An identity circuit accepted the space in `" a"` and reported the impossible letter at index 1.

Starting from zero, the RTX 5070 checker compared the exported model on a held-out sonnet IX prefix, eight repeated letters and ascending IDs 0–31. A second model used distinct angles evenly spaced from −1.7 to 2.1 radians on the same topology and all 32 IDs. Each fixture also teacher-forced eight actual Rust samples in PyTorch and checked their conditional likelihood separately. The text diagnostic and the low-level qstate path produced identical generated IDs on the held-out prompt. For `"Is it for fear t"`, seed 5070 generated `"  dh  ah"` (two leading spaces). All scores were finite. Positions below start at zero and include the prompt.

| Comparison | Worst absolute error | Limit | Where |
|---|---:|---:|---|
| Token probability | 1.076068211e-7 | 1e-5 | Held-out position 21, ID 0 |
| Token natural log | 8.458769210e-7 | 1e-4 | Repeated letter position 1, ID 1 |
| Sequence natural log | 2.931094343e-6 | length × 1e-4 | Held-out prompt, length 16 (limit 0.0016) |

## Engine verification

`cargo fmt --check`, `cargo check`, `cargo build --release` and `cargo clippy -- -D warnings` passed. The existing tokenizer corpus and three flow tests passed using the local Qwen tokenizer fixture. For the full `cargo test` pass, set `RUSTDOCFLAGS=-C target-feature=+avx2,+fma,+f16c` so rustdoc receives the same CPU features as rustc. The first invocation passed the tokenizer tests and stopped on the existing rustdoc CPU-feature guard.

The existing NumPy-only `qstate-reference.py` passed in 115.3 s, including the 30-qubit check, 594 processes, 375 exact comparisons and 240 circuit comparisons. Circuit relative L2 peaked at 1.079e-6 (limit 1e-5). Across 288 decode token scores, probability error used at most 0.0208 of the allowed `2e-6 + 1e-5 × p`, token log error peaked at 4.643e-7 (limit 1e-4), and final-state relative L2 peaked at 1.089e-6 (limit 1e-5).

## Qwen regressions

The separate clean Part 4 worktree at `1638926` supplied the baseline release build. After training and parity exited, Git Bash launched both binaries through the candidate's `scripts/run.ps1` with `-Verbose`, default 8192 context, greedy decoding and uncapped output. Git Bash redirected stdout bytes and stderr to separate files. Each fixture ran once per binary, baseline first. All eight stderr logs reported `last 40 of 40 layers on GPU, output on GPU`. Desktop applications stayed open. The GPU was initially idle (0% utilization, 1,697 MiB occupied). These checks measure output identity.

| Mode and fixture | Stdout bytes per run | Git Bash cmp | SHA-256 of both captures |
|---|---:|---|---|
| Chat / essay | 8,984 | identical | `3b1474c22ca59aa5b37b71384553dad9960c10a4631a1f324c964e55bd798c6b` |
| Chat / slow HTML | 8,550 | identical | `d7fb6502b29be2acc50e01f75587f67d6b6cb2a997f8440020922bc58023e070` |
| Plain / essay | 8,957 | identical | `a62c8ae9feb16becab138bfeb39ca2dfd2fe9da58bed9ef43fa4a111d85d6a90` |
| Copy / document | 14,613 | identical | `cce4a284b34693301b3aa7e69e007cd62b0a97e3865b5a1c9b75b916a6e6ca57` |

The implementation used the planned vocabulary, profiles, file formats and tolerances. The existing target-feature requirement for rustdoc was the only verification adjustment. The local smoke export is packaged as `jinference/target/qseq-smoke.zip`.
