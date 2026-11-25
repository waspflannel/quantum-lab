# Looping Qwen3-1.7B on Colab

This folder turns Qwen3-1.7B into a *looped* model and teaches it to behave like the original. Nothing here has been trained yet. It is the PyTorch scaffold for a cheap first proof: does a looped retrofit keep most of the quality? If it does, the same recipe can later shrink a much bigger Qwen enough to fit in 12 GB, and Jinference can learn to run looped models (`docs/looped.md`).

## What a looped model is

A normal transformer is a stack of N different layers. Each token's hidden state goes through layer 1, then layer 2, up to layer N, and each layer has its own weights.

A looped transformer keeps one block of layers and runs it several times in a row. Running a 10-layer block twice gives 20 layers of depth from 10 layers of weights. So looping saves **memory, not compute**: the GPU still does 20 layers of work per token, but only has to store 10.

## How Qwen's 28 layers become the student

Qwen3-1.7B has 28 decoder layers. `model.py` rebuilds it like this (the defaults are K = 4, L = 2):

```
teacher:  [0 1 2 3] [4 5 6 7 8 9 10 11 12 13 | 14 15 16 17 18 19 20 21 22 23] [24 25 26 27]
student:  [0 1 2 3] [shared block S0..S9, pass 1 | shared block S0..S9, pass 2] [24 25 26 27]
            unique          one 10-layer block run L = 2 times                    unique
```

- **K unique layers at each end** (`unique_layers`). The first and last layers do special jobs (reading raw token embeddings, preparing the final prediction), so they stay as they are.
- **The middle 28 − 2K layers become one shared block of S layers run L times** (`loops`), with S = (28 − 2K) / L. With K = 4 and L = 2 that is 20 middle layers, replaced by 10 shared ones. With L = 4 it would be 5 shared layers run 4 times. Pass p, position j of the loop stands in for the teacher's layer K + p·S + j, so the student still runs exactly 28 layers per token.
- **Starting weights for the shared block** (`init`), from Relaxed Recursive Transformers:
  - `average`: shared layer j is the mean of the teacher layers it replaces (j, j + S, j + 2S, …, counted from the start of the middle).
  - `every_nth`: shared layer j is a copy of one middle layer, number j·L + `every_nth_offset`. With S = 1 that is simply "pick one layer".
  - Layer norms are averaged or copied the same way.
- **A small LoRA per loop** (`lora_rank`, `lora_alpha`). Exact weight sharing is a big constraint, so each pass gets its own low-rank correction on all seven linear layers (q, k, v, o, gate, up, down): `output = shared(x) + scale · B(A(x))`, with A and B tiny matrices (rank 64 by default). The shared weights stay shared; only A and B differ per pass. With `lora_init = "svd"` they start as the best rank-r approximation of *the difference between the original layer and the shared one*, so before any training each pass already looks close to the teacher layer it replaced. `lora_init = "zero"` starts them at zero instead.
- **Messages between passes** (`messages`, off by default). Inspired by Inkling 2 Mini: before pass 2, 3, …, a small module reads the outputs of the earlier passes (and the block's input) with a learned mix, and a gate decides, per channel, how much of that "message" to blend into the current hidden state. The gate starts closed, so turning messages on does not change the starting model; training opens it if it helps. The merge is the one vLLM's post describes (`h = W_down · [rms(input), rms(message)]`, `out = (1 − tanh(W_forget · h)) · input + tanh(W_gain · h) · message`), with two simplifications: it runs once at the start of each pass rather than on every sublayer's q, k, v and MLP input, and each pass still starts from the previous pass's output. Inkling restarts every pass from the prelude's output, but a retrofit needs the chain, because the teacher's layer 14 expects layer 13's output.
- **The KV cache keeps one slot per pass.** Pass 1 and pass 2 of shared layer j see different hidden states, so they produce different keys and values and must not share a cache entry. Each pass's layer uses cache slot K + p·S + j, the index of the teacher layer it replaces, so the cache has the same 28 slots as the teacher and `model.generate` works unchanged.

`model.py` prints the counts. With the defaults (K = 4, L = 2, rank 64):

| | Parameters |
|---|---:|
| Teacher, total | 1,720.6M |
| Student embeddings + final norm (`outer`, tied with `lm_head`, frozen) | 311.2M |
| Student unique layers (8) | 402.7M |
| Student shared block (10 layers) | 503.4M |
| Student per-loop LoRAs (2 × 10 layers) | 49.8M |
| Student messages (when on) | 0.5M |
| **Student, total** | **1,267.0M** (decoder layers at 64% of the teacher's) |

With L = 4 the shared block drops to 251.7M and the decoder layers to 46% of the teacher's.

## What distillation and backprop do

The **teacher** is the original Qwen3-1.7B, frozen: it only ever runs forward, in eval mode, with no gradients. The **student** is the looped model. Both read the same chunk of FineWeb-Edu text.

At every position the teacher does not just say "the next word is *cat*". It gives a full probability spread over all 151,936 tokens: 60% *cat*, 20% *dog*, 5% *kitten*, … That spread carries much more information than the single right answer, so the student is trained to match the whole thing.

The loss (`distill.py`, `chunked_distill_loss`) is the exact full-vocab **KL divergence** from the teacher's distribution to the student's: zero when they agree exactly, larger the more they differ. To avoid materializing full `[B*(S-1), 151936]` FP32 logit tensors, `lm_head`, FP32 `log_softmax`, KL and its exact analytic gradient `(T/N)(p_S - p_T)` run in 512-token chunks. Both distributions are softened by a temperature T first, and the KL is multiplied by T² so its size does not shrink as T grows (default T = 1). It can be mixed with ordinary **cross-entropy** on the real next token: `loss = (1 − ce_weight) · KL + ce_weight · CE` (default `ce_weight = 0`, pure distillation; CE is still logged from the same log-probabilities without any extra backward work).

**Backpropagation** then works out, for every trainable weight, which direction would lower the loss, and **AdamW** nudges each weight a small step that way. Repeat that for thousands of steps and the student's spread moves toward the teacher's. Details:

- Trainable by default: the unique layers, the shared block, the LoRAs and the messages (`trainable`). The embeddings, final norm and `lm_head` (`outer`) stay frozen in BF16 and are shared with the teacher, saving 1.25 GB of VRAM. Removing a name from the list freezes that part.
- Trainable student weights are kept in FP32 and the maths runs in BF16 through autocast (with fused `F.rms_norm` keeping residual and Q/K activations in BF16, and `LoRALinear` scaling on the rank-64 bottleneck and fusing the epilogue with `torch.addmm`), so small updates are not lost to BF16 rounding.
- Two learning rates: `lr` (5e-5) for full weights, `adapter_lr` (2e-4) for LoRAs and messages. Linear warmup, then cosine decay to zero at the token budget.
- Gradient clipping at 1.0, `torch.compile` enabled by default (`compile = True`, with automatic fallback to eager if compilation fails), and `gradient_checkpointing` off by default now that chunked KL frees ~8–18 GB of VRAM (kept as a config knob if needed).
- 4 sequences × 1,024 tokens per micro-batch, 8 micro-batches per optimizer step: 32,768 tokens per step (about 30–32 GB on a 40 GB A100). A 1-thread pinned prefetch queue overlaps FineWeb-Edu streaming and tokenization with GPU work, and `.item()` syncs happen only on `log_every` steps.

## What PyTorch and Colab each do

- **PyTorch** is the maths library: tensors, the GPU kernels, automatic gradients (`loss.backward()`), and the AdamW optimizer. **Transformers** supplies Qwen3's layers and `generate`; `model.py` reuses its decoder layer and only changes which layers run in what order. **Datasets** streams FineWeb-Edu without downloading it whole.
- **Colab** rents the GPU (an A100) by the hour, paid in compute units. Checkpoints and results go to your Google Drive through the Drive API so they outlive the session. `run.py` is the driver: it runs each script as its own process, launched headless by `colab exec` or from the notebook.

## Files

| File | What it does |
|---|---|
| `run.py` | The entrypoint: GPU and credential checks, then model, distill, eval and verify, one process each |
| `config.py` | Every setting, the smoke and crash-test overrides, the model and dataset revisions, and the unit budget helpers |
| `model.py` | Builds the looped student from Qwen3-1.7B; run alone it prints parameter counts |
| `data.py` | Streams FineWeb-Edu and packs it into fixed-length sequences, with a resumable position |
| `distill.py` | The distillation loop, background checkpoints, `progress.json` and resume |
| `eval.py` | Teacher vs student: held-out perplexity, MMLU, GSM8K |
| `storage.py` | Drive API uploads and downloads, each md5-verified, and the `manifest.json` they are checked against |
| `looped.ipynb` | A thin Colab notebook that signs in, installs and calls `run.py` |
| `requirements.txt` | Pinned package versions |

## Data and evaluation

- **Training text**: FineWeb-Edu, `sample-10BT`, streamed. Documents are tokenized, joined with `<|endoftext|>` and cut into 1,024-token sequences.
- **Held out**: a document is held out when the SHA-256 of its `id` is divisible by 100 (`held_out_every`). Training skips those documents and perplexity uses only them, so the two never overlap, wherever the stream is.
- **MMLU**: a seeded random sample of the test set (200 questions), zero-shot; the answer is whichever of ` A`, ` B`, ` C`, ` D` gets the highest next-token logit.
- **GSM8K**: a seeded random sample of the test set (100 problems), asked through Qwen's chat template with thinking off, greedy, up to 384 new tokens; the last number in the reply must equal the reference answer.
- Teacher and student see exactly the same prompts. `eval.py` writes `eval.json` (settings, numbers, one sample reply each) and `eval.md` (a side-by-side table). Run it with no checkpoint and it evaluates the student as built, which shows how much the init alone keeps.

## Running it

`run.py` is the one entrypoint. It prints the GPU (`GPU <name> <MiB> MiB`) and refuses one under 39 GB for a full run, checks that the VM has Google credentials that can reach Drive, writes the config to local disk, then runs `model.py`, `distill.py`, `eval.py` and `storage.py` (the final verify) as separate processes, and prints `RUN COMPLETE` when every file on Drive matches `manifest.json`.

| Option | Effect |
|---|---|
| `--smoke` | 250k tokens, small eval; same `4 × 1024` micro-batch as a full run, so post-warmup `tok/s` and VRAM are real |
| `--crash-test` | Smoke settings with 6M tokens (732 steps), a checkpoint every 3 minutes and progress every minute, for killing the VM after a checkpoint and resuming |
| `--run-name NAME` | Run folder `drive_dir/NAME` (default: the mode, `full`, `smoke` or `crash-test`) |
| `--run-dir PATH` | Run folder by Drive path, e.g. `MyDrive/looped/runs/k4-l2` (`/content/drive/MyDrive/...` also works) |
| `--tokens N` | `token_budget` |
| `--checkpoint-minutes M`, `--progress-minutes M` | Checkpoint and progress intervals (default 20 and 5) |
| `--resume` / `--no-resume` | Continue from `checkpoint.pt` if the run folder has one (default), or start over |
| `--set KEY=VALUE` | Any `config.py` setting; the value is read as JSON when it parses, else as a string (`--set loops=4 --set init=every_nth --set messages=true`) |

Make room on Drive first. A mid-run resumable `checkpoint.pt` is 10.68 GiB (FP32 trainable weights plus AdamW state) and a finished run adds BF16 `weights.pt` (1.78 GiB). Keep **about 25 GB free**: while a new checkpoint uploads, Drive holds the old one too, until the old revision is deleted after the new one verifies.

### Headless, with the Colab CLI

1. `colab auth -s <session>` and approve. It leaves Google credentials in `/content/.config/legacy_credentials/<account>/adc.json`, but sets `GOOGLE_APPLICATION_CREDENTIALS` only in its own kernel, so `run.py` points that variable at the file when it is unset (a `colab exec` runs in another kernel). Nothing in `run.py` prompts or waits for input. Without them, `run.py` stops before loading any model with ``No Google credentials on this VM. Run `colab auth -s <session>` and approve, then rerun.``
2. Put the `looped/` folder on the VM (the repo is private, so the VM cannot clone it; reading it from the Drive mount is fine, since nothing is written there).
3. Through `colab exec`, run, from the folder: `pip install -q -r requirements.txt`, then `python -u run.py --crash-test` (or `--smoke`, or no mode for a full run).

### From the notebook

1. Copy `looped/` to `MyDrive/jinference-train/looped/code/` and open `looped.ipynb` there with Google Colaboratory.
2. Runtime → Change runtime type → **A100 GPU**. 40 GB is enough (about 30–32 GB used with `micro_batch = 4`, chunked KL and no gradient checkpointing).
3. Set `RUN_ARGS` (`["--smoke"]` first), then **Run all** and approve the sign-in and the Drive mount. The notebook calls `google.colab.auth.authenticate_user()`, installs `requirements.txt` and runs `run.py` with `RUN_ARGS`.

Crash test: measured on 839b827 at about 9.8k tok/s, with Drive API uploads at about 41 MB/s, so a 10.68 GiB checkpoint takes about 4.4 minutes to upload and verify. The first `CHECKPOINT VERIFIED` lands about 7.5 minutes into training, about 3 minutes before training ends; stop the VM then, check that `distill-state.json` on Drive still says `"done": false`, and rerun the same command on a new VM. It should print `RESUMED step=N` after downloading and md5-checking `checkpoint.pt`.

Read the smoke log (especially post-warmup `tok/s`), adjust `--tokens` if needed, then run without `--smoke`.

Do not change design settings while resuming a run: the checkpoint only fits the student it was made from. Use a new `--run-name` for each ablation.

If a session ends before the token budget, run the same command again: `distill.py` downloads `checkpoint.pt`, prints `RESUMED step=N` and continues from the same step, the same optimizer state and the same place in the data stream. Pass `--set units_spent_before=N` with what the earlier sessions used so the budget stays honest.

### Checkpoints and progress

- Every `checkpoint_minutes`, counted from the end of the session's first optimizer step so the `torch.compile` warmup is not counted, the training thread writes `checkpoint.pt` to local disk and a background thread uploads it, then `distill-state.json`, while training continues. When Drive's md5 matches, the log prints `CHECKPOINT VERIFIED step=N md5=...`. There is one `checkpoint.pt`, replaced in place by its Drive file id. If the previous upload is still running when the next checkpoint is due, that checkpoint is skipped and the log says so.
- Every `progress_minutes` the log prints a `PROGRESS {...}` line and a background upload writes the same JSON to `progress.json` (skipped if the previous one is still uploading): `step`, `total_steps`, `tokens`, latest `loss`, `kl`, `ce` and `tokens_per_second`, `elapsed_seconds`, `units_used` (`gpu_units_per_hour × elapsed hours`, plus `units_spent_before`) and a UTC `time`.
- A failed background upload (after retries) stops the run on the training thread. At the end `distill.py` waits for every upload, writes `weights.pt` (or, on a budget stop, a last checkpoint) and a final `progress.json`, and only then exits.

## Colab units

The budget is counted from `run.py`'s start at `gpu_units_per_hour = 6.73` (A100), plus `units_spent_before`. `distill.py` stops cleanly, saving and verifying a checkpoint, when the budget minus `reserve_minutes` (time kept for eval and the final uploads) is reached. The budget is capped at **50 units** per attempt whatever `budget_units` says.

| Run | Estimated units (until measured on Colab) |
|---|---:|
| Smoke (`--smoke`): model download, `torch.compile` warmup, 30 steps at `4 × 1024`, BF16 `weights.pt` (1.78 GiB), eval on a few samples, upload and verify | 1.5–3 |
| Crash test (`--crash-test`): as smoke, 732 steps (about 10 min of training), a 10.68 GiB checkpoint every 3 minutes once the last upload has verified | 2–3 |
| 120M-token run (~3.0–3.7 hr distill + ~0.5 hr setup/eval) | 24–28 |
| Default 150M-token run (~3.8–4.6 hr distill + ~0.5 hr setup/eval) | 29–34 |
| One ablation (another L, init or messages setting, ~80–100M tokens) | 17–24 |

These are estimates until measured on the updated scaffold. Without gradient checkpointing, teacher forward plus student forward and backward is about 14.0 GFLOP per token; with chunked KL, `torch.compile`, BF16 norms/residual, shared BF16 outer weights, `addmm` LoRA and `micro_batch = 4`, an estimated 40–50% of the A100's BF16 peak is **9–11k tokens/s** (about 30–32 GB VRAM). `token_budget` defaults to 150M so the cosine schedule finishes comfortably under the 50-unit cap in one attempt. Check the smoke run's steady-state `tok/s` (steps 10–30, after compile warmup) to calibrate `token_budget`.

## Where outputs land

Everything goes in the run folder: `drive_dir/<run name>` (default `MyDrive/jinference-train/looped/full`, `.../smoke` or `.../crash-test`) or `--run-dir`:

| File | Contents |
|---|---|
| `weights.pt` | Final BF16 trainable student weights (1.78 GiB) and step count, written when `done = True` and loaded by `eval.py` |
| `checkpoint.pt` | Mid-run / budget-stop resumable checkpoint (10.68 GiB): FP32 trainable weights, AdamW and scheduler state, step, tokens seen, exact data stream position |
| `distill-state.json` | Step, tokens seen, finished or not |
| `progress.json` | The latest `PROGRESS` line (see above) |
| `eval.json`, `eval.md` | Teacher vs student results |
| `manifest.json` | Bytes, md5, Drive file id and write time of every file above |

## Not losing the results

An earlier pipeline (`train/dspark_finetune.ipynb`) lost its last checkpoint because the runtime was released before Drive finished uploading, and a later full run here lost an 11 GB `checkpoint.pt` the same way: it was copied through the Colab Drive mount, and the SHA-256 check read the file back from the mount's local cache, so it passed while the upload was still unfinished. Nothing is written through the mount any more. Every file is written on local disk (`/content/looped-stage/<run path>`, or the temp folder off Colab), then uploaded with the Drive v3 API as a resumable upload in 64 MiB chunks, replacing an existing file of the same name by its file id (the newest one, if there are duplicates). A file counts as saved only when `files.get` returns an `md5Checksum` and `size` equal to the local file's; on a mismatch or any HTTP or network error the upload is retried with backoff (5 attempts) and then the run fails. Older revisions of a replaced file are then deleted so they stop counting against the Drive quota, and only then is `manifest.json` uploaded with the new record. Downloads (resume, eval) are checked the same way against Drive's md5 and the manifest. `storage.py` run alone checks every manifest entry against Drive's md5 and size. Both `distill.py` and `eval.py` explicitly close their `PackedStream` iterator and flush stdio before `os._exit(0)` so streaming Parquet teardown threads cannot hang process exit, and `distill.py` waits for every background upload first. The notebook releases the runtime only after `run.py` prints `RUN COMPLETE`, and only if `RELEASE_GPU_AT_END = True` (off by default).

## References

- Relaxed Recursive Transformers (shared-block init, per-loop LoRA with SVD init): https://arxiv.org/abs/2410.20672
- Inkling 2 Mini (prelude / loop core / coda, messages between passes): https://thinkingmachines.ai/news/inkling-2-mini/ and https://vllm.ai/blog/2026-11-20-inkling2-mini
- Ouro / LoopLM: https://arxiv.org/abs/2510.25741
- Huginn, recurrent depth: https://arxiv.org/abs/2502.05171
- Mixture-of-Recursions (KV sharing across recursions): https://arxiv.org/abs/2507.10524
- How to Loop Your Transformer (loop scaling, loop-specific adapters): https://arxiv.org/abs/2610.40325
