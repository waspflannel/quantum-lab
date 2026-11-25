# Looped Qwen

Plan for retrofitting Qwen into a looped (recurrent-depth) transformer by distillation, and the engine work it would need. The PyTorch scaffold for step 1 is in `looped/`; its `README.md` explains the design in detail.

## The idea

Captured on 2026-11-21 from Jaden's chat with Juju.

- A regular transformer has N distinct layers, each run once. A looped transformer runs one shared block L times: about the same depth from about 1/L of the weights. Looping saves memory, not compute.
- Long-term goal: retrofit a much larger Qwen (around 27B) into a looped student of about 7B that fits fully in 12 GB of VRAM at Q4, then teach Jinference to run looped models.
- Recipe: keep the first and last few layers unique, collapse the middle into one shared block run 2-4 times, initialize it from the original layers (average them, or keep every Nth layer), give each loop its own LoRA (Relaxed Recursive Transformers), and distill from the teacher. For big models later: QLoRA on one 80 GB card and precomputed teacher top-k logits.
- Risks: the student may land well below the teacher on a Colab budget, and without engine work a looped model is just a slower small model.

## Step 1: the Qwen3-1.7B proof

`looped/` builds a looped Qwen3-1.7B (K = 4 unique layers at each end, a 10-layer shared block run twice, per-loop rank-64 LoRAs initialized from the SVD of each original layer's difference from the shared one, optional Inkling-style messages between passes) and distills it from the frozen original on FineWeb-Edu with an exact chunked full-distribution FP32 KL loss (`torch.compile`, shared BF16 outer weights, fused RMSNorm/addmm LoRA, `micro_batch = 4`, no gradient checkpointing, ~30–32 GB on a 40 GB A100, estimated 9–11k tok/s and ~29–34 units at 6.73 units/hour for the 150M-token default until measured). Completed runs write BF16 `weights.pt` (1.78 GiB) while mid-run/budget stops write full resumable `checkpoint.pt` (10.68 GiB), written to local disk and uploaded through the Drive API, each file counted as saved only once Drive's md5 matches. `looped/run.py` runs the whole thing headless under `colab exec` (or from the notebook): `--smoke`, `--crash-test` (2M tokens, a checkpoint every 2 minutes, for kill-and-resume checks) or a full run, with checkpoints uploaded in the background every 20 minutes and a `progress.json` every 5. `eval.py` compares teacher and student on held-out perplexity, MMLU and GSM8K. The question it answers: how much quality survives at 64% (L = 2) or 46% (L = 4) of the decoder weights?

## Engine follow-ups

Only worth starting if step 1 keeps most of the quality.

- **Looped models in Jinference.** Load one copy of the shared block's weights and run it L times; per-loop LoRA deltas either stay separate (small extra matvecs) or get merged into L full copies, which defeats the memory saving. The loop count becomes a runtime setting.
- **Per-loop KV cache.** Each pass of a shared layer needs its own keys and values, so a naive looped model has as many KV cache layers as the teacher. Mixture-of-Recursions-style sharing (pass 2 reusing pass 1's keys and values, as Inkling's `loop_share_cache` option does) would cut the cache by up to L times; it needs training with sharing on.
- **Loop self-speculation.** Draft with 1 loop, verify with all L. The draft is the same model with fewer passes, so there is no separate draft head to train or load, and the verifier is the full model, so greedy output stays exact.
- **Early exit.** Stop looping when the hidden state stops changing (or a small exit head is confident), spending fewer passes on easy tokens. This interacts with the per-loop cache: a skipped pass leaves no keys and values for later tokens to read.

## References

- Relaxed Recursive Transformers: https://arxiv.org/abs/2410.20672
- Inkling 2 Mini: https://thinkingmachines.ai/news/inkling-2-mini/, https://thinkingmachines.ai/model-card/inkling-2-mini/, https://vllm.ai/blog/2026-11-20-inkling2-mini
- Ouro / LoopLM: https://arxiv.org/abs/2510.25741
- Huginn (recurrent depth): https://arxiv.org/abs/2502.05171
- Mixture-of-Recursions: https://arxiv.org/abs/2507.10524
- How to Loop Your Transformer: https://arxiv.org/abs/2610.40325
