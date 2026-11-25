# Roadmap

Direction only. Each step is planned with Jaden before it starts, and each
step is one branch and one PR.

Starting point (Nov 19, 2026): Qwen3-14B Q4_K_M on an RTX 5070 12 GB.
Plain decode is about 64 tok/s (llama.cpp b12177: 60.6-66.0). DSpark
speculative decoding gives about 143-150 tok/s on the essay prompt,
181-190 on HTML, and 455.7 on document copy.

1. **Hand reorganization by Jaden.** Jaden goes through the codebase
   himself and reorganizes it so he understands every part. Nothing else
   lands on main while this is in progress.
2. **Quality proof.** Show that DSpark output is byte-identical to plain
   decode, and measure KL divergence against the full-precision model next
   to llama.cpp on the same quant.
3. **Tree drafts and adaptive draft length.** Verify several candidate
   continuations in one pass and size each draft to how confident the head
   is. Target: 200+ tok/s on a single chat stream.
4. **FP8 KV cache and prefix caching.** Halve KV memory and reuse the KV of
   a shared prompt prefix instead of recomputing it.
5. **Our own draft head.** Train a DSpark-style head on Google Colab, matched
   to our quant and kernels, under a credit cap Jaden sets. Goal: higher
   acceptance than the public heads.
6. **Persistent decode kernel.** Run the whole forward pass as one kernel
   launch that stays resident on the GPU, removing per-layer launch cost.
7. **Qwen3-32B on 12 GB.** Stream weights from system RAM over PCIe and hide
   the transfer behind speculative decoding, so each weight pass yields
   several tokens.
8. **FP4 weights experiment.** Try NVFP4/MXFP4 on Blackwell's FP4 tensor
   cores and measure speed against quality loss.
9. **Bench repo and write-up.** One command that reproduces every number,
   Nsight Compute roofline and bandwidth traces, and the story from a naive
   baseline to 150+ tok/s.
