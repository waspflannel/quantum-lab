# Component 7: Speculative decoding

**Status:** Replaced by DSpark (see `docs/DESIGN.md`). Only n-gram lookup survives from this component, inside DSpark rounds and as copy mode: the draft model, adaptive length, cumulative-probability stopping, tree drafts, lookup rounds and lookahead were removed in PR #75 (`results/rfix-retire-modes-2026-11-17.md`). The sections below are the original plan.

Background: [speculative decoding wiki](../speculative-decoding/WIKI.md). Results and exact Windows commands: [Component 7 results](../../results/comp-07-speculative-decoding-2026-11-10.md).
**Depends on:** Component 6.

Every drafted token is verified by 32B. Greedy output must equal non-speculative output; use rejection sampling for non-greedy decoding. Add each method to the previous best and record results even when slower. No trained heads are required.

## Speculative decoding with a draft model

**Tag:** Lossless

### What it is
Qwen3-0.6B quickly guesses the next K tokens; 32B checks all K in one forward pass and keeps the longest correct prefix plus one token of its own.

### Why it matters
One slow 32B pass can yield several tokens. Because every token is verified, output is identical to running 32B alone.

### How it works
Run both models in one process, draft fully on GPU, batched verify over K positions, roll back KV for rejected tokens; rejection sampling for non-greedy.

### Reference (learn from and check against)
Papers first; vLLM and SGLang speculative decoding; llama.cpp `llama-speculative` / `-md` for single-user speed.

**Reading:** Leviathan et al. 2023, *Fast Inference from Transformers via Speculative Decoding*; Chen et al. 2023, *Accelerating LLM Decoding with Speculative Sampling*.

### Check against reference
Lossless: greedy output identical to non-speculative; acceptance and tok/s vs llama.cpp with the same draft. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s, acceptance rate, mean tokens per pass, VRAM; 0.6B vs 1.7B draft.

### Done when
Recorded for both drafts.

## Draft tuning

**Tag:** Lossless

### What it is
Tunes draft length (max/min K) and a per-token probability cutoff for the draft.

### Why it matters
Too long wastes work on rejected tokens; too short leaves speed on the table.

### How it works
Grid over K in {4, 8, 16} and cutoff in {0.5, 0.75, 0.9}.

### Reference (learn from and check against)
llama.cpp speculative parameters (draft n-max/n-min/p-min) and vLLM `num_speculative_tokens`.

**Reading:** Same as the draft-model subsection.

### Check against reference
Output still identical to non-speculative; best tok/s vs llama.cpp's best tuned settings. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s, acceptance per setting.

### Done when
Best settings chosen.

## N-gram / prompt lookup

**Tag:** Lossless

### What it is
Drafts tokens by copying text already in the context when the last few tokens match an earlier spot.

### Why it matters
Free speedup on code editing, summaries and quoting; uses no VRAM and no draft model.

### How it works
Index n-grams of the context; on match, propose the following tokens; verify with 32B.

### Reference (learn from and check against)
Prompt lookup decoding (apoorvumang/prompt-lookup-decoding); HF transformers `prompt_lookup_num_tokens`; llama.cpp n-gram speculative types.

**Reading:** Saxena 2023, prompt-lookup-decoding README; Yang et al. 2023, *Inference with Reference: Lossless Acceleration of LLMs* (LLMA).

### Check against reference
Output identical to non-speculative; per-category tok/s vs llama.cpp n-gram mode. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s, acceptance per prompt category, with and without the draft model.

### Done when
Per-category table.

## Adaptive draft length

**Tag:** Lossless

### What it is
Sets the next draft length from a moving average of recent acceptance.

### Why it matters
Text alternates between easy and hard stretches; a fixed K is a compromise.

### How it works
EMA of accepted tokens per pass; next K = clamp(f(EMA), min, max).

### Reference (learn from and check against)
Papers on adaptive draft length.

**Reading:** Huang et al. 2024, *SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths*.

### Check against reference
Output identical to non-speculative; tok/s vs the best static draft-tuning setting. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s vs the best static draft-tuning setting, per category.

### Done when
Table recorded.

## Confidence-based draft stopping

**Tag:** Lossless

### What it is
Stops drafting when the draft's cumulative probability or entropy crosses a threshold.

### Why it matters
Low-confidence drafts are usually rejected. This only decides how much to draft; every token is still verified.

### How it works
Track cumulative log-probability while drafting; stop at threshold.

### Reference (learn from and check against)
llama.cpp's draft `p-min` cutoff as the simple baseline; SpecDec++ and EAGLE-2 (confidence-guided drafting) as research references.

**Reading:** Huang et al. 2024, SpecDec++; Li et al. 2024, *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees*.

### Check against reference
Output identical to non-speculative; tok/s and acceptance vs static tuning and adaptive length. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Threshold sweep: acceptance, gen tok/s vs static tuning and adaptive length.

### Done when
Sweep recorded.

## Tree drafts (EAGLE-style)

**Tag:** Lossless; trained EAGLE heads are outside scope

### What it is
Drafts a small tree of alternatives (e.g. top-2 at the first 2 positions) and verifies the whole tree in one pass.

### Why it matters
If the first guess at a branch is wrong, a sibling may be right, so more tokens are accepted per slow pass.

### How it works
Build the tree from the 0.6B draft, flatten it, verify with a tree attention mask, accept the longest valid path, fix up the KV cache. Trained EAGLE heads would draft better but need training.

### Reference (learn from and check against)
Official EAGLE code (SafeAILab/EAGLE, covers EAGLE-1/2/3); SpecInfer for tree verification.

**Reading:** Li et al. 2024, *EAGLE*; EAGLE-2; EAGLE-3 (2025); Miao et al. 2023, *SpecInfer* (token tree verification).

### Check against reference
Output identical to non-speculative; mean tokens per pass vs linear drafts. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Mean tokens per pass, gen tok/s, VRAM vs confidence-based stopping.

### Done when
Tree vs linear recorded, even if slower.

## Lookahead decoding

**Tag:** Lossless

### What it is
The target model guesses future tokens itself using Jacobi iteration, collects n-grams from those guesses, and verifies candidates, all in the same pass.

### Why it matters
Speculation without any draft model.

### How it works
Maintain a lookahead window and n-gram pool; each step runs lookahead and verification branches together with a custom mask.

### Reference (learn from and check against)
Official Lookahead Decoding code (hao-ai-lab/LookaheadDecoding).

**Reading:** Fu et al. 2024, *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding*.

### Check against reference
Output identical to non-speculative; tokens per pass vs draft-model speculation and n-gram lookup. Speed is judged against llama.cpp on Jaden's PC.

### Measure
Gen tok/s, tokens per pass vs draft-model speculation and n-gram lookup.

### Done when
Recorded.

## Implementation decisions (2026-11-10)

All seven methods are opt-in, with their measured 0.6B results and limitations in the [results](../../results/comp-07-speculative-decoding-2026-11-10.md). No 1.7B or 32B file was available; those done-when measurement gates remain pending.

- Linear model proposals run on GPU and the target verifies the pending token plus K candidates in a single batched layer pass. Packed arithmetic avoids prefill's additional F16 rounding. Host head scoring and filtered rejection sampling preserve the target decision rule; stale paged-KV suffixes are hidden by rewinding positions.
- CLI tuning exposes min/max length and per-token probability cutoff. An acceptance EMA chooses adaptive length. Cumulative log-probability stopping includes each draw before deciding to stop, so confidence filtering does not bias the proposal distribution.
- Prompt lookup incrementally indexes n-grams and copies the latest matching continuation. It can stand alone or precede model drafting as a fallback. Copied proposals use deterministic point-mass rejection sampling.
- Trees use top-two alternatives at two depths with a real ancestor mask and logical-depth RoPE on CPU and GPU. Target categorical draws select the matching path; the selected KV rows are compacted through host scratch. No trained heads or claimed EAGLE reproduction.
- Lookahead uses a small Jacobi window and a latest-4-gram pool, with isolated verification and refinement branches in one masked pass. It is a simple variant, not the official multi-level implementation. Extra target work and host compaction made it slower in the available runs.
- Kept tree and lookahead as experiments despite slower 0.6B results: no evidence supports extrapolating that loss to a CPU-offloaded 32B target. No requested technique is omitted. Skipped optimized device sampling/compaction and trained heads; the former need real-target profiling, the latter are outside scope.
- StreamingLLM eviction cannot safely roll back overwritten committed pages and is incompatible with speculation in this version. Full paged KV, all three existing cache formats and prompt snapshots remain available. Draft request-length cache reservation occurs before target VRAM placement.

The recorded checks are formatter, check, release build, clippy and manual model runs. No automated tests were added or run. Text equality on two prompts is not a universal token-ID/logit or non-greedy statistical certification. The project implementation is complete; larger-model, quality and matched llama.cpp speculative measurements remain open.
