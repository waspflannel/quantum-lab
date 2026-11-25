# Speculative decoding background

A small model guesses several tokens. The target checks their whole prefix together, keeps the accepted part, then supplies a correction or a bonus token. The draft never decides the final answer.

For greedy generation, a guess is accepted only when it is the target's highest scoring token. For sampling, acceptance uses the target probability divided by the draft probability. A rejection draws from the positive difference between the two distributions. Sampling directly from the target after a rejection would bias the answer. Both probabilities must include the actual temperature and filtering rules.

Prompt lookup copies a continuation from an earlier matching phrase. Its proposal is deterministic, so its draft distribution puts all probability on the copied token. The same rejection rule applies.

Longer drafts trade fewer target passes for wasted work. Recent acceptance can set the next length. Individual probability and cumulative probability cutoffs stop unlikely continuations early. These decisions change work, not verification.

Paged KV rollback hides rejected positions and overwrites them on the next pass. It must not evict committed pages. Streaming window eviction therefore needs separate snapshot handling before it can safely speculate.

A tree gives siblings the same position and lets each node attend only to its ancestors and the committed prefix. Accepting one path requires moving its KV rows into consecutive positions. A causal triangular mask is not a tree mask.

Lookahead decoding refines a window of guesses with parallel Jacobi steps. It saves short trajectories as possible continuations and verifies them alongside further refinement using separate attention branches. Ordinary prompt lookup is not lookahead decoding.

Speculation is most promising when the target is much slower than the draft. A second copy of the same small model is useful for checking the mechanics but is not a speedup claim for a CPU-offloaded 32B target.

## Reading

- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).
- [Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).
- [Lookahead Decoding authors' explanation](https://lmsys.org/blog/2023-11-21-lookahead-decoding/).
