# Speculative launcher: draft, lookup and EAGLE-3 on Qwen3-14B

Measured Nov 13, 2026 on the RTX 5070 with `scripts/run.ps1` on main 93eca25's engine (binary built Nov 12). Qwen3-14B Q4_K_M target, greedy, 256 new tokens max, 4K context, lookup n-gram 5. Single runs, so treat differences under ~5% as noise. Prompts are in `scripts/prompts/` and end with `/no_think`.

## Results (decode tok/s)

| Setup | Essay (new text) | Document copy | Code rewrite |
|---|---:|---:|---:|
| Plain, no drafting | 61.4 | 60.8 | 59.5 |
| 0.6B draft, guesses 4 + lookup (`chat`) | **102.3** (46% accepted) | n/a | **184.9** (89%) |
| 0.6B draft, guesses 6 + lookup | 99.7 | n/a | n/a |
| 0.6B draft, guesses 8 + lookup (`copy`) | 82.5 | **217.5** (98%, 8.5 tokens/pass) | 149.1 |
| 0.6B draft, guesses 16 + lookup | n/a | 208.0 (15.0 tokens/pass) | n/a |
| 1.7B draft, guesses 4 + lookup | 91.0 | n/a | n/a |
| 1.7B draft, guesses 8 + lookup | 60.1 | 207.1 | 108.7 |
| EAGLE-3 head, guesses 16 + lookup (`eagle`) | n/a | 182.1 (98%, 13.4 tokens/pass) | 70.8 |

Recheck with the final launcher: `chat` essay 100.0, `copy` document 222.3.

## What this means

- The 0.6B draft beats the 1.7B on this card. The 1.7B accepts slightly more, but costs too much per guess.
- Shorter guesses win on new text (4), longer guesses win when the answer is copied from the prompt (8). Past 8, copying doesn't get faster even though more tokens are accepted per pass.
- In Jinference, EAGLE-3 is slower than the 0.6B draft both for copying (182 vs 217) and for code (71 vs 185). It stays available as the `eagle` mode, but isn't the default anywhere.
- The `lookup rounds` count stays at 0: plain lookup feeds the draft chain, and the confident lookup-only rounds need `--tree-draft`. That's a possible next lever for copy-heavy prompts.
- Qwen3 thinks before answering unless the prompt ends with `/no_think`. Without it, a copy prompt spends its tokens thinking and gets 45 tok/s.
## Copy mode update: lookup only, verify up to 32

Same document-copy prompt, 256 new tokens, lookup n-gram 5, no draft model, `--draft-max 32`. Every guess accepted (239/239), 15.94 tokens per pass, 16 passes.

| Engine build | Decode tok/s |
|---|---:|
| main 93eca25 | 219.5 |
| #26 mmq-fast-epilogue (16-token int8 mmq) | **435.8** |
| llama.cpp b12177, EAGLE-3 + ngram-mod, n-max 16 (Nov 13) | 391.4 |

Both Jinference builds printed identical output. On main each 16-token verify pass costs about 4.5 single-token passes. The #26 mmq makes verification cheap, which is where llama.cpp's advantage came from. Lookup-only also beats the 0.6B draft (217) and EAGLE-3 (182) when copying, so `copy` mode now uses it. The 0.6B chat path on #26: essay 106.5 tok/s.