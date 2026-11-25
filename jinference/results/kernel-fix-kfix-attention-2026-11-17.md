# Kernel fix 1/5: attention — 2026-11-17

Qwen3-14B Q4_K_M, RTX 5070 12 GB, context 8192, Q8_0 K/V, temperature 0, 40/40 layers on GPU. Base is `origin/main` 5a74254. Fix #1 of `results/kernel-profile-2026-11-17.md`.

## What the time was

nsys on plain decode (positions 68–218, one split) showed the attention kernel at **~5.4 µs per 32-key tile plus ~8 µs fixed**, independent of width. Throwaway probes then isolated the cost:

| Probe (plain decode, µs per launch at 3 / 7 tiles) | 3 tiles | 7 tiles | per tile |
| --- | --- | --- | --- |
| base | 23.7 | 45.1 | 5.35 |
| no staging (compute + barriers only) | 16.3 | 21.3 | 1.25 |
| every key read from page 0 (wrong data, timing only) | 16.4 | 24.9 | 2.1 |
| vectorized Q8 staging, conflict-free V, register prefetch of next tile | 22.4 | 41.6 | 4.8 |
| + L2 prefetch of the split's rows | 19.1 | 33.9 | 3.7 |
| + eight warps per block | 16.8 | 27.6 | 2.7 |

Padding was not the cost: MMA work per tile is ~1.25 µs even with 11 of 16 rows padded. The cost was **K/V latency**. Every 16-key KV page is a separate allocation, so each tile paid a full miss. On top of that, staging ran with one warp per scheduler and nothing hid its latency. A one-tile register prefetch barely helped (≈3%, for +60 registers), so it was dropped.

The DSpark draft ran its seven block rows as seven one-token lanes over the same cache, so each (head, split) launched seven blocks, each staging identical K/V.

## Change

- K and V are staged with vectorized Q8_0 loads (one scale per eight values, byte-pair code loads) into the same `[key][dim]` layout. The old V transpose had a 16-way bank conflict. PV B fragments now come from `ldmatrix.trans`. Staged f16 values and MMA fragments are the same bits as before.
- At block start the split's K and V rows are prefetched into L2 together, so the page misses overlap.
- Eight warps per block: verify widths up to 8 (the whole DSpark histogram) share one staged tile in one block instead of two.
- `whole_pass`: a DSpark block runs as one 7-token pass in which every row sits at the block's last position. Each token keeps its own tile at the same MMA row positions, so it computes exactly as the old one-token lane did. DSpark's per-row lane tables and positions are deleted.
- The int8 epilogue reads its row before the first store.

Unchanged: split boundaries, 32-key tiles, per-row softmax order, MMA accumulation order, merge.

## Kernel time (nsys, DSpark essay, whole run)

| | base ms | after ms |
| --- | --- | --- |
| target attention | 1156.7 | 711.5 (−38%) |
| draft attention | 256.5 | 96.7 (−62%) |
| merge_attention (credited) | 46.1 | 45.1 |

## End-to-end (interleaved, 3 pairs each, order alternated per round)

| Workload | base tok/s | after tok/s | median change |
| --- | --- | --- | --- |
| DSpark chat essay | 132.4 / 132.4 / 132.8 | 139.7 / 139.6 / 140.0 | 132.4 → 139.7 (+5.5%) |
| DSpark chat HTML | 162.6 / 162.4 / 162.4 | 169.2 / 167.9 / 169.2 | 162.4 → 169.2 (+4.2%) |
| plain essay | 61.2 / 61.5 / 61.5 | 64.3 / 64.5 / 64.4 | 61.5 → 64.4 (+4.7%) |
| copy (document-copy.txt) | 421.8 / 422.4 / 422.1 | 448.5 / 448.9 / 449.0 | 422.1 → 448.9 (+6.3%) |

Prompt throughput did not regress (copy prompt, 3205 tokens: 2034 → 2089 tok/s).

## Byte-identical

All 24 A/B outputs (6 per workload) match the base binary byte-for-byte. Acceptance is unchanged (essay 1084/1968 over 564 passes, HTML 1680/3050 over 617, copy 3008/3617 over 150). Candidate DSpark essay equals candidate plain essay, and candidate DSpark HTML equals candidate plain HTML. The final binary run through `scripts/run.ps1 chat` on the essay matches base (139.9 tok/s).
