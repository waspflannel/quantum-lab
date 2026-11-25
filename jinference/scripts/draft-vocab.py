"""Writes src/model/draft_vocab.txt: Qwen3 token ids ranked by how often Qwen3-14B produces them.

The DSpark head drafts from the first --draft-vocab ids of this list (see `pruned_vocab`
in src/model/draft_head.rs), so the ranking only needs to be roughly right; the target still
verifies against its full vocabulary.

Source: the assistant turns of Rano23/qwen3-14b-perfectblend-regen (Qwen3-14B's own regenerated
replies to open-perfectblend, the data DeepSeek trained both heads on). The 5.7 GB file is sampled
with HTTP range reads spread evenly across it; partial lines at the range edges are dropped.

    python -m pip install tokenizers
    python scripts/draft-vocab.py
"""

import collections
import json
import pathlib
import urllib.request

from tokenizers import Tokenizer

DATASET = (
    "https://huggingface.co/datasets/Rano23/qwen3-14b-perfectblend-regen/resolve/main/"
    "generated_sequences/qwen3_14b/perfectblend_train_regen.jsonl"
)
TOKENIZER = "https://huggingface.co/Qwen/Qwen3-14B/resolve/main/tokenizer.json"
FILE_BYTES = 5_686_002_824
RANGES = 24
RANGE_BYTES = 16_000_000
LISTED = 65_536
OUTPUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "model" / "draft_vocab.txt"


def fetch(url, start=None, length=None):
    request = urllib.request.Request(url)
    if start is not None:
        request.add_header("Range", f"bytes={start}-{start + length - 1}")
    with urllib.request.urlopen(request) as response:
        return response.read()


def sampled_replies():
    """Assistant replies from the complete lines of each evenly spaced byte range."""
    step = FILE_BYTES // RANGES
    for index in range(RANGES):
        lines = fetch(DATASET, index * step, RANGE_BYTES).split(b"\n")[1:-1]
        for line in lines:
            record = json.loads(line)
            for turn in record["conversations"]:
                if turn["role"] == "assistant":
                    yield turn["content"]


def main():
    tokenizer = Tokenizer.from_str(fetch(TOKENIZER).decode())
    counts = collections.Counter()
    replies = list(sampled_replies())
    for encoding in tokenizer.encode_batch(replies, add_special_tokens=False):
        counts.update(encoding.ids)
    added_start = min(tokenizer.get_added_tokens_decoder())
    ordinary = [token for token in counts if token < added_start]
    ranked = sorted(ordinary, key=lambda token: (-counts[token], token))[:LISTED]
    OUTPUT.write_text("".join(f"{token}\n" for token in ranked))
    total = sum(counts.values())
    print(f"{len(replies)} replies, {total} tokens, {len(counts)} distinct ids")
    for kept in (8192, 16384, 32768, 65536):
        covered = sum(counts[token] for token in ranked[:kept])
        print(f"top {kept}: {covered / total:.4%} of sampled tokens")


if __name__ == "__main__":
    main()
