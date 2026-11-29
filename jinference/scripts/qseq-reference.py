import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "qseq"))
from qseq import Circuit, QSeqTokenizer, angle_count


def numerics(*args, check=True):
    return subprocess.run([root / "target/release/numerics", *map(str, args)],
                          capture_output=True, encoding="utf-8", check=check)


def text_decode(model, sidecar, prompt):
    return json.loads(numerics("qseq-text", model, sidecar, 5070, 8, prompt).stdout)


def tokenizer_parity(model, sidecar, tokenizer, directory):
    for text in ("", " abcdefghijklmnopqrstuvwxyz\n',.", "MiXeD", "A\r\nB\rC\n", "e\u0301\U0001f600"):
        reply = text_decode(model, sidecar, text)
        assert reply["prompt_ids"] == tokenizer.encode(text)
        assert reply["outcome"]["kind"] == "complete"
        assert reply["continuation"] == tokenizer.decode([s["id"] for s in reply["scores"]["generated"]])
    for invalid in (-1, 32):
        try:
            tokenizer.decode([invalid])
        except ValueError:
            continue
        raise AssertionError(f"decoded {invalid}")
    probe = directory / "width probe.qseq"
    Circuit(3, 4, 0, torch.empty(0)).save(probe)
    rejected = numerics("qseq-text", probe, sidecar, 0, 0, "", check=False)
    assert rejected.returncode and "tokenizer width" in rejected.stderr
    Circuit(3, 5, 0, torch.empty(0)).save(probe)
    reply = text_decode(probe, sidecar, " a")
    assert reply["outcome"] == dict(kind="impossible_prompt", index=1, id=tokenizer.encode("a")[0])
    assert [s["id"] for s in reply["scores"]["prompt"]] == tokenizer.encode(" ")
    print("tokenizer parity, width rejection, invalid IDs and impossible prefix passed")


@torch.no_grad()
def compare(model, path, name, ids, worst):
    operation = f"decode:5070:8:{','.join(map(str, ids))}:{path}"
    reply = numerics("qstate", model.n_m, model.n_v, "zero", operation).stdout
    transcript = reply.removeprefix(operation + " complete ").strip()
    fields = dict(re.findall(r"(\w+)=([^ ]*)", transcript))
    def tokens(key):
        return [entry.split("/") for entry in fields[key].split(",") if entry]
    prompt, generated = tokens("prompt"), tokens("generated")
    assert [int(entry[0]) for entry in prompt] == ids and len(generated) == 8
    sequence = ids + [int(entry[0]) for entry in generated]
    logs = model(torch.tensor([sequence], device="cuda"))[0].tolist()
    for pos, ((token, probability, log_p), predicted) in enumerate(zip(prompt + generated, logs)):
        for metric, delta, limit in (("probability", abs(math.exp(predicted)-float(probability)), 1e-5),
                                     ("token log", abs(predicted-float(log_p)), 1e-4)):
            assert delta <= limit, (name, pos, token, metric, delta)
            worst[metric] = max(worst[metric], (delta, f"{name} position {pos} ID {token}"))
    for segment, scores in (("prompt", logs[:len(ids)]), ("generated", logs[len(ids):])):
        delta = abs(sum(scores) - float(fields[segment + "_log"]))
        assert delta <= len(scores)*1e-4, (name, segment, delta)
        worst["sequence log"] = max(worst["sequence log"], (delta, f"{name} {segment} length {len(scores)}"))
    return generated, logs


def main():
    directory = Path(sys.argv[1]).resolve()
    model_path, sidecar = directory / "model.qseq", directory / "tokenizer.json"
    tokenizer = QSeqTokenizer.load(sidecar)
    held = (root / "qseq/sonnets.txt").read_text(encoding="utf-8").split("\n\n")[8][:16]
    worst = {m: (-1, "") for m in ("probability", "token log", "sequence log")}
    with tempfile.TemporaryDirectory(prefix="qseq parity ") as temp:
        temp = Path(temp)
        tokenizer_parity(model_path, sidecar, tokenizer, temp)
        model = Circuit.load(model_path).cuda()
        for label, ids in (("held-out", tokenizer.encode(held)), ("repeat", tokenizer.encode("aaaaaaaa")),
                           ("all IDs", list(range(32)))):
            generated, logs = compare(model, model_path, label, ids, worst)
            if label == "held-out":
                reply = text_decode(model_path, sidecar, held)
                scores = reply["scores"]
                assert reply["prompt_ids"] == ids
                assert [s["id"] for s in scores["generated"]] == [int(s[0]) for s in generated]
                assert all(abs(log-s["log_probability"]) <= 1e-4
                           for log, s in zip(logs, scores["prompt"] + scores["generated"]))
                print("held-out", repr(held), "continuation", repr(reply["continuation"]))
        for metric, (error, where) in worst.items():
            print(f"export {metric}: {error:.10g} ({where})")
        distinct = temp / "distinct angles.qseq"
        for layout in ("brickwall_xyz_rzz", "bipartite_xyz_rzz_ry"):
            angles = torch.linspace(-1.7, 2.1, angle_count(8, 3, layout, 3))
            Circuit(3, 5, 3, angles, layout).save(distinct)
            compare(Circuit.load(distinct).cuda(), distinct, layout, list(range(32)), worst)
    for metric, (error, where) in worst.items():
        print(f"{metric}: {error:.10g} ({where})")


if __name__ == "__main__":
    main()
