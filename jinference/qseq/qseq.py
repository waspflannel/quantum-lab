import json
import struct
from pathlib import Path

import numpy as np
import torch


class QSeqTokenizer:
    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tokens = data["tokens"]
        if (type(data["version"]) is not int or data["version"] != 1
                or data["kind"] != "qseq_char" or type(data["n_v"]) is not int
                or data["n_v"] != 5 or not isinstance(tokens, list) or len(tokens) != 32
                or tokens[-1] != "<unk>" or len(set(tokens)) != 32
                or any(not isinstance(c, str) or len(c) != 1 or 0xd800 <= ord(c) <= 0xdfff
                       for c in tokens[:-1])):
            raise ValueError("invalid Q-Seq v1 tokenizer")
        return cls(tokens)

    def __init__(self, tokens):
        self.ids = {c: i for i, c in enumerate(tokens[:-1])}
        self.characters = tokens[:-1] + ["\ufffd"]

    def encode(self, text):
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return [self.ids.get(c.lower() if "A" <= c <= "Z" else c, 31) for c in text]

    def decode(self, ids):
        if any(i < 0 or i >= len(self.characters) for i in ids):
            raise ValueError("token ID outside vocabulary")
        return "".join(self.characters[i] for i in ids)


def angle_count(n, depth):
    return 3*n*depth + ((depth+1)//2)*(n//2) + (depth//2)*(max(n-1, 0)//2)


class Circuit(torch.nn.Module):
    def __init__(self, n_m, n_v, depth, angles):
        super().__init__()
        self.n_m, self.n_v, self.depth = n_m, n_v, depth
        if angles.shape != (angle_count(n_m+n_v, depth),):
            raise ValueError("wrong angle count")
        self.angles = torch.nn.Parameter(angles)

    def apply_gates(self, state, cosine, sine):
        n = self.n_m + self.n_v
        batch = state.shape[0]
        index = 0
        for layer in range(self.depth):
            for q in range(n):
                low, high = state.reshape(batch, -1, 2, 1 << q).unbind(2)
                c, s = cosine[index], sine[index]
                low, high = c*low - 1j*s*high, c*high - 1j*s*low
                c, s = cosine[index+1], sine[index+1]
                low, high = c*low - s*high, s*low + c*high
                phase = torch.complex(cosine[index+2], sine[index+2])
                state = torch.stack((low*phase.conj(), high*phase), dim=2)
                index += 3
            for q in range(layer % 2, n-1, 2):
                phase = torch.complex(cosine[index], sine[index])
                phases = torch.stack((phase.conj(), phase, phase, phase.conj()))
                state = state.reshape(batch, -1, 4, 1 << q) * phases[:, None]
                index += 1
        return state.reshape(batch, 1 << self.n_v, 1 << self.n_m)

    def forward(self, ids):
        batch, length = ids.shape
        state = self.angles.new_zeros((batch, 1 << self.n_v, 1 << self.n_m),
                                      dtype=torch.complex64)
        state[:, 0, 0] = 1
        rows = torch.arange(batch, device=ids.device)
        half = self.angles.double() / 2
        cosine, sine = half.cos().float(), half.sin().float()
        scores = []
        for position in range(length):
            state = self.apply_gates(state, cosine, sine)
            weights = (state.real.double().square() + state.imag.double().square()).sum(-1)
            observed = ids[:, position]
            chosen = weights[rows, observed]
            if (chosen == 0).any():
                row = (chosen == 0).nonzero()[0].item()
                raise ValueError(f"impossible window {row} {ids[row].tolist()} at {position}")
            scores.append(chosen.log() - weights.sum(1).log())
            memory = state[rows, observed] * chosen.rsqrt().float()[:, None]
            state = torch.nn.functional.pad(memory[:, None, :], (0, 0, 0, (1 << self.n_v)-1))
        return torch.stack(scores, dim=1) if scores else self.angles.new_empty((batch, 0), dtype=torch.float64)

    def save(self, path):
        header = json.dumps(dict(version=1, layout="brickwall_xyz_rzz", n_m=self.n_m,
                                 n_v=self.n_v, depth=self.depth)).encode()
        angles = self.angles.detach().cpu().numpy().astype("<f4")
        Path(path).write_bytes(b"QSEQ" + struct.pack("<I", len(header)) + header + angles.tobytes())

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        magic, size = struct.unpack_from("<4sI", data)
        header = json.loads(data[8:8+size].decode())
        if (magic != b"QSEQ" or set(header) != {"version", "layout", "n_m", "n_v", "depth"}
                or header["version"] != 1 or header["layout"] != "brickwall_xyz_rzz"):
            raise ValueError("invalid QSEQ header")
        angles = np.frombuffer(data[8+size:], dtype="<f4").copy()
        if not np.isfinite(angles).all():
            raise ValueError("nonfinite angle")
        return cls(header["n_m"], header["n_v"], header["depth"], torch.from_numpy(angles))
