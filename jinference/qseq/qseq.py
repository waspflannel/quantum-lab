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


BRICK = "brickwall_xyz_rzz"
MIXER = "bipartite_xyz_rzz_ry"


def angle_count(n, depth, layout=BRICK, n_m=0):
    if layout == MIXER:
        v = n - n_m
        return angle_count(v, depth) + depth*(3*n_m + n_m*v + v)
    if layout != BRICK:
        raise ValueError("unknown circuit layout")
    return 3*n*depth + ((depth+1)//2)*(n//2) + (depth//2)*(max(n-1, 0)//2)


class Circuit(torch.nn.Module):
    def __init__(self, n_m, n_v, depth, angles, layout=BRICK):
        super().__init__()
        self.n_m, self.n_v, self.depth = n_m, n_v, depth
        self.layout = layout
        if angles.shape != (angle_count(n_m+n_v, depth, layout, n_m),):
            raise ValueError("wrong angle count")
        self.angles = torch.nn.Parameter(angles)

        if layout == MIXER:
            basis = torch.arange(1 << (n_m+n_v), device=angles.device)
            for parity in range(2):
                pairs = [(q, q+1) for q in range(n_m+parity, n_m+n_v-1, 2)]
                pairs += [(m, q) for m in range(n_m) for q in range(n_m, n_m+n_v)]
                signs = [1 - 2*(((basis >> a) ^ (basis >> b)) & 1) for a, b in pairs]
                table = torch.stack(signs) if signs else basis.new_empty((0, basis.numel()))
                self.register_buffer(f"signs_{parity}", table.double(), persistent=False)

    def diagonal_phases(self, angles=None, first_layer=0):
        if angles is None:
            angles = self.angles
        phases = []
        if self.layout == MIXER:
            n = self.n_m + self.n_v
            for layer in range(first_layer, self.depth):
                start = angle_count(n, layer, self.layout, self.n_m) + 3*n
                signs = getattr(self, f"signs_{layer % 2}")
                half = angles[start:start+len(signs)].double() * -0.5
                phase = half @ signs
                phases.append(torch.complex(phase.cos(), phase.sin()).to(torch.complex64))
        return phases

    def apply_gates(self, state, cosine, sine, phases=None, first_layer=0, end_layer=None):
        n = self.n_m + self.n_v
        batch = state.shape[0]
        index = angle_count(n, first_layer, self.layout, self.n_m)
        if phases is None:
            phases = self.diagonal_phases(first_layer=first_layer)
        for layer in range(first_layer, self.depth if end_layer is None else end_layer):
            for q in range(n):
                low, high = state.reshape(batch, -1, 2, 1 << q).unbind(2)
                c, s = cosine[index], sine[index]
                low, high = c*low - 1j*s*high, c*high - 1j*s*low
                c, s = cosine[index+1], sine[index+1]
                low, high = c*low - s*high, s*low + c*high
                phase = torch.complex(cosine[index+2], sine[index+2])
                state = torch.stack((low*phase.conj(), high*phase), dim=2)
                index += 3
            if self.layout == MIXER:
                state = state.reshape(batch, -1) * phases[layer-first_layer]
                index += getattr(self, f"signs_{layer % 2}").shape[0]
                for q in range(self.n_m, n):
                    low, high = state.reshape(batch, -1, 2, 1 << q).unbind(2)
                    c, s = cosine[index], sine[index]
                    state = torch.stack((c*low - s*high, s*low + c*high), dim=2)
                    index += 1
                continue
            for q in range(layer % 2, n-1, 2):
                phase = torch.complex(cosine[index], sine[index])
                factors = torch.stack((phase.conj(), phase, phase, phase.conj()))
                state = state.reshape(batch, -1, 4, 1 << q) * factors[:, None]
                index += 1
        return state.reshape(batch, 1 << self.n_v, 1 << self.n_m)

    def forward(self, ids):
        return self.score_angles(ids, self.angles)

    def score_angles(self, ids, angles, prefix=None, first_layer=0):
        batch, length = ids.shape
        state = self.angles.new_zeros((batch, 1 << self.n_v, 1 << self.n_m),
                                      dtype=torch.complex64)
        state[:, 0, 0] = 1
        rows = torch.arange(batch, device=ids.device)
        half = angles.double() / 2
        cosine, sine = half.cos().float(), half.sin().float()
        phases = self.diagonal_phases(angles, first_layer)
        scores = []
        for position in range(length):
            if prefix is not None:
                state = prefix * state[:, :1]
            state = self.apply_gates(state, cosine, sine, phases, first_layer)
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
        header = json.dumps(dict(version=1, layout=self.layout, n_m=self.n_m,
                                 n_v=self.n_v, depth=self.depth)).encode()
        angles = self.angles.detach().cpu().numpy().astype("<f4")
        Path(path).write_bytes(b"QSEQ" + struct.pack("<I", len(header)) + header + angles.tobytes())

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        magic, size = struct.unpack_from("<4sI", data)
        header = json.loads(data[8:8+size].decode())
        if (magic != b"QSEQ" or set(header) != {"version", "layout", "n_m", "n_v", "depth"}
                or header["version"] != 1 or header["layout"] not in (BRICK, MIXER)):
            raise ValueError("invalid QSEQ header")
        angles = np.frombuffer(data[8+size:], dtype="<f4").copy()
        if not np.isfinite(angles).all():
            raise ValueError("nonfinite angle")
        return cls(header["n_m"], header["n_v"], header["depth"], torch.from_numpy(angles), header["layout"])

class WarmMixer(torch.nn.Module):
    def __init__(self, token, n_m, seed):
        super().__init__()
        n_v, depth = token.n_v, token.depth
        n = n_m + n_v
        self.first_layer = depth - 3
        self.n_m = n_m
        angles = token.angles.new_zeros(angle_count(n, depth, MIXER, n_m))
        token_indices, memory_indices = [], []
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for layer in range(depth):
                src = angle_count(n_v, layer)
                src_end = angle_count(n_v, layer+1)
                dst = angle_count(n, layer, MIXER, n_m)
                dst_end = angle_count(n, layer+1, MIXER, n_m)
                copied = dst + 3*n_m
                copied_end = copied + src_end - src
                angles[copied:copied_end] = token.angles[src:src_end]
                if layer >= self.first_layer:
                    angles[dst:copied].view(n_m, 3)[:, :2] = .05*torch.randn(n_m, 2, generator=generator)
                    token_indices.extend(range(copied, copied_end))
                    memory_indices.extend(range(dst, copied))
                    memory_indices.extend(range(copied_end, dst_end))
            state = angles.new_zeros((1, 1 << n_v, 1), dtype=torch.complex64)
            state[:, 0] = 1
            half = token.angles.double()/2
            prefix = token.apply_gates(state, half.cos().float(), half.sin().float(), end_layer=self.first_layer)
        self.register_buffer("prefix", prefix)
        self.circuit = Circuit(n_m, n_v, depth, angles, MIXER).to(angles.device)
        self.circuit.angles.requires_grad_(False)
        self.register_buffer("indices", torch.tensor(token_indices + memory_indices, device=angles.device))
        self.token_angles = torch.nn.Parameter(angles[token_indices])
        self.memory_angles = torch.nn.Parameter(angles[memory_indices])

    def packed(self):
        return self.circuit.angles.index_copy(0, self.indices, torch.cat((self.token_angles, self.memory_angles)))

    def forward(self, ids):
        return self.circuit.score_angles(ids, self.packed(), self.prefix, self.first_layer)

    def export_model(self):
        return Circuit(self.n_m, self.circuit.n_v, self.circuit.depth, self.packed().detach(), MIXER)
