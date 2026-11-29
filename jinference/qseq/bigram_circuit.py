import numpy as np
import torch

from qseq import Circuit, MIXER


def tree_angles(masses):
    levels = []
    for depth in range(5):
        children = masses.reshape(-1, 2**depth, 2, 16 >> depth).sum(-1)
        levels.append(2 * np.arctan2(np.sqrt(children[:, :, 1]), np.sqrt(children[:, :, 0])))
    return np.concatenate(levels, axis=1)


def tree_gates(angles):
    gates = []
    for depth in range(5):
        target = 4 - depth
        prefixes = 2**depth
        values = angles[:, prefixes-1:2*prefixes-1].T.flatten()
        controls = list(range(5, 10)) if len(angles) == 32 else []
        controls += list(range(target + 1, 5))
        for step in range(len(values)):
            gray = step ^ (step >> 1)
            signs = [(-1)**((gray & index).bit_count()) for index in range(len(values))]
            gates.append(('ry', target, np.dot(values, signs) / len(values)))
            if controls:
                successor = (step + 1) % len(values)
                flip = gray ^ successor ^ (successor >> 1)
                gates.append(('cx', controls[flip.bit_length()-1], target))
    return gates


def inverse(gates):
    return [(op, q, -arg if op == 'ry' else arg) for op, q, arg in reversed(gates)]


def compile_model(preparation, rows):
    swap = []
    for m in range(5):
        swap.extend([('cx', m, m+5), ('cx', m+5, m), ('cx', m, m+5)])
    layers = [np.zeros(62)]

    def cross(control, target):
        layer = layers[-1]
        layer[3*target+1] -= np.pi/2
        layer[3*target+2] = layer[3*control+2] = np.pi/2
        memory, token = sorted((control, target))
        layer[32 + 5*memory + token-5] = -np.pi/2
        layers.append(np.zeros(62))
        layers[-1][3*target+1] = np.pi/2

    for op, q, arg in preparation + swap + tree_gates(rows) + inverse(preparation):
        if op == 'ry':
            layers[-1][3*q+1] += arg
        elif max(q, arg) >= 5:
            cross(q, arg)
        else:
            for _ in range(2):
                cross(q, 5)
                cross(5, arg)
    return Circuit(5, 5, len(layers), torch.from_numpy(np.concatenate(layers)), MIXER)


def apply_tree(gates, memory):
    state = memory.copy()
    indices = np.arange(32)
    for op, q, arg in gates:
        if op == 'cx':
            state = state[:, indices ^ (((indices >> q) & 1) << arg)]
        else:
            low = indices[(indices & (1 << q)) == 0]
            high = low + (1 << q)
            c, s = np.cos(arg/2), np.sin(arg/2)
            a, b = state[:, low], state[:, high]
            state[:, low], state[:, high] = c*a - s*b, s*a + c*b
    return state


def apply_layers(model, memories, dtype):
    state = np.zeros((1024, len(memories)), dtype=dtype)
    state[:32] = memories.T
    basis = np.arange(1024)
    for layer in model.angles.detach().numpy().reshape(-1, 62):
        for slot in np.flatnonzero(layer):
            half = float(layer[slot]) / 2
            c, s = dtype(np.cos(half)), dtype(np.sin(half))
            if slot < 30 and slot % 3 == 1:
                stride = 1 << (slot // 3)
                pairs = state.reshape(-1, 2, stride, len(memories))
                a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
                pairs[:, 0], pairs[:, 1] = c*a - s*b, s*a + c*b
            else:
                if slot < 30 and slot % 3 == 2:
                    parity = basis >> (slot // 3)
                else:
                    assert 32 <= slot < 57
                    m, t = divmod(slot-32, 5)
                    parity = (basis >> m) ^ (basis >> (5+t))
                phase = np.where(parity & 1, c+1j*s, c-1j*s).astype(dtype)
                state *= phase[:, None]
    return state.T.reshape(-1, 32, 32)
