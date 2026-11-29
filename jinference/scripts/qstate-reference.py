import argparse
import hashlib
import itertools
import json
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SEED = 20261125
SCALE_ATOL = 2e-7
SCALE_RTOL = 2e-6
REDUCE_RTOL = 1e-11
NORM_DRIFT = 5e-7
RETURN_RTOL = 5e-6
CIRCUIT_L2 = 1e-5
CIRCUIT_ATOL = 2e-6
CIRCUIT_RTOL = 1e-5
CIRCUIT_DRIFT = 1e-5
DECODE_ATOL = 2e-6
DECODE_RTOL = 1e-5
DECODE_LOG = 1e-4
DECODE_L2 = 1e-5
DECODE_SUM = 1e-12
TINY_RTOL = 1e-5
HISTORY_SPREAD = 1e-2
MASK64 = (1 << 64) - 1
LAYOUT = "brickwall_xyz_rzz"
FIVE_QUBIT_PAIRS = [[(0, 1), (2, 3)], [(1, 2), (3, 4)]]
GATES = {"rx": 1, "ry": 1, "rz": 1, "cz": 2, "rzz": 2}
MUTATING = ("project", "renormalize", "reset", *GATES)
ANGLES = [0.0, 0.73, -1.21, np.pi, 2.0**-10 - np.pi, 2.0 * np.pi]

rng = np.random.default_rng(SEED)
counts = {"processes": 0, "exact": 0, "scaled": 0, "reduced": 0, "errors": 0, "gates": 0, "drifts": 0, "returns": 0}
worst = {"scaled_abs": 0.0, "scaled_ratio": 0.0, "reduced_rel": 0.0, "tiny_rel": 0.0}
worst.update({"wide_abs": 0.0, "wide_ratio": 0.0, "drift": 0.0, "return_error": 0.0, "return_drift": 0.0})
counts.update({"circuits": 0, "circuit_exact": 0, "circuit_rejections": 0, "circuit_launches": 0})
worst.update({"circuit_l2": 0.0, "circuit_ratio": 0.0, "circuit_abs": 0.0, "circuit_drift": 0.0})
worst.update({"circuit_return_l2": 0.0, "circuit_return_drift": 0.0})
counts.update({"decodes": 0, "decode_tokens": 0, "sequences": 0, "decode_exact": 0, "impossible": 0})
worst.update({"decode_ratio": 0.0, "decode_log": 0.0, "decode_l2": 0.0, "decode_sum": 0.0, "decode_total": 0.0})
worst.update({"sequence_ratio": 0.0, "sequence_total": 0.0, "conditional_sum": 0.0, "tiny_prob": 0.0, "tiny_log": 0.0})
worst.update({"history": None})
failures = []


def promote(pairs):
    return np.ascontiguousarray(pairs, dtype=np.float64).view(np.complex128).ravel()


def as_pairs(state):
    return np.stack([state.real, state.imag], axis=1)


def branch_weights(state, qubit):
    qubits = state.size.bit_length() - 1
    branches = state.reshape(1 << (qubits - qubit - 1), 2, 1 << qubit)
    with np.errstate(all="ignore"):
        density = branches.real**2 + branches.imag**2
        return [float(np.sum(np.ascontiguousarray(density[:, value, :]).ravel())) for value in (0, 1)]


def norm_squared(state):
    with np.errstate(all="ignore"):
        return float(np.sum(state.real**2 + state.imag**2))


def can_normalize(weight):
    return weight > 0.0 and np.isfinite(weight)


def projected(state, qubit, value):
    qubits = state.size.bit_length() - 1
    branches = state.reshape(1 << (qubits - qubit - 1), 2, 1 << qubit).copy()
    branches[:, 1 - value, :] = 0.0
    kept = branches[:, value, :]
    branches[:, value, :] = kept * (1.0 / np.sqrt(branch_weights(state, qubit)[value]))
    return branches.ravel()


def measured_slab(state, memory_qubits, token):
    slabs = state.reshape(-1, 1 << memory_qubits)
    moved = np.zeros_like(slabs)
    moved[0] = slabs[token]
    return moved.ravel()


def moved_slab(pairs, memory_qubits, token):
    slabs = pairs.reshape(-1, 1 << memory_qubits, 2).copy()
    slabs[0] = slabs[token]
    slabs[token] = 0.0
    return slabs.reshape(-1, 2)


def gate_matrix(kind, angle):
    half = float(angle) / 2.0
    cosine, sine = np.cos(half), np.sin(half)
    if kind == "rx":
        return np.array([[cosine, -1j * sine], [-1j * sine, cosine]])
    if kind == "ry":
        return np.array([[cosine, -sine], [sine, cosine]], dtype=np.complex128)
    if kind == "rz":
        return np.diag(np.exp(1j * half * np.array([-1.0, 1.0])))
    if kind == "cz":
        return np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    return np.diag(np.exp(1j * half * np.array([-1.0, 1.0, 1.0, -1.0])))


def apply_gate(state, kind, targets, angle):
    qubits = state.size.bit_length() - 1
    axes = [qubits - 1 - qubit for qubit in targets]
    front = list(range(len(axes)))
    tensor = np.moveaxis(state.reshape((2,) * qubits), axes, front)
    rotated = (gate_matrix(kind, angle) @ tensor.reshape(1 << len(axes), -1)).reshape(tensor.shape)
    return np.moveaxis(rotated, front, axes).ravel()


def negated_where_both_set(pairs, targets):
    index = np.arange(pairs.shape[0])
    both = (index >> targets[0]) & (index >> targets[1]) & 1 == 1
    flipped = pairs.copy()
    flipped[both] = -flipped[both]
    return flipped


def gate_arguments(kind, fields):
    targets = [int(field) for field in fields[: GATES[kind]]]
    with np.errstate(over="ignore"):
        angle = np.float32(float(fields[-1])) if kind != "cz" else np.float32(0.0)
    return targets, angle


def gate_is_valid(targets, angle, qubits):
    distinct = len(set(targets)) == len(targets)
    return distinct and all(0 <= qubit < qubits for qubit in targets) and bool(np.isfinite(angle))


def gate_step(kind, targets, angle=None):
    fields = [kind, *map(str, targets)]
    if kind != "cz":
        fields.append(repr(float(np.float32(angle))))
    return ":".join(fields)


def read_pairs(text):
    return np.frombuffer(bytes.fromhex(text), dtype="<f4").reshape(-1, 2)


def fail(label, message):
    failures.append(f"{label}: {message}")


def check_exact(label, got, expected):
    counts["exact"] += 1
    if got.shape != expected.shape or not np.array_equal(got.view(np.uint32), expected.view(np.uint32)):
        fail(label, "amplitudes are not bit-identical")


def check_scaled(label, got, reference, input_scale=1.0):
    counts["scaled"] += 1
    wide = "wide" if input_scale > 1.0 else "scaled"
    expected = as_pairs(reference)
    if got.shape != expected.shape:
        return fail(label, f"read {got.shape[0]} amplitudes, expected {expected.shape[0]}")
    got = got.astype(np.float64)
    finite = np.isfinite(expected)
    error = np.abs(got[finite] - expected[finite])
    ratio = error / (SCALE_ATOL * input_scale + SCALE_RTOL * np.abs(expected[finite]))
    if error.size:
        worst[wide + "_abs"] = max(worst[wide + "_abs"], float(error.max()))
        worst[wide + "_ratio"] = max(worst[wide + "_ratio"], float(ratio.max()))
        if not ratio.max() <= 1.0:
            fail(label, f"amplitude error {error.max():.3e} is {ratio.max():.3f} of the tolerance")
    if not np.array_equal(got[~finite], expected[~finite], equal_nan=True):
        fail(label, "nonfinite amplitudes differ")


def check_reduced(label, text, expected, tiny=False):
    counts["reduced"] += 1
    got = float(text)
    if np.isnan(expected):
        if not np.isnan(got):
            fail(label, f"{got} should be NaN")
    elif expected == 0.0 or np.isinf(expected):
        if got != expected:
            fail(label, f"{got} should be exactly {expected}")
    else:
        relative = abs(got - expected) / abs(expected)
        key = "tiny_rel" if tiny else "reduced_rel"
        worst[key] = max(worst[key], relative)
        if not relative <= REDUCE_RTOL:
            fail(label, f"{got!r} differs from {expected!r} by {relative:.3e}")


def check_drift(label, got, before):
    counts["drifts"] += 1
    drift = abs(norm_squared(promote(got)) - before) / before
    worst["drift"] = max(worst["drift"], drift)
    if not drift <= NORM_DRIFT:
        fail(label, f"squared norm drifted by {drift:.3e}")


def check_return(label, got, pairs):
    counts["returns"] += 1
    start, end = promote(pairs), promote(got)
    error = float(np.linalg.norm(end - start) / np.linalg.norm(start))
    drift = abs(norm_squared(end) - norm_squared(start)) / norm_squared(start)
    worst["return_error"] = max(worst["return_error"], error)
    worst["return_drift"] = max(worst["return_drift"], drift)
    if not max(error, drift) <= RETURN_RTOL:
        fail(label, f"returned with L2 error {error:.3e} and squared-norm drift {drift:.3e}")


def succeeded(label, result, should_succeed):
    errored = result.startswith("error ")
    if not should_succeed:
        counts["errors"] += 1
    if errored == should_succeed:
        fail(label, f"expected {'a result' if should_succeed else 'an error'}, got {result[:60]!r}")
    return should_succeed and not errored


def run(binary, memory_qubits, token_qubits, source, operations):
    counts["processes"] += 1
    command = [binary, "qstate", str(memory_qubits), str(token_qubits), source, *operations]
    return subprocess.run(command, capture_output=True, text=True)


def run_case(binary, folder, name, memory_qubits, token_qubits, pairs, steps, full_reads=True, tiny=False, returns=False):
    qubits = memory_qubits + token_qubits
    dimension = 1 << qubits
    if pairs is None:
        source = "zero"
        pairs = np.zeros((dimension, 2), dtype=np.float32)
        pairs[0, 0] = 1.0
    else:
        source = str(folder / "state.bin")
        pairs.astype("<f4").tofile(source)
    operations = []
    for step in steps:
        operations.append(step)
        if full_reads and step.split(":")[0] in MUTATING:
            operations.append(f"read:0:{dimension}")
    done = run(binary, memory_qubits, token_qubits, source, operations)
    lines = done.stdout.splitlines()
    if done.returncode != 0 or len(lines) != len(operations):
        return fail(name, f"exit {done.returncode}, {len(lines)} of {len(operations)} results: {done.stderr.strip()[:200]}")
    device = pairs
    pending = None
    one_step = True
    input_scale = 1.0
    norm_before = None
    chain = promote(pairs)
    chain_moved = False
    for operation, line in zip(operations, lines):
        label = f"{name} [{memory_qubits},{token_qubits}] {operation}"
        echoed, _, result = line.partition(" ")
        if echoed != operation:
            return fail(label, f"result line is for {echoed}")
        fields = operation.split(":")
        kind = fields[0]
        if kind in GATES:
            targets, angle = gate_arguments(kind, fields[1:])
            if not succeeded(label, result, gate_is_valid(targets, angle, qubits)):
                continue
            counts["gates"] += 1
            chain = apply_gate(chain, kind, targets, angle)
            if device is None:
                pending = apply_gate(pending, kind, targets, angle)
                one_step = False
                norm_before = None
            elif kind == "cz":
                flipped = negated_where_both_set(device, targets)
                if not np.array_equal(as_pairs(apply_gate(promote(device), kind, targets, angle)), flipped):
                    fail(label, "the CZ matrix and the sign-flip rule disagree")
                device = flipped
            else:
                current = promote(device)
                pending = apply_gate(current, kind, targets, angle)
                one_step = True
                input_scale = max(1.0, float(np.abs(device).max()))
                norm_before = norm_squared(current)
                device = None
            continue
        numbers = [int(field) for field in fields[1:]]
        if kind == "read":
            start, end = numbers
            if not succeeded(label, result, start <= end <= dimension):
                continue
            got = read_pairs(result)
            if device is not None:
                check_exact(label, got, device[start:end])
            elif one_step:
                check_scaled(label + " vs one step", got, pending[start:end], input_scale)
            if chain_moved:
                check_scaled(label + " vs chain", got, chain[start:end])
            if device is None and (start, end) == (0, dimension):
                if norm_before is not None:
                    check_drift(label, got, norm_before)
                device = got.copy()
                pending = None
            continue
        if device is None:
            return fail(label, "the case needs a full read before this operation")
        current = promote(device)
        if kind == "norm":
            check_reduced(label, result, norm_squared(current), tiny)
        elif kind == "probability":
            if succeeded(label, result, numbers[0] < qubits):
                zero, one = branch_weights(current, numbers[0])
                with np.errstate(all="ignore"):
                    check_reduced(label, result, float(np.float64(one) / np.float64(zero + one)), tiny)
        elif kind == "renormalize":
            weight = norm_squared(current)
            if succeeded(label, result, can_normalize(weight)):
                pending = current * (1.0 / np.sqrt(weight))
                chain = chain * (1.0 / np.sqrt(norm_squared(chain)))
                one_step = True
                input_scale = 1.0
                norm_before = None
                device = None
                chain_moved = True
        elif kind == "project":
            qubit, value = numbers
            possible = qubit < qubits and can_normalize(branch_weights(current, qubit)[value])
            if succeeded(label, result, possible):
                pending = projected(current, qubit, value)
                chain = projected(chain, qubit, value)
                one_step = True
                input_scale = 1.0
                norm_before = None
                device = None
                chain_moved = True
        elif kind == "reset":
            token = numbers[0]
            if succeeded(label, result, token < 1 << token_qubits) and token != 0:
                device = moved_slab(device, memory_qubits, token)
                chain = measured_slab(chain, memory_qubits, token)
    if returns and device is None:
        fail(name, "the round trip needs a final full read")
    elif returns:
        check_return(f"{name} [{memory_qubits},{token_qubits}]", device, pairs)


def random_pairs(dimension, scale=1.0):
    return (rng.standard_normal((dimension, 2)) * scale).astype(np.float32)


def all_probabilities(qubits):
    return [f"probability:{qubit}" for qubit in range(qubits)]


def token_path(pairs, memory_qubits, token_qubits, token):
    state = promote(pairs)
    steps = []
    for bit in range(token_qubits):
        qubit = memory_qubits + bit
        value = token >> bit & 1
        steps += [f"probability:{qubit}", f"project:{qubit}:{value}"]
        if not can_normalize(branch_weights(state, qubit)[value]):
            return steps
        state = projected(state, qubit, value)
    return steps + [f"reset:{token}", "norm"] + all_probabilities(memory_qubits + token_qubits)


def zero_initialization(case):
    for memory_qubits, token_qubits in [(0, 0), (1, 0), (0, 1), (3, 2), (2, 7), (9, 3), (1, 10)]:
        qubits = memory_qubits + token_qubits
        dimension = 1 << qubits
        steps = [f"read:0:{dimension}", "norm"] + all_probabilities(qubits)
        if qubits:
            steps += [f"project:{qubits - 1}:1", f"project:{qubits - 1}:0", f"project:{qubits}:0"]
        steps += ["renormalize", "norm", "reset:0", f"reset:{1 << token_qubits}", f"read:0:{dimension}"]
        case("zero initialization", memory_qubits, token_qubits, None, steps)


def upload_and_readback(case):
    for memory_qubits, token_qubits in [(4, 3), (3, 5), (0, 6), (6, 0), (7, 2)]:
        qubits = memory_qubits + token_qubits
        dimension = 1 << qubits
        pairs = random_pairs(dimension, 3.7)
        pairs[1] = [-0.0, 1e-45]
        pairs[dimension - 2] = [3e38, -3e38]
        middle = dimension // 2
        reads = [
            f"read:0:{dimension}",
            "read:0:0",
            f"read:{dimension}:{dimension}",
            "read:0:1",
            f"read:{dimension - 1}:{dimension}",
            f"read:{middle - 3}:{middle + 5}",
            f"read:{dimension - 1}:{dimension + 1}",
            "read:5:3",
        ]
        case("upload and ranged readback", memory_qubits, token_qubits, pairs, reads)
        pairs = random_pairs(dimension, 3.7)
        steps = ["norm"] + all_probabilities(qubits) + [f"probability:{qubits}", "renormalize", "norm"]
        case("unnormalized input", memory_qubits, token_qubits, pairs, steps + all_probabilities(qubits))


def zero_width_registers(case):
    scalar = np.array([[3.0, -4.0]], dtype=np.float32)
    steps = ["norm", "probability:0", "project:0:0", "reset:0", "reset:1", "renormalize", "norm", "read:0:1"]
    case("zero-width registers", 0, 0, scalar, steps)
    memory_only = random_pairs(32)
    steps = ["norm", "probability:4", "project:4:1", "probability:0", "project:0:0", "reset:0", "reset:1", "norm"]
    case("zero-width registers", 5, 0, memory_only, steps)
    token_only = random_pairs(32)
    for token in (0, 19, 31):
        case("zero-width registers", 0, 5, token_only, token_path(token_only, 0, 5, token))


def phased_states():
    ghz = np.zeros((32, 2), dtype=np.float32)
    ghz[0] = [np.sqrt(0.5), 0.0]
    ghz[31] = [np.sqrt(0.5) * np.cos(1.1), np.sqrt(0.5) * np.sin(1.1)]
    spread = np.zeros((32, 2), dtype=np.float32)
    for qubit in range(5):
        angle = 0.7 * qubit + 0.3
        spread[1 << qubit] = [np.cos(angle) * (qubit + 1), np.sin(angle) * (qubit + 1)]
    states = [("phased GHZ", 3, 2, ghz), ("phased one-hot", 3, 2, spread)]
    for memory_qubits, token_qubits in [(3, 2), (2, 3), (5, 1), (1, 4), (4, 3)]:
        pairs = random_pairs(1 << (memory_qubits + token_qubits))
        states.append(("phased entangled", memory_qubits, token_qubits, pairs))
    return states


def forced_outcomes(case):
    for name, memory_qubits, token_qubits, pairs in phased_states():
        qubits = memory_qubits + token_qubits
        for qubit in range(qubits):
            for value in (0, 1):
                steps = [f"probability:{qubit}", f"project:{qubit}:{value}", "norm"] + all_probabilities(qubits)
                case(name + ", one qubit", memory_qubits, token_qubits, pairs, steps)
        for token in range(1 << token_qubits):
            steps = token_path(pairs, memory_qubits, token_qubits, token)
            case(name + ", measure and reset", memory_qubits, token_qubits, pairs, steps)


def tiny_branch(case):
    for scale in (1e-25, 1e-38):
        pairs = random_pairs(64)
        slabs = pairs.reshape(4, 16, 2)
        slabs[2:] = random_pairs(32, scale).reshape(2, 16, 2)
        steps = ["norm", "probability:5", "project:5:1", "norm"] + all_probabilities(6)
        steps += ["project:4:1", "reset:3", "norm"] + all_probabilities(6)
        case(f"tiny branch {scale:g}", 4, 2, pairs, steps, tiny=True)


def impossible_and_degenerate(case):
    pairs = random_pairs(32)
    pairs.reshape(2, 2, 8, 2)[:, 1] = 0.0
    steps = ["probability:3", "project:3:1", "norm", "project:3:0", "probability:4", "project:4:1", "reset:2", "norm"]
    case("impossible outcome", 3, 2, pairs, steps)
    empty = np.zeros((32, 2), dtype=np.float32)
    steps = ["norm", "renormalize", "probability:0", "project:0:0", "project:4:1", "reset:0", "norm"]
    case("zero norm", 3, 2, empty, steps)
    broken = random_pairs(32)
    broken[21] = [np.inf, 1.0]
    broken[23] = [np.nan, 0.5]
    steps = ["norm", "renormalize", "probability:0", "project:0:1", "project:0:0", "norm"] + all_probabilities(5)
    case("nonfinite input", 3, 2, broken, steps)


def large_states(case):
    pairs = random_pairs(1 << 22)
    steps = ["norm"] + all_probabilities(22) + ["project:20:1", "probability:21", "project:21:0", "reset:1", "norm"]
    case("large measured state", 20, 2, pairs, steps + all_probabilities(22))
    pairs = random_pairs(1 << 24)
    top = 1 << 24
    slab = 1 << 14
    reads = ["read:0:64", f"read:{slab - 8}:{slab + 8}", f"read:{top // 2 - 8}:{top // 2 + 8}", f"read:{top - 64}:{top}"]
    steps = ["norm"] + [f"probability:{qubit}" for qubit in (0, 13, 14, 23)] + reads + ["renormalize"] + reads
    case("large ranged state", 14, 10, pairs, steps, full_reads=False)


def normalized_pairs(dimension):
    pairs = rng.standard_normal((dimension, 2))
    return (pairs / np.sqrt(np.sum(pairs**2))).astype(np.float32)


def every_gate(qubits, pairs, angles):
    steps = []
    for qubit in range(qubits):
        steps += [gate_step(kind, [qubit], next(angles)) for kind in ("rx", "ry", "rz")]
    for pair in pairs:
        steps += [gate_step("cz", pair), gate_step("rzz", pair, next(angles))]
    return steps


def gate_basis_inputs(case):
    angles = itertools.cycle(ANGLES)
    for basis in range(8):
        pairs = np.zeros((8, 2), dtype=np.float32)
        pairs[basis, 0] = 1.0
        for gate in every_gate(3, [(0, 1), (2, 0), (1, 2)], angles):
            case("gate on a basis input", 2, 1, pairs, [gate, "norm"])


def gate_superpositions(case):
    angles = itertools.cycle(ANGLES)
    case("gates from zero", 2, 1, None, every_gate(3, itertools.permutations(range(3), 2), angles))
    for memory_qubits, token_qubits in [(1, 1), (3, 0), (0, 3), (2, 2), (1, 3), (4, 1)]:
        qubits = memory_qubits + token_qubits
        for pairs in (normalized_pairs(1 << qubits), random_pairs(1 << qubits, 3.7)):
            steps = []
            for gate in every_gate(qubits, itertools.permutations(range(qubits), 2), angles):
                steps += [gate, "norm"]
            case("gates on a phased superposition", memory_qubits, token_qubits, pairs, steps + all_probabilities(qubits))
    steps = []
    for angle in ANGLES:
        for qubit in (0, 3):
            steps += [gate_step(kind, [qubit], angle) for kind in ("rx", "ry", "rz")]
        steps += [gate_step("rzz", [0, 3], angle), gate_step("rzz", [2, 1], angle)]
    case("angle sweep", 2, 2, normalized_pairs(16), steps)


def random_gates(qubits, count):
    gates = []
    for _ in range(count):
        kind = str(rng.choice(list(GATES)))
        targets = [int(qubit) for qubit in rng.choice(qubits, size=GATES[kind], replace=False)]
        gates.append((kind, targets, np.float32(rng.uniform(-np.pi, np.pi))))
    return gates


def round_trips(case):
    for memory_qubits, token_qubits, full_reads in [(3, 2, True), (0, 6, True), (5, 3, True), (12, 8, False)]:
        qubits = memory_qubits + token_qubits
        dimension = 1 << qubits
        for pairs in (normalized_pairs(dimension), random_pairs(dimension, 3.7)):
            gates = random_gates(qubits, 16)
            steps = [gate_step(*gate) for gate in gates]
            steps += [gate_step(kind, targets, -angle) for kind, targets, angle in reversed(gates)]
            if not full_reads:
                steps.append(f"read:0:{dimension}")
            case("round trip", memory_qubits, token_qubits, pairs, steps + ["norm"], full_reads=full_reads, returns=True)


def large_gates(case):
    steps = ["rx:0:0.73", "ry:17:-1.21", "rz:11:2.5", "cz:11:12", "rzz:0:17:0.4", "cz:17:0", "rx:12:-0.9", "ry:11:1.3", "rzz:12:11:-2.2", "norm"]
    case("large gated state", 12, 6, normalized_pairs(1 << 18), steps + all_probabilities(18))


def rejected_gates(case):
    steps = ["rx:5:0.5", "ry:99:0.5", "rz:4294967296:0.5", "rx:-1:0.5", "cz:1:1", "rzz:2:2:0.3", "cz:0:5", "cz:5:0", "rzz:0:7:0.2", "rzz:7:0:0.2"]
    steps += ["rx:0:nan", "ry:1:inf", "rz:2:-inf", "rzz:0:1:nan", "rzz:1:0:inf", "rx:0:1e39"]
    case("rejected gates", 3, 2, random_pairs(32), steps + ["norm"])
    scalar = np.array([[3.0, -4.0]], dtype=np.float32)
    steps = ["rx:0:0.5", "ry:0:0.5", "rz:0:0.5", "cz:0:1", "cz:0:0", "rzz:0:1:0.5", "rzz:0:0:0.5", "norm"]
    case("gates on a zero-qubit state", 0, 0, scalar, steps)
    for memory_qubits in (0, 1):
        steps = ["cz:0:0", "cz:0:1", "rzz:0:0:0.5", "rzz:1:0:0.5", "rx:1:0.5", "rx:0:0.9", "ry:0:-0.4", "rz:0:1.1", "norm"]
        case("gates on a one-qubit state", memory_qubits, 1 - memory_qubits, random_pairs(2), steps)


def sparse_thirty_qubits(binary):
    name = "sparse 30 qubits [20,10]"
    top = 1 << 29
    gates = [("ry", [0], 0.9), ("rx", [29], 1.3), ("cz", [0, 29]), ("rzz", [0, 29], 0.7), ("rz", [29], -0.4)]
    gates += [("rzz", [29, 0], -1.9), ("ry", [29], 2.2), ("cz", [29, 0]), ("rx", [0], -0.6), ("rz", [0], 1.7)]
    empty = ["read:2:6", f"read:{top - 4}:{top}", f"read:{top + 2}:{top + 6}", f"read:{2 * top - 4}:{2 * top}"]
    operations = []
    for gate in gates:
        operations += [gate_step(*gate), "read:0:2", f"read:{top}:{top + 2}"]
    operations += empty + ["norm"]
    started = time.perf_counter()
    done = run(binary, 20, 10, "zero", operations)
    lines = done.stdout.splitlines()
    if done.returncode != 0 or len(lines) != len(operations):
        return fail(name, f"exit {done.returncode}, {len(lines)} of {len(operations)} results: {done.stderr.strip()[:200]}")
    results = (line.partition(" ")[2] for line in lines)
    held = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    for gate in gates:
        step = gate_step(*gate)
        kind = gate[0]
        angle = gate_arguments(kind, step.split(":")[1:])[1]
        local = [min(qubit, 1) for qubit in gate[1]]
        succeeded(f"{name} {step}", next(results), True)
        counts["gates"] += 1
        got = np.concatenate([read_pairs(next(results)), read_pairs(next(results))])
        if kind == "cz":
            check_exact(f"{name} {step}", got, negated_where_both_set(held, local))
        else:
            check_scaled(f"{name} {step}", got, apply_gate(promote(held), kind, local, angle))
        held = got
    for operation in empty:
        if read_pairs(next(results)).any():
            fail(f"{name} {operation}", "an amplitude outside the support is not zero")
    check_reduced(f"{name} norm", next(results), norm_squared(promote(held)))
    print(f"  ten gates on bits 0 and 29: four amplitudes, 16 zeros and the whole norm compared, {time.perf_counter() - started:.1f} s")


def rejected_constructions(binary, folder):
    for memory_qubits, token_qubits in [(31, 0), (0, 31), (16, 15), (30, 1), (40, 40)]:
        started = time.perf_counter()
        done = run(binary, memory_qubits, token_qubits, "zero", ["norm"])
        elapsed = time.perf_counter() - started
        counts["errors"] += 1
        if done.returncode == 0 or "too large" not in done.stderr or done.stdout:
            fail(f"oversized [{memory_qubits},{token_qubits}]", f"exit {done.returncode}: {done.stderr.strip()[:200]}")
        print(f"  [{memory_qubits},{token_qubits}] rejected in {elapsed * 1000:.0f} ms: {done.stderr.strip()}")
    for count in (31, 33):
        source = str(folder / "wrong-length.bin")
        random_pairs(count).astype("<f4").tofile(source)
        done = run(binary, 3, 2, source, ["norm"])
        counts["errors"] += 1
        if done.returncode == 0 or "amplitudes given" not in done.stderr or done.stdout:
            fail(f"upload of {count} amplitudes", f"exit {done.returncode}: {done.stderr.strip()[:200]}")


def brick_pairs(qubits, layer):
    return [(first, first + 1) for first in range(layer % 2, qubits - 1, 2)]


def angle_count(qubits, depth):
    return 3 * qubits * depth + (depth + 1) // 2 * (qubits // 2) + depth // 2 * (max(qubits - 1, 0) // 2)


def circuit_bytes(header, angles):
    text = json.dumps(header, separators=(",", ":")).encode()
    return b"QSEQ" + struct.pack("<I", len(text)) + text + np.asarray(angles, dtype="<f4").tobytes()


def write_circuit(path, memory_qubits, token_qubits, depth, angles, layout=LAYOUT):
    header = {"version": 1, "layout": layout, "n_m": memory_qubits, "n_v": token_qubits, "depth": depth}
    Path(path).write_bytes(circuit_bytes(header, angles))
    return str(path)


def read_circuit(path):
    data = Path(path).read_bytes()
    assert data[:4] == b"QSEQ"
    length = struct.unpack("<I", data[4:8])[0]
    header = json.loads(data[8 : 8 + length])
    angles = np.frombuffer(data[8 + length :], dtype="<f4")
    return header, angles


def circuit_steps(path, pair_lists=None):
    header, angles = read_circuit(path)
    qubits = header["n_m"] + header["n_v"]
    steps = []
    for layer in range(header["depth"] if qubits else 0):
        for qubit in range(qubits):
            steps += [(kind, [qubit]) for kind in ("rx", "ry", "rz")]
        pairs = pair_lists[layer] if pair_lists else brick_pairs(qubits, layer)
        if header["layout"] == "bipartite_xyz_rzz_ry":
            memory = header["n_m"]
            tokens = range(memory, qubits)
            pairs = [(memory+a, memory+b) for a, b in brick_pairs(len(tokens), layer)]
            pairs.extend(itertools.product(range(memory), tokens))
            steps.extend(("rzz", list(pair)) for pair in pairs)
            steps.extend(("ry", [q]) for q in tokens)
        else:
            steps += [("rzz", list(pair)) for pair in pairs]
    if len(steps) != len(angles):
        raise ValueError(f"{path}: {len(angles)} angles for {len(steps)} gates")
    return [(kind, targets, angle) for (kind, targets), angle in zip(steps, angles)]


def circuit_reference(state, steps, inverse=False):
    if inverse:
        steps = [(kind, targets, -angle) for kind, targets, angle in reversed(steps)]
    for kind, targets, angle in steps:
        state = apply_gate(state, kind, targets, angle)
    return state


def circuit_process(binary, folder, label, memory_qubits, token_qubits, pairs, operations):
    source = folder / "state.bin"
    if pairs is None:
        source = "zero"
    else:
        pairs.astype("<f4").tofile(source)
    done = run(binary, memory_qubits, token_qubits, str(source), operations)
    lines = done.stdout.splitlines()
    if done.returncode != 0 or len(lines) != len(operations):
        fail(label, f"exit {done.returncode}, {len(lines)} of {len(operations)} results: {done.stderr.strip()[:200]}")
        return None
    results = []
    for operation, line in zip(operations, lines):
        if not line.startswith(operation + " "):
            fail(label, f"result line {line[:80]!r} is not for {operation}")
            return None
        results.append(line[len(operation) + 1 :])
    return results


def check_circuit(label, got, reference, start):
    counts["circuits"] += 1
    if got.shape != (start.size, 2):
        return fail(label, f"read {got.shape[0]} amplitudes, expected {start.size}")
    got_state = promote(got)
    input_norm = float(np.linalg.norm(start))
    l2 = float(np.linalg.norm(got_state - reference) / np.linalg.norm(reference))
    expected = as_pairs(reference)
    error = np.abs(got.astype(np.float64) - expected)
    ratio = float((error / (CIRCUIT_ATOL * input_norm + CIRCUIT_RTOL * np.abs(expected))).max())
    drift = abs(norm_squared(got_state) - input_norm**2) / input_norm**2
    worst["circuit_l2"] = max(worst["circuit_l2"], l2)
    worst["circuit_ratio"] = max(worst["circuit_ratio"], ratio)
    worst["circuit_abs"] = max(worst["circuit_abs"], float(error.max()))
    worst["circuit_drift"] = max(worst["circuit_drift"], drift)
    if not (l2 <= CIRCUIT_L2 and ratio <= 1.0 and drift <= CIRCUIT_DRIFT):
        fail(label, f"relative L2 {l2:.3e}, component error {ratio:.3f} of the tolerance, squared-norm drift {drift:.3e}")


def check_circuit_return(label, got, pairs):
    start, end = promote(pairs), promote(got)
    worst["circuit_return_l2"] = max(worst["circuit_return_l2"], float(np.linalg.norm(end - start) / np.linalg.norm(start)))
    worst["circuit_return_drift"] = max(worst["circuit_return_drift"], abs(norm_squared(end) - norm_squared(start)) / norm_squared(start))
    check_circuit(label, got, start, start)


def check_unchanged(label, got, pairs):
    counts["circuit_exact"] += 1
    if got.shape != pairs.shape or not np.array_equal(got.view(np.uint32), pairs.view(np.uint32)):
        fail(label, "amplitudes are not bit-identical to the input")


def nonzero_pairs(dimension, scale=1.0):
    pairs = random_pairs(dimension, scale)
    pairs[pairs == 0.0] = 0.5
    return pairs


def forward_inverse_round_trip(binary, folder, label, memory_qubits, token_qubits, pairs, path, pair_lists=None):
    read = f"read:0:{pairs.shape[0]}"
    steps = circuit_steps(path, pair_lists)
    counts["circuit_launches"] += 4 * len(steps)
    start = promote(pairs)
    forward = circuit_reference(start, steps)
    inverse = circuit_reference(start, steps, inverse=True)
    for direction, operation, reference in (("forward", "circuit", forward), ("inverse", "circuit-inverse", inverse)):
        operations = [f"{operation}:{path}", read]
        results = circuit_process(binary, folder, f"{label} {direction}", memory_qubits, token_qubits, pairs, operations)
        if results and succeeded(f"{label} {direction}", results[0], True):
            check_circuit(f"{label} {direction}", read_pairs(results[1]), reference, start)
    operations = [f"circuit:{path}", read, f"circuit-inverse:{path}", read]
    results = circuit_process(binary, folder, f"{label} round trip", memory_qubits, token_qubits, pairs, operations)
    if results and succeeded(label, results[0], True) and succeeded(label, results[2], True):
        check_circuit(f"{label} round trip forward", read_pairs(results[1]), forward, start)
        check_circuit_return(f"{label} round trip", read_pairs(results[3]), pairs)


def circuit_angles(qubits, depth):
    return rng.uniform(-2.0 * np.pi, 2.0 * np.pi, angle_count(qubits, depth)).astype(np.float32)


def circuit_counts_and_pairs(binary, folder):
    for qubits in range(9):
        for depth in range(10):
            path = write_circuit(folder / "count.qseq", qubits, 0, depth, np.zeros(angle_count(qubits, depth)))
            if len(circuit_steps(path)) != angle_count(qubits, depth):
                fail(f"angle count n={qubits} d={depth}", "the formula and the enumeration disagree")
    enumerated = [brick_pairs(5, layer) for layer in range(2)]
    if enumerated != FIVE_QUBIT_PAIRS:
        fail("five-qubit pairs", f"enumerated {enumerated}")
    print(f"  angle formula equals the enumerated gate count for n 0..8, depth 0..9; five-qubit pairs {FIVE_QUBIT_PAIRS}")


def circuit_ordering(binary, folder):
    angles = (np.arange(1, angle_count(5, 2) + 1) * 0.0937 - 1.6).astype(np.float32)
    if len(set(angles.tolist())) != angles.size:
        fail("ordering fixture", "angles are not distinct")
    path = write_circuit(folder / "ordering fixture.qseq", 3, 2, 2, angles)
    for pairs in (nonzero_pairs(32), nonzero_pairs(32, 3.7)):
        forward_inverse_round_trip(binary, folder, "ordering fixture [3,2] depth 2", 3, 2, pairs, path, FIVE_QUBIT_PAIRS)


def circuit_identity(binary, folder):
    shapes = [(3, 2, 1), (3, 2, 2), (3, 3, 7), (2, 2, 8), (1, 0, 3), (0, 1, 2), (4, 0, 2), (0, 4, 3)]
    shapes += [(3, 2, 0), (0, 0, 0), (0, 0, 5), (0, 0, 4294967295)]
    for memory_qubits, token_qubits, depth in shapes:
        label = f"identity [{memory_qubits},{token_qubits}] depth {depth}"
        qubits = memory_qubits + token_qubits
        path = write_circuit(folder / "zero angles.qseq", memory_qubits, token_qubits, depth, np.zeros(angle_count(qubits, depth)))
        pairs = nonzero_pairs(1 << qubits, 2.3)
        read = f"read:0:{1 << qubits}"
        operations = [f"circuit:{path}", read, f"circuit-inverse:{path}", read]
        results = circuit_process(binary, folder, label, memory_qubits, token_qubits, pairs, operations)
        if results and succeeded(label, results[0], True) and succeeded(label, results[2], True):
            check_unchanged(label + " forward", read_pairs(results[1]), pairs)
            check_unchanged(label + " round trip", read_pairs(results[3]), pairs)


def circuit_random(binary, folder):
    shapes = [(2, 2), (3, 2), (3, 3), (1, 0), (0, 1), (4, 0), (0, 4), (1, 1), (2, 5), (8, 6)]
    for memory_qubits, token_qubits in shapes:
        qubits = memory_qubits + token_qubits
        for depth in (1, 2, 8) if qubits < 10 else (1, 4):
            path = write_circuit(folder / "random angles.qseq", memory_qubits, token_qubits, depth, circuit_angles(qubits, depth))
            for scale, pairs in (("normalized", normalized_pairs(1 << qubits)), ("scale 3.7", random_pairs(1 << qubits, 3.7))):
                label = f"random [{memory_qubits},{token_qubits}] depth {depth} {scale}"
                forward_inverse_round_trip(binary, folder, label, memory_qubits, token_qubits, pairs, path)


def malformed_files():
    header = {"version": 1, "layout": LAYOUT, "n_m": 3, "n_v": 2, "depth": 2}
    angles = circuit_angles(5, 2)
    good = circuit_bytes(header, angles)
    text = json.dumps(header, separators=(",", ":")).encode()

    def raw(header_bytes, payload=angles.tobytes()):
        return b"QSEQ" + struct.pack("<I", len(header_bytes)) + header_bytes + payload

    def changed(**fields):
        return circuit_bytes({**header, **fields}, angles)

    def without(field):
        return circuit_bytes({key: value for key, value in header.items() if key != field}, angles)

    def last_angle(value):
        bad = angles.copy()
        bad[-1] = value
        return circuit_bytes(header, bad)

    files = {
        "empty file": b"",
        "three magic bytes": b"QSE",
        "bad magic": b"QSEX" + good[4:],
        "lowercase magic": b"qseq" + good[4:],
        "truncated length": b"QSEQ\x10\x00",
        "header longer than the file": b"QSEQ" + struct.pack("<I", len(text) + 4096) + text,
        "header length 2^32-1": b"QSEQ" + struct.pack("<I", 0xFFFFFFFF) + text[:10],
        "incomplete JSON": raw(text[:-1]),
        "empty JSON": raw(b""),
        "JSON array": raw(b"[1,3,2,2]"),
        "invalid UTF-8": raw(text.replace(b"brickwall", b"brick\xffwall")),
        "trailing JSON garbage": raw(text + b"x"),
        "missing depth": without("depth"),
        "missing layout": without("layout"),
        "missing version": without("version"),
        "unknown field": changed(extra=0),
        "duplicate n_m": raw(text.replace(b'"n_m":3,', b'"n_m":3,"n_m":3,')),
        "version 2": changed(version=2),
        "version 0": changed(version=0),
        "version string": changed(version="1"),
        "layout cz": changed(layout="brickwall_xyz_cz"),
        "layout number": changed(layout=1),
        "negative n_m": changed(n_m=-1),
        "fractional n_v": changed(n_v=1.5),
        "n_m above u32": changed(n_m=1 << 32),
        "31 qubits": changed(n_m=21, n_v=10),
        "u32 overflow widths": changed(n_m=0xFFFFFFFF, n_v=1),
        "negative depth": changed(depth=-1),
        "depth above u32": changed(depth=1 << 32),
        "null depth": changed(depth=None),
        "payload short by one angle": good[:-4],
        "payload short by one byte": good[:-1],
        "empty payload": raw(text, b""),
        "payload surplus angle": good + b"\x00\x00\x80\x3f",
        "payload surplus byte": good + b"\x00",
        "depth 3 for a depth-2 payload": changed(depth=3),
        "depth 1 for a depth-2 payload": changed(depth=1),
        "NaN in the final slot": last_angle(np.nan),
        "+Inf in the final slot": last_angle(np.inf),
        "-Inf in the final slot": last_angle(-np.inf),
    }
    return files, len(angles)


def circuit_rejections(binary, folder):
    files, count = malformed_files()
    pairs = nonzero_pairs(32)
    names, operations = [], []
    for index, (name, data) in enumerate(files.items()):
        path = folder / f"bad {index:02d}.qseq"
        path.write_bytes(data)
        names += [name] * 2
        operations += [f"circuit:{path}", "read:0:32", f"circuit-inverse:{path}", "read:0:32"]
    names.append("missing file")
    operations += [f"circuit:{folder / 'no such file.qseq'}", "read:0:32"]
    loads = set(names)
    mismatched = [
        ("split [2,3] depth 2", write_circuit(folder / "split 2 3.qseq", 2, 3, 2, circuit_angles(5, 2))),
        ("split [2,3] depth 0", write_circuit(folder / "split 2 3 depth 0.qseq", 2, 3, 0, [])),
        ("split [5,0] depth 1", write_circuit(folder / "split 5 0.qseq", 5, 0, 1, circuit_angles(5, 1))),
        ("width [4,2] depth 1", write_circuit(folder / "split 4 2.qseq", 4, 2, 1, circuit_angles(6, 1))),
    ]
    for name, path in mismatched:
        names += [name] * 2
        operations += [f"circuit:{path}", "read:0:32", f"circuit-inverse:{path}", "read:0:32"]
    results = circuit_process(binary, folder, "rejections", 3, 2, pairs, operations)
    if not results:
        return
    shown = set()
    for index in range(0, len(operations), 2):
        operation, result = operations[index], results[index]
        name = names[index // 2]
        label = f"rejected {name}: {operation.split(':')[0]}"
        counts["circuit_rejections"] += 1
        check_unchanged(label, read_pairs(results[index + 1]), pairs)
        succeeded(label, result, False)
        if not result.startswith("error "):
            continue
        if name not in shown:
            shown.add(name)
            print(f"  {name}: {result.replace(str(folder), '<dir>')[:160]}")
        if name in loads and operation.split(":", 1)[1] not in result:
            fail(label, "the error does not name the file")
    for name, needle in (("payload short by one angle", f"{count} angles"), ("NaN in the final slot", f"angle {count - 1} ")):
        result = results[2 * names.index(name)]
        if needle not in result:
            fail(f"rejected {name}", f"the error does not say {needle!r}")


def circuits(binary, folder):
    for m, v, depth in [(2, 3, 3), (0, 3, 2), (3, 0, 2), (0, 0, 3), (2, 3, 0)]:
        count = angle_count(v, depth) + depth*(3*m + m*v + v)
        angles = np.linspace(-1.7, 2.1, count)
        path = write_circuit(folder / "mixer.qseq", m, v, depth, angles, "bipartite_xyz_rzz_ry")
        forward_inverse_round_trip(binary, folder, "mixer", m, v, nonzero_pairs(1 << (m+v)), path)

    folder = folder / "circuit files with spaces"
    folder.mkdir()
    for group in (circuit_counts_and_pairs, circuit_ordering, circuit_identity, circuit_random, circuit_rejections):
        before = (counts["processes"], len(failures))
        print(f"{group.__name__}:")
        group(binary, folder)
        print(f"  {counts['processes'] - before[0]} processes, {len(failures) - before[1]} failures")


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & MASK64

    def next_f64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return ((z ^ (z >> 31)) >> 11) / float(1 << 53)


def draw_bit(sampler, zero, one):
    uniform = sampler.next_f64()
    return one > 0.0 and (zero == 0.0 or uniform < one / (zero + one))


def token_weights(state, memory_qubits):
    slabs = state.reshape(-1, 1 << memory_qubits)
    return np.sum(slabs.real**2 + slabs.imag**2, axis=1)


def reference_token(state, steps, memory_qubits, token_qubits, choose):
    before = norm_squared(state)
    state = circuit_reference(state, steps)
    weights = token_weights(state, memory_qubits) / before
    tokens = np.arange(weights.size)
    token, log_probability = 0, 0.0
    for bit in range(token_qubits):
        consistent = (tokens & ((1 << bit) - 1)) == token
        branch = [float(weights[consistent & ((tokens >> bit & 1) == value)].sum()) for value in (0, 1)]
        value = int(choose(bit, branch))
        if branch[value] == 0.0:
            return None, weights
        log_probability += np.log(branch[value] / (branch[0] + branch[1]))
        token |= value << bit
    collapsed = np.zeros_like(state).reshape(-1, 1 << memory_qubits)
    collapsed[0] = state.reshape(-1, 1 << memory_qubits)[token] / np.sqrt(weights[token] * before)
    return (token, float(log_probability), collapsed.ravel()), weights


def reference_decode(state, steps, memory_qubits, token_qubits, prompt, generate, sampler):
    transcript = {"status": "complete", "prompt": [], "generated": [], "weights": []}
    for index, token in enumerate(prompt):
        scored, weights = reference_token(state, steps, memory_qubits, token_qubits, lambda bit, _: token >> bit & 1)
        transcript["weights"].append(weights)
        if scored is None:
            transcript.update(status="impossible", index=index, id=token)
            return transcript, state
        transcript["prompt"].append(scored[:2])
        state = scored[2]
    for _ in range(generate):
        scored, weights = reference_token(state, steps, memory_qubits, token_qubits, lambda bit, branch: draw_bit(sampler, *branch))
        transcript["weights"].append(weights)
        transcript["generated"].append(scored[:2])
        state = scored[2]
    return transcript, state


def parse_transcript(result):
    status, *fields = result.split(" ")
    values = dict(field.split("=", 1) for field in fields)

    def scores(text):
        items = (item.split("/") for item in text.split(",") if item)
        return [(int(token), float(probability), float(log)) for token, probability, log in items]

    parsed = {"status": status, "prompt": scores(values["prompt"]), "generated": scores(values["generated"])}
    parsed.update(prompt_log=float(values["prompt_log"]), generated_log=float(values["generated_log"]))
    parsed.update(index=int(values.get("index", -1)), id=int(values.get("id", -1)))
    return parsed


def decode_operation(seed, count, prompt, path):
    return f"decode:{seed}:{count}:{','.join(map(str, prompt))}:{path}"


def decode_fixture(folder, name, memory_qubits, token_qubits, depth, fixed=()):
    qubits = memory_qubits + token_qubits
    angles = rng.uniform(-np.pi, np.pi, angle_count(qubits, depth)).astype(np.float32)
    for layer, qubit, kind, angle in fixed:
        angles[angle_count(qubits, layer) + 3 * qubit + kind] = angle
    path = write_circuit(folder / f"{name}.qseq", memory_qubits, token_qubits, depth, angles)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    print(f"  fixture {name!r} [{memory_qubits},{token_qubits}] depth {depth}: sha256 {digest}")
    return path


def memory_state(memory_qubits, token_qubits):
    pairs = np.zeros((1 << (memory_qubits + token_qubits), 2), dtype=np.float32)
    pairs[: 1 << memory_qubits] = normalized_pairs(1 << memory_qubits)
    return pairs


def start_state(pairs, qubits):
    if pairs is not None:
        return promote(pairs)
    return np.eye(1 << qubits, dtype=np.complex128)[0]


def check_scores(label, got, expected, tiny):
    if [score[0] for score in got] != [score[0] for score in expected]:
        return fail(label, f"ids {[score[0] for score in got]} differ from the reference {[score[0] for score in expected]}")
    for (token, probability, log_probability), (_, reference_log) in zip(got, expected):
        counts["decode_tokens"] += 1
        reference = float(np.exp(reference_log))
        log_error = abs(log_probability - reference_log)
        if abs(probability - np.exp(log_probability)) > 1e-14 * probability:
            fail(label, f"token {token}: probability {probability!r} is not exp of its log score {log_probability!r}")
        if tiny:
            relative = abs(probability - reference) / reference
            worst["tiny_prob"] = max(worst["tiny_prob"], relative)
            worst["tiny_log"] = max(worst["tiny_log"], log_error)
            within = relative <= TINY_RTOL and log_error <= DECODE_LOG
        else:
            ratio = abs(probability - reference) / (DECODE_ATOL + DECODE_RTOL * reference)
            worst["decode_ratio"] = max(worst["decode_ratio"], ratio)
            worst["decode_log"] = max(worst["decode_log"], log_error)
            within = ratio <= 1.0 and log_error <= DECODE_LOG
        if not within:
            fail(label, f"token {token}: probability {probability!r}, log {log_probability!r}; reference {reference!r}, {reference_log!r}")


def check_decode(label, result, transcript, read=None, reference_state=None, memory_qubits=0, tiny=False):
    counts["decodes"] += 1
    if not succeeded(label, result, True):
        return None
    got = parse_transcript(result)
    outcome = (transcript["status"], transcript.get("index", -1), transcript.get("id", -1))
    if (got["status"], got["index"], got["id"]) != outcome:
        fail(label, f"outcome {got['status']} {got['index']} {got['id']}, reference {outcome}")
        return got
    counts["impossible"] += got["status"] == "impossible"
    for part in ("prompt", "generated"):
        check_scores(f"{label} {part}", got[part], transcript[part], tiny)
        reference_sum = sum(log for _, log in transcript[part])
        own_sum = sum(score[2] for score in got[part])
        error = abs(got[part + "_log"] - reference_sum)
        worst["decode_sum"] = max(worst["decode_sum"], error / max(1, len(got[part])))
        if error > DECODE_LOG * max(1, len(got[part])) or abs(got[part + "_log"] - own_sum) > 1e-12 * (1 + abs(own_sum)):
            fail(label, f"{part} log-likelihood {got[part + '_log']!r}, token sum {own_sum!r}, reference {reference_sum!r}")
    for weights in transcript["weights"]:
        worst["decode_total"] = max(worst["decode_total"], abs(float(weights.sum()) - 1.0))
        if abs(float(weights.sum()) - 1.0) > DECODE_SUM:
            fail(label, f"the reference distribution sums to {weights.sum()!r}")
    if read is not None:
        pairs = read_pairs(read)
        l2 = float(np.linalg.norm(promote(pairs) - reference_state) / np.linalg.norm(reference_state))
        worst["decode_l2"] = max(worst["decode_l2"], l2)
        if l2 > DECODE_L2:
            fail(label, f"state relative L2 {l2:.3e}")
        if pairs[1 << memory_qubits :].any():
            fail(label, "an amplitude outside the token-zero slab is not zero")
    return got


def check_same(label, got, expected):
    counts["decode_exact"] += 1
    if got != expected:
        fail(label, f"{str(got)[:120]!r} differs from {str(expected)[:120]!r}")


def history_dependence(steps, memory_qubits, token_qubits):
    start = start_state(None, memory_qubits + token_qubits)
    following = []
    for token in range(1 << token_qubits):
        scored, _ = reference_token(start, steps, memory_qubits, token_qubits, lambda bit, _: token >> bit & 1)
        weights = token_weights(circuit_reference(scored[2], steps), memory_qubits)
        following.append(weights / weights.sum())
    spread = max(float(np.abs(first - second).max()) for first in following for second in following)
    worst["history"] = spread
    print(f"  next-token distributions after each first token: largest difference {spread:.4f}")
    if spread < HISTORY_SPREAD:
        fail("history dependence", f"the next-token distribution moves by only {spread:.3e}")


def decode_replay(binary, folder):
    cases = [
        (3, 2, 2, [1, 3, 0], 8, False),
        (4, 3, 3, [5, 2], 6, True),
        (2, 4, 2, [], 10, False),
        (6, 4, 2, [9, 1, 14], 0, False),
        (10, 4, 2, [3], 5, True),
        (0, 3, 2, [6], 6, False),
        (3, 0, 2, [0, 0], 4, True),
        (0, 0, 1, [0], 3, False),
    ]
    for memory_qubits, token_qubits, depth, prompt, generate, uploaded in cases:
        qubits = memory_qubits + token_qubits
        label = f"replay [{memory_qubits},{token_qubits}] depth {depth} prompt {prompt} generate {generate}"
        path = decode_fixture(folder, f"replay {memory_qubits} {token_qubits}", memory_qubits, token_qubits, depth)
        pairs = memory_state(memory_qubits, token_qubits) if uploaded else None
        seed = int(rng.integers(0, 1 << 63)) * 2 + 1
        operations = [decode_operation(seed, generate, prompt, path), "norm", f"read:0:{1 << qubits}"]
        results = circuit_process(binary, folder, label, memory_qubits, token_qubits, pairs, operations)
        if not results:
            continue
        steps = circuit_steps(path)
        start = start_state(pairs, qubits)
        transcript, reference_state = reference_decode(start, steps, memory_qubits, token_qubits, prompt, generate, SplitMix64(seed))
        check_decode(label, results[0], transcript, results[2], reference_state, memory_qubits)
        if abs(float(results[1]) - 1.0) > CIRCUIT_DRIFT:
            fail(label, f"squared norm after decoding is {results[1]}")
        again = circuit_process(binary, folder, label + " again", memory_qubits, token_qubits, pairs, operations)
        if again:
            check_same(label + " same-seed replay", again, results)
        if (memory_qubits, token_qubits) == (3, 2):
            other = circuit_process(binary, folder, label, memory_qubits, token_qubits, pairs, [decode_operation(seed + 1, generate, prompt, path)])
            print(f"  seed {seed}: generated {[score[0] for score in parse_transcript(results[0])['generated']]}")
            print(f"  seed {seed + 1}: generated {[score[0] for score in parse_transcript(other[0])['generated']]}")
            history_dependence(steps, memory_qubits, token_qubits)


def decode_split(binary, folder):
    path = decode_fixture(folder, "split", 3, 2, 2)
    seed = 20261128
    split = [decode_operation(seed, 2, [1, 3], path), decode_operation("same", 3, [], path)]
    split += [decode_operation("same", 5, [], path), "read:0:32"]
    whole = [decode_operation(seed, 10, [1, 3], path), "read:0:32"]
    split_results = circuit_process(binary, folder, "split sampling", 3, 2, None, split)
    whole_results = circuit_process(binary, folder, "uninterrupted sampling", 3, 2, None, whole)
    if not (split_results and whole_results):
        return
    transcript, reference_state = reference_decode(start_state(None, 5), circuit_steps(path), 3, 2, [1, 3], 10, SplitMix64(seed))
    whole_got = check_decode("uninterrupted sampling", whole_results[0], transcript, whole_results[1], reference_state, 3)
    if whole_got is None:
        return
    parts = [parse_transcript(result) for result in split_results[:3]]
    check_same("split sampling prompt", parts[0]["prompt"], whole_got["prompt"])
    check_same("split sampling tokens", [score for part in parts for score in part["generated"]], whole_got["generated"])
    check_same("split sampling state", split_results[3], whole_results[1])
    print(f"  2 + 3 + 5 tokens equal 10 in one call: {[score[0] for score in whole_got['generated']]}")


def decode_exact_sequences(binary, folder):
    path = decode_fixture(folder, "sequences", 1, 2, 3)
    steps = circuit_steps(path)
    unitary = np.stack([circuit_reference(np.eye(8, dtype=np.complex128)[memory], steps) for memory in range(2)], axis=1)
    blocks = [unitary[2 * token : 2 * token + 2] for token in range(4)]
    got = {}
    for sequence in itertools.product(range(4), repeat=3):
        label = f"sequence {sequence}"
        results = circuit_process(binary, folder, label, 1, 2, None, [decode_operation(0, 0, sequence, path)])
        if not results or not succeeded(label, results[0], True):
            continue
        counts["sequences"] += 1
        got[sequence] = parse_transcript(results[0])
        vector = np.array([1.0, 0.0], dtype=np.complex128)
        expected = []
        for token in sequence:
            following = blocks[token] @ vector
            expected.append((token, float(np.log(norm_squared(following) / norm_squared(vector)))))
            vector = following
        check_scores(label, got[sequence]["prompt"], expected, False)
        probability, reference = float(np.exp(got[sequence]["prompt_log"])), norm_squared(vector)
        ratio = abs(probability - reference) / (DECODE_ATOL + DECODE_RTOL * reference)
        worst["sequence_ratio"] = max(worst["sequence_ratio"], ratio)
        if ratio > 1.0:
            fail(label, f"sequence probability {probability!r}, reference ||A_c A_b A_a|0>||^2 = {reference!r}")
    if len(got) != 64:
        return
    total = sum(np.exp(transcript["prompt_log"]) for transcript in got.values())
    worst["sequence_total"] = abs(total - 1.0)
    if abs(total - 1.0) > 64 * DECODE_ATOL:
        fail("sequence total", f"64 sequence probabilities sum to {total!r}")
    for length in range(3):
        for prefix in itertools.product(range(4), repeat=length):
            fill = (0,) * (2 - length)
            following = [got[prefix + (token,) + fill]["prompt"][length][1] for token in range(4)]
            worst["conditional_sum"] = max(worst["conditional_sum"], abs(sum(following) - 1.0))
            if abs(sum(following) - 1.0) > 4 * DECODE_ATOL:
                fail(f"prefix {prefix}", f"next-token probabilities sum to {sum(following)!r}")
            for token in range(4):
                for tail in itertools.product(range(4), repeat=2 - length):
                    scores = got[prefix + (token,) + tail]["prompt"][: length + 1]
                    if scores != got[prefix + (token,) + fill]["prompt"][: length + 1]:
                        fail(f"prefix {prefix + (token,)}", "the prefix scores depend on later tokens")
    print(f"  64 sequences: probability total {total!r}, 21 prefixes' next-token sums checked")


def decode_rejections(binary, folder):
    path = decode_fixture(folder, "boundary", 3, 2, 2)
    pairs = memory_state(3, 2)
    read = "read:0:32"
    operations = [read, decode_operation(1, 0, [], path), read, "norm"]
    results = circuit_process(binary, folder, "empty request", 3, 2, pairs, operations)
    if results and succeeded("empty request", results[1], True):
        got = parse_transcript(results[1])
        empty = (got["status"], got["prompt"], got["generated"], got["prompt_log"], got["generated_log"])
        check_same("empty request result", empty, ("complete", [], [], 0.0, 0.0))
        check_unchanged("empty request state", read_pairs(results[0]), pairs)
        check_unchanged("empty request state after", read_pairs(results[2]), pairs)
    mismatched = write_circuit(folder / "decode split 2 3.qseq", 2, 3, 2, circuit_angles(5, 2))
    wider = write_circuit(folder / "decode width 4 2.qseq", 4, 2, 1, circuit_angles(6, 1))
    rejected = [
        decode_operation(1, 0, [0, 1, 4], path),
        decode_operation(1, 5, [4], path),
        decode_operation(1, 0, [1, 4294967295], path),
        decode_operation(1, 2, [1, -1], path),
        decode_operation(1, 2, [1, 2], mismatched),
        decode_operation(1, 2, [], wider),
        decode_operation(1, 2, [1], folder / "no such decode file.qseq"),
        decode_operation("x", 2, [], path),
        "decode:1:2",
    ]
    operations = [step for operation in rejected for step in (operation, read)]
    results = circuit_process(binary, folder, "decode rejections", 3, 2, pairs, operations)
    for index, operation in enumerate(rejected if results else []):
        label = f"rejected {operation.replace(str(folder), '<dir>')[:60]}"
        succeeded(label, results[2 * index], False)
        check_unchanged(label, read_pairs(results[2 * index + 1]), pairs)
        print(f"  {label}: {results[2 * index].replace(str(folder), '<dir>')[:100]}")
    for memory_qubits, token_qubits in [(0, 0), (3, 0)]:
        empty = decode_fixture(folder, f"zero width {memory_qubits} {token_qubits}", memory_qubits, token_qubits, 1)
        pairs = memory_state(memory_qubits, token_qubits)
        operations = [decode_operation(1, 1, [0, 1], empty), f"read:0:{pairs.shape[0]}"]
        results = circuit_process(binary, folder, "zero-width rejection", memory_qubits, token_qubits, pairs, operations)
        if results:
            succeeded(f"zero-width [{memory_qubits},{token_qubits}] prompt token 1", results[0], False)
            check_unchanged(f"zero-width [{memory_qubits},{token_qubits}] state", read_pairs(results[1]), pairs)


def decode_impossible(binary, folder):
    fixed = [(layer, 3, kind, 0.0) for layer in range(2) for kind in (0, 1)]
    path = decode_fixture(folder, "impossible", 2, 2, 2, fixed)
    steps = circuit_steps(path)
    read = "read:0:16"
    seed = 77
    for pairs, accepted, failing in [(None, [1, 0], [2, 1]), (None, [], [3]), (memory_state(2, 2), [0], [3, 2])]:
        label = f"impossible {failing[0]} after {accepted}{' from an uploaded memory state' if pairs is not None else ''}"
        start = start_state(pairs, 4)
        transcript, reference_state = reference_decode(start, steps, 2, 2, accepted + failing, 0, SplitMix64(seed))
        weights = transcript["weights"][-1]
        first_bit = weights[failing[0] & 1] + weights[(failing[0] & 1) + 2]
        if not (weights[failing[0]] == 0.0 and first_bit > 0.0):
            fail(label, f"the fixture does not give token {failing[0]} a possible first bit and an empty second bit")
        stopped = [decode_operation(seed, 0, accepted + failing, path), read, decode_operation("same", 4, [], path), read]
        prefix = [decode_operation(seed, 0, accepted, path), read, decode_operation("same", 4, [], path), read]
        stopped_results = circuit_process(binary, folder, label, 2, 2, pairs, stopped)
        prefix_results = circuit_process(binary, folder, label + " prefix", 2, 2, pairs, prefix)
        if not (stopped_results and prefix_results):
            continue
        got = check_decode(label, stopped_results[0], transcript, stopped_results[1], reference_state, 2)
        if got is None:
            continue
        check_same(label + " accepted scores", got["prompt"], parse_transcript(prefix_results[0])["prompt"])
        check_unchanged(label + " restored state", read_pairs(stopped_results[1]), read_pairs(prefix_results[1]))
        if not accepted:
            check_unchanged(label + " restored state is the start", read_pairs(stopped_results[1]), as_pairs(start).astype(np.float32))
        check_same(label + " decoding again", stopped_results[2], prefix_results[2])
        check_same(label + " state after decoding again", stopped_results[3], prefix_results[3])
        continued, continued_state = reference_decode(reference_state, steps, 2, 2, [], 4, SplitMix64(seed))
        check_decode(label + " decoding again vs reference", stopped_results[2], continued, stopped_results[3], continued_state, 2)
        print(f"  {label}: {stopped_results[0][:60]}..., restored bit for bit")


def decode_tiny(binary, folder):
    pi = np.float32(np.pi)
    for name, angles, prompt in [("tiny one branch", (1e-20, 0.0), [2, 3, 1, 2]), ("tiny zero branch", (0.0, pi), [0, 1, 2, 0])]:
        fixed = [(0, 3, 0, angles[0]), (0, 3, 1, angles[1])]
        path = decode_fixture(folder, name, 2, 2, 1, fixed)
        transcript, reference_state = reference_decode(start_state(None, 4), circuit_steps(path), 2, 2, prompt, 3, SplitMix64(5))
        results = circuit_process(binary, folder, name, 2, 2, None, [decode_operation(5, 3, prompt, path), "read:0:16"])
        if results:
            got = check_decode(name, results[0], transcript, results[1], reference_state, 2, tiny=True)
            smallest = min(score[1] for score in got["prompt"]) if got else float("nan")
            reference = min(np.exp(log) for _, log in transcript["prompt"])
            print(f"  {name}: smallest forced probability {smallest:.6e}, reference {reference:.6e}")


def decoding(binary, folder):
    folder = folder / "decode files with spaces"
    folder.mkdir()
    for group in (decode_replay, decode_split, decode_exact_sequences, decode_rejections, decode_impossible, decode_tiny):
        before = (counts["processes"], len(failures))
        print(f"{group.__name__}:")
        group(binary, folder)
        print(f"  {counts['processes'] - before[0]} processes, {len(failures) - before[1]} failures")


def main():
    default_binary = Path(__file__).resolve().parent.parent / "target" / "release" / "numerics.exe"
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(default_binary))
    binary = parser.parse_args().binary
    groups = [
        zero_initialization,
        upload_and_readback,
        zero_width_registers,
        forced_outcomes,
        tiny_branch,
        impossible_and_degenerate,
        large_states,
        gate_basis_inputs,
        gate_superpositions,
        round_trips,
        large_gates,
        rejected_gates,
    ]
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        def case(*arguments, **options):
            run_case(binary, folder, *arguments, **options)

        for group in groups:
            before = (counts["processes"], len(failures))
            group(case)
            print(f"{group.__name__}: {counts['processes'] - before[0]} processes, {len(failures) - before[1]} failures")
        print("sparse_thirty_qubits:")
        sparse_thirty_qubits(binary)
        print("rejected_constructions:")
        rejected_constructions(binary, folder)
        circuits(binary, folder)
        decoding(binary, folder)
    print(f"seed {SEED}, numpy {np.__version__}, {time.perf_counter() - started:.1f} s")
    print(f"processes {counts['processes']}, expected errors {counts['errors']}")
    print(f"exact comparisons {counts['exact']} (bit-identical required)")
    print(
        f"scaled comparisons {counts['scaled']}: worst absolute error {worst['scaled_abs']:.3e}, "
        f"worst error / (atol {SCALE_ATOL:g} + rtol {SCALE_RTOL:g} * |reference|) = {worst['scaled_ratio']:.4f}"
    )
    print(
        f"reductions {counts['reduced']}: worst relative error {worst['reduced_rel']:.3e}, "
        f"tiny-branch cases {worst['tiny_rel']:.3e} (rtol {REDUCE_RTOL:g}, atol 0)"
    )
    print(
        f"gate outputs from inputs with a component above 1, atol times the largest input component: "
        f"worst absolute error {worst['wide_abs']:.3e}, worst error / tolerance = {worst['wide_ratio']:.4f}"
    )
    print(
        f"gates {counts['gates']}: worst squared-norm drift over {counts['drifts']} single angle gates "
        f"{worst['drift']:.3e} (limit {NORM_DRIFT:g})"
    )
    print(
        f"round trips {counts['returns']}: worst relative L2 return error {worst['return_error']:.3e}, "
        f"worst squared-norm drift {worst['return_drift']:.3e} (limit {RETURN_RTOL:g} each)"
    )
    print(
        f"circuits {counts['circuits']} compared, {counts['circuit_launches']} gates launched: worst relative L2 "
        f"{worst['circuit_l2']:.3e} (limit {CIRCUIT_L2:g}), worst component error / (atol {CIRCUIT_ATOL:g} * |input| "
        f"+ rtol {CIRCUIT_RTOL:g} * |reference|) = {worst['circuit_ratio']:.4f} ({worst['circuit_abs']:.3e} absolute), "
        f"worst squared-norm drift {worst['circuit_drift']:.3e} (limit {CIRCUIT_DRIFT:g})"
    )
    print(
        f"circuit round trips: worst relative L2 to the input {worst['circuit_return_l2']:.3e}, "
        f"squared-norm drift {worst['circuit_return_drift']:.3e}"
    )
    print(
        f"circuit identities and rejections: {counts['circuit_exact']} bit-identical reads, "
        f"{counts['circuit_rejections']} rejected operations"
    )
    print(
        f"decodes {counts['decodes']} compared, {counts['decode_tokens']} token scores: worst probability error / "
        f"(atol {DECODE_ATOL:g} + rtol {DECODE_RTOL:g} * p) = {worst['decode_ratio']:.4f}, worst log-score error "
        f"{worst['decode_log']:.3e} (limit {DECODE_LOG:g}), worst log-likelihood error per token {worst['decode_sum']:.3e}, "
        f"worst state relative L2 {worst['decode_l2']:.3e} (limit {DECODE_L2:g})"
    )
    print(
        f"reference token distributions before normalization: worst |sum - 1| {worst['decode_total']:.3e} "
        f"(limit {DECODE_SUM:g}); history spread {worst['history']}"
    )
    print(
        f"exact sequences {counts['sequences']}: worst probability error / tolerance {worst['sequence_ratio']:.4f}, "
        f"|total - 1| {worst['sequence_total']:.3e}, worst |next-token sum - 1| {worst['conditional_sum']:.3e}"
    )
    print(
        f"tiny branches: worst relative probability error {worst['tiny_prob']:.3e} (limit {TINY_RTOL:g}), "
        f"worst log error {worst['tiny_log']:.3e}"
    )
    print(f"decode exact matches {counts['decode_exact']}, impossible prompts recovered {counts['impossible']}")
    for failure in failures:
        print("FAIL", failure)
    print("PASS" if not failures else f"{len(failures)} FAILURES")
    sys.exit(bool(failures))


main()
