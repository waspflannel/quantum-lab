import argparse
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
MUTATING = ("project", "renormalize", "reset")

rng = np.random.default_rng(SEED)
counts = {"processes": 0, "exact": 0, "scaled": 0, "reduced": 0, "errors": 0}
worst = {"scaled_abs": 0.0, "scaled_ratio": 0.0, "reduced_rel": 0.0, "tiny_rel": 0.0}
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


def fail(label, message):
    failures.append(f"{label}: {message}")


def check_exact(label, got, expected):
    counts["exact"] += 1
    if got.shape != expected.shape or not np.array_equal(got.view(np.uint32), expected.view(np.uint32)):
        fail(label, "amplitudes are not bit-identical")


def check_scaled(label, got, reference):
    counts["scaled"] += 1
    expected = as_pairs(reference)
    if got.shape != expected.shape:
        return fail(label, f"read {got.shape[0]} amplitudes, expected {expected.shape[0]}")
    got = got.astype(np.float64)
    finite = np.isfinite(expected)
    error = np.abs(got[finite] - expected[finite])
    ratio = error / (SCALE_ATOL + SCALE_RTOL * np.abs(expected[finite]))
    if error.size:
        worst["scaled_abs"] = max(worst["scaled_abs"], float(error.max()))
        worst["scaled_ratio"] = max(worst["scaled_ratio"], float(ratio.max()))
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


def run_case(binary, folder, name, memory_qubits, token_qubits, pairs, steps, full_reads=True, tiny=False):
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
    chain = promote(pairs)
    chain_moved = False
    for operation, line in zip(operations, lines):
        label = f"{name} [{memory_qubits},{token_qubits}] {operation}"
        echoed, _, result = line.partition(" ")
        if echoed != operation:
            return fail(label, f"result line is for {echoed}")
        fields = operation.split(":")
        kind = fields[0]
        numbers = [int(field) for field in fields[1:]]
        if kind == "read":
            start, end = numbers
            if not succeeded(label, result, start <= end <= dimension):
                continue
            got = np.frombuffer(bytes.fromhex(result), dtype="<f4").reshape(-1, 2)
            if device is not None:
                check_exact(label, got, device[start:end])
            else:
                check_scaled(label + " vs one step", got, pending[start:end])
            if chain_moved:
                check_scaled(label + " vs chain", got, chain[start:end])
            if device is None and (start, end) == (0, dimension):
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
                device = None
                chain_moved = True
        elif kind == "project":
            qubit, value = numbers
            possible = qubit < qubits and can_normalize(branch_weights(current, qubit)[value])
            if succeeded(label, result, possible):
                pending = projected(current, qubit, value)
                chain = projected(chain, qubit, value)
                device = None
                chain_moved = True
        elif kind == "reset":
            token = numbers[0]
            if succeeded(label, result, token < 1 << token_qubits) and token != 0:
                device = moved_slab(device, memory_qubits, token)
                chain = measured_slab(chain, memory_qubits, token)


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
        print("rejected_constructions:")
        rejected_constructions(binary, folder)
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
    for failure in failures:
        print("FAIL", failure)
    print("PASS" if not failures else f"{len(failures)} FAILURES")
    sys.exit(bool(failures))


main()
