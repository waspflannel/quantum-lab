import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bigram_circuit import apply_layers, apply_tree, compile_model, inverse, tree_angles, tree_gates
from qseq import Circuit, QSeqTokenizer


HERE = Path(__file__).resolve().parent
EXPORT = HERE / 'part9-bigram.qseq'


def corpus():
    tokenizer = QSeqTokenizer.load(HERE / 'tokenizer.json')
    poems = [tokenizer.encode(p) for p in (HERE / 'sonnets.txt').read_text().rstrip('\n').split('\n\n')]
    counts = np.full((32, 32), 0.1)
    for poem in poems[:8]:
        np.add.at(counts, (poem[:-1], poem[1:]), 1)
    train = np.concatenate(poems[:8])
    unigram = np.bincount(train, minlength=32) / len(train)
    windows = [p[i:i+8] for p in poems[8:] for i in range(0, len(p), 8)]
    assert (len(train), len(windows), sum(map(len, windows))) == (4895, 155, 1238)
    return counts, unigram, windows, tokenizer


def amplitudes(angles):
    tokens = torch.arange(32)
    amplitudes = torch.ones((32, 32), dtype=torch.float64)
    for depth in range(5):
        prefix = tokens >> (5-depth)
        half = angles[:, (1 << depth)-1 + prefix] / 2
        amplitudes *= torch.where((tokens >> (4-depth)) & 1 != 0, half.sin(), half.cos())
    return amplitudes


def score_table(windows, unigram, table):
    return -sum(np.log(unigram[w[0]]) + np.log(table[w[:-1], w[1:]]).sum()
                for w in windows) / sum(map(len, windows))


def recurrent_logs(windows, step):
    memories = np.eye(32)[:1].repeat(len(windows), axis=0)
    logs = [[] for w in windows]
    for pos in range(max(map(len, windows))):
        active = [i for i, w in enumerate(windows) if pos < len(w)]
        states = step(memories[active])
        weights = (np.abs(states.astype(np.complex128))**2).sum(-1)
        ids = [windows[i][pos] for i in active]
        chosen = weights[np.arange(len(active)), ids]
        memories = memories.astype(states.dtype, copy=False)
        memories[active] = states[np.arange(len(active)), ids] / np.sqrt(chosen[:, None])
        for i, logp in zip(active, np.log(chosen / weights.sum(-1))):
            logs[i].append(logp)
    return logs


def nll(logs):
    return -np.concatenate(logs).mean()


def check_recurrence(windows, unigram, angles, basis):
    rows = amplitudes(angles).detach().numpy()
    encoded = rows @ basis.T
    logs = recurrent_logs(windows, lambda m: (m @ basis)[:, :, None] * encoded)
    expected = [np.log(np.r_[unigram[w[0]], rows[w[:-1], w[1:]]**2]) for w in windows]
    assert np.max(np.abs(np.concatenate(logs)-np.concatenate(expected))) < 1e-10
    return nll(logs)


def train(initial, counts, unigram, windows, basis):
    angles = torch.tensor(initial, requires_grad=True)
    optimizer = torch.optim.Adam([angles], lr=.02)
    weights = torch.tensor(counts / counts.sum())
    target = counts / counts.sum(1, keepdims=True)
    optimum = -(weights * torch.from_numpy(target).log()).sum().item()
    print('initial recurrence', check_recurrence(windows, unigram, angles, basis))
    for update in range(201):
        probs = amplitudes(angles).square()
        loss = -(weights * probs.log()).sum()
        if update in (0, 50, 200):
            print('update', update, score_table(windows, unigram, probs.detach().numpy()))
        if update < 200:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print('excess, max row error', loss.item()-optimum, np.abs(probs.detach().numpy()-target).max())
    print('final recurrence', check_recurrence(windows, unigram, angles, basis))
    return angles.detach().numpy()


def verify_states(model, memories, encoded, expected, dtype):
    states = apply_layers(model, memories, dtype)
    masses = (np.abs(states.astype(np.complex128))**2).sum(-1)
    probs = masses / masses.sum(-1, keepdims=True)
    valid = expected > 0
    slabs = states[valid] / np.sqrt(masses[valid, None])
    target = np.broadcast_to(encoded, states.shape)[valid]
    overlaps = (target.conj()*slabs).sum(-1)
    distance = np.linalg.norm(slabs - target*(overlaps/abs(overlaps))[:, None], axis=-1)
    errors = (abs(probs-expected).max(), abs(np.log(probs[valid]/expected[valid])).max(), distance.max())
    print(dtype.__name__, 'prob, log, state L2', *errors)
    if model.angles.dtype == torch.float64:
        assert max(errors) < 1e-10
    else:
        assert errors[0] < 1e-5 and errors[1] < 1e-4


def rust_check(binary, tokenizer, unigram, table, model):
    prompts = ['a', ' ', '  ', 'aaaa', 'the world', 'z z']
    worst = np.zeros((2, 2))
    sequences = [tokenizer.encode(prompt) for prompt in prompts]
    padded = [ids + [0]*(max(map(len, sequences))-len(ids)) for ids in sequences]
    with torch.no_grad():
        python_logs = model(torch.tensor(padded)).numpy()
    elapsed = 0
    for prompt, ids, logs in zip(prompts, sequences, python_logs):
        start = perf_counter()
        reply = subprocess.check_output([binary, 'qseq-text', EXPORT, HERE / 'tokenizer.json',
                                         '5070', '0', prompt], encoding='utf-8')
        reply = json.loads(reply)
        elapsed += perf_counter()-start
        scores = reply['scores']['prompt']
        assert reply['outcome']['kind'] == 'complete' and [s['id'] for s in scores] == ids
        logs = logs[:len(ids)]
        exact = np.log(np.r_[unigram[ids[0]], table[ids[:-1], ids[1:]]])
        for i, ref in enumerate([logs, exact]):
            for logp, score in zip(ref, scores):
                errors = [abs(np.exp(logp)-score['probability']), abs(logp-score['log_probability'])]
                worst[i] = np.maximum(worst[i], errors)
    print('Rust vs Python, Rust vs exact (prob, log)', worst.tolist(), 'Rust seconds', elapsed)
    assert (worst <= [1e-5, 1e-4]).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--numerics', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    counts, unigram, windows, tokenizer = corpus()
    table = counts / counts.sum(1, keepdims=True)
    baseline = score_table(windows, unigram, table)
    print('unigram, bigram, space', -np.log(unigram[np.concatenate(windows)]).mean(),
          baseline, table[:, tokenizer.ids[' ']].sum())
    preparation = tree_gates(tree_angles(unigram))
    basis = apply_tree(preparation, np.eye(32))
    angles = tree_angles(table)
    assert abs(baseline-2.461067993) < 1e-9
    analytical = check_recurrence(windows, unigram, torch.tensor(angles), basis)
    print('analytical recurrence', analytical)
    assert abs(analytical-baseline) < 1e-10
    noise = np.random.default_rng(5070).normal(0, .05, angles.shape)
    for name in ['exact', 'perturbed', 'scratch']:
        start = perf_counter()
        rows = angles if name == 'exact' else train(
            (angles if name == 'perturbed' else np.pi/2) + noise, counts, unigram, windows, basis)
        model = compile_model(preparation, rows)
        if name == 'exact':
            encoded = apply_tree(inverse(preparation), np.sqrt(table))
            memories = np.vstack([np.eye(32)[0], encoded])
            expected = np.vstack([unigram, table])
            verify_states(model, memories, encoded, expected, np.complex128)
            model.save(EXPORT)
            model = Circuit.load(EXPORT)
            verify_states(model, memories, encoded, expected, np.complex128)
            verify_states(model, memories, encoded, expected, np.complex64)
            print('depth, active, total, bytes', model.depth, model.angles.count_nonzero().item(),
                  model.angles.numel(), EXPORT.stat().st_size)
            if args.numerics:
                rust_check(args.numerics, tokenizer, unigram, table, model)
        else:
            model.float()
        score = nll(recurrent_logs(windows, lambda m: apply_layers(model, m, np.complex64)))
        reference = score_table(windows, unigram, amplitudes(torch.tensor(rows)).square().numpy())
        assert abs(score-reference) < 1e-4
        print(name, 'compiled score', score, 'elapsed', perf_counter()-start)
        if name == 'exact':
            production = []
            with torch.no_grad():
                for length in sorted(set(map(len, windows))):
                    batch = [w for w in windows if len(w) == length]
                    production.extend(model(torch.tensor(batch)).numpy())
            print('production forward', nll(production), 'elapsed total', perf_counter()-start)


if __name__ == '__main__':
    main()
