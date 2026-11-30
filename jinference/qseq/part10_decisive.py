import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bigram_circuit import apply_tree, tree_angles, tree_gates
from part9_bigram import HERE, corpus


SEED = 5070
PROMPTS = ("Is it for fear t", "the world", "shall i")
NAMES = ("Q6", "Q7", "Q8", "Matched", "Larger")
PARAMS = (2016, 4064, 8160, 8160, 19296)


def tables(poems, k):
    tokens = np.concatenate(poems)
    uni = np.bincount(tokens, minlength=32) / len(tokens)
    bi = np.full((32, 32), 0.1)
    tri = np.full((32, 32, 32), float(k))
    for poem in poems:
        np.add.at(bi, (poem[:-1], poem[1:]), 1)
        np.add.at(tri, (poem[:-2], poem[1:-1], poem[2:]), 1)
    return [np.full(32, 1/32), uni, bi/bi.sum(-1, keepdims=True),
            tri/tri.sum(-1, keepdims=True)]


def distribution(tables, order, prefix):
    depth = min(order, len(prefix)+1)
    if depth < 2:
        return tables[depth]
    return tables[depth][tuple(prefix[-(depth-1):])]


def table_score(tables, order, windows):
    losses = [-math.log(distribution(tables, order, w[:i])[y])
              for w in windows for i, y in enumerate(w)]
    return np.mean(losses)


def samples(tokenizer, predict):
    result = []
    for i, prompt in enumerate(PROMPTS):
        prefix = tokenizer.encode(prompt)
        rng = np.random.default_rng(SEED+i)
        generated = []
        for _ in range(24):
            p = np.asarray(predict(prefix + generated), dtype=float)
            generated.append(int(rng.choice(32, p=p/p.sum())))
        result.append(tokenizer.decode(generated))
    return result


def evaluation_batch(windows, device):
    ids = torch.tensor([w+[0]*(8-len(w)) for w in windows], device=device)
    mask = torch.arange(8, device=device) < torch.tensor(list(map(len, windows)), device=device)[:, None]
    return ids, mask


class QSeq(nn.Module):
    def __init__(self, width, uni, bigram):
        super().__init__()
        h = 1 << (width-5)
        self.h = h
        self.rows = nn.Parameter(torch.tensor(tree_angles(bigram))[:, None].repeat(1, h, 1))
        mixer = np.random.default_rng(SEED).uniform(-np.pi, np.pi, (32, h-1))
        self.rotations = nn.Parameter(torch.tensor(mixer))
        self.register_buffer("start", torch.tensor(uni).sqrt())
        self.register_buffer("identity", torch.eye(h, dtype=torch.double))
        self.pairs = [(a, a+stride) for level in range(width-5)
                      for stride in [1 << level] for a in range(0, h, 2*stride)]

    def operators(self):
        amp = torch.ones_like(self.rows[..., :1])
        for depth in range(5):
            size = 1 << depth
            half = self.rows[..., size-1:2*size-1] * .5
            amp = (amp.unsqueeze(-1)*torch.stack((half.cos(), half.sin()), -1)).flatten(-2)
        mixer = self.identity.expand(32, -1, -1)
        cos, sin = self.rotations.cos(), self.rotations.sin()
        for k, (a, b) in enumerate(self.pairs):
            c, s = cos[:, k:k+1], sin[:, k:k+1]
            left, right = mixer[:, a], mixer[:, b]
            mixer = mixer.clone()
            mixer[:, a] = c*left-s*right
            mixer[:, b] = s*left+c*right
        return amp.transpose(1, 2), mixer

    def forward(self, ids, successor=False):
        rows, mixers = self.operators()
        memory = (self.start[:, None]*self.identity[0]).expand(len(ids), -1, -1)
        batch = torch.arange(len(ids), device=ids.device)
        logs = []
        for i, y in enumerate(ids.T):
            selected = memory[batch, y]
            mass = selected.square().sum(-1)
            logs.append(mass.log())
            if successor or i+1 < ids.size(1):
                history = selected * mass.rsqrt()[:, None]
                history = (mixers[y] @ history.unsqueeze(-1)).squeeze(-1)
                memory = rows[y]*history[:, None]
        if successor:
            return memory.square().sum(-1)
        return torch.stack(logs, 1)


class Transformer(nn.Module):
    def __init__(self, d, heads, ff, uni):
        super().__init__()
        self.heads = heads
        self.register_buffer("unigram", torch.tensor(uni).float())
        self.tokens = nn.Embedding(32, d)
        nn.init.normal_(self.tokens.weight, std=.02)
        self.pos = nn.Parameter(torch.randn(7, d)*.02)
        self.norms = nn.ModuleList(nn.RMSNorm(d) for _ in range(3))
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.output = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, ff, bias=False), nn.GELU(), nn.Linear(ff, d, bias=False))

    def logits(self, prefix):
        x = self.tokens(prefix)+self.pos[:prefix.size(1)]
        q, k, v = self.qkv(self.norms[0](x)).reshape(
            *prefix.shape, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x+self.output(attn.transpose(1, 2).reshape_as(x))
        x = x+self.ff(self.norms[1](x))
        return F.linear(self.norms[2](x), self.tokens.weight)

    def forward(self, ids, successor=False):
        if successor:
            return self.logits(ids[:, -7:])[:, -1].softmax(-1)
        first = self.unigram[ids[:, :1]].log()
        logits = self.logits(ids[:, :-1])
        return torch.cat((first, logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)), 1)


@torch.no_grad()
def reference(model, windows, uni):
    ids, mask = evaluation_batch(windows, "cpu")
    zero = -model(ids)[mask].mean().item()
    assert abs(zero-2.461067993) < 1e-8
    model.rows[:, 1, 0].add_(.8)
    rows, mixers = model.operators()
    h = model.h
    blocks = torch.einsum("yxj,yjh->yxjh", rows, mixers).reshape(32, 32*h, h)
    operator = torch.block_diag(*blocks.unbind())
    gram = (operator.T @ operator-torch.eye(32*h)).abs().max().item()
    basis = apply_tree(tree_gates(tree_angles(uni)), np.eye(32))
    state = torch.tensor(basis[0, :, None])*model.identity[0]
    prefix = torch.tensor([[1, 4, 2, 1]])
    errors = []
    for i, y in enumerate(prefix[0]):
        joint = (operator @ state.flatten()).reshape(32, 32, h)
        p = joint.square().sum((1, 2))
        errors.append(abs(p[y].log()-model(prefix[:, :i+1])[0, -1]).item())
        state = joint[y]/p[y].sqrt()
        errors.append((state.square().sum(-1)-model(prefix[:, :i+1], True)[0]).abs().max().item())
    a, b = model(torch.tensor([[1, 4], [2, 4]]), True)
    delta = (a-b).abs().max().item()
    assert max(gram, *errors) < 1e-10 and delta > 1e-6
    return dict(zero=zero, gram=gram, projection=max(errors), sensitivity=delta)


def training_windows(poems):
    rng = random.Random(SEED)
    batches = []
    for _ in range(2000):
        batch = []
        for _ in range(32):
            poem = rng.choice(poems)
            i = rng.randrange(len(poem)-7)
            batch.append(poem[i:i+8])
        batches.append(batch)
    return torch.tensor(batches, device="cuda")


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


class Run:
    def __init__(self, name, model, budget, path):
        self.name = name
        self.model = model.float().cuda()
        self.path = path
        self.opt = (torch.optim.Adam(model.parameters(), lr=.003) if isinstance(model, QSeq)
                    else torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01))
        self.remaining = budget
        self.best = math.inf
        self.step = self.best_step = self.stale = 0
        self.evaluated = -1
        self.reason = ""
        self.batch_time = self.eval_time = .01

    @torch.no_grad()
    def evaluate(self, validation):
        start = time.monotonic()
        ids, mask = validation
        score = -self.model(ids)[mask].double().mean().item()
        assert math.isfinite(score)
        if score < self.best:
            self.best, self.best_step, self.stale = score, self.step, 0
            temp = self.path.with_suffix(".tmp")
            torch.save(dict(weights=self.model.state_dict(), update=self.step, nll=score), temp)
            temp.replace(self.path)
        else:
            self.stale += 1
        self.evaluated = self.step
        self.eval_time = time.monotonic()-start

    def advance(self, batches, validation, deadline, pilot):
        start = time.monotonic()
        limit = min(deadline, start+self.remaining)
        target = 5 if pilot else min(2000, (self.step//25+1)*25)
        if self.step == 0:
            if start+self.eval_time >= limit:
                raise TimeoutError("Insufficient time for update-zero evaluation")
            self.evaluate(validation)
        while self.step < target:
            if time.monotonic()+1.5*(self.batch_time+self.eval_time) >= limit:
                self.reason = "time allocation"
                break
            tick = time.monotonic()
            self.opt.zero_grad()
            (-self.model(batches[self.step]).mean()).backward()
            self.opt.step()
            torch.cuda.synchronize()
            self.batch_time = time.monotonic()-tick
            self.step += 1
        if self.step != self.evaluated and (not pilot or self.reason):
            if time.monotonic()+self.eval_time >= deadline:
                raise TimeoutError("Final evaluation exceeds training deadline")
            self.evaluate(validation)
        if self.stale >= 8:
            self.reason = "early stopping"
        elif self.step == 2000:
            self.reason = "target"
        self.remaining -= time.monotonic()-start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--started", type=float, default=time.monotonic())
    parser.add_argument("--rate", type=float, default=1.24)
    parser.add_argument("--capped", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    counts, uni, windows, tokenizer = corpus()
    poems = [tokenizer.encode(p) for p in (HERE/"sonnets.txt").read_text().rstrip("\n").split("\n\n")]
    tune_windows = [poems[7][i:i+8] for i in range(0, len(poems[7]), 8)]
    tune = {k: table_score(tables(poems[:7], k), 3, tune_windows) for k in (.01, .03, .1, .3, 1, 3)}
    k = min(tune, key=lambda key: (tune[key], -key))
    fitted = tables(poems[:8], k)
    bigram = counts/counts.sum(1, keepdims=True)
    results = {}
    data = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), k=k,
                tuning=tune, controls={}, results=results)
    for order, (name, params) in enumerate(zip(("Uniform", "Unigram", "Bigram", "Trigram"),
                                                (0, 31, 1023, 32767))):
        score = table_score(fitted, order, windows)
        reset = table_score(fitted, min(order, 1), windows)
        results[name] = dict(params=params, nll=score, ppl=math.exp(score), gap=reset-score,
                             samples=samples(tokenizer, lambda p: distribution(fitted, order, p)))
    for name, anchor in zip(results, (3.465735903, 2.985560493, 2.461067993)):
        assert abs(results[name]["nll"]-anchor) < 1e-8
    for width in (6, 7, 8):
        data["controls"][width] = reference(QSeq(width, uni, bigram), windows, uni)
    print(data["device"], flush=True)
    batches = training_windows(poems[:8])
    validation = evaluation_batch(windows, "cuda")
    models = [QSeq(w, uni, bigram) for w in (6, 7, 8)]
    models.extend([Transformer(30, 3, 55, uni), Transformer(48, 4, 84, uni)])
    scale = 1.24/args.rate
    cap = args.started+1.90*3600/args.rate
    deadline = cap-8*60*scale if args.capped else math.inf
    runs = []
    for name, model, minutes, expected in zip(NAMES, models, (16, 20, 24, 8, 8), PARAMS):
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected
        runs.append(Run(name, model, minutes*60*scale if args.capped else math.inf, out/(name+".pt")))
    for run in runs:
        run.advance(batches, validation, min(deadline, args.started+360*scale) if args.capped else deadline, True)
    data["pilot_seconds"] = {r.name: [r.batch_time, r.eval_time] for r in runs}
    forecast = time.monotonic()-args.started + 8*60*scale + sum(
        (2000-r.step)*r.batch_time + 80*r.eval_time for r in runs)
    data["pilot_full_schedule_cu"] = forecast*args.rate/3600
    print("Uncapped pilot forecast in CU", data["pilot_full_schedule_cu"], flush=True)
    save_json(out/"results.json", data)
    while any(not r.reason for r in runs):
        for run in runs:
            if not run.reason:
                run.advance(batches, validation, deadline, False)
                print(run.name, run.step, run.best_step, run.best, run.reason, flush=True)
    with torch.no_grad():
        ids, mask = validation
        for run in runs:
            model = run.model
            model.load_state_dict(torch.load(run.path, weights_only=True)["weights"])
            logs = model(ids)
            reset = (model.start[ids].square().log() if isinstance(model, QSeq)
                     else model.unigram[ids].log())
            delta = (logs-reset).double()
            first = delta[:, 0].abs().max().item()
            assert first < 1e-6
            def predict(prefix):
                return model(torch.tensor([prefix], device="cuda"), True)[0].cpu().numpy()
            results[run.name] = dict(nll=run.best, ppl=math.exp(run.best), params=sum(
                p.numel() for p in model.parameters()), best=run.best_step, stop=run.step,
                reason=run.reason, gap=delta[mask].mean().item(),
                later=delta[:, 1:][mask[:, 1:]].mean().item(), first=first,
                samples=samples(tokenizer, predict))
    data["elapsed"] = time.monotonic()-args.started
    save_json(out/"results.json", data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
