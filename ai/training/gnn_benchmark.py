"""Does a graph neural network add anything? Same split, same test rows.

The transactions of each week are classified with a GraphSAGE encoder that only
sees the graph of the 30 days BEFORE that week, so no future edge leaks in.
Two networks get identical transaction features; only one also gets the graph:
    mlp  transaction features only
    gnn  transaction features + GraphSAGE embeddings of both accounts

    pip install -r training/requirements.txt torch
    python -m training.gnn_benchmark
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from detector.features import CATEGORICAL
from training.metrics import best_f1_threshold, report
from training.split import load

GRAPH_DAYS, BLOCK_DAYS, HIDDEN = 30, 7, 48
EPOCHS = {"mlp": 12, "gnn": 20}   # the GNN takes fewer, larger steps per epoch


class SAGE(nn.Module):
    """GraphSAGE layer that averages neighbours separately in each direction."""

    def __init__(self, i, o):
        super().__init__()
        self.me, self.inc, self.out = nn.Linear(i, o), nn.Linear(i, o), nn.Linear(i, o)
        self.norm = nn.LayerNorm(o)

    @staticmethod
    def mean(x, src, dst):
        s = torch.zeros_like(x).index_add_(0, dst, x[src])
        n = torch.zeros(len(x)).index_add_(0, dst, torch.ones(len(dst))).clamp(min=1)
        return s / n[:, None]

    def forward(self, x, e):
        return F.relu(self.norm(self.me(x) + self.inc(self.mean(x, e[0], e[1]))
                                + self.out(self.mean(x, e[1], e[0]))))


class Net(nn.Module):
    def __init__(self, n_edge, use_graph):
        super().__init__()
        self.use_graph = use_graph
        if use_graph:
            self.g1, self.g2 = SAGE(4, HIDDEN), SAGE(HIDDEN, HIDDEN)
        self.head = nn.Sequential(nn.Linear(n_edge + (2 * HIDDEN if use_graph else 0), 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nodes, graph, s, r, z):
        if self.use_graph:
            h = self.g2(self.g1(nodes, graph), graph)
            z = torch.cat([z, h[s], h[r]], 1)
        return self.head(z).squeeze(1)


def main(prepared="data/prepared", out="models/gnn_benchmark.json", names=("mlp", "gnn")) -> None:
    torch.manual_seed(7)
    torch.set_num_threads(2)
    X, meta, vocab, tr, va, te = load(prepared)
    y, ts = meta["y"].astype(np.float32), meta["ts"]
    sender, receiver = meta["sender"], meta["receiver"]
    n_num = X.shape[1] - len(CATEGORICAL)
    sizes = [len(vocab[c]) for c in CATEGORICAL]
    sample = np.sign(X[tr][::50, :n_num]) * np.log1p(np.abs(X[tr][::50, :n_num]))
    mu, sd = np.nanmean(sample, 0), np.nanstd(sample, 0) + 1e-6

    def edge_input(a, b):
        raw = np.array(X[a:b])
        num = (np.sign(raw[:, :n_num]) * np.log1p(np.abs(raw[:, :n_num])) - mu) / sd
        cats = [np.eye(k, dtype=np.float32)[raw[:, n_num + i].astype(int)] for i, k in enumerate(sizes)]
        return torch.from_numpy(np.concatenate(
            [np.nan_to_num(num), np.isnan(num)[:, 5:], *cats], 1).astype(np.float32))

    def blocks(sl):
        edges = np.arange(ts[sl.start], ts[sl.stop - 1] + 1, BLOCK_DAYS * 86400)
        cuts = np.clip(np.searchsorted(ts, edges), sl.start, sl.stop).tolist() + [sl.stop]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b > a:
                g = int(np.searchsorted(ts, ts[a] - GRAPH_DAYS * 86400))
                yield g, a, b

    def batch(g, a, b, graph):
        z = edge_input(a, b)
        if not graph:
            return None, None, None, None, z
        ids, code = np.unique(np.concatenate([sender[g:b], receiver[g:b]]), return_inverse=True)
        s, r = code[: b - g], code[b - g:]
        e = torch.from_numpy(np.stack([s[: a - g], r[: a - g]]))
        amt = X[g:a, 0]
        nodes = np.stack([np.bincount(e[0], minlength=len(ids)), np.bincount(e[1], minlength=len(ids)),
                          np.bincount(e[0], amt, len(ids)), np.bincount(e[1], amt, len(ids))], 1)
        return (torch.from_numpy(np.log1p(nodes).astype(np.float32) / 5), e,
                torch.from_numpy(s[a - g:]), torch.from_numpy(r[a - g:]), z)

    def score(net, sl, graph):
        net.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(*batch(*k, graph))).numpy() for k in blocks(sl)])

    result = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for name in names:
        graph, t0 = name == "gnn", time.time()
        torch.manual_seed(7)
        net = Net(n_num + n_num - 5 + sum(sizes), graph)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        todo, rng, best = list(blocks(tr)), np.random.default_rng(7), (-1, None)
        for ep in range(EPOCHS[name]):
            net.train()
            for k in rng.permutation(len(todo)):
                g, a, b = todo[k]
                d = batch(g, a, b, graph)
                if graph:   # one graph pass feeds one step
                    loss = F.binary_cross_entropy_with_logits(net(*d), torch.from_numpy(y[a:b]), pos_weight=torch.tensor(20.))
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                else:       # no graph to rebuild: more, smaller steps cost nothing
                    for q in torch.randperm(b - a).split(16384):
                        loss = F.binary_cross_entropy_with_logits(net(None, None, None, None, d[4][q]), torch.from_numpy(y[a:b])[q], pos_weight=torch.tensor(20.))
                        opt.zero_grad(); loss.backward(); opt.step()
            pv = score(net, va, graph)
            m = report(y[va], pv)["pr_auc"]
            print(name, "epoch", ep + 1, "valid PR-AUC", round(m, 4), f"{time.time() - t0:.0f}s", flush=True)
            if m > best[0]:
                best = (m, {k: v.clone() for k, v in net.state_dict().items()})
        net.load_state_dict(best[1])
        result[name] = report(y[te], score(net, te, graph), best_f1_threshold(y[va], score(net, va, graph)))
        result[name]["train_seconds"] = round(time.time() - t0)
        print(name, "TEST", result[name], flush=True)
        Path(out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(names=sys.argv[1:] or ("mlp", "gnn"))
