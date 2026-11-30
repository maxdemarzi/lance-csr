"""ogbn-arxiv node classification (official OGB split: train <= 2017, val 2018, test 2019; accuracy; ODC-BY data).

Models on the 128-d features, with and without graph aggregation (symmetrised, row-normalised adjacency, 0/1/2 hops):
  ridge  one-vs-rest ridge on random Fourier features (sum-only statistics: exact federation / deletion), D=2048 or 4096
  mlp    plain MLP, epoch by validation accuracy
  sage   full-batch GraphSAGE (mean), 3 layers
Published reference points (OGB leaderboard): MLP 0.5550, GraphSAGE 0.7149, GCN 0.7174 on the same split.
Usage: python ogbn_arxiv.py        (writes ogbn_arxiv.out via shell redirect)
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse

torch.set_num_threads(int(os.environ.get("THREADS", 8)))
ROOT = os.path.join(os.path.dirname(__file__), "data", "ogb")


def load():
    # torch>=2.6 defaults weights_only=True, which OGB's cached files do not satisfy
    _orig = torch.load
    torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": False})
    from ogb.nodeproppred import NodePropPredDataset

    ds = NodePropPredDataset("ogbn-arxiv", root=ROOT)
    g, y = ds[0]
    sp = ds.get_idx_split()
    n = g["num_nodes"]
    e = g["edge_index"]
    A = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float32), (e[0], e[1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32).tocsr()
    return g["node_feat"].astype(np.float32), y[:, 0], sp, A


def rownorm(A):
    d = np.asarray(A.sum(1)).ravel()
    d[d == 0] = 1
    return sparse.diags(1.0 / d) @ A


def ridge_fourier(X, y, tr, va, te, D, sigma, lams):
    rng = np.random.default_rng(0)
    W = rng.normal(0, sigma, (X.shape[1], D)).astype(np.float32)
    b = rng.uniform(0, 2 * np.pi, D).astype(np.float32)
    F = lambda M: np.sqrt(2.0 / D) * np.cos(M @ W + b)
    Ftr = F(X[tr])
    Y = np.eye(40, dtype=np.float32)[y[tr]]
    A = Ftr.T @ Ftr
    B = Ftr.T @ Y
    Fva, Fte = F(X[va]), F(X[te])
    best = None
    for lam in lams:
        w = np.linalg.solve(A + lam * np.trace(A) / D * np.eye(D, dtype=np.float32), B)
        v = ((Fva @ w).argmax(1) == y[va]).mean()
        if best is None or v > best[0]:
            best = (v, lam, ((Fte @ w).argmax(1) == y[te]).mean())
    return best


def mlp(X, y, tr, va, te, seed, epochs=200, hid=256, drop=0.5):
    torch.manual_seed(seed)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y).long()
    net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, 40))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    best = (0, 0)
    for ep in range(epochs):
        net.train()
        perm = torch.from_numpy(np.random.default_rng(seed * 1000 + ep).permutation(tr))
        for i in range(0, len(perm), 4096):
            idx = perm[i : i + 4096]
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xt[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(Xt).argmax(1).numpy()
        v = (p[va] == y[va]).mean()
        if v > best[0]:
            best = (v, (p[te] == y[te]).mean())
    return best


class Sage(nn.Module):
    def __init__(self, din, hid, layers=3, drop=0.5):
        super().__init__()
        dims = [din] + [hid] * (layers - 1) + [40]
        self.self_ = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.nb = nn.ModuleList(nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(layers))
        self.bn = nn.ModuleList(nn.BatchNorm1d(hid) for _ in range(layers - 1))
        self.drop = drop

    def forward(self, x, A):
        for i in range(len(self.self_)):
            x = self.self_[i](x) + self.nb[i](torch.sparse.mm(A, x))
            if i < len(self.self_) - 1:
                x = nn.functional.dropout(torch.relu(self.bn[i](x)), self.drop, self.training)
        return x


def sage(X, y, A, tr, va, te, seed, epochs, hid=256):
    torch.manual_seed(seed)
    M = A.tocoo()
    At = torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce()
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y).long()
    net = Sage(X.shape[1], hid)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    best = (0, 0, 0)
    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        out = net(Xt, At)
        nn.functional.cross_entropy(out[tr], yt[tr]).backward()
        opt.step()
        if ep % 5 == 4:
            net.eval()
            with torch.no_grad():
                p = net(Xt, At).argmax(1).numpy()
            v = (p[va] == y[va]).mean()
            if v > best[0]:
                best = (v, (p[te] == y[te]).mean(), ep)
        if ep % 50 == 49:
            print(f"      sage seed {seed} epoch {ep + 1}: best val {best[0]:.4f} test {best[1]:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return best


def main():
    t0 = time.perf_counter()
    X, y, sp, A = load()
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    print(f"{len(y):,} nodes, {A.nnz // 2:,} undirected links, train {len(tr):,}, val {len(va):,}, test {len(te):,} ({time.perf_counter()-t0:.0f}s)", flush=True)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = ((X - mu) / sd).astype(np.float32)
    P = rownorm(A)
    hops = [Xs]
    for _ in range(2):
        hops.append((P @ hops[-1]).astype(np.float32))
    variants = {"own": hops[0], "own+1hop": np.hstack(hops[:2]), "own+2hop": np.hstack(hops)}
    for name, G in ([] if os.environ.get("SAGE_ONLY") else variants.items()):
        best = None
        for sigma in (0.03, 0.06, 0.12):
            r = ridge_fourier(G, y, tr, va, te, 2048, sigma / np.sqrt(G.shape[1] / 128), (1e-4, 1e-3, 1e-2, 1e-1))
            if best is None or r[0] > best[0]:
                best = r + (sigma,)
        print(f"  ridge (sum-only, D=2048) {name:<9} val {best[0]:.4f} test {best[2]:.4f} (sigma {best[3]}, lam {best[1]}) ({time.perf_counter()-t0:.0f}s)", flush=True)
        m = [mlp(G, y, tr, va, te, s) for s in range(3)]
        print(f"  MLP {name:<9} val {np.mean([a for a, _ in m]):.4f} test {np.mean([b for _, b in m]):.4f} (sd {np.std([b for _, b in m]):.4f}) ({time.perf_counter()-t0:.0f}s)", flush=True)
    ep = int(os.environ.get("EPOCHS", 300))
    s = [sage(Xs, y, P, tr, va, te, seed, ep) for seed in range(int(os.environ.get("SEED0", 0)), int(os.environ.get("SEED0", 0)) + int(os.environ.get("SEEDS", 2)))]
    print(f"  GraphSAGE 3 layers ({ep} epochs): val {np.mean([a for a, _, _ in s]):.4f} test {np.mean([b for _, b, _ in s]):.4f} (sd {np.std([b for _, b, _ in s]):.4f}; best epochs {[e for _, _, e in s]}) ({time.perf_counter()-t0:.0f}s)")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
