"""GIN baseline for graph classification on the cleaned TU datasets (plain PyTorch, CPU; same data as graphhd_tu.py: NOT the standard
TUDataset splits, see DATASETS.md). Topology only: node features are one-hot degrees (capped at 10), as in the GraphHD / VS-Graph
setups. 3 GIN layers (MLP with 32 hidden units, sum aggregation, learnable epsilon), sum pooling of every layer concatenated, linear
head; Adam lr 0.01, batch 64, 10-fold stratified CV (1 repeat, seed 0), fixed number of epochs per dataset (no early stopping on
the test fold). Compare with GraphHD and WL + linear SVM in HYPERVECTOR_PLAN.md (3 repeats there).
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent.parent / "phase1"))
import graphhd_tu as gt  # noqa: E402

torch.set_num_threads(8)
MAXDEG = 10


def batch_of(graphs, idx):
    xs, rows, cols, gid, off = [], [], [], [], 0
    for g, i in enumerate(idx):
        n, e = graphs[i]
        deg = np.bincount(e[1], minlength=n) if e.shape[1] else np.zeros(n, dtype=int)
        oh = np.zeros((n, MAXDEG + 1), dtype=np.float32)
        oh[np.arange(n), np.minimum(deg, MAXDEG)] = 1
        xs.append(oh)
        rows.append(e[1] + off)
        cols.append(e[0] + off)
        gid.append(np.full(n, g))
        off += n
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = torch.sparse_coo_tensor(np.vstack([r, c]), np.ones(len(r), dtype=np.float32), (off, off)).coalesce()
    return torch.tensor(np.vstack(xs)), A, torch.tensor(np.concatenate(gid)), len(idx)


class GIN(nn.Module):
    def __init__(self, nin, hid=32, layers=3):
        super().__init__()
        self.eps = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(nin if k == 0 else hid, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU()) for k in range(layers)])
        self.head = nn.Linear(nin + hid * layers, 2)

    def forward(self, x, A, gid, ng):
        pools = [torch.zeros(ng, x.shape[1]).index_add_(0, gid, x)]
        h = x
        for eps, mlp in zip(self.eps, self.mlps):
            h = mlp((1 + eps) * h + torch.sparse.mm(A, h))
            pools.append(torch.zeros(ng, h.shape[1]).index_add_(0, gid, h))
        return self.head(torch.cat(pools, dim=1))


def run(name, epochs):
    graphs, y = gt.load_tu(name)
    accs = []
    t0 = time.perf_counter()
    for fold, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
        torch.manual_seed(fold)
        net = GIN(MAXDEG + 1)
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        rng = np.random.default_rng(fold)
        for ep in range(epochs):
            net.train()
            perm = rng.permutation(tr)
            for b in range(0, len(perm), 64):
                x, A, gid, ng = batch_of(graphs, perm[b : b + 64])
                opt.zero_grad()
                loss = nn.functional.cross_entropy(net(x, A, gid, ng), torch.tensor(y[perm[b : b + 64]]))
                loss.backward()
                opt.step()
        net.eval()
        correct = 0
        with torch.no_grad():
            for b in range(0, len(te), 256):
                x, A, gid, ng = batch_of(graphs, te[b : b + 256])
                correct += int((net(x, A, gid, ng).argmax(dim=1).numpy() == y[te[b : b + 256]]).sum())
        accs.append(correct / len(te))
        print(f"  {name} fold {fold}: acc {accs[-1]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"{name}: GIN {epochs} epochs, 10-fold acc {np.mean(accs):.3f} (sd over folds {np.std(accs):.3f}); majority {max(np.bincount(y))/len(y):.3f}", flush=True)


if __name__ == "__main__":
    plan = {"MUTAG": 60, "PTC_FM": 60, "PROTEINS": 40, "NCI1": 30, "DD": 20}
    for name in sys.argv[1:] or list(plan):
        run(name, plan[name])
