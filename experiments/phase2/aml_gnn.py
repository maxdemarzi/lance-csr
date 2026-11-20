"""AMLworld accounts: plain-PyTorch GNN baselines on the SAME features, graph and splits as aml_fpe_head.py / aml_gbm_tune.py (open item 3;
internal use, see DATASETS.md). Full-batch, transductive (the whole transaction graph is visible; only train labels are used).

Inputs: the rank-transformed own log features (Z). Models, 2 layers, hidden 128, dropout 0.3, Adam lr 0.01, weighted cross-entropy
(positive weight = train neg/pos), 150 epochs, epoch chosen by VALIDATION average precision:
  sage-und  GraphSAGE with mean aggregation over undirected neighbours
  sage-dir  GraphSAGE with separate out- and in-neighbour mean aggregations (matches the encoder's out/in split)
Usage: GNN_SEEDS=0,1 python aml_gnn.py   (AML_TRANS selects the dataset). Reference, HI-Small: tuned boosting AP 0.291, encoder + MLP head 0.28.
"""
import sys
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

torch.set_num_threads(8)
import os

SEEDS = [int(x) for x in os.environ.get("GNN_SEEDS", "0,1").split(",")]  # not argv: aml_accounts parses argv[1] on import


def tsp(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce()


class Net(nn.Module):
    def __init__(self, nin, nops, hid=128, drop=0.3):
        super().__init__()
        self.l1, self.l2 = nn.Linear(nin * (1 + nops), hid), nn.Linear(hid * (1 + nops), 2)
        self.drop = nn.Dropout(drop)

    def prop(self, As, x):
        return torch.cat([x] + [torch.sparse.mm(A, x) for A in As], dim=1)

    def forward(self, As, x):
        h = torch.relu(self.l1(self.prop(As, self.drop(x))))
        return self.l2(self.prop(As, self.drop(h)))


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, _ = aa.own_features(df, n)
    Z = np.log1p(np.abs(X))
    Zn = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(Z), -4, 4).astype(np.float32)
    Zt = torch.from_numpy(Zn)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    Asym = ((A + A.T) > 0).astype(np.float32)
    Aund = aa.row_norm(Asym.tocsr())
    ops = {"sage-und": [tsp(Aund)], "sage-dir": [tsp(Aout), tsp(Ain)]}
    yt_all = torch.from_numpy(y)
    print(f"{n:,} accounts, {len(e):,} edges", flush=True)
    res = {k: [] for k in ops}
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        w = torch.tensor([1.0, float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))])
        trt = torch.from_numpy(tr)
        for kind, As in ops.items():
            torch.manual_seed(seed)
            net = Net(Zt.shape[1], len(As))
            opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
            best, state = -1, None
            for ep in range(150):
                net.train()
                opt.zero_grad()
                nn.functional.cross_entropy(net(As, Zt)[trt], yt_all[trt], weight=w).backward()
                opt.step()
                if ep % 5 == 4:
                    net.eval()
                    with torch.no_grad():
                        s = net(As, Zt)[:, 1].numpy()
                    ap = average_precision_score(y[va], s[va])
                    if ap > best:
                        best, state = ap, {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                s = net(As, Zt)[:, 1].numpy()
            res[kind].append((average_precision_score(y[te], s[te]), aa.topk_recall(y[te], s[te])))
            print(f"  seed {seed} {kind}: val AP {best:.3f} test AP {res[kind][-1][0]:.3f} recall@1% {res[kind][-1][1]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    for k, v in res.items():
        a = np.array(v)
        print(f"GNN {k}: test AP {a[:,0].mean():.3f} (sd {a[:,0].std():.3f})  recall@1% {a[:,1].mean():.3f}  ({len(SEEDS)} seed(s))")


if __name__ == "__main__":
    main()
