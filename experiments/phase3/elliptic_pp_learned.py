"""Elliptic++ actors: does learning the Fourier frequencies close the gap to boosting? (internal use only, see DATASETS.md)

Same data, split, features and training subsample as elliptic_pp_actors.py. Three networks trained identically (Adam, weighted BCE, up to 30 epochs, epoch picked on
validation AP, MLP head 256 hidden with dropout 0.2):
  frozen   random Fourier layer phi(x) = [cos(sigma W x), sin(sigma W x)], W fixed at its random initialisation (the current encoder)
  learned  the same layer with W and a phase offset b trainable (initialised identically)
  raw_mlp  no Fourier layer: an MLP on the rank-normal features (control for whether the Fourier layer helps at all)
Reference: boosting (HistGradientBoosting) from elliptic_pp_actors.py, retrained here for the same seeds.
Usage: SEEDS=0,1,2 python elliptic_pp_learned.py 512
Note: with learned frequencies the encoder is a trained neural network; the exact hypervector (kernel) interpretation is no longer guaranteed.
"""
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
SIGMA = 0.35
EPOCHS = 30
D = os.path.join(os.path.dirname(__file__), "data", "elliptic_pp", "Elliptic++ Dataset")


class Net(torch.nn.Module):
    def __init__(self, d_in, dim, mode, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mode = mode
        if mode == "raw_mlp":
            self.head = torch.nn.Sequential(torch.nn.Linear(d_in, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
        else:
            w = torch.randn(d_in, dim, generator=g) * SIGMA
            self.W = torch.nn.Parameter(w, requires_grad=(mode == "learned"))
            self.b = torch.nn.Parameter(torch.zeros(dim), requires_grad=(mode == "learned"))
            self.head = torch.nn.Sequential(torch.nn.Linear(2 * dim, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))

    def forward(self, x):
        if self.mode != "raw_mlp":
            ph = x @ self.W + self.b
            x = torch.cat([torch.cos(ph), torch.sin(ph)], dim=1)
        return self.head(x).squeeze(1)


def train(mode, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    net = Net(Xtr.shape[1], DIM, mode, seed)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, yt, Xv = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)), torch.from_numpy(Xva)
    best = (-1.0, None)
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            b = perm[i : i + 512]
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ap = average_precision_score(yva, net(Xv).numpy())
        if ap > best[0]:
            best = (ap, {k: v.clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[2]


def main():
    t0 = time.perf_counter()
    f = pl.read_csv(os.path.join(D, "wallets_features.csv"), infer_schema_length=20000)
    c = pl.read_csv(os.path.join(D, "wallets_classes.csv"))
    f = f.join(c, on="address", how="inner").filter(pl.col("class").is_in([1, 2]))
    step = f["Time step"].to_numpy()
    y = (f["class"].to_numpy() == 1).astype(int)
    addr = f["address"].to_numpy()
    cols = [x for x in f.columns if x not in ("address", "Time step", "class")]
    X = np.nan_to_num(f.select(cols).fill_null(0).to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(np.log1p(np.abs(X))), -4, 4).astype(np.float32)
    seen = set(addr[tr | va].tolist())
    new = np.array([a not in seen for a in addr[te]])
    names = ["gbm", "frozen", "learned", "raw_mlp"]
    res = {k: [] for k in names}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        itr = np.where(tr)[0]
        sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=60000, replace=False)])
        out = {}
        for mode in ("frozen", "learned", "raw_mlp"):
            net, ep = train(mode, Z[sub], y[sub], Z[va], y[va], seed)
            with torch.no_grad():
                out[mode] = net(torch.from_numpy(Z[te])).numpy()
            print(f"    seed {seed} {mode}: best epoch {ep}", flush=True)
        gb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(Z[tr], y[tr])
        out["gbm"] = gb.decision_function(Z[te])
        for k in names:
            res[k].append((average_precision_score(y[te], out[k]), average_precision_score(y[te][new], out[k][new])))
        print(f"  seed {seed}: " + "  ".join(f"{k} AP {res[k][-1][0]:.3f}" for k in names) + f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"\nD={DIM}, {len(SEEDS)} seeds: test AP (all rows) | test AP (new addresses)")
    for k in names:
        a = np.array(res[k])
        print(f"  {k:<8} AP {a[:,0].mean():.3f} (sd {a[:,0].std():.3f}) | new {a[:,1].mean():.3f} (sd {a[:,1].std():.3f})")


if __name__ == "__main__":
    main()
