"""AMLworld accounts: does a nonlinear head or a larger D close the gap to tuned boosting? (open item 5; internal use, see DATASETS.md)

Same task, rank-transformed features, joint-RBF FPE (prod mode, sigma 0.35), neighbour-mean embeddings and split as aml_numeric_fpe.py
(stratified 60/20/20; train subsample = all positives + 60,000 negatives). Heads on [own, mean-out, mean-in] (real and imaginary parts):
  lr   logistic regression, C=0.1, balanced (the earlier head)
  mlp  one hidden layer (256, ReLU, dropout 0.2), weighted BCE, Adam, up to 25 epochs, epoch chosen by VALIDATION AP
Usage: python aml_fpe_head.py DIM [seeds]   (AML_TRANS selects the dataset as in aml_accounts.py)
Reference (HI-Small): tuned boosting own + neighbour means AP 0.291; FPE D=512/1024 + LR about 0.246.
"""
import sys
import time

import numpy as np
import polars as pl
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
SIGMA = 0.35


def train_mlp(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv = torch.from_numpy(Xva)
    best = (-1, None)
    for ep in range(25):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            b = perm[i : i + 512]
            opt.zero_grad()
            lossf(net(Xt[b]).squeeze(1), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ap = average_precision_score(yva, net(Xv).squeeze(1).numpy())
        if ap > best[0]:
            best = (ap, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    net.eval()
    return net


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
    Z = np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(Z), -4, 4).astype(np.float32)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    R = Z.shape[1]
    theta = np.random.default_rng(0).standard_normal((R, DIM)).astype(np.float32)
    phase = SIGMA * (Z @ theta)
    own = np.exp(1j * phase).astype(np.complex64)
    del phase
    print(f"{n:,} accounts, D={DIM}, joint RBF sigma {SIGMA}", flush=True)

    def feats(idx):
        parts = [own[idx], Aout[idx] @ own, Ain[idx] @ own]
        return np.hstack([x for p in parts for x in (p.real, p.imag)]).astype(np.float32)

    res = {"lr": [], "mlp": []}
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        sub = np.concatenate([tr[y[tr] == 1], np.random.default_rng(seed).choice(tr[y[tr] == 0], size=60000, replace=False)])
        Ftr, Fva, Fte = feats(sub), feats(va), feats(te)
        lr = LogisticRegression(max_iter=400, C=0.1, class_weight="balanced").fit(Ftr, y[sub])
        s = lr.decision_function(Fte)
        res["lr"].append((average_precision_score(y[te], s), aa.topk_recall(y[te], s)))
        net = train_mlp(Ftr, y[sub], Fva, y[va], seed)
        with torch.no_grad():
            s = net(torch.from_numpy(Fte)).squeeze(1).numpy()
        res["mlp"].append((average_precision_score(y[te], s), aa.topk_recall(y[te], s)))
        print(f"  seed {seed}: lr AP {res['lr'][-1][0]:.3f}  mlp AP {res['mlp'][-1][0]:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    for k, v in res.items():
        a = np.array(v)
        print(f"D={DIM} head {k:<4} AP {a[:,0].mean():.3f}  recall@1% {a[:,1].mean():.3f}  ({len(SEEDS)} seed(s))")


if __name__ == "__main__":
    main()
