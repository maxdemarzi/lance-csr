"""Review-fraud graphs YelpChi (45,954 nodes) and Amazon (11,944 users), from the CARE-GNN .mat files (Apache-2.0 repo; data from Rayana & Akoglu 2015 and McAuley & Leskovec 2013).
GADBench fully-supervised protocol for these two datasets (GADBench paper Table 3: 70% training ratio; I assume the remaining 30% is split 1:2 into validation 10% / test 20%, as its 40/20/40 default has validation:test 1:2; random stratified; AUROC, AUPRC), 3 split seeds. Amazon: only nodes 3305 onward carry labels (the first 3,305 are unlabelled in CARE-GNN / DGL), so train/validation/test use those nodes only (fraud rate 9.5%, as in GADBench) while the graph aggregation still uses every node. Our own implementation, not GADBench's code.
Inputs: own features, + 1-hop mean over the union graph, + per-relation 1-hop means, + 2-hop means. Models: sum-only Fourier ridge, plain MLP, HistGradientBoosting (config by validation AP among 3).
Usage: python gad_fraud.py
"""
import os, time
import numpy as np
import scipy.io as sio
from scipy import sparse
import torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import train_test_split

D = os.path.join(os.path.dirname(__file__), "data", "gadbench")
SETS = {"YelpChi": ("YelpChi/YelpChi.mat", ["net_rur", "net_rtr", "net_rsr"]), "Amazon": ("Amazon/Amazon.mat", ["net_upu", "net_usu", "net_uvu"])}
CONFIGS = [(0.05, 7, 20, 10.0, 300), (0.1, 31, 20, 0.0, 300), (0.05, 63, 20, 1.0, 300)]


def rn(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    return sparse.diags(1.0 / d) @ A


def fourier_ridge(Gtr, ytr, Gva, yva, Gte, dim=1024):
    best = None
    for sigma in (0.05, 0.1, 0.2, 0.4):
        rng = np.random.default_rng(0)
        W = rng.normal(0, sigma, (Gtr.shape[1], dim)).astype(np.float32); b = rng.uniform(0, 2 * np.pi, dim).astype(np.float32)
        F = lambda M: np.sqrt(2.0 / dim) * np.cos(M @ W + b)
        Ftr, Fva, Fte = F(Gtr), F(Gva), F(Gte)
        w = np.where(ytr == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())).astype(np.float32)
        A = (Ftr * w[:, None]).T @ Ftr; B = (Ftr * w[:, None]).T @ (2.0 * ytr - 1)
        for lam in (1e-6, 1e-4, 1e-2, 1e-1):
            c = np.linalg.solve(A + lam * np.trace(A) / dim * np.eye(dim, dtype=np.float32), B)
            v = ap(yva, Fva @ c)
            if best is None or v > best[0]:
                best = (v, Fte @ c)
    return best[1]


def mlp(Gtr, ytr, Gva, yva, Gte, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Gtr.shape[1], 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
    Xt, yt = torch.from_numpy(Gtr), torch.from_numpy(ytr.astype(np.float32))
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean())
    best = (-1, None)
    for ep in range(150):
        net.train()
        for idx in torch.randperm(len(Xt)).split(512):
            opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(Xt[idx]).squeeze(1), yt[idx], pos_weight=pw).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = ap(yva, net(torch.from_numpy(Gva)).squeeze(1).numpy())
            if v > best[0]:
                best = (v, net(torch.from_numpy(Gte)).squeeze(1).numpy())
    return best[1]


def boost(Gtr, ytr, Gva, yva, Gte, seed):
    fits = []
    for lr, lv, msl, l2, it in CONFIGS:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=seed).fit(Gtr, ytr)
        fits.append((ap(yva, gb.decision_function(Gva)), gb))
    return max(fits, key=lambda f: f[0])[1].decision_function(Gte)


def main():
    t0 = time.perf_counter()
    for name, (path, rels) in SETS.items():
        m = sio.loadmat(os.path.join(D, path))
        X = m["features"].toarray() if sparse.issparse(m["features"]) else m["features"]
        X = X.astype(np.float32); y = m["label"].ravel().astype(int)
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        Ah = m["homo"].tocsr().astype(np.float32); Ah.setdiag(0); Ah.eliminate_zeros()
        P = rn(Ah)
        nb1 = P @ X; nb2 = P @ nb1
        relnb = [rn(m[r].tocsr().astype(np.float32)) @ X for r in rels]
        lab = np.arange(3305, len(y)) if name == 'Amazon' else np.arange(len(y))
        V = {"own": X, "own+1hop": np.hstack([X, nb1]), "own+rel": np.hstack([X] + relnb), "own+1+2hop": np.hstack([X, nb1, nb2]), "own+rel+2hop": np.hstack([X] + relnb + [nb2])}
        print(f"{name}: {len(y):,} nodes, {Ah.nnz // 2:,} links, fraud rate {y[lab].mean():.3f} on {len(lab):,} labelled nodes ({time.perf_counter()-t0:.0f}s)", flush=True)
        for vn, G in V.items():
            G = G.astype(np.float32)
            res = {"ridge": [], "MLP": [], "boosting": []}
            for seed in range(3):
                tr, rest = train_test_split(lab, train_size=0.7, stratify=y[lab], random_state=seed)
                va, te = train_test_split(rest, train_size=1 / 3, stratify=y[rest], random_state=seed)
                for k, f in (("ridge", lambda: fourier_ridge(G[tr], y[tr], G[va], y[va], G[te])), ("MLP", lambda: mlp(G[tr], y[tr], G[va], y[va], G[te], seed)), ("boosting", lambda: boost(G[tr], y[tr], G[va], y[va], G[te], seed))):
                    s = f(); res[k].append((auc(y[te], s), ap(y[te], s)))
            print(f"  {name:<8} {vn:<13} {G.shape[1]:>3} in | " + " | ".join(f"{k} AUROC {np.mean([a for a, _ in v]):.3f} AUPRC {np.mean([b for _, b in v]):.3f}" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
