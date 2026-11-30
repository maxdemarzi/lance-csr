"""ogbg-molhiv (41,127 molecules, scaffold split, ROC-AUC; MIT-licensed MoleculeNet data via OGB).
Graph features: Weisfeiler-Lehman subtree tokens (0-3 iterations; atom = 9 categorical OGB features, bond type ignored) hashed into K buckets.
  hv      graph vector = sum of random +-1 codes of every token (a count sketch / bundle of node hypervectors, K=4096), sum-only ridge classifier
  counts  hashed token counts (log1p), ridge classifier (sum-only statistics)
  boost   HistGradientBoosting on the hashed counts (config by validation AUC among 3)
Published reference (OGB leaderboard, test ROC-AUC): GCN 0.7606, GIN 0.7558, GIN+virtual node 0.7707; Morgan-fingerprint random forest is usually ~0.74-0.80.
"""
import os, time, hashlib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import Ridge

ROOT = os.path.join(os.path.dirname(__file__), "data", "ogb")
K = 4096


def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def tokens(g, iters):
    n = g["num_nodes"]
    feat = g["node_feat"]
    nbr = [[] for _ in range(n)]
    for a, b in g["edge_index"].T:
        nbr[a].append(b)
    lab = [h(",".join(map(str, feat[i]))) for i in range(n)]
    out = list(lab)
    for _ in range(iters):
        lab = [h(str(lab[i]) + "|" + ",".join(map(str, sorted(lab[j] for j in nbr[i])))) for i in range(n)]
        out += lab
    return out


def main():
    t0 = time.perf_counter()
    _orig = torch.load
    torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": False})
    from ogb.graphproppred import GraphPropPredDataset
    ds = GraphPropPredDataset("ogbg-molhiv", root=ROOT)
    sp = ds.get_idx_split()
    y = np.array([ds[i][1][0] for i in range(len(ds))])
    print(f"{len(ds):,} molecules, positives {np.nansum(y):.0f}; train {len(sp['train']):,} val {len(sp['valid']):,} test {len(sp['test']):,} ({time.perf_counter()-t0:.0f}s)", flush=True)
    for iters in (1, 2, 3):
        Hv = np.zeros((len(ds), K), dtype=np.float32)
        Cn = np.zeros((len(ds), K), dtype=np.float32)
        for i in range(len(ds)):
            for t in tokens(ds[i][0], iters):
                b = t % K
                Hv[i, b] += 1.0 if (t >> 40) & 1 else -1.0
                Cn[i, b] += 1.0
        Cl = np.log1p(Cn)
        tr, va, te = sp["train"], sp["valid"], sp["test"]
        res = {}
        for name, G in (("hv sketch + ridge", Hv / np.sqrt(np.maximum((Hv ** 2).sum(1, keepdims=True), 1))), ("counts + ridge", Cl / np.sqrt(np.maximum((Cl ** 2).sum(1, keepdims=True), 1)))):
            best = None
            for lam in (0.01, 0.1, 1, 10, 100):
                m = Ridge(alpha=lam).fit(G[tr], 2.0 * y[tr] - 1)
                v = auc(y[va], m.predict(G[va]))
                if best is None or v > best[0]:
                    best = (v, auc(y[te], m.predict(G[te])), lam)
            res[name] = best
        fits = []
        for lr, lv, msl, l2 in ((0.05, 7, 20, 10.0), (0.1, 15, 20, 1.0), (0.05, 31, 40, 5.0)):
            gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=l2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=0).fit(Cl[tr], y[tr])
            fits.append((auc(y[va], gb.decision_function(Cl[va])), auc(y[te], gb.decision_function(Cl[te]))))
        res["counts + boosting"] = max(fits)
        print(f"  WL {iters} iterations: " + " | ".join(f"{k} val {v[0]:.3f} test {v[1]:.3f}" for k, v in res.items()) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
