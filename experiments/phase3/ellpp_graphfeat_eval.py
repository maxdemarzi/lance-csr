"""Ablation of the Elliptic++ graph feature groups on deduplicated rows (internal use only, see DATASETS.md).

Reads data/ellpp_cache/groups.npz written by ellpp_graphfeat.py (labelled, distinct (address, step) rows; absolute-time columns dropped). Temporal split: train steps <= 29, validation 30-34, test >= 35.
Variants are unions of the groups own / nb / cent / tx / lag. Models: plain MLP (3 seeds; all positives + up to 60,000 negatives; epoch by validation AP) and boosting (config chosen among 3 by validation AP, 3 seeds;
the configurations of elliptic_pp_splits.py). Reports test AP over all rows and over rows whose address never occurs in steps <= 34 ('new'), mean (sd) over seeds. For own and own+nb a sum-only Fourier ridge is added.
Usage: VARIANTS=own,own+nb python ellpp_graphfeat_eval.py     (default: all variants)
"""
import os
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from elliptic_pp_learned import train
from suffstat_pp import Fourier, ap, balanced_w, solve, stats

CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache", "groups.npz")
CONFIGS = [(0.05, 7, 200, 10.0, 300), (0.02, 15, 1000, 30.0, 500), (0.1, 63, 20, 0.0, 300)]
VARIANTS = {
    "own": ["own"],
    "own+nb": ["own", "nb"],
    "own+cent": ["own", "cent"],
    "own+tx": ["own", "tx"],
    "own+lag": ["own", "lag"],
    "own+nb+cent": ["own", "nb", "cent"],
    "own+nb+tx": ["own", "nb", "tx"],
    "all": ["own", "nb", "cent", "tx", "lag"],
    # second feature set (ellpp_graphfeat2.py): neighbour labels from the past, two-level transaction scores, pass-through chains
    "own+nb+nlab": ["own", "nb", "nlab"],
    "own+nb+txs": ["own", "nb", "txs"],
    "own+nb+txsfc": ["own", "nb", "txsfc"],
    "own+nb+chain": ["own", "nb", "chain"],
    "own+nb+cent+chain": ["own", "nb", "cent", "chain"],
    "everything": ["own", "nb", "cent", "tx", "lag", "nlab", "txsfc", "chain"],
}
G2_KEYS = {"nlab", "txs", "txsfc", "chain"}
LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def main():
    t0 = time.perf_counter()
    g = np.load(CACHE, allow_pickle=True)
    y, step, addr = g["y"], g["step"], g["addr"]
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    seen = set(addr[tr | va].tolist())
    new = np.array([a not in seen for a in addr[te]])
    print(f"{len(y):,} labelled distinct rows; train {tr.sum():,} ({y[tr].mean():.3f} illicit), val {va.sum():,}, test {te.sum():,} ({y[te].mean():.3f}); test rows with a new address {new.sum():,}", flush=True)
    todo = os.environ.get("VARIANTS", ",".join(VARIANTS)).split(",")
    for name in todo:
        g2 = np.load(CACHE.replace("groups.npz", "groups2.npz")) if any(k in G2_KEYS for k in VARIANTS[name]) else None
        G = np.hstack([(g2[k] if k in G2_KEYS else g[k]) for k in VARIANTS[name]]).astype(np.float32)
        mlp, mlp_new, gbm, gbm_new = [], [], [], []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            itr = np.where(tr)[0]
            neg = itr[y[itr] == 0]
            sub = np.concatenate([itr[y[itr] == 1], rng.choice(neg, size=min(60000, len(neg)), replace=False)])
            net, _ = train("raw_mlp", G[sub], y[sub], G[va], y[va], seed)
            with torch.no_grad():
                s = net(torch.from_numpy(G[te])).numpy()
            mlp.append(ap(y[te], s))
            mlp_new.append(ap(y[te][new], s[new]))
        fits = []
        for cfg in CONFIGS:
            lr, leaves, msl, l2, it = cfg
            gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], y[tr])
            fits.append((cfg, ap(y[va], gb.decision_function(G[va]))))
        lr, leaves, msl, l2, it = max(fits, key=lambda f: f[1])[0]
        for seed in range(3):
            gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=seed).fit(G[tr], y[tr])
            s = gb.decision_function(G[te])
            gbm.append(ap(y[te], s))
            gbm_new.append(ap(y[te][new], s[new]))
        line = (f"  {name:<12} {G.shape[1]:>4} inputs: MLP {np.mean(mlp):.3f} (sd {np.std(mlp):.3f}; new {np.mean(mlp_new):.3f}) | boosting {np.mean(gbm):.3f} (sd {np.std(gbm):.3f}; new {np.mean(gbm_new):.3f}; config {(lr, leaves, msl, l2, it)})")
        if name in ("own", "own+nb"):
            best = None
            for sigma in (0.005, 0.01, 0.02, 0.05):
                fo = Fourier(G.shape[1], 1024, sigma, 0)
                Ftr, Fva, Fte = fo(G[tr]), fo(G[va]), fo(G[te])
                A, b = stats(Ftr, y[tr], balanced_w(y[tr]))
                v, l = max((ap(y[va], Fva @ solve(A, b, l_)), l_) for l_ in LAMS)
                if best is None or v > best[0]:
                    best = (v, sigma, ap(y[te], Fte @ solve(A, b, l)))
            line += f" | ridge {best[2]:.3f} (sigma {best[1]})"
        print(line + f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
