"""Which structural features carry the AML accounts lift? (internal use, see DATASETS.md)

Boosting only (the better model in aml_structfeat_eval.py), same task, splits and 2-configuration selection. Part 1: groups added to the base inputs RN (own + neighbour means, 30 inputs):
  +graph   the 14 graph features (PageRank, reverse PageRank, core, triangles, clustering, egonet, neighbour degree, 2-hop paths, reciprocity, 3-cycles, degree, hub flag)
  +time    the temporal features (mean, std, CV and minimum of gaps between consecutive transactions, out and in) = 8
  +amount  amount mean, std, max/mean ratio (out and in) = 6
  +mix     counterparty concentration (HHI) and number of currencies (out and in) = 4
  +S       all 32
Part 2 (seed 0, base + S model): permutation importance of each of the 32 features on the test split (drop in test AP when the feature is shuffled).
Usage: python aml_structfeat_ablate.py
"""
import os
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

GRID = [(0.05, 127, 10.0), (0.1, 31, 0.0)]


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    name = os.path.basename(aa.TRANS_PATH).replace("_Trans.csv", "")
    pos = np.zeros(n, dtype=bool)
    lp = df.filter(pl.col("y") == 1)
    pos[lp["si"].to_numpy()] = True
    pos[lp["di"].to_numpy()] = True
    y = pos.astype(int)
    X, _ = aa.own_features(df, n)
    rn = lambda M: np.clip(QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit_transform(M), -4, 4).astype(np.float32)
    Z = rn(np.log1p(np.abs(X)))
    d = np.load(os.path.join(os.path.dirname(__file__), "data", f"aml_struct_{name}.npz"))
    S, names = rn(d["S"]), list(d["names"])
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    RN = np.hstack([Z, Aout @ Z, Ain @ Z]).astype(np.float32)
    idx = {"graph": list(range(14)), "time": [14 + k for k in range(4)] + [23 + k for k in range(4)], "amount": [14 + k for k in range(4, 7)] + [23 + k for k in range(4, 7)], "mix": [14 + 7, 14 + 8, 23 + 7, 23 + 8]}
    sets = {"base": RN}
    for k, ii in idx.items():
        sets["+" + k] = np.hstack([RN, S[:, ii]])
    sets["+S"] = np.hstack([RN, S])
    res = {k: [] for k in sets}
    model0 = None
    for seed in range(3):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        for k, G in sets.items():
            best = None
            for lr, leaves, l2 in GRID:
                gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(G[tr], y[tr])
                v = average_precision_score(y[va], gb.decision_function(G[va]))
                if best is None or v > best[0]:
                    best = (v, gb)
            res[k].append(average_precision_score(y[te], best[1].decision_function(G[te])))
            if seed == 0 and k == "+S":
                model0 = (best[1], te)
            print(f"  seed {seed} {k:<8} {G.shape[1]:>3} inputs: boosting {res[k][-1]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print("\nmean test AP over 3 splits (base reference 0.28-0.29)")
    for k in sets:
        print(f"  {k:<8} {np.mean(res[k]):.3f} (sd {np.std(res[k]):.3f})")
    gb, te = model0
    G = sets["+S"]
    base = average_precision_score(y[te], gb.decision_function(G[te]))
    rng = np.random.default_rng(0)
    drops = []
    for j in range(RN.shape[1], G.shape[1]):
        Gt = G[te].copy()
        Gt[:, j] = rng.permutation(Gt[:, j])
        drops.append((base - average_precision_score(y[te], gb.decision_function(Gt)), names[j - RN.shape[1]]))
    drops.sort(reverse=True)
    print(f"\npermutation importance on the seed-0 test split (AP {base:.3f}): " + ", ".join(f"{nm} {dr:.3f}" for dr, nm in drops[:12]))
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
