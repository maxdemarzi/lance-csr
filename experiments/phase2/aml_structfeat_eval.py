"""Do structural / temporal / concentration features lift the AMLworld accounts task? (internal use, see DATASETS.md)

Same task, splits (stratified 60/20/20, seeds 0-2), own features and neighbour means as aml_ensemble.py; boosting chooses between 2 configurations of its grid by validation AP (class-balanced HistGradientBoosting, 300 rounds):
(0.05 lr, 127 leaves, L2 10) and (0.1 lr, 31 leaves, L2 0). Plain MLP (all positives + 60,000 negatives, epoch by validation AP) on rank-normal inputs. Feature sets:
  base       RN = [own, mean-out own, mean-in own] (30 inputs; reference boosting AP 0.291 in aml_ensemble.py)
  base+S     RN plus the 32 structural / temporal / concentration features of aml_structfeat.py
  own+S      own features plus S (no neighbour means)
  base+S+nbS RN, S and the neighbour means of S (32 x 2 more)
Usage: python aml_structfeat_eval.py   (needs data/aml_struct_HI-Small.npz from aml_structfeat.py)
"""
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

import aml_accounts as aa

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase3"))
from elliptic_pp_learned import train  # noqa: E402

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
    S = np.load(os.path.join(os.path.dirname(__file__), "data", f"aml_struct_{name}.npz"))["S"]
    Sz = rn(S)
    e = df.select("si", "di").unique().filter(pl.col("si") != pl.col("di")).to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    Aout, Ain = aa.row_norm(A), aa.row_norm(A.T.tocsr())
    RN = np.hstack([Z, Aout @ Z, Ain @ Z]).astype(np.float32)
    sets = {"base": RN, "base+S": np.hstack([RN, Sz]), "own+S": np.hstack([Z, Sz]), "base+S+nbS": np.hstack([RN, Sz, Aout @ Sz, Ain @ Sz])}
    print(f"{n:,} accounts, {int(y.sum()):,} positives; S {S.shape[1]} features ({time.perf_counter()-t0:.0f}s)", flush=True)
    res = {k: {"gbm": [], "mlp": []} for k in sets}
    for seed in range(3):
        tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
        sub = np.concatenate([tr[y[tr] == 1], np.random.default_rng(seed).choice(tr[y[tr] == 0], size=60000, replace=False)])
        for k, G in sets.items():
            G = G.astype(np.float32)
            best = None
            for lr, leaves, l2 in GRID:
                gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(G[tr], y[tr])
                v = average_precision_score(y[va], gb.decision_function(G[va]))
                if best is None or v > best[0]:
                    best = (v, gb)
            res[k]["gbm"].append(average_precision_score(y[te], best[1].decision_function(G[te])))
            net, _ = train("raw_mlp", G[sub], y[sub], G[va], y[va], seed)
            with torch.no_grad():
                res[k]["mlp"].append(average_precision_score(y[te], net(torch.from_numpy(G[te])).numpy()))
            print(f"  seed {seed} {k:<11} {G.shape[1]:>3} inputs: boosting {res[k]['gbm'][-1]:.3f}  MLP {res[k]['mlp'][-1]:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print("\nmean test AP over 3 splits (reference: boosting on base 0.291)")
    for k in sets:
        print(f"  {k:<11} boosting {np.mean(res[k]['gbm']):.3f} (sd {np.std(res[k]['gbm']):.3f}) | MLP {np.mean(res[k]['mlp']):.3f} (sd {np.std(res[k]['mlp']):.3f})")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
