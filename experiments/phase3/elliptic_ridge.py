"""Replication on the original Elliptic transaction graph: sum-only ridge on Fourier features vs tuned boosting vs plain MLP (internal use only, see DATASETS.md).

Same data, features and temporal split as elliptic_calib.py / elliptic_ensemble.py (train steps 1-29, validation 30-34, test 35-49; labelled nodes only). Inputs: 93 local features (rank-normal)
and the mean of out- and in-neighbour features (279 inputs). Models: ridge on random Fourier features (D=1024, sigma in {0.01, 0.02, 0.05, 0.1}, lambda and sigma chosen on validation AP, 3 seeds);
boosting over the 8-configuration grid of elliptic_pp_boost_tune.py chosen by validation AP (seed 0, plus 3 seeds of the chosen config); plain MLP (3 seeds).
Reference (test AP, this protocol): FPE + logistic head 0.805, boosting (lr 0.1, 63 leaves) 0.796-0.802, GraphSAGE 0.799, GCN 0.704, GIN 0.544.
Usage: python elliptic_ridge.py
"""
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from elliptic_calib import Aout, Ain, Z, y, tr, va, te
from elliptic_pp_boost_tune import GRID
from elliptic_pp_learned import train
from suffstat_pp import Fourier, ap, balanced_w, solve, stats

LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def main():
    t0 = time.perf_counter()
    G = np.hstack([Z, Aout @ Z, Ain @ Z]).astype(np.float32)
    ytr, yva, yte = y[tr], y[va], y[te]
    print(f"{G.shape[1]} inputs; train {tr.sum():,} val {va.sum():,} test {te.sum():,} ({yte.mean():.3f} illicit)", flush=True)
    best = None
    for sigma in (0.01, 0.02, 0.05, 0.1):
        vals, tests = [], []
        for seed in range(3):
            fo = Fourier(G.shape[1], 1024, sigma, seed)
            Ftr, Fva, Fte = fo(G[tr]), fo(G[va]), fo(G[te])
            A, b = stats(Ftr, ytr, balanced_w(ytr))
            v, l = max((ap(yva, Fva @ solve(A, b, l_)), l_) for l_ in LAMS)
            vals.append(v)
            tests.append(ap(yte, Fte @ solve(A, b, l)))
        print(f"  ridge_fourier sigma {sigma}: val AP {np.mean(vals):.3f}, test AP {np.mean(tests):.3f} (sd {np.std(tests):.3f}) {np.round(tests,3).tolist()} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if best is None or np.mean(vals) > best[0]:
            best = (np.mean(vals), sigma, tests)
    print(f"  ridge selected by validation: sigma {best[1]}, test AP {np.mean(best[2]):.3f}", flush=True)
    rows = []
    for lr, leaves, msl, l2, it in GRID:
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=0).fit(G[tr], ytr)
        rows.append(((lr, leaves, msl, l2, it), ap(yva, gb.decision_function(G[va])), ap(yte, gb.decision_function(G[te]))))
    sel = max(rows, key=lambda r: r[1])
    print(f"  boosting grid: chosen by validation {sel[0]} -> test AP {sel[2]:.3f}; best of grid (oracle) {max(r[2] for r in rows):.3f}; fixed lr 0.1/63 leaves {rows[0][2]:.3f}", flush=True)
    res = []
    for seed in range(3):
        lr, leaves, msl, l2, it = sel[0]
        gb = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_iter=it, early_stopping=False, class_weight="balanced", random_state=seed).fit(G[tr], ytr)
        res.append(ap(yte, gb.decision_function(G[te])))
    print(f"  boosting (chosen config, 3 seeds) test AP {np.mean(res):.3f} (sd {np.std(res):.3f})", flush=True)
    res = []
    tri = np.where(tr)[0]
    for seed in range(3):
        rng = np.random.default_rng(seed)
        sub = tri if len(tri) <= 80000 else rng.choice(tri, size=80000, replace=False)
        net, _ = train("raw_mlp", G[sub], y[sub], G[va], yva, seed)
        with torch.no_grad():
            res.append(ap(yte, net(torch.from_numpy(G[te])).numpy()))
    print(f"  plain MLP test AP {np.mean(res):.3f} (sd {np.std(res):.3f}) {np.round(res,3).tolist()}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
