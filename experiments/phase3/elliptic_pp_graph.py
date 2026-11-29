"""Elliptic++ actors with graph context: neighbour-mean features (internal use only, see DATASETS.md).

The address-address edge list has no time column, so two address-step rows are linked only if the two addresses are connected in the edge list AND both have a row in the same time step
(same-step co-occurrence; an edge is not guaranteed to be an interaction in that step; this uses no later steps). For each row: own features Z, mean of its out-neighbours' Z and mean of its
in-neighbours' Z (zero when none), and the in/out degree (log1p) inside the step. Models on [own, mean-out, mean-in, degrees] (166 inputs), same temporal split (train steps 1-29,
validation 30-34, test 35-49; classes 1 and 2), same protocols as the own-feature runs:
  boosting      HistGradientBoosting (lr 0.1, 63 leaves, 300 iterations, balanced)
  ridge_fourier ridge (sufficient statistics) on random Fourier features, sigma in {0.01, 0.02, 0.04}, lambda grid, chosen on validation AP (3 seeds)
  raw_mlp       plain MLP on the inputs, epoch chosen on validation AP (3 seeds)
Reference, own features only: boosting 0.466, ridge_fourier 0.459, raw_mlp 0.494 (test AP, all rows).
Usage: python elliptic_pp_graph.py
"""
import os
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from elliptic_pp_learned import train
from suffstat_pp import D as DDIR
from suffstat_pp import Fourier, ap, balanced_w, load, solve, stats

LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def main():
    import torch

    t0 = time.perf_counter()
    f = pl.read_csv(os.path.join(DDIR, "wallets_features.csv"), infer_schema_length=20000, columns=["address", "Time step"])
    c = pl.read_csv(os.path.join(DDIR, "wallets_classes.csv"))
    f = f.join(c, on="address", how="inner").filter(pl.col("class").is_in([1, 2]))
    Z, y, step, addr = load()
    assert len(f) == len(y)
    rows = pl.DataFrame({"address": addr, "step": step, "rid": np.arange(len(y))})
    e = pl.read_csv(os.path.join(DDIR, "AddrAddr_edgelist.csv")).rename({"input_address": "a", "output_address": "b"}).unique()
    j = (e.join(rows.rename({"address": "a", "rid": "ra"}), on="a").join(rows.rename({"address": "b", "rid": "rb"}), on=["b", "step"]))
    j = j.filter(pl.col("ra") != pl.col("rb"))
    ra, rb = j["ra"].to_numpy(), j["rb"].to_numpy()
    n = len(y)
    A = sparse.csr_matrix((np.ones(len(ra), np.float32), (ra, rb)), shape=(n, n))
    A.data[:] = 1.0
    deg_o, deg_i = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    Aout, Ain = inv(deg_o) @ A, inv(deg_i) @ A.T.tocsr()
    G = np.hstack([Z, Aout @ Z, Ain @ Z, np.log1p(deg_o)[:, None], np.log1p(deg_i)[:, None]]).astype(np.float32)
    print(f"{n:,} rows, {A.nnz:,} same-step links; rows with an out-neighbour {np.mean(deg_o > 0):.2f}, in-neighbour {np.mean(deg_i > 0):.2f}; {G.shape[1]} inputs ({time.perf_counter()-t0:.0f}s)", flush=True)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    out = {}
    # boosting
    res = []
    for seed in range(3):
        gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10.0, max_iter=300, early_stopping=False, class_weight="balanced", random_state=seed).fit(G[tr], y[tr])  # config chosen on validation in elliptic_pp_boost_tune.py
        res.append(ap(y[te], gb.decision_function(G[te])))
    out["boosting"] = res
    print(f"  boosting (own+neighbours) test AP {np.mean(res):.3f} (sd {np.std(res):.3f}) per seed {np.round(res,3).tolist()} ({time.perf_counter()-t0:.0f}s)", flush=True)
    # ridge on Fourier features
    best_overall = None
    for sigma in (0.01, 0.02, 0.04):
        res, vals = [], []
        for seed in range(3):
            fo = Fourier(G.shape[1], 1024, sigma, seed)
            Ftr, Fva, Fte = fo(G[tr]), fo(G[va]), fo(G[te])
            Aa, bb = stats(Ftr, y[tr], balanced_w(y[tr]))
            v, l = max((ap(y[va], Fva @ solve(Aa, bb, l_)), l_) for l_ in LAMS)
            res.append(ap(y[te], Fte @ solve(Aa, bb, l)))
            vals.append(v)
        print(f"  ridge_fourier sigma {sigma}: val AP {np.mean(vals):.3f}, test AP {np.mean(res):.3f} (sd {np.std(res):.3f}) per seed {np.round(res,3).tolist()} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if best_overall is None or np.mean(vals) > best_overall[0]:
            best_overall = (np.mean(vals), sigma, res)
    out["ridge_fourier"] = best_overall[2]
    print(f"  ridge_fourier selected by validation: sigma {best_overall[1]}, test AP {np.mean(best_overall[2]):.3f}", flush=True)
    # plain MLP
    res = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        itr = np.where(tr)[0]
        sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=60000, replace=False)])
        net, ep = train("raw_mlp", G[sub], y[sub], G[va], y[va], seed)
        with torch.no_grad():
            res.append(ap(y[te], net(torch.from_numpy(G[te])).numpy()))
    out["raw_mlp"] = res
    print(f"  raw_mlp (own+neighbours) test AP {np.mean(res):.3f} (sd {np.std(res):.3f}) per seed {np.round(res,3).tolist()} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
