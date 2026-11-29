"""Elliptic++ actors: hypervector-style graph context (bundle the neighbours' Fourier embeddings) vs concatenating neighbour feature means (internal use only).

Same rows, same-step links, split and metric as elliptic_pp_graph.py. Two ways to give a row graph context:
  raw     [own Z, mean of out-neighbour Z, mean of in-neighbour Z, log degrees]  (167 inputs; the elliptic_pp_graph.py setup)
  bundle  phi = Fourier(Z) with D complex dims; [phi(own), mean over out-neighbours of phi, mean over in-neighbours of phi, log degrees]
          (a kernel mean embedding of the neighbour set: 3 * 2D + 2 inputs; this is the hypervector encoding used in the AML experiments)
Heads on each: ridge (sufficient statistics, lambda on validation AP) and a plain MLP, 3 seeds (frequency seed / network seed). Reference (raw, from elliptic_pp_graph.py): boosting 0.752, ridge 0.558, MLP 0.806.
Usage: python elliptic_pp_graph_kme.py [D]  (default 256)
"""
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from scipy import sparse

from elliptic_pp_learned import train
from suffstat_pp import D as DDIR
from suffstat_pp import ap, balanced_w, load, solve, stats

D_BUNDLE = int(sys.argv[1]) if len(sys.argv) > 1 else 256
LAMS = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def build_graph(y, step, addr):
    rows = pl.DataFrame({"address": addr, "step": step, "rid": np.arange(len(y))})
    e = pl.read_csv(os.path.join(DDIR, "AddrAddr_edgelist.csv")).rename({"input_address": "a", "output_address": "b"}).unique()
    j = e.join(rows.rename({"address": "a", "rid": "ra"}), on="a").join(rows.rename({"address": "b", "rid": "rb"}), on=["b", "step"])
    j = j.filter(pl.col("ra") != pl.col("rb"))
    ra, rb = j["ra"].to_numpy(), j["rb"].to_numpy()
    n = len(y)
    A = sparse.csr_matrix((np.ones(len(ra), np.float32), (ra, rb)), shape=(n, n))
    A.data[:] = 1.0
    deg_o, deg_i = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    return inv(deg_o) @ A, inv(deg_i) @ A.T.tocsr(), np.log1p(deg_o), np.log1p(deg_i)


def main():
    t0 = time.perf_counter()
    Z, y, step, addr = load()
    Aout, Ain, lo, li = build_graph(y, step, addr)
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    deg = np.stack([lo, li], axis=1).astype(np.float32)
    print(f"{len(y):,} rows; bundle D={D_BUNDLE} complex ({time.perf_counter()-t0:.0f}s)", flush=True)
    for sigma in (0.02, 0.05, 0.1):
        r_ridge, r_mlp, v_ridge = [], [], []
        for seed in range(3):
            theta = (np.random.default_rng(seed).standard_normal((Z.shape[1], D_BUNDLE)) * sigma).astype(np.float32)
            ph = Z @ theta
            P = np.hstack([np.cos(ph), np.sin(ph)]).astype(np.float32) / np.float32(np.sqrt(D_BUNDLE))
            G = np.hstack([P, Aout @ P, Ain @ P, deg, np.ones((len(y), 1), np.float32)]).astype(np.float32)
            A_, b_ = stats(G[tr], y[tr], balanced_w(y[tr]))
            v, l = max((ap(y[va], G[va] @ solve(A_, b_, l_)), l_) for l_ in LAMS)
            r_ridge.append(ap(y[te], G[te] @ solve(A_, b_, l)))
            v_ridge.append(v)
            rng = np.random.default_rng(seed)
            itr = np.where(tr)[0]
            sub = np.concatenate([itr[y[itr] == 1], rng.choice(itr[y[itr] == 0], size=60000, replace=False)])
            net, _ = train("raw_mlp", G[sub], y[sub], G[va], y[va], seed)
            with torch.no_grad():
                r_mlp.append(ap(y[te], net(torch.from_numpy(G[te])).numpy()))
            del G, P
        print(f"  bundle sigma {sigma}: ridge val AP {np.mean(v_ridge):.3f} test AP {np.mean(r_ridge):.3f} (sd {np.std(r_ridge):.3f}) {np.round(r_ridge,3).tolist()} | MLP on bundle test AP {np.mean(r_mlp):.3f} (sd {np.std(r_mlp):.3f}) {np.round(r_mlp,3).tolist()}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
