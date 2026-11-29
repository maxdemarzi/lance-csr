"""Structural, temporal and concentration features for the AMLworld accounts task (internal use, see DATASETS.md).

Builds account-level features on top of aa.own_features (10 columns) and saves them to data/aml_struct_<name>.npz:
  graph   (directed, unique account pairs) PageRank and reverse PageRank (log), undirected k-core number (k <= 12), triangles and clustering (nodes of undirected degree <= 200), egonet internal / boundary edges,
          mean neighbour degree, 2-hop out and in path counts, reciprocal pair count, directed 3-cycles through the node (degree-capped), undirected degree, hub flag
  time    per account, over its outgoing and over its incoming transactions: mean, standard deviation, coefficient of variation and minimum of the gaps between consecutive transactions (seconds, log1p)
  amount  per account: mean, standard deviation and max/mean ratio of the amounts it sent and of the amounts it received
  mix     Herfindahl concentration of the amount shares over counterparties (out and in), number of distinct payment currencies sent and received
Usage: python aml_structfeat.py   (AML_TRANS selects the dataset; HI-Small by default)
"""
import os
import sys
import time

import numpy as np
import polars as pl
from scipy import sparse

import aml_accounts as aa

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase3"))
from ellpp_graphfeat import core_number, pagerank  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "data")


def main():
    t0 = time.perf_counter()
    df, n = aa.load()
    name = os.path.basename(aa.TRANS_PATH).replace("_Trans.csv", "")
    e = df.select(["si", "di"]).filter(pl.col("si") != pl.col("di")).unique().to_numpy()
    A = sparse.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    d_out, d_in = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    Aout, Ain = inv(d_out) @ A, inv(d_in) @ A.T.tocsr()
    pr = np.log(pagerank(Aout, n) + 1e-9)
    prr = np.log(pagerank(Ain, n) + 1e-9)
    U = ((A + A.T) > 0).astype(np.float32).tocsr()
    U.setdiag(0)
    U.eliminate_zeros()
    ud = np.asarray(U.sum(axis=1)).ravel()
    core = core_number(U)
    low = sparse.diags((ud <= 200).astype(np.float32))
    Uc = (low @ U @ low).tocsr()
    tri = np.asarray((Uc @ Uc).multiply(Uc).sum(axis=1)).ravel() / 2.0
    clus = np.where(ud > 1, tri / np.maximum(ud * (ud - 1) / 2.0, 1.0), 0.0)
    S = U @ ud
    ego_boundary = np.maximum(S - ud - 2 * tri, 0.0)
    Ac = (low @ A @ low).tocsr()
    cyc3 = np.asarray(((Ac @ Ac).multiply(Ac.T)).sum(axis=1)).ravel()
    recip = np.asarray(A.multiply(A.T).sum(axis=1)).ravel()
    p2o, p2i = A @ (A @ np.ones(n, np.float32)), A.T @ (A.T @ np.ones(n, np.float32))
    graph = np.stack([pr, prr, core, np.log1p(tri), clus, np.log1p(ud + tri), np.log1p(ego_boundary), np.log1p(S / np.maximum(ud, 1.0)), np.log1p(p2o), np.log1p(p2i), np.log1p(recip), np.log1p(cyc3), np.log1p(ud), (ud > 200).astype(np.float32)], axis=1)
    print(f"{n:,} accounts; graph features ({time.perf_counter()-t0:.0f}s)", flush=True)

    def per_account(key, tcol, amtcol, curcol, other):
        s = df.sort([key, "t"]).with_columns(pl.col("t").diff().over(key).alias("dt"))
        g = s.group_by(key).agg(
            pl.col("dt").mean().alias("dt_mean"), pl.col("dt").std().alias("dt_std"), pl.col("dt").min().alias("dt_min"),
            pl.col(amtcol).mean().alias("a_mean"), pl.col(amtcol).std().alias("a_std"), pl.col(amtcol).max().alias("a_max"),
            pl.col(curcol).n_unique().alias("n_cur"))
        pair = df.group_by([key, other]).agg(pl.col(amtcol).sum().alias("amt"))
        tot = pair.group_by(key).agg(pl.col("amt").sum().alias("tot"))
        hhi = pair.join(tot, on=key).with_columns(((pl.col("amt") / pl.col("tot")) ** 2).alias("sh2")).group_by(key).agg(pl.col("sh2").sum().alias("hhi"))
        g = g.join(hhi, on=key, how="left")
        out = np.zeros((n, 9), dtype=np.float64)
        idx = g[key].to_numpy()
        dt_mean = np.nan_to_num(g["dt_mean"].to_numpy().astype(float))
        dt_std = np.nan_to_num(g["dt_std"].to_numpy().astype(float))
        a_mean = np.nan_to_num(g["a_mean"].to_numpy().astype(float))
        a_max = np.nan_to_num(g["a_max"].to_numpy().astype(float))
        out[idx, 0] = np.log1p(np.abs(dt_mean))
        out[idx, 1] = np.log1p(np.abs(dt_std))
        out[idx, 2] = dt_std / np.maximum(dt_mean, 1.0)
        out[idx, 3] = np.log1p(np.nan_to_num(g["dt_min"].to_numpy().astype(float)))
        out[idx, 4] = np.log1p(np.abs(a_mean))
        out[idx, 5] = np.log1p(np.abs(np.nan_to_num(g["a_std"].to_numpy().astype(float))))
        out[idx, 6] = a_max / np.maximum(a_mean, 1e-9)
        out[idx, 7] = np.nan_to_num(g["hhi"].to_numpy().astype(float))
        out[idx, 8] = g["n_cur"].to_numpy().astype(float)
        return out

    tm_out = per_account("si", "t", "amt_paid", "cur_paid", "di")
    tm_in = per_account("di", "t", "amt_recv", "cur_recv", "si")
    S_all = np.nan_to_num(np.hstack([graph, tm_out, tm_in]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    names = ["pr", "pr_rev", "core", "tri", "clus", "ego_in", "ego_boundary", "nbr_deg", "p2_out", "p2_in", "recip", "cyc3", "udeg", "hub"] + [f"{d}_{k}" for d in ("out", "in") for k in ("dt_mean", "dt_std", "dt_cv", "dt_min", "a_mean", "a_std", "a_maxratio", "hhi", "ncur")]
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"aml_struct_{name}.npz"), S=S_all, names=np.array(names))
    print(f"saved {S_all.shape} to data/aml_struct_{name}.npz ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
