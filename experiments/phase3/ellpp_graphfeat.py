"""Rich graph features for Elliptic++ actors (internal use only, see DATASETS.md): neighbours over ALL rows, centralities, transaction-level features, address history.

Nodes are ALL distinct address-step rows (920,691 after dropping repeated keys; the raw table has 1,268,260 rows), labelled or not; features are built on the full time-resolved graph and then restricted to the labelled rows (class 1 or 2) for training and evaluation.
Dated links (as elliptic_pp_dated_graph.py): for every transaction at step s, each input address links to each output address at step s (transactions with more than 2,500 input x output pairs skipped).
Feature groups (saved to data/ellpp_cache/groups.npz for the labelled rows; absolute-time columns dropped, rank-normal transform fitted on rows of steps <= 29):
  own    51 wallet features
  nb     mean over out-neighbours and in-neighbours (ALL rows, labelled or not) of the own features (102), log in/out degree and log weighted in/out degree (link multiplicity) (4)
  cent   structural features of the per-step graph (log-scaled): PageRank and reverse PageRank, k-core number (undirected, k <= 12), triangles and clustering (nodes of undirected degree <= 150), egonet internal edges and
         boundary edges, mean neighbour degree, 2-hop out and in path counts, reciprocal link count, undirected degree (13)
  tx     mean of the rank-normal features of the transactions the address is an input of and an output of at that step (2 x 182); address-transaction links come from the AddrTx and TxAddr edge lists
  lag    features of the same address's previous appearance (51), has-previous flag, steps since it, number of previous appearances (54)
Usage: python ellpp_graphfeat.py   (builds the cache)
"""
import os
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.preprocessing import QuantileTransformer

from suffstat_pp import D as DDIR

CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
ABS_TIME = ("first_block_appeared_in", "last_block_appeared_in", "first_sent_block", "first_received_block")
CAP = 2500


def rn(X, fit_mask, seed=0):
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=seed).fit(X[fit_mask])
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, len(X), 200000):
        out[i : i + 200000] = np.clip(qt.transform(X[i : i + 200000]), -4, 4)
    return out


def pagerank(P, n, iters=30, d=0.85):
    """P row-stochastic (out-links); returns the stationary scores scaled so the mean is 1."""
    r = np.full(n, 1.0 / n)
    PT = P.T.tocsr()
    for _ in range(iters):
        r = (1 - d) / n + d * (PT @ r)
    return r * n


def core_number(U, kmax=12):
    n = U.shape[0]
    core = np.zeros(n, dtype=np.float32)
    for k in range(1, kmax + 1):
        alive = np.ones(n, dtype=np.float32)
        while True:
            deg = U @ alive
            new = alive * (deg >= k)
            if (new == alive).all():
                break
            alive = new
        core += alive
        if alive.sum() == 0:
            break
    return core


def build():
    t0 = time.perf_counter()
    os.makedirs(CACHE, exist_ok=True)
    f = pl.read_csv(os.path.join(DDIR, "wallets_features.csv"), infer_schema_length=20000)
    c = pl.read_csv(os.path.join(DDIR, "wallets_classes.csv"))
    f = f.join(c, on="address", how="left")
    f = f.unique(subset=["address", "Time step"], keep="first", maintain_order=True)  # the raw table repeats (address, step) keys with identical rows (up to 393 copies); keep one
    cols = [x for x in f.columns if x not in ("address", "Time step", "class") and x not in ABS_TIME]
    step, addr = f["Time step"].to_numpy(), f["address"].to_numpy()
    cls = f["class"].to_numpy()
    y = np.where(cls == 1, 1, np.where(cls == 2, 0, -1))
    X = np.log1p(np.abs(np.nan_to_num(f.select(cols).fill_null(0).to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)))
    n = len(y)
    print(f"{n:,} address-step rows, {len(cols)} features, labelled {int((y >= 0).sum()):,} ({time.perf_counter()-t0:.0f}s)", flush=True)
    Z = rn(X, step <= 29)
    del X
    rows = pl.DataFrame({"address": addr, "step": step, "rid": np.arange(n)})
    assert rows.select(["address", "step"]).unique().height == n, "(address, step) is not unique"

    # ---- dated links over all rows
    txs = pl.read_csv(os.path.join(DDIR, "txs_features.csv"))
    ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique()
    aout = pl.read_csv(os.path.join(DDIR, "TxAddr_edgelist.csv")).unique()
    tstep = txs.select(["txId", "Time step"]).rename({"Time step": "tstep"})
    n_in = ain.group_by("txId").agg(pl.len().alias("n_in"))
    n_out = aout.group_by("txId").agg(pl.len().alias("n_out"))
    ok = n_in.join(n_out, on="txId").filter(pl.col("n_in") * pl.col("n_out") <= CAP).select("txId")
    links = ain.join(ok, on="txId").join(aout, on="txId").join(tstep, on="txId").rename({"input_address": "a", "output_address": "b", "tstep": "step"})
    links = links.filter(pl.col("a") != pl.col("b"))
    j = links.join(rows.rename({"address": "a", "rid": "ra"}), on=["a", "step"]).join(rows.rename({"address": "b", "rid": "rb"}), on=["b", "step"])
    ra, rb = j["ra"].to_numpy(), j["rb"].to_numpy()
    W = sparse.csr_matrix((np.ones(len(ra), np.float32), (ra, rb)), shape=(n, n))  # duplicate links add up: multiplicity
    A = W.copy()
    A.data[:] = 1.0
    d_out, d_in = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    w_out, w_in = np.asarray(W.sum(axis=1)).ravel(), np.asarray(W.sum(axis=0)).ravel()
    print(f"{A.nnz:,} dated row-row links; rows with an out-neighbour {np.mean(d_out > 0):.2f}, in-neighbour {np.mean(d_in > 0):.2f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    Aout, Ain = inv(d_out) @ A, inv(d_in) @ A.T.tocsr()
    nb = np.hstack([Aout @ Z, Ain @ Z, np.log1p(np.stack([d_out, d_in, w_out, w_in], axis=1))]).astype(np.float32)

    # ---- centralities
    pr = np.log(pagerank(Aout, n) + 1e-9)
    prr = np.log(pagerank(inv(d_in) @ A.T.tocsr(), n) + 1e-9)
    U = ((A + A.T) > 0).astype(np.float32).tocsr()
    U.setdiag(0)
    U.eliminate_zeros()
    ud = np.asarray(U.sum(axis=1)).ravel()
    core = core_number(U)
    low = (ud <= 150).astype(np.float32)
    L = sparse.diags(low)
    Uc = (L @ U @ L).tocsr()
    tri = np.asarray((Uc @ Uc).multiply(Uc).sum(axis=1)).ravel() / 2.0
    clus = np.where(ud > 1, tri / np.maximum(ud * (ud - 1) / 2.0, 1.0), 0.0)
    S = U @ ud
    ego_in = ud + tri
    ego_boundary = np.maximum(S - ud - 2 * tri, 0.0)
    nb_deg = S / np.maximum(ud, 1.0)
    p2o = A @ (A @ np.ones(n, np.float32))
    p2i = A.T @ (A.T @ np.ones(n, np.float32))
    recip = np.asarray(A.multiply(A.T).sum(axis=1)).ravel()
    cent = np.stack([pr, prr, core, np.log1p(tri), clus, np.log1p(ego_in), np.log1p(ego_boundary), np.log1p(nb_deg), np.log1p(p2o), np.log1p(p2i), np.log1p(recip), np.log1p(ud), (ud > 150).astype(np.float32)], axis=1).astype(np.float32)
    print(f"centralities built ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---- transaction-level features of the transactions an address takes part in (same step)
    tcols = [x for x in txs.columns if x not in ("txId", "Time step")]
    Tz = rn(np.log1p(np.abs(np.nan_to_num(txs.select(tcols).fill_null(0).to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))), txs["Time step"].to_numpy() <= 29)
    tx_index = pl.DataFrame({"txId": txs["txId"].to_numpy(), "ti": np.arange(txs.height), "tstep": txs["Time step"].to_numpy()})
    pin = ain.join(tx_index, on="txId").join(rows.rename({"address": "input_address"}), on="input_address").filter(pl.col("step") == pl.col("tstep"))
    pout = aout.join(tx_index, on="txId").join(rows.rename({"address": "output_address"}), on="output_address").filter(pl.col("step") == pl.col("tstep"))
    lab = np.where(y >= 0)[0]
    mk = lambda p: sparse.csr_matrix((np.ones(p.height, np.float32), (p["rid"].to_numpy(), p["ti"].to_numpy())), shape=(n, txs.height))[lab]
    Bin, Bout = mk(pin), mk(pout)
    nrm = lambda B: sparse.diags(1.0 / np.maximum(np.asarray(B.sum(axis=1)).ravel(), 1.0)) @ B
    tx = np.hstack([nrm(Bin) @ Tz, nrm(Bout) @ Tz]).astype(np.float32)
    print(f"transaction features built: rows with an input-tx {np.mean(np.asarray(Bin.sum(axis=1)).ravel() > 0):.2f}, output-tx {np.mean(np.asarray(Bout.sum(axis=1)).ravel() > 0):.2f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---- address history
    codes = pl.Series(addr).cast(pl.Categorical).to_physical().to_numpy()
    order = np.lexsort((step, codes))
    sc, ss = codes[order], step[order]
    same = np.r_[False, sc[1:] == sc[:-1]]
    prev = np.where(same, np.r_[0, order[:-1]], -1)
    prev_rid = np.full(n, -1)
    prev_rid[order] = prev
    cnt = np.zeros(n, dtype=np.float32)
    grp_start = np.r_[True, sc[1:] != sc[:-1]]
    idx = np.arange(len(order))
    start_idx = np.maximum.accumulate(np.where(grp_start, idx, 0))
    run = (idx - start_idx).astype(np.float32)
    cnt[order] = run
    has = prev_rid >= 0
    prevZ = np.zeros_like(Z)
    prevZ[has] = Z[prev_rid[has]]
    gap = np.zeros(n, dtype=np.float32)
    gap[has] = step[has] - step[prev_rid[has]]
    lag = np.hstack([prevZ, has[:, None].astype(np.float32), np.log1p(gap)[:, None], np.log1p(cnt)[:, None]]).astype(np.float32)

    sparse.save_npz(os.path.join(CACHE, "A.npz"), A.tocsr())
    np.save(os.path.join(CACHE, "Zall.npy"), Z)
    np.savez(os.path.join(CACHE, "graph_meta.npz"), lab=lab, y=y, step=step, addr=addr)
    if os.environ.get("SKIP_GROUPS") == "1":
        print(f"saved the graph (A.npz, Zall.npy, graph_meta.npz); groups.npz left untouched ({time.perf_counter()-t0:.0f}s)", flush=True)
        return
    own = Z[lab]
    np.savez(os.path.join(CACHE, "groups.npz"), own=own, nb=nb[lab], cent=cent[lab], tx=tx, lag=lag[lab], y=y[lab], step=step[lab], addr=addr[lab])
    print(f"saved groups for {len(lab):,} labelled rows: own {own.shape[1]}, nb {nb.shape[1]}, cent {cent.shape[1]}, tx {tx.shape[1]}, lag {lag.shape[1]} ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    build()
