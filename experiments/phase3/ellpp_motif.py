"""Typed / temporal directed triangle features for Elliptic++ (internal use only, see DATASETS.md); the 'typed and temporal motif' idea of the tabicl scaling fork, here as directed triangle roles.
Directed address graph L (input address -> output address, dated by the transaction step), hubs (total degree > HUB) removed from the motif graph. For a row at step s, over links dated <= s (all-time) and over links dated s-2..s (recent window):
  trans_src  number of transitive triangles i->j, j->k, i->k in which the address is i (source)
  trans_mid  ... in which it is j (middle)      trans_sink  ... in which it is k (sink)      cyc  number of directed 3-cycles through it
log1p-scaled, 8 features (4 all-time, 4 recent). No labels are used, so no label leak is possible; the check is the noise-column scale (0.003).
Writes data/ellpp_cache/groups5.npz (motif, 8 columns) aligned with groups.npz. Usage: python ellpp_motif.py"""
import os, time
import numpy as np
import polars as pl
from scipy import sparse
from suffstat_pp import D as DDIR
CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
HUB, CAP = 1000, 2500
t0 = time.perf_counter()
g = np.load(os.path.join(CACHE, "groups.npz"), allow_pickle=True)
addr, step = g["addr"], g["step"]
txs = pl.read_csv(os.path.join(DDIR, "txs_features.csv"), columns=["txId", "Time step"]).rename({"Time step": "ts"})
ain = pl.read_csv(os.path.join(DDIR, "AddrTx_edgelist.csv")).unique().rename({"input_address": "a"})
aout = pl.read_csv(os.path.join(DDIR, "TxAddr_edgelist.csv")).unique().rename({"output_address": "b"})
ni, no = ain.group_by("txId").len().rename({"len": "ni"}), aout.group_by("txId").len().rename({"len": "no"})
ok = ni.join(no, on="txId").filter(pl.col("ni") * pl.col("no") <= CAP).select("txId")
pairs = ain.join(ok, on="txId").join(aout, on="txId").join(txs, on="txId").select("a", "b", "ts").unique()
ids = pl.concat([pairs["a"].alias("x"), pairs["b"].alias("x"), pl.Series("x", addr)]).unique().to_frame("x").with_row_index("i")
pairs = pairs.join(ids.rename({"x": "a", "i": "ai"}), on="a").join(ids.rename({"x": "b", "i": "bi"}), on="b").filter(pl.col("ai") != pl.col("bi"))
n = ids.height
src, dst, pts = pairs["ai"].to_numpy(), pairs["bi"].to_numpy(), pairs["ts"].to_numpy()
deg = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
keep = (deg[src] <= HUB) & (deg[dst] <= HUB)
src, dst, pts = src[keep], dst[keep], pts[keep]
print(f"{n:,} nodes, {len(src):,} links after removing hubs (> {HUB} links; {int((deg > HUB).sum()):,} nodes) ({time.perf_counter()-t0:.0f}s)", flush=True)
row_ai = pl.DataFrame({"x": addr}).join(ids, on="x", how="left")["i"].to_numpy()

def roles(m):
    L = sparse.csr_matrix((np.ones(m.sum(), np.float32), (src[m], dst[m])), shape=(n, n))
    L.data[:] = 1.0
    P = L @ L                                   # paths i -> j -> k
    T = P.multiply(L).tocsr()                    # per link i -> k: number of j closing a transitive triangle
    srcc = np.asarray(T.sum(axis=1)).ravel()
    sink = np.asarray(T.sum(axis=0)).ravel()
    mid = np.asarray(L.multiply(L @ L.T).sum(axis=0)).ravel()   # sum over i of L[i,j] * (common out-neighbours of i and j)
    cyc = np.asarray(P.multiply(L.T).sum(axis=1)).ravel()
    return np.stack([srcc, mid, sink, cyc], axis=1)

F = np.zeros((len(step), 8), np.float32)
for s in np.unique(step):
    r = np.where(step == s)[0]
    a = roles(pts <= s)[row_ai[r]]
    b = roles((pts <= s) & (pts >= s - 2))[row_ai[r]]
    F[r] = np.log1p(np.hstack([a, b]))
    print(f"  step {s}: rows {len(r):,}, share with an all-time triangle role {np.mean(a.sum(axis=1) > 0):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
np.savez(os.path.join(CACHE, "groups5.npz"), motif=F)
print("total")
